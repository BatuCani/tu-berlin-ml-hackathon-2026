"""Full timm fine-tuning pipeline: grouped CV, bf16, differential LR, EMA, MixUp cool-down, 8x D4 TTA."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader

from dataset import SkyCloudDataset, load_labeled_folds, prepare_sky_images, read_manifest
from fisheye import apply_d4_view
from metrics import compute_metric


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SkyClassifier(nn.Module):
    """timm backbone with Concat(GAP, GMP) for CNNs or Concat(CLS, patch-mean) for ViTs."""

    def __init__(self, model_name: str, num_classes: int, pretrained: bool, img_size: int) -> None:
        super().__init__()
        kwargs = {"pretrained": pretrained, "num_classes": 0}
        try:
            self.backbone = timm.create_model(model_name, img_size=img_size, **kwargs)
        except TypeError:
            self.backbone = timm.create_model(model_name, **kwargs)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            feat = self._pool(self.backbone.forward_features(dummy))
        self.head = nn.Linear(feat.shape[1], num_classes)

    def _pool(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.ndim == 4:
            return torch.cat([feats.mean(dim=(-2, -1)), feats.amax(dim=(-2, -1))], dim=1)
        if feats.ndim == 3:
            num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            cls_tok = feats[:, 0]
            patches = feats[:, num_prefix:].mean(dim=1)
            return torch.cat([cls_tok, patches], dim=1)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._pool(self.backbone.forward_features(x)))


@torch.inference_mode()
def predict_with_tta(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_views: int,
    channels_last: bool,
) -> np.ndarray:
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        logits_sum = None
        for v in range(tta_views):
            xv = apply_d4_view(xb, v) if v > 0 else xb
            if channels_last:
                xv = xv.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xv)
            logits_sum = out.float() if logits_sum is None else logits_sum + out.float()
        preds.append((logits_sum / tta_views).cpu().numpy())
    return np.concatenate(preds, axis=0)


def load_pseudo_labels(
    path: Path | None, data: dict, train: pd.DataFrame, test: pd.DataFrame, classes: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    if path is None:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int64)

    id_col, label, source = data["id_col"], data["label_col"], data["path_col"]
    pseudo = read_manifest(path, data)
    ids = pseudo[id_col]
    if ids.eq("").any() or ids.duplicated().any() or ids.isin(train[id_col]).any():
        raise ValueError("Pseudo-label IDs must be unique, nonempty and disjoint from training IDs")
    indices = pd.Index(test[id_col]).get_indexer(ids)
    if (indices < 0).any():
        raise ValueError("Pseudo-label IDs must exist in data.test_csv")
    root = Path(data["image_dir"])
    labeled = {(root / p).resolve() for p in train[source]}
    if any((root / p).resolve() in labeled for p in test.iloc[indices][source]):
        raise ValueError("Pseudo-label paths overlap labeled training paths")
    labels = pd.Index(classes).get_indexer(pseudo[label].astype(str))
    if (labels < 0).any():
        raise ValueError("Pseudo-label CSV contains unknown class labels")
    return indices, labels


def macro_f1_weights(labels: np.ndarray) -> np.ndarray:
    weights = 1 / np.sqrt(np.bincount(labels)[labels])
    return (weights / weights.mean()).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=str, default=None, help="Comma-separated fold indices, e.g. 0 or 0,1,2")
    parser.add_argument("--pseudo-csv", type=Path, help="Multiclass pseudo-labels for images in data.test_csv")
    parser.add_argument("--pseudo-weight", type=float, default=0.5, help="Loss weight per pseudo-labeled image")
    parser.add_argument("--grad-accum", type=int, default=1, help="Batches per optimizer update")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline dummy smoke-test mode")
    parser.add_argument("--resume", action="store_true", help="Reuse saved fold checkpoints instead of retraining them")
    args = parser.parse_args()
    if not 0.0 <= args.pseudo_weight <= 1.0:
        parser.error("--pseudo-weight must be between 0 and 1")
    if args.grad_accum < 1:
        parser.error("--grad-accum must be at least 1")

    cfg = yaml.safe_load(args.config.read_text())
    tcfg = cfg["train"]
    dcfg = cfg["data"]
    if args.pseudo_csv is not None and cfg["task"] == "multilabel":
        parser.error("--pseudo-csv requires a multiclass task")

    run_name = args.run_name or tcfg["run_name"]
    model_name = args.model_name or tcfg["model_name"]
    img_size = args.img_size or int(tcfg["img_size"])
    epochs = args.epochs or int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    pretrained = False if args.no_pretrained else bool(tcfg["pretrained"])

    seed_everything(int(cfg["seed"]))
    device = select_device()
    print(f"[{run_name}] device={device} model={model_name} size={img_size} batch={batch_size}")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, classes, y = load_labeled_folds(cfg)
    test_df = read_manifest(dcfg["test_csv"], dcfg)
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    pseudo_indices, pseudo_labels = load_pseudo_labels(args.pseudo_csv, dcfg, train_df, test_df, classes)
    train_paths, test_paths = prepare_sky_images(cfg, train_df, test_df, img_size)

    all_folds = sorted(train_df["fold"].unique().tolist())
    active_folds = [int(f) for f in args.folds.split(",")] if args.folds else all_folds
    n_classes = len(classes)
    oof_logits = np.zeros((len(train_df), n_classes), dtype=np.float32)
    test_logits = np.zeros((len(test_df), n_classes), dtype=np.float32)

    pretrained_cfg = timm.get_pretrained_cfg(model_name)
    normalization = {"mean": pretrained_cfg.mean, "std": pretrained_cfg.std}
    test_ds = SkyCloudDataset(test_paths, labels=None, img_size=img_size, task=cfg["task"],
                              is_train=False, **normalization)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    pseudo_paths = [test_paths[i] for i in pseudo_indices]

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    channels_last = bool(tcfg.get("channels_last", False)) and device.type in {"cuda", "mps"}

    for fold in active_folds:
        tr_mask = train_df["fold"].values != fold
        va_mask = train_df["fold"].values == fold

        tr_labels = y[tr_mask]
        tr_weights = np.ones(len(tr_labels) + len(pseudo_paths), dtype=np.float32)
        if cfg["metric"] == "macro_f1" and cfg["task"] == "multiclass":
            tr_weights[:len(tr_labels)] = macro_f1_weights(tr_labels)
        if pseudo_paths:
            tr_weights[len(tr_labels):] = args.pseudo_weight
            tr_labels = np.concatenate([tr_labels, pseudo_labels])
        tr_ds = SkyCloudDataset(
            [train_paths[i] for i in np.where(tr_mask)[0]] + pseudo_paths,
            labels=tr_labels,
            img_size=img_size,
            task=cfg["task"],
            is_train=True,
            use_d4_aug=bool(tcfg["use_d4_aug"]),
            exposure_jitter=float(tcfg["exposure_jitter"]),
            weights=tr_weights,
            **normalization,
        )
        va_ds = SkyCloudDataset(
            [train_paths[i] for i in np.where(va_mask)[0]],
            labels=y[va_mask],
            img_size=img_size,
            task=cfg["task"],
            is_train=False,
            **normalization,
        )
        num_workers = int(tcfg["num_workers"]) if device.type != "cpu" else 0
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                               persistent_workers=(num_workers > 0))

        model = SkyClassifier(model_name, num_classes=n_classes, pretrained=pretrained, img_size=img_size).to(device)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        ckpt_path = out_dir / f"{run_name}_fold{fold}.pt"
        resumed = args.resume and ckpt_path.exists()
        if resumed:
            model.load_state_dict(torch.load(ckpt_path))
            eval_model = model
        ema = ModelEmaV2(model, decay=float(tcfg["ema_decay"])) if tcfg.get("use_ema", True) else None

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(tcfg["backbone_lr"])},
                {"params": model.head.parameters(), "lr": float(tcfg["head_lr"])},
            ],
            weight_decay=float(tcfg["weight_decay"]),
        )
        total_steps = max(1, epochs * math.ceil(len(tr_loader) / args.grad_accum))
        warmup_steps = max(1, int(total_steps * float(tcfg["warmup_ratio"])))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        if cfg["task"] == "multilabel":
            criterion: nn.Module = nn.BCEWithLogitsLoss(reduction="none")
        else:
            ls = 0.0 if cfg["metric"] == "logloss" else float(tcfg["label_smoothing"])
            criterion = nn.CrossEntropyLoss(label_smoothing=ls, reduction="none")

        mixup_alpha = float(tcfg.get("mixup_alpha", 0.0))
        cooldown_epoch = int(epochs * (1.0 - float(tcfg.get("mixup_cooldown_frac", 0.2))))
        accumulation_size = batch_size * args.grad_accum

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(0 if resumed else epochs):
            start = perf_counter()
            model.train()
            for step, (xb, yb, weights) in enumerate(tr_loader, start=1):
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                weights = weights.to(device, non_blocking=True)
                if channels_last:
                    xb = xb.to(memory_format=torch.channels_last)

                use_mixup = mixup_alpha > 0.0 and epoch < cooldown_epoch and len(xb) > 1
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if use_mixup:
                        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                        perm = torch.randperm(len(xb), device=device)
                        xb = lam * xb + (1.0 - lam) * xb[perm]
                    logits = model(xb)
                    per_sample = criterion(logits, yb).reshape(len(xb), -1).mean(dim=1)
                    loss = (per_sample * weights).sum()
                    if use_mixup:
                        mixed = criterion(logits, yb[perm]).reshape(len(xb), -1).mean(dim=1)
                        loss = lam * loss + (1.0 - lam) * (mixed * weights[perm]).sum()

                # Normalize by sample count so a pseudo-only batch keeps its lower weight.
                window_start = ((step - 1) // args.grad_accum) * accumulation_size
                window_size = min(accumulation_size, len(tr_ds) - window_start)
                (loss / window_size).backward()
                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    scheduler.step()
                    if ema is not None:
                        ema.update(model)
                    optimizer.zero_grad(set_to_none=True)

            if device.type == "mps":
                torch.mps.synchronize()
            trained = perf_counter()
            eval_model = ema.module if ema is not None else model
            va_logits = predict_with_tta(eval_model, va_loader, device, tta_views=1, channels_last=channels_last)
            score = compute_metric(y[va_mask], va_logits, cfg["metric"])
            print(f"[{run_name}] fold={fold} epoch={epoch+1}/{epochs} val_{cfg['metric']}={score:.4f} "
                  f"train={trained-start:.2f}s total={perf_counter()-start:.2f}s")

        # A fixed final epoch keeps held-out labels out of checkpoint selection.
        tta_views = int(tcfg["tta_views"])
        start = perf_counter()
        oof_logits[va_mask] = predict_with_tta(eval_model, va_loader, device, tta_views=tta_views, channels_last=channels_last)
        test_logits += predict_with_tta(eval_model, test_loader, device, tta_views=tta_views, channels_last=channels_last) / len(active_folds)
        torch.save({k: v.cpu() for k, v in eval_model.state_dict().items()}, ckpt_path)
        print(f"[{run_name}] fold={fold} tta={tta_views} inference_and_save={perf_counter()-start:.2f}s")

    if len(active_folds) == len(all_folds):
        full_score = compute_metric(y, oof_logits, cfg["metric"])
        print(f"[{run_name}] FULL_OOF_{cfg['metric']}={full_score:.4f}")
        np.save(out_dir / f"oof_{run_name}.npy", oof_logits)
        np.save(out_dir / f"test_{run_name}.npy", test_logits)
    else:
        fold_mask = train_df["fold"].isin(active_folds).values
        part_score = compute_metric(y[fold_mask], oof_logits[fold_mask], cfg["metric"])
        print(f"[{run_name}] PARTIAL_OOF(folds={active_folds})_{cfg['metric']}={part_score:.4f}")


if __name__ == "__main__":
    main()
