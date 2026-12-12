"""Full timm fine-tuning pipeline: grouped CV, bf16, differential LR, EMA, MixUp cool-down, 8x D4 TTA."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader

from dataset import SkyCloudDataset, make_grouped_folds, prepare_cropped_cache
from fisheye import apply_d4_view
from metrics import compute_metric, is_higher_better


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
        kwargs = {"pretrained": pretrained, "num_classes": 0, "global_pool": ""}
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
            if channels_last and device.type == "cuda":
                xv = xv.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xv)
            logits_sum = out.float() if logits_sum is None else logits_sum + out.float()
        preds.append((logits_sum / tta_views).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=str, default=None, help="Comma-separated fold indices, e.g. 0 or 0,1,2")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline dummy smoke-test mode")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    tcfg = cfg["train"]
    dcfg = cfg["data"]

    run_name = args.run_name or tcfg["run_name"]
    model_name = args.model_name or tcfg["model_name"]
    img_size = args.img_size or int(tcfg["img_size"])
    epochs = args.epochs or int(tcfg["epochs"])
    pretrained = False if args.no_pretrained else bool(tcfg["pretrained"])

    seed_everything(int(cfg["seed"]))
    device = select_device()
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(dcfg["train_csv"])
    test_df = pd.read_csv(dcfg["test_csv"])
    img_root = Path(dcfg["image_dir"])

    label_col = dcfg["label_col"]
    if cfg["task"] == "multilabel":
        classes = label_col if isinstance(label_col, list) else [c.strip() for c in label_col.split(",")]
        y = train_df[classes].values.astype(np.float32)
    else:
        classes = sorted(train_df[label_col].astype(str).unique().tolist())
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = train_df[label_col].astype(str).map(cls_to_idx).values

    folds_path = out_dir / "folds.csv"
    if folds_path.exists():
        train_df = pd.read_csv(folds_path)
    else:
        train_df = make_grouped_folds(
            train_df,
            label_col=classes if cfg["task"] == "multilabel" else label_col,
            group_col=dcfg["group_col"],
            n_splits=int(dcfg["n_splits"]),
            seed=int(cfg["seed"]),
        )
        train_df.to_csv(folds_path, index=False)
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    cache_dir = Path(dcfg["cache_dir"])
    train_paths, circle = prepare_cropped_cache(
        [img_root / p for p in train_df[dcfg["path_col"]]],
        cache_dir,
        img_size=img_size,
        radius_scale=cfg["fisheye"]["fov_radius_scale"],
        fill_mode=cfg["fisheye"]["fill_mode"],
    )
    test_paths, _ = prepare_cropped_cache(
        [img_root / p for p in test_df[dcfg["path_col"]]],
        cache_dir,
        img_size=img_size,
        circle=circle,
        radius_scale=cfg["fisheye"]["fov_radius_scale"],
        fill_mode=cfg["fisheye"]["fill_mode"],
    )

    all_folds = sorted(train_df["fold"].unique().tolist())
    active_folds = [int(f) for f in args.folds.split(",")] if args.folds else all_folds
    n_classes = len(classes)
    oof_logits = np.zeros((len(train_df), n_classes), dtype=np.float32)
    test_logits = np.zeros((len(test_df), n_classes), dtype=np.float32)

    test_ds = SkyCloudDataset(test_paths, labels=None, img_size=img_size, task=cfg["task"], is_train=False)
    test_loader = DataLoader(test_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, num_workers=0)

    higher = is_higher_better(cfg["metric"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    channels_last = bool(tcfg.get("channels_last", False)) and device.type == "cuda"

    for fold in active_folds:
        tr_mask = train_df["fold"].values != fold
        va_mask = train_df["fold"].values == fold

        tr_ds = SkyCloudDataset(
            [train_paths[i] for i in np.where(tr_mask)[0]],
            labels=y[tr_mask],
            img_size=img_size,
            task=cfg["task"],
            is_train=True,
            use_d4_aug=bool(tcfg["use_d4_aug"]),
            exposure_jitter=float(tcfg["exposure_jitter"]),
        )
        va_ds = SkyCloudDataset(
            [train_paths[i] for i in np.where(va_mask)[0]],
            labels=y[va_mask],
            img_size=img_size,
            task=cfg["task"],
            is_train=False,
        )
        num_workers = int(tcfg["num_workers"]) if device.type == "cuda" else 0
        tr_loader = DataLoader(
            tr_ds,
            batch_size=int(tcfg["batch_size"]),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        va_loader = DataLoader(va_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, num_workers=num_workers)

        model = SkyClassifier(model_name, num_classes=n_classes, pretrained=pretrained, img_size=img_size).to(device)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        ema = ModelEmaV2(model, decay=float(tcfg["ema_decay"])) if tcfg.get("use_ema", True) else None

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(tcfg["backbone_lr"])},
                {"params": model.head.parameters(), "lr": float(tcfg["head_lr"])},
            ],
            weight_decay=float(tcfg["weight_decay"]),
        )
        total_steps = max(1, epochs * len(tr_loader))
        warmup_steps = max(1, int(total_steps * float(tcfg["warmup_ratio"])))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        if cfg["task"] == "multilabel":
            criterion: nn.Module = nn.BCEWithLogitsLoss()
        else:
            ls = 0.0 if cfg["metric"] == "logloss" else float(tcfg["label_smoothing"])
            criterion = nn.CrossEntropyLoss(label_smoothing=ls)

        best_score = -1e9 if higher else 1e9
        best_va_logits = None
        best_state = None
        mixup_alpha = float(tcfg.get("mixup_alpha", 0.0))
        cooldown_epoch = int(epochs * (1.0 - float(tcfg.get("mixup_cooldown_frac", 0.2))))

        for epoch in range(epochs):
            model.train()
            for xb, yb in tr_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                if channels_last:
                    xb = xb.to(memory_format=torch.channels_last)

                use_mixup = mixup_alpha > 0.0 and epoch < cooldown_epoch and len(xb) > 1
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if use_mixup:
                        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                        perm = torch.randperm(len(xb), device=device)
                        xb = lam * xb + (1.0 - lam) * xb[perm]
                        logits = model(xb)
                        loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
                    else:
                        logits = model(xb)
                        loss = criterion(logits, yb)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                if ema is not None:
                    ema.update(model)

            eval_model = ema.module if ema is not None else model
            va_logits = predict_with_tta(eval_model, va_loader, device, tta_views=1, channels_last=channels_last)
            score = compute_metric(y[va_mask], va_logits, cfg["metric"])
            improved = (score > best_score) if higher else (score < best_score)
            if improved:
                best_score = score
                best_va_logits = va_logits
                best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            print(f"[{run_name}] fold={fold} epoch={epoch+1}/{epochs} val_{cfg['metric']}={score:.4f} best={best_score:.4f}")

        # Reload best weights for final TTA inference on val & test
        assert best_state is not None
        eval_model = ema.module if ema is not None else model
        eval_model.load_state_dict(best_state)
        tta_views = int(tcfg["tta_views"])
        oof_logits[va_mask] = predict_with_tta(eval_model, va_loader, device, tta_views=tta_views, channels_last=channels_last)
        test_logits += predict_with_tta(eval_model, test_loader, device, tta_views=tta_views, channels_last=channels_last) / len(active_folds)
        torch.save(best_state, out_dir / f"{run_name}_fold{fold}.pt")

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
