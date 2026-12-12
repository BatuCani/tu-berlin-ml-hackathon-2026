"""Fine-tune / train the improved CNN on the TU Berlin data with the shared 5-fold split.

python train_cnn2.py --fold 0 --epochs 60 --res 224 --width 48 --seed 1 [--init gcd_w48_r224.pt]
--fold -1 trains on all labelled images. Saves val_/hid_ probabilities under preds/.
"""
from pathlib import Path
import argparse, math, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
from cnn_common import Net, prep_batch, tta_views

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--res", type=int, default=224)
ap.add_argument("--width", type=int, default=48)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--init", default="")
ap.add_argument("--cache", type=int, default=256)
ap.add_argument("--ema", type=float, default=0.0, help="EMA decay, 0 = off")
ap.add_argument("--bb-mult", type=float, default=1.0, help="backbone lr = lr * bb_mult")
ap.add_argument("--joint-gcd", type=float, default=0.0, help="weight of auxiliary GCD loss during fine-tuning")
ap.add_argument("--tag", default="")
ap.add_argument("--groups", action="store_true", help="pseudo-day grouped folds")
ap.add_argument("--folds-csv", default="", help="use fold column of this csv (e.g. teammate folds)")
a = ap.parse_args()

ROOT = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"
torch.manual_seed(a.seed * 100 + a.fold)
rng = np.random.default_rng(a.seed * 100 + a.fold)
K = 7

manifest = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
d = np.load(ROOT / f"cache_{a.cache}.npz")
imgs = torch.from_numpy(d["rgb"]).permute(0, 3, 1, 2).contiguous().to(DEV)
masks = torch.from_numpy(d["mask"]).unsqueeze(1).to(DEV)
is_train = (manifest.split == "train").to_numpy()
tr_all, hid_idx = np.where(is_train)[0], np.where(~is_train)[0]
y_all = manifest.label.fillna(-1).astype(int).to_numpy()
if a.fold >= 0:
    if a.folds_csv:
        fc = pd.read_csv(ROOT / a.folds_csv).set_index("image_id").fold
        fo = fc.loc[manifest.image_id.to_numpy()[tr_all]].to_numpy()
        sp = [(np.where(fo != k)[0], np.where(fo == k)[0]) for k in range(5)]
    elif a.groups:
        g = np.load(ROOT / "pseudo_groups.npy")
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr_all, y_all[tr_all], g)
    else:
        sp = StratifiedKFold(5, shuffle=True, random_state=0).split(tr_all, y_all[tr_all])
    tr, va = list(sp)[a.fold]
    tr_idx, va_idx = tr_all[tr], tr_all[va]
else:
    tr_idx, va_idx = tr_all, np.array([], dtype=int)


def prep(idx, train):
    ii = torch.as_tensor(idx, device=DEV)
    return prep_batch(imgs[ii], masks[ii], a.res, train, DEV)


model = Net(K, a.width).to(DEV).to(memory_format=torch.channels_last)
gcd_head = None
if a.init:
    sd = torch.load(ROOT / a.init, map_location=DEV)
    if a.joint_gcd > 0:
        gcd_head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(model.feat_dim, 6)).to(DEV)
        gcd_head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    missing = model.load_state_dict(sd, strict=False)
    print("init from", a.init, "| missing:", missing.missing_keys)

# one imbalance correction only: sqrt class-balanced sampling (+ light label smoothing)
counts = np.bincount(y_all[tr_idx], minlength=K)
sw = (1.0 / counts[y_all[tr_idx]]) ** 0.5
sw /= sw.sum()
head_params = list(model.head.parameters()) + (list(gcd_head.parameters()) if gcd_head is not None else [])
bb_params = [q for n_, q in model.named_parameters() if not n_.startswith("head.")]
opt = torch.optim.AdamW([{"params": bb_params, "lr": a.lr * a.bb_mult}, {"params": head_params, "lr": a.lr}], weight_decay=5e-4)
if a.joint_gcd > 0:
    gd = np.load(ROOT / "gcd_cache_256.npz")
    _yy, _xx = np.mgrid[:256, :256]
    _circ = np.hypot(_yy - 127.5, _xx - 127.5) <= 128
    g_imgs = torch.from_numpy(gd["rgb"] * _circ[None, :, :, None]).permute(0, 3, 1, 2).contiguous().to(DEV)
    g_y = torch.from_numpy(gd["y"]).to(DEV)
    g_mask = torch.from_numpy(_circ).view(1, 1, 256, 256).to(DEV)
steps = a.epochs * math.ceil(len(tr_idx) / a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * a.bb_mult, a.lr], total_steps=steps,
                                            pct_start=0.1 if a.init else 0.15)
scaler = torch.amp.GradScaler(enabled=AMP)
import copy
ema = copy.deepcopy(model).eval() if a.ema > 0 else None


@torch.no_grad()
def ema_update():
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


@torch.no_grad()
def predict(idx, tta=True):
    net = ema if ema is not None else model
    net.eval()
    out = []
    for s in range(0, len(idx), 128):
        x = prep(idx[s:s + 128], False)
        with torch.autocast(DEV.type, enabled=AMP):
            vs = tta_views(x) if tta else [x]
            out.append(torch.stack([F.softmax(net(v).float(), 1) for v in vs]).mean(0))
    return torch.cat(out).cpu().numpy()


mf1 = lambda y, p: f1_score(y, p, labels=range(K), average="macro", zero_division=0)
tag = a.tag or f"cnn2_r{a.res}_w{a.width}_s{a.seed}{'_gcd' if a.init else ''}"
for ep in range(a.epochs):
    model.train()
    if gcd_head is not None:
        gcd_head.train()
    t0, tot = time.time(), 0.0
    order = rng.choice(tr_idx, size=len(tr_idx), replace=True, p=sw)
    for s in range(0, len(order), a.bs):
        bi = order[s:s + a.bs]
        x, yb = prep(bi, True), torch.from_numpy(y_all[bi]).to(DEV)
        with torch.autocast(DEV.type, enabled=AMP):
            loss = F.cross_entropy(model(x).float(), yb, label_smoothing=0.05)
            if gcd_head is not None:
                gi = torch.randint(0, len(g_y), (len(bi),), device=DEV)
                gx = prep_batch(g_imgs[gi], g_mask.expand(len(bi), -1, -1, -1), a.res, True, DEV, strong_color=True)
                loss = loss + a.joint_gcd * F.cross_entropy(gcd_head(model.features(gx)).float(), g_y[gi], label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            ema_update()
        tot += loss.item() * len(bi)
    msg = f"ep {ep + 1:2d}/{a.epochs} loss {tot / len(order):.3f} {time.time() - t0:.1f}s"
    if len(va_idx) and (ep % 10 == 9 or ep == a.epochs - 1):
        msg += f"  val mF1 {mf1(y_all[va_idx], predict(va_idx, False).argmax(1)):.4f}"
    print(msg, flush=True)

out = ROOT / "preds"
out.mkdir(exist_ok=True)
if len(va_idx):
    pv = predict(va_idx)
    np.save(out / f"val_{tag}_f{a.fold}.npy", pv)
    print(f"final val macro-F1 (TTA) {mf1(y_all[va_idx], pv.argmax(1)):.4f}")
np.save(out / f"hid_{tag}_f{a.fold}.npy", predict(hid_idx))
print("done", tag, a.fold)
