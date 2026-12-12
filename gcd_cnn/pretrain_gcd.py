"""Pretrain our own CNN (from scratch) on the external TJNU GCD dataset, 6 classes ("mixed" dropped).

GCD images are square, narrow-field sky photos, so an inscribed circular mask is applied to
match our fisheye input format, and strong colour jitter is used so the network learns
cloud texture/shape rather than GCD's colour balance.

python pretrain_gcd.py --epochs 30 --res 224 --width 48
"""
from pathlib import Path
import argparse, glob, math, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from cnn_common import Net, prep_batch

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--res", type=int, default=224)
ap.add_argument("--width", type=int, default=48)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--out", default="")
a = ap.parse_args()
SIZE = a.size

ROOT = Path(__file__).resolve().parent
CLASSES = ["1_cumulus", "2_altocumulus", "3_cirrus", "4_clearsky", "5_stratocumulus", "6_cumulonimbus"]
DEV = torch.device("cuda")
torch.manual_seed(0)


def load(f):
    with Image.open(f) as im:
        return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))


cache = ROOT / f"gcd_cache_{SIZE}.npz"
if not cache.exists():
    files, labels = [], []
    for ci, c in enumerate(CLASSES):
        fs = sorted(glob.glob(str(ROOT / "gcd" / "GCD" / "*" / c / "*.jpg")))
        files += fs
        labels += [ci] * len(fs)
    with ProcessPoolExecutor(16) as ex:
        imgs = np.stack(list(ex.map(load, files, chunksize=64)))
    np.savez(cache, rgb=imgs, y=np.array(labels))
d = np.load(cache)
imgs_np, y_np = d["rgb"], d["y"]
print("GCD images:", imgs_np.shape, "per class:", np.bincount(y_np))

yy, xx = np.mgrid[:SIZE, :SIZE]
circle = np.hypot(yy - (SIZE - 1) / 2, xx - (SIZE - 1) / 2) <= SIZE / 2
imgs_np = imgs_np * circle[None, :, :, None]
imgs = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).contiguous().to(DEV)
mask = torch.from_numpy(circle).view(1, 1, SIZE, SIZE).to(DEV)
y = torch.from_numpy(y_np).to(DEV)

rng = np.random.default_rng(0)
perm = rng.permutation(len(y_np))
va_idx, tr_idx = perm[:1000], perm[1000:]
counts = np.bincount(y_np[tr_idx], minlength=len(CLASSES))
sw = (1.0 / counts[y_np[tr_idx]]) ** 0.5
sw /= sw.sum()

model = Net(len(CLASSES), a.width).to(DEV).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
steps = a.epochs * math.ceil(len(tr_idx) / a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler()


def batch(idx, train):
    ii = torch.as_tensor(idx, device=DEV)
    return prep_batch(imgs[ii], mask.expand(len(idx), -1, -1, -1), a.res, train, DEV, strong_color=train)


@torch.no_grad()
def evaluate():
    model.eval()
    pred = []
    for s in range(0, len(va_idx), 256):
        with torch.autocast("cuda"):
            pred.append(model(batch(va_idx[s:s + 256], False)).argmax(1))
    return (torch.cat(pred).cpu().numpy() == y_np[va_idx]).mean()


for ep in range(a.epochs):
    model.train()
    t0, tot = time.time(), 0.0
    order = rng.choice(tr_idx, size=len(tr_idx), replace=True, p=sw)
    for s in range(0, len(order), a.bs):
        bi = order[s:s + a.bs]
        with torch.autocast("cuda"):
            loss = F.cross_entropy(model(batch(bi, True)).float(), y[torch.as_tensor(bi, device=DEV)],
                                   label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item() * len(bi)
    print(f"ep {ep + 1:2d}/{a.epochs} loss {tot / len(order):.3f} {time.time() - t0:.1f}s"
          f"  GCD holdout acc {evaluate():.3f}", flush=True)

dst = ROOT / (a.out or f"gcd_w{a.width}_r{a.res}.pt")
torch.save(model.state_dict(), dst)
print("saved", dst.name)
