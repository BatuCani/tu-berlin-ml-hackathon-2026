"""Small CNN trained from scratch on CPU. Usage: python train_cnn.py FOLD [EPOCHS] [RES]

Uses the same 5-fold split as train_gbm.py (seed 0), so out-of-fold probabilities
can be blended. FOLD=-1 trains on all labelled data.
Augmentation: arbitrary rotation + flips (a fisheye sky view has no fixed
orientation), mild brightness/contrast jitter, small zoom.
"""
from pathlib import Path
import sys, time, json, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

torch.set_num_threads(12)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "skyclass-dataset"
K = 7
FOLD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 160
WIDTH = int(sys.argv[4]) if len(sys.argv) > 4 else 32
BS = 32
torch.manual_seed(FOLD + 1)
np.random.seed(FOLD + 1)

manifest = pd.read_csv(DATA / "manifest.csv")
d = np.load(ROOT / "cache_256.npz")
imgs = torch.from_numpy(d["rgb"]).permute(0, 3, 1, 2).contiguous().to(DEV)      # uint8 N,3,256,256
masks = torch.from_numpy(d["mask"]).unsqueeze(1).to(DEV)
is_train = (manifest.split == "train").to_numpy()
tr_idx_all = np.where(is_train)[0]
hid_idx = np.where(~is_train)[0]
y_all = manifest.label.fillna(-1).astype(int).to_numpy()

if FOLD >= 0:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    tr, va = list(skf.split(tr_idx_all, y_all[tr_idx_all]))[FOLD]
    tr_idx, va_idx = tr_idx_all[tr], tr_idx_all[va]
else:
    tr_idx, va_idx = tr_idx_all, np.array([], dtype=int)

MEAN = torch.tensor([0.45, 0.5, 0.6], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.25, 0.25, 0.25], device=DEV).view(1, 3, 1, 1)


def prep(idx, train):
    ii = torch.as_tensor(idx, device=DEV)
    x = imgs[ii].float() / 255.0
    m = masks[ii].float()
    n = x.shape[0]
    if train:
        ang = torch.rand(n, device=DEV) * 2 * math.pi
        scale = 1.0 / (1.0 + 0.15 * torch.rand(n, device=DEV))           # zoom in up to 15%
        flip = torch.where(torch.rand(n, device=DEV) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        theta = torch.stack([torch.stack([cos * flip, -sin, torch.zeros(n, device=DEV)], 1),
                             torch.stack([sin * flip, cos, torch.zeros(n, device=DEV)], 1)], 1)
        grid = F.affine_grid(theta, (n, 3, RES, RES), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        m = F.grid_sample(m, grid, align_corners=False)
        b = 1 + 0.15 * (torch.rand(n, 1, 1, 1, device=DEV) - 0.5)
        c = 1 + 0.2 * (torch.rand(n, 1, 1, 1, device=DEV) - 0.5)
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mu) * c + mu) * b
    else:
        x = F.interpolate(x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
        m = F.interpolate(m, size=(RES, RES), mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    return torch.cat([x * (m > 0.5), m], 1)                  # 4 channels: RGB + mask


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(4, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.body = nn.Sequential(block(w, w, 1), block(w, 2 * w, 2), block(2 * w, 4 * w, 2),
                                  block(4 * w, 8 * w, 2), block(8 * w, 8 * w, 2))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(16 * w, K))

    def forward(self, x):
        x = self.body(self.stem(x))
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)   # avg + max pooling
        return self.head(x)


model = Net(WIDTH).to(DEV).to(memory_format=torch.channels_last)
scaler = torch.amp.GradScaler(enabled=AMP)
counts = np.bincount(y_all[tr_idx], minlength=K)
cw = torch.tensor((counts.sum() / (K * counts)) ** 0.5, dtype=torch.float32, device=DEV)   # softened class weights
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
steps = EPOCHS * math.ceil(len(tr_idx) / BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)

# class-balanced sampling (sqrt) + softened loss weights
sw = (1.0 / counts[y_all[tr_idx]]) ** 0.5
sw = sw / sw.sum()


@torch.no_grad()
def predict(idx, tta=True):
    model.eval()
    out = []
    for s in range(0, len(idx), 64):
        x = prep(idx[s:s + 64], train=False)
        views = [x, x.flip(3), x.rot90(1, (2, 3)), x.rot90(2, (2, 3)), x.rot90(3, (2, 3)),
                 x.flip(2), x.flip(3).rot90(1, (2, 3)), x.flip(2).rot90(1, (2, 3))] if tta else [x]
        with torch.autocast(DEV.type, enabled=AMP):
            out.append(torch.stack([F.softmax(model(v).float(), 1) for v in views]).mean(0))
    return torch.cat(out).cpu().numpy()


def mf1(y, p):
    return f1_score(y, p, labels=range(K), average="macro", zero_division=0)


best, tag = -1, f"cnn_r{RES}_w{WIDTH}_f{FOLD}"
for ep in range(EPOCHS):
    model.train()
    t0, tot = time.time(), 0.0
    order = np.random.choice(tr_idx, size=len(tr_idx), replace=True, p=sw)
    for s in range(0, len(order), BS):
        bi = order[s:s + BS]
        x, yb = prep(bi, train=True), torch.from_numpy(y_all[bi]).to(DEV)
        with torch.autocast(DEV.type, enabled=AMP):
            loss = F.cross_entropy(model(x).float(), yb, weight=cw, label_smoothing=0.05)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item() * len(bi)
    msg = f"ep {ep + 1:2d}/{EPOCHS} loss {tot / len(order):.3f} {time.time() - t0:.0f}s"
    if len(va_idx) and (ep % 5 == 4 or ep >= EPOCHS - 5):
        p = predict(va_idx, tta=False)
        msg += f"  val macro-F1 {mf1(y_all[va_idx], p.argmax(1)):.4f}"
    print(msg, flush=True)

torch.save(model.state_dict(), ROOT / f"{tag}.pt")
if len(va_idx):
    pv = predict(va_idx)
    np.save(ROOT / f"val_{tag}.npy", pv)
    print(f"final val macro-F1 (TTA) {mf1(y_all[va_idx], pv.argmax(1)):.4f}")
np.save(ROOT / f"hid_{tag}.npy", predict(hid_idx))
print("done", tag)
