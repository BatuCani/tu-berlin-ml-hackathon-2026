"""Shared CNN pieces: 6-channel physics-informed input, masked pooling, GPU augmentation.

Input channels: normalised RGB, normalised blue-red ratio (NBRR), radial distance from
zenith (0 centre -> 1 horizon), fisheye mask. Everything outside the mask is zero.
Augmentation keeps fisheye geometry: any rotation + flip, at most 5% zoom, mild photometric
jitter only (strong white-balance / brightness / haze jitter would erase class cues).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.45, 0.5, 0.6)
STD = (0.25, 0.25, 0.25)
IN_CH = 6


def _radial(res, device):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, res, device=device),
                            torch.linspace(-1, 1, res, device=device), indexing="ij")
    return torch.sqrt(xx ** 2 + yy ** 2).clamp(max=1.0).view(1, 1, res, res)


def prep_batch(x_u8, m, res, train, device, strong_color=False):
    """x_u8: uint8 (N,3,H,W) on device; m: (N,1,H,W) bool/float mask on device.

    strong_color: heavy white-balance / saturation / gamma jitter, used only when
    pretraining on the external GCD data so the network does not rely on its colours.
    """
    x = x_u8.float() / 255.0
    m = m.float()
    n = x.shape[0]
    if train:
        ang = torch.rand(n, device=device) * 2 * math.pi
        scale = 1.0 / (1.0 + 0.05 * torch.rand(n, device=device))
        flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        z = torch.zeros(n, device=device)
        theta = torch.stack([torch.stack([cos * flip, -sin, z], 1),
                             torch.stack([sin * flip, cos, z], 1)], 1)
        grid = F.affine_grid(theta, (n, 3, res, res), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        m = F.grid_sample(m, grid, align_corners=False)
        b = 1 + 0.10 * (torch.rand(n, 1, 1, 1, device=device) - 0.5)      # +-5% brightness
        c = 1 + 0.10 * (torch.rand(n, 1, 1, 1, device=device) - 0.5)      # +-5% contrast
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (((x - mu) * c + mu) * b).clamp(0, 1)
        if strong_color:
            gain = 1 + 0.4 * (torch.rand(n, 3, 1, 1, device=device) - 0.5)      # white balance +-20%
            gray = x.mean(1, keepdim=True)
            sat = 0.4 + 0.8 * torch.rand(n, 1, 1, 1, device=device)            # saturation 0.4-1.2
            gamma = torch.exp(0.5 * (torch.rand(n, 1, 1, 1, device=device) - 0.5))
            x = ((gray + (x - gray) * sat) * gain).clamp(1e-4, 1) ** gamma
    else:
        x = F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
        m = F.interpolate(m, size=(res, res), mode="bilinear", align_corners=False)
    m = (m > 0.5).float()
    r, b_ = x[:, 0:1], x[:, 2:3]
    nbrr = (b_ - r) / (b_ + r + 1e-3)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    rgb = (x - mean) / std
    rad = _radial(res, device).expand(n, -1, -1, -1)
    return torch.cat([rgb * m, nbrr * m * 3.0, rad * m, m], 1)


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Net(nn.Module):
    """Small ResNet-like CNN with masked avg+max+std pooling over the fisheye circle."""

    def __init__(self, n_classes, w=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(IN_CH, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.body = nn.Sequential(block(w, w, 1), block(w, 2 * w, 2), block(2 * w, 4 * w, 2),
                                  block(4 * w, 8 * w, 2), block(8 * w, 8 * w, 2))
        self.feat_dim = 24 * w
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feat_dim, n_classes))

    def features(self, x):
        mask = x[:, -1:]
        f = self.body(self.stem(x))
        mk = F.adaptive_max_pool2d(mask, f.shape[-2:])                 # cells touching the circle
        cnt = mk.sum((2, 3)).clamp(min=1.0)
        avg = (f * mk).sum((2, 3)) / cnt
        mx = (f * mk - (1 - mk) * 1e4).amax((2, 3))
        var = ((f - avg[..., None, None]) ** 2 * mk).sum((2, 3)) / cnt
        return torch.cat([avg, mx, var.clamp(min=1e-6).sqrt()], 1)

    def forward(self, x):
        return self.head(self.features(x))


def tta_views(x):
    return [x, x.flip(3), x.rot90(1, (2, 3)), x.rot90(2, (2, 3)), x.rot90(3, (2, 3)),
            x.flip(2), x.flip(3).rot90(1, (2, 3)), x.flip(2).rot90(1, (2, 3))]
