"""Every place in a straightened strip gets a short code, and one sheet keeps one code along the whole centimetre.

Depth stays sharp while the length is squeezed, so the middle of the network sees the whole strip at once."""

import torch
import torch.nn.functional as F
from torch import nn

GRID = (6, 128, 160)  # heights, stations and depths that get a code


class Point(nn.Linear):
    """A 1x1x1 convolution as a matrix, since torch's own hangs on some processors in half precision."""

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1).contiguous(memory_format=torch.channels_last_3d)


class Block(nn.Module):
    def __init__(self, c, long=7):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.a = nn.Conv3d(c, c, 3, padding=1)
        self.l = nn.Conv3d(c, c, (1, long, 3), padding=(0, long // 2, 1))
        self.o = Point(c, c)

    def forward(self, x):
        return x + self.o(F.silu(self.n2(self.l(F.silu(self.a(self.n1(x)))))))


class Light(nn.Module):
    """The sharpest level, kept cheap."""

    def __init__(self, c):
        super().__init__()
        self.n, self.a, self.o = nn.GroupNorm(8, c), nn.Conv3d(c, c, 3, padding=1), Point(c, c)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=x.device.type == "cuda", dtype=torch.bfloat16):
            return x + self.o(F.silu(self.a(F.silu(self.n(x.float())))))


class Attend(nn.Module):
    def __init__(self, c, places, heads=6):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.q, self.o = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.m = nn.Sequential(nn.Linear(c, 3 * c), nn.SiLU(), nn.Linear(3 * c, c))
        self.pos = nn.Parameter(torch.zeros(1, places, c))

    def forward(self, x):
        b, c, *grid = x.shape
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.q(self.n1(t + self.pos)).reshape(b, -1, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        t = t + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, -1, c))
        return (t + self.m(self.n2(t))).transpose(1, 2).reshape(b, c, *grid)


def stack(c, n, sharpest):
    return nn.Sequential(*(Light(c) if sharpest else Block(c) for _ in range(n)))


class SameSheet(nn.Module):
    """A strip (batch, 1, 12, 256, 160) to unit codes (batch, code, 6, 128, 160)."""

    def __init__(self, widths=(24, 64, 128, 192), depths=(1, 3, 2, 3), code=32):
        super().__init__()
        squeeze = [(1, 2, 2), (2, 2, 2), (1, 2, 2)]
        levels = list(zip(widths, depths))[:3]
        steps = list(zip(widths, widths[1:], squeeze))
        self.stem = nn.Conv3d(3, widths[0], (4, 4, 5), stride=(2, 2, 1), padding=(1, 1, 2))
        self.down = nn.ModuleList(stack(c, n, i == 0) for i, (c, n) in enumerate(levels))
        self.join = nn.ModuleList(nn.Conv3d(a, b, k, stride=k) for a, b, k in steps)
        self.mid = nn.Sequential(Block(widths[3]), *(Attend(widths[3], 3 * 16 * 20) for _ in range(depths[3])))
        self.lift = nn.ModuleList(nn.ConvTranspose3d(b, a, k, stride=k) for a, b, k in steps)
        self.mix = nn.ModuleList(Point(2 * c, c) for c in widths[:3])
        self.up = nn.ModuleList(stack(c, n, i == 0) for i, (c, n) in enumerate(levels))
        self.head = nn.Sequential(nn.GroupNorm(8, widths[0]), nn.SiLU(), Point(widths[0], code))
        self.sharp = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        b, _, h, s, d = x.shape
        depth = torch.linspace(-1, 1, d, device=x.device, dtype=x.dtype).expand(b, 1, h, s, d)
        x, kept = self.stem(torch.cat([x, depth, depth.abs()], 1)), []
        for level, join in zip(self.down, self.join):
            kept.append(level(x))
            x = join(kept[-1])
        x = self.mid(x)
        for level, lift, mix, before in reversed(list(zip(self.up, self.lift, self.mix, kept))):
            x = level(mix(torch.cat([lift(x), before], 1)))
        return F.normalize(self.head(x).float(), dim=1)


def load(weights, device):
    saved = torch.load(weights, map_location="cpu")
    net = SameSheet().eval()
    net.load_state_dict(saved.get("net", saved))
    return net.to(device, memory_format=torch.channels_last_3d)
