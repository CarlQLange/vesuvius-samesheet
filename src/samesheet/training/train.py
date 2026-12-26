"""Teach the network that places on one hand-traced sheet share a code.

A place is asked about, the network says how alike every other place looks at each station, and it should pick the depth where
the same sheet runs. Strips are bent, stretched, flipped and smeared as they go in, so it has to carry sheets across crushed places."""

import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..net import GRID, Attend, Block, Light, SameSheet
from ..strip import DEPTHS, HEIGHTS, STATIONS
from ..follow import level
from .strips import LAPS, NONE

ROWS, SPAN, _ = GRID
ASKED = 96  # places asked about in a strip
FAR = ((60, 180), (180, 360), (360, 540), (540, 1024))  # distances to report, in strip voxels
FULL = 0.7  # of the run at the full rate, then down to a thirtieth


def load(path):
    d = np.load(path)
    return {k: torch.from_numpy(d[k]) for k in ("ct", "lap", "Y")}


def aside(path):
    """Every eighth box is kept aside to see how it's getting on."""
    return int(path.stem[-4:]) % 8 == 7


def plain(box, i):
    depth = box["Y"][i].float()
    return level(box["ct"][i].numpy()), depth[box["lap"][i] != NONE]


def wave(n, size, rng):
    """A slow random curve."""
    t = torch.linspace(0, 1, n)
    return sum(rng.gauss(0, 1) * size / k * torch.sin(2 * math.pi * (k * t / 2 + rng.random())) for k in range(1, 6)) / 1.5


def bend(x, depth, rng):
    zoom = math.exp(rng.uniform(-0.3, 0.3))
    shift = wave(STATIONS, rng.uniform(0, 7), rng)[None] + wave(HEIGHTS, rng.uniform(0, 2), rng)[:, None] + rng.uniform(-14, 14)
    at = (torch.arange(DEPTHS) + 0.5 - DEPTHS / 2)[None, None] * zoom + shift[..., None] + DEPTHS / 2 - 0.5
    low = at.floor().clamp(0, DEPTHS - 2).long()
    part = (at - low).clamp(0, 1)
    x = torch.where((at < 0) | (at > DEPTHS - 1), -2.0, torch.gather(x, 2, low) * (1 - part) + torch.gather(x, 2, low + 1) * part)
    depth = (depth - shift) / zoom
    return x, torch.where(depth.abs() < DEPTHS / 2 - 1, depth, torch.nan)


def smear(x, rng):
    """Blur the layers out of sight for a stretch, as crushing does."""
    n = rng.randint(6, 40)
    s = rng.randrange(STATIONS - n)
    m = rng.randint(20, DEPTHS)
    d = rng.randrange(DEPTHS - m + 1)
    patch, how, wide = x[:, s : s + n, d : d + m], rng.random(), rng.choice((5, 11, 21))
    if how < 0.7:
        flat = F.avg_pool1d(patch.reshape(-1, 1, m), wide, 1, wide // 2, count_include_pad=False).reshape(patch.shape)
    else:
        flat = patch.mean() + 0 * patch
    x[:, s : s + n, d : d + m] = flat + torch.randn_like(patch) * 0.4 * how


def varied(box, i, rng):
    x, depth = bend(*plain(box, i), rng)
    if rng.random() < 0.5:
        x, depth = x.flip(1), depth.flip(2)
    if rng.random() < 0.5:
        x, depth = x.flip(0), depth.flip(1)
    if rng.random() < 0.5:
        x, depth = x.flip(2), -depth
    if rng.random() < 0.6:
        for _ in range(rng.randint(1, 3)):
            smear(x, rng)
    return x * math.exp(rng.uniform(-0.3, 0.3)) + rng.uniform(-0.3, 0.3) + torch.randn_like(x) * rng.uniform(0, 0.4), depth


def questions(depth, rng, anchors=6, rows=2):
    """Places to ask about (row, station, depth below, part of the way to the next), the rows to answer at,
    where each place's own sheet is there, and where every sheet is."""
    laps = len(depth)
    depth = torch.nanmean(depth.reshape(laps, ROWS, 2, SPAN, 2).permute(0, 1, 3, 2, 4).reshape(laps, ROWS, SPAN, 4), -1)
    asked, own, n = torch.zeros(ASKED, 4), torch.zeros(ASKED, dtype=torch.long), 0
    where = rng.sample(range(ROWS), rows)
    for _ in range(anchors):
        s, h = rng.randrange(SPAN), rng.randrange(ROWS)
        here = torch.isfinite(depth[:, h, s]).nonzero()[:, 0][: ASKED - n]
        m = len(here)
        if m:
            d = depth[here, h, s] + DEPTHS / 2 - 0.5
            low = d.floor().clamp(0, DEPTHS - 2)
            asked[n : n + m] = torch.stack([torch.full((m,), h), torch.full((m,), s), low, d - low], 1)
            own[n : n + m] = here
            n += m
    every = torch.full((LAPS, rows, SPAN), float("nan"))
    every[: min(laps, LAPS)] = depth[:LAPS, where]
    own = own.clamp(max=LAPS - 1)
    target = every[own]
    target[n:] = float("nan")
    return asked, own, torch.tensor(where), target, every


def answer(codes, asked, sharp):
    """The loss, and how many answers fell nearest the right sheet at each distance, out of how many."""
    asked, own, where, target, every = (torch.stack(v).to(codes.device, non_blocking=True) for v in zip(*asked))
    strip = torch.arange(len(codes), device=codes.device)[:, None]
    (h, s, d), part = asked[..., :3].long().unbind(-1), asked[..., 3:]
    code = F.normalize(codes[strip, :, h, s, d] * (1 - part) + codes[strip, :, h, s, d + 1] * part, dim=-1)
    alike = torch.einsum("bqc,brcsd->bqrsd", code, codes[strip, :, where]) * sharp.exp() * 4
    known, goal = torch.isfinite(target), torch.nan_to_num(target) + DEPTHS / 2 - 0.5
    low = goal.floor().clamp(0, DEPTHS - 2).long()
    odds = lambda at: alike.log_softmax(-1).gather(-1, at[..., None])[..., 0]
    loss = -(odds(low) * (1 - goal + low) + odds(low + 1) * (goal - low)) * known
    each = loss.sum((1, 2, 3)) / known.sum((1, 2, 3)).clamp(min=1)
    with torch.no_grad():
        best = alike.argmax(-1) - DEPTHS / 2 + 0.5
        nearest = torch.stack([(torch.nan_to_num(e, nan=1e4)[None] - b[:, None]).abs().argmin(1) for e, b in zip(every, best)])
        apart = ((torch.arange(SPAN, device=codes.device) - s[..., None]).abs() * 8)[:, :, None].expand_as(known)
        right = nearest == own[..., None, None]
        bands = [known & (apart >= a) & (apart < b) for a, b in FAR]
        tally = torch.stack([torch.stack([(right & k).sum(), k.sum()]) for k in bands]).float()
    return each.sum() / known.any((1, 2, 3)).sum().clamp(min=1), tally


def shares(tallies):
    right, of = sum(tallies).cpu().T
    return " ".join(f"{v:.3f}" for v in right / of.clamp(min=1))


def rate(step, steps, top):
    down = max((step / steps - FULL) / (1 - FULL), 0)
    return top * min(1, (step + 1) / 300) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * down)))


def fresh():
    """A new network, whose blocks start by passing everything straight through."""
    net = SameSheet()
    for part in net.modules():
        if isinstance(part, (Block, Light, Attend)):
            nn.init.zeros_(part.o.weight)
        if isinstance(part, Attend):
            nn.init.zeros_(part.m[-1].weight)
            nn.init.normal_(part.pos, std=0.02)
    return net


def batches(boxes, size, rng):
    """Strips in equal shares from each scroll, varied on spare threads, one batch ahead."""
    scrolls = sorted({name for name, _ in boxes})
    by = {s: [box for name, box in boxes if name == s] for s in scrolls}

    def one(job):
        box, i, dice = job
        x, depth = varied(box, i, dice)
        return x, questions(depth, dice)

    def batch():
        picked = [rng.choice(by[rng.choice(scrolls)]) for _ in range(size)]
        dice = [random.Random(rng.random()) for _ in picked]
        jobs = [(box, d.randrange(len(box["ct"])), d) for box, d in zip(picked, dice)]
        strips, asked = zip(*workers.map(one, jobs))
        return torch.stack(strips)[:, None], asked

    with ThreadPoolExecutor(8) as workers, ThreadPoolExecutor(1) as ahead:
        ready = ahead.submit(batch)
        while True:
            now, ready = ready.result(), ahead.submit(batch)
            yield now


def look(net, boxes, device):
    """How often it finds the right sheet on the boxes kept aside, scroll by scroll."""
    net.eval()
    dice, tallies = random.Random(1), {}
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for name, box in boxes:
            for i in range(0, len(box["ct"]), 5):
                x, depth = plain(box, i)
                codes = net(x[None, None].to(device, memory_format=torch.channels_last_3d))
                tallies.setdefault(name, []).append(answer(codes, [questions(depth, dice, 12)], net.sharp)[1])
    net.train()
    return ", ".join(f"{name} {shares(t)}" for name, t in tallies.items())


def train(folder, out, steps=8000, size=24, parts=1, top=1.1e-3, device="cuda" if torch.cuda.is_available() else "cpu"):
    """Train on the boxes in a folder. Stop it any time: the same command carries on from the last 500 steps."""
    torch.manual_seed(0)
    paths = sorted(p for p in Path(folder).glob("PHerc*.npz") if not p.stem.endswith(".part"))
    boxes = [(p.stem.split("_")[0], load(p), aside(p)) for p in paths]
    lessons, kept = ([(n, b) for n, b, a in boxes if a == which] for which in (False, True))
    if not lessons:
        raise SystemExit(f"no strips in {folder}")
    out, step, rng = Path(out), 0, random.Random(0)
    out.mkdir(parents=True, exist_ok=True)
    net = fresh().to(device, memory_format=torch.channels_last_3d)
    groups = [{"params": [p for p in net.parameters() if (p.ndim > 1) == big], "weight_decay": 0.02 * big} for big in (True, False)]
    opt = torch.optim.AdamW(groups, lr=top, betas=(0.9, 0.98))
    if (out / "last.pt").exists():
        last = torch.load(out / "last.pt", map_location=device)
        net.load_state_dict(last["net"])
        opt.load_state_dict(last["opt"])
        step = last["step"]
        rng.seed(step)
    losses, tallies, stuck = [], [], 0
    for strips, asked in batches(lessons, size, rng):
        if step >= steps:
            break
        for g in opt.param_groups:
            g["lr"] = rate(step, steps, top)
        opt.zero_grad(set_to_none=True)
        for i in range(0, size, size // parts):
            now = slice(i, i + size // parts)
            with torch.autocast(device, dtype=torch.bfloat16):
                codes = net(strips[now].to(device, memory_format=torch.channels_last_3d, non_blocking=True))
            loss, tally = answer(codes, asked[now], net.sharp)
            (loss / parts).backward()
            losses.append(loss.detach())
            tallies.append(tally)
        stuck = 0 if torch.isfinite(nn.utils.clip_grad_norm_(net.parameters(), 1.0)) else stuck + 1
        if stuck >= 20:
            raise SystemExit("the slopes keep coming out as not a number")
        if not stuck:
            opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step} of {steps}: loss {torch.stack(losses).mean():.3f}, right by distance {shares(tallies)}", flush=True)
            losses, tallies = [], []
        if step % 500 == 0 or step == steps:
            print(f"  kept aside: {look(net, kept, device)}", flush=True)
            half = out / "last.part"
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, half)
            os.replace(half, out / "last.pt")
            torch.save(net.state_dict(), out / "samesheet.pt")
