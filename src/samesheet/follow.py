"""Follow sheets from points: where each point's sheet is up to 5 mm either way, and how sure the network is there."""

from typing import NamedTuple

import numpy as np
import torch

from .directions import CELL, Directions
from .net import GRID
from .strip import DEPTHS, REACH, STATIONS, STEP, guides, outward, straighten

TOGETHER = (50, 200)  # starts this close, up the roll and round it, share one piece of scan
NEAR = 4  # odds within this many voxels of the best guess count towards sureness


class Tracks(NamedTuple):
    at: np.ndarray  # (points, stations, 3): x y z in scan voxels
    sure: np.ndarray  # (points, stations): 0 to 1
    mm: np.ndarray  # (stations,): how far along from the start


def level(strip):
    x = torch.from_numpy(strip).float()
    on = x > 0
    return torch.where(on, (x - x[on].mean()) / (x[on].std() + 1), torch.full_like(x, -2.0)) if on.any() else x - 2


def same(net, strip, device):
    """The depth of the start's sheet at every station, and the share of the odds near it."""
    x = level(strip.scan)[None, None].to(device).contiguous(memory_format=torch.channels_last_3d)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        codes = net(x)[0].float()
    row, start, middle = GRID[0] // 2 - 1, GRID[1] // 2, DEPTHS // 2
    sheet = codes[:, row, start, middle - 1 : middle + 1].mean(-1)
    with torch.inference_mode():
        odds = (torch.einsum("c,csd->sd", sheet / sheet.norm(), codes[:, row]) * net.sharp.exp() * 4).softmax(-1)
        best = odds.argmax(-1)
        near = (torch.arange(DEPTHS, device=device) - best[:, None]).abs() <= NEAR
    return best.cpu().numpy(), (odds * near).sum(-1).cpu().numpy(), row


def place(strip, depth, row):
    """Depths at every second station of one height, as x y z in the scan."""
    station = np.arange(GRID[1]) * 2
    middle = (strip.base[2 * row : 2 * row + 2, station] + strip.base[2 * row : 2 * row + 2, station + 1]).mean(0) / 2
    return (middle + ((depth - (DEPTHS - 1) / 2) * strip.voxel)[:, None] * strip.across[station])[:, ::-1]


def neighbours(points, voxel):
    """Lots of points that can share a piece of scan: each is everything left that lies close to the first point left."""
    left, reach = np.arange(len(points)), np.array([TOGETHER[0], TOGETHER[1], TOGETHER[1]]) * voxel
    while len(left):
        close = (abs(points[left] - points[left[0]]) <= reach).all(1)
        yield left[close]
        left = left[~close]


def follow(scan, points, net, um, centre=None, before=None, keep=lambda tracks: None, say=print):
    """points: x y z in voxels of the scan, which are um across. centre: x y of the roll's middle for each point, if known.
    before: tracks from a run that was cut short, to carry on from. keep: called with the tracks so far after every lot."""
    device, voxel, points = net.sharp.device, STEP / um, np.asarray(points, float)[:, ::-1]
    middle = None if centre is None else np.c_[np.zeros(len(points)), np.asarray(centre, float)[:, ::-1]]
    mm = (np.arange(GRID[1]) * 2 + 0.5 - STATIONS / 2) * 4 * STEP / 1000
    tracks = before or Tracks(np.full((len(points), GRID[1], 3), np.nan), np.zeros((len(points), GRID[1])), mm)
    at, sure, left = tracks.at, tracks.sure, np.flatnonzero(np.isnan(tracks.at).all((1, 2)))
    lots, reach = [left[lot] for lot in neighbours(points[left], voxel)], np.array([REACH[0], REACH[1], REACH[1]]) * voxel
    for done, lot in enumerate(lots, 1):
        lo = np.maximum((points[lot].min(0) - reach).astype(int), 0) // CELL * CELL
        hi = lo + np.ceil((points[lot].max(0) + reach - lo) / CELL).astype(int) * CELL
        piece = scan.box(lo, hi)
        if not piece.any():
            say(f"{done}/{len(lots)}: nothing scanned near {len(lot)} points", flush=True)
            continue
        field, starts = Directions(piece), points[lot] - lo
        out = outward(field, starts, None if middle is None else middle[lot] - lo)
        for i, *guide in zip(lot, *guides(field, starts, out, voxel)):
            strip = straighten(piece, *guide, voxel)
            depth, sure[i], row = same(net, strip, device)
            at[i] = place(strip, depth, row) + lo[::-1]
        say(f"{done}/{len(lots)}: followed {len(lot)} points", flush=True)
        keep(tracks)
    return tracks
