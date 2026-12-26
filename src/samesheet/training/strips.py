"""Straightened strips of scan with the depth of every traced lap in them: what the network learns from."""

import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..directions import directions
from ..scan import Scan
from ..strip import DEPTHS, HEIGHTS, RISE, STATIONS, STEP, guides, outward, straighten, unit
from .traces import SOURCES, angle, inside, traces

BOX = np.array([90, 600, 600])  # half its size, in strip voxels
STRIPS = 16  # in a box
LAPS = 40  # at most, in a strip
NONE = 99999


def frame(strip):
    """Along the sheets, across them and up, at every station."""
    middle = strip.base.mean(0)
    along = np.gradient(middle, axis=0)
    along = unit(along - (along * strip.across).sum(-1, keepdims=True) * strip.across)
    up = np.cross(along, strip.across)
    return middle, along, strip.across, unit(up * np.sign(up[:, :1]))


def placed(strip, points):
    """Points in the strip's own terms: nearest station, row, depth, and how far off that station's plane."""
    middle, along, across, up = frame(strip)
    tree, voxel = cKDTree(middle[:, 1:]), strip.voxel
    station = tree.query(points[:, 1:])[1]
    for _ in range(2):  # a tilted strip leans away from its middle, so look again from the right height
        height = ((points - middle[station]) * up[station]).sum(1)
        station = tree.query((points - height[:, None] * up[station])[:, 1:])[1]
    apart = points - middle[station]
    how = lambda axis: (apart * axis[station]).sum(1) / voxel
    return station, np.rint(how(up) / RISE + (HEIGHTS - 1) / 2).astype(int), how(across), how(along)


def labels(strip, points, turns, laps, angle_at):
    """Names of the laps in a strip and their depths, (laps, heights, stations). None if the tracing says too little or contradicts itself.

    A lap that crosses its mesh's seam gets two names, which does no harm: names are only compared at one station."""
    edge = 85 * strip.voxel
    near = ((points > strip.base.min((0, 1)) - edge) & (points < strip.base.max((0, 1)) + edge)).all(1)
    points, turns, laps = points[near], turns[near], laps[near]
    if len(points) < 50:
        return None
    station, row, depth, off = placed(strip, points)
    on = (abs(off) < 4) & (row >= 0) & (row < HEIGHTS) & (abs(depth) < DEPTHS / 2 - 1)
    if on.sum() < 50:
        return None
    points, turns, laps, station, row, depth = (v[on] for v in (points, turns, laps, station, row, depth))
    here = np.unwrap(angle_at(strip.base[HEIGHTS // 2]), period=1)[station]
    whole = turns - here - (angle_at(points) - here + 0.5) % 1 + 0.5
    whole -= np.angle(np.exp(2j * np.pi * whole).mean()) / (2 * np.pi)
    sound = abs(whole - np.rint(whole)) < 0.1
    if sound.mean() < 0.95:
        return None
    names, which = np.unique((laps * 100 + np.rint(whole).astype(int))[sound], return_inverse=True)
    total, count = np.zeros((2, len(names), HEIGHTS, STATIONS))
    cell = which, row[sound], station[sound]
    np.add.at(total, cell, depth[sound])
    np.add.at(count, cell, 1)
    return names, np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("f4")


def box(source, sheets, scan, rng):
    """Strips from one random box: scan, names and depths of each."""
    size = np.array([np.isfinite(a).sum() for a in sheets.angles])
    lap = rng.choice(len(size), p=size / size.sum())
    r, c = np.nonzero(np.isfinite(sheets.angles[lap]))
    i = rng.integers(len(r))
    centre, voxel = sheets.meshes[lap][r[i], c[i]][::-1].astype(float), STEP / source.um
    lo = np.maximum(np.round(centre - BOX * voxel).astype(int) // 4 * 4, 0)
    hi = lo + (2 * BOX * voxel).astype(int) // 4 * 4
    piece = scan.box(lo, hi)
    found = inside(sheets, lo[::-1], hi[::-1]) if (piece > 0).mean() >= 0.3 else None
    if found is None:
        return []
    points, turns, laps = found[0][:, ::-1].astype(float), *found[1:]
    near = np.flatnonzero(np.linalg.norm(points[:, 1:] - centre[1:], axis=1) < 180 * voxel)
    if len(near) < 200:
        return []
    starts = points[rng.choice(near, STRIPS)]
    starts[:, 0] = centre[0] + rng.uniform(-30, 30, STRIPS)
    starts += rng.normal(0, 5, starts.shape) * [0, 1, 1]
    middle = np.stack([np.zeros(STRIPS), *(np.interp(starts[:, 0], sheets.axis[:, 0], sheets.axis[:, k]) for k in (2, 1))], 1)
    field, starts, middle = directions(piece), starts - lo, middle - lo
    out = []
    for guide in zip(*guides(field, starts, outward(field, starts, middle), voxel)):
        strip = straighten(piece, *guide, voxel)
        moved = strip._replace(base=strip.base + lo)
        named = labels(moved, points, turns, laps, lambda p: angle(p[..., ::-1], sheets.axis))
        if named and len(named[0]) >= 2 and np.isfinite(named[1]).mean() >= 0.15:
            out.append((strip.scan, *named))
    return out


def pad(strips):
    """Boxes hold strips with different numbers of laps; fill them up to the most."""
    most = min(LAPS, max(len(names) for _, names, _ in strips))
    names, depths = np.full((len(strips), most), NONE), np.full((len(strips), most, HEIGHTS, STATIONS), np.nan, "f2")
    for i, (_, n, d) in enumerate(strips):
        names[i, : len(n)], depths[i, : len(n)] = n[:most], d[:most]
    return {"ct": np.stack([scan for scan, _, _ in strips]), "lap": names, "Y": depths}


def cut(name, seed, boxes, folder):
    """Cut some boxes of strips. Boxes already in the folder are left alone."""
    source, folder = SOURCES[name], Path(folder)
    sheets, scan = traces(name, folder), Scan(f"{source.scroll}/volumes/{source.volume}")
    for b in range(boxes):
        path = folder / f"{source.scroll}_{name}_{seed}_{b:04d}.npz"
        if path.exists():
            continue
        began = time.time()
        which, scroll = source.key
        strips = box(source, sheets, scan, np.random.default_rng([seed, which, scroll, b]))
        if not strips:
            print(f"{name} box {b}: too little traced here", flush=True)
            continue
        half = path.with_name(path.stem + ".part.npz")
        np.savez(half, **pad(strips))
        half.replace(path)
        print(f"{name} box {b}: {len(strips)} strips in {time.time() - began:.0f} s", flush=True)
