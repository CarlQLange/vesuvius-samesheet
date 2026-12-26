import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import files
from .follow import follow
from .net import load
from .scan import Scan


def middles(path, points):
    """x y of the roll's middle at each point's height, from lines of x y z."""
    line = files.points(path)
    line = line[np.argsort(line[:, 2])]
    return np.stack([np.interp(points[:, 2], line[:, 2], line[:, k]) for k in (0, 1)], 1)


def fingerprint(path):
    return path and hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(prog="samesheet", description="Follow sheets of papyrus through a scan, 5 mm each way from every point you give it. Stop it any time: the same command carries on.")
    p.add_argument("scan", help="one level of a zarr scan, on disk, on the web or in the organisers' bucket; about 5 to 10 um suits it")
    p.add_argument("points", help="where to start: x y z in that level's voxels, as text, .npy or a point collection .json")
    p.add_argument("out", help="folder for tracks.npz and same_windings.json")
    p.add_argument("--um", type=float, required=True, help="size of that level's voxels in micrometres")
    p.add_argument("--weights", default=Path(__file__).with_name("samesheet.pt"), help="another set of weights, if you trained your own")
    p.add_argument("--centre", help="x y z points down the middle of the roll; with them, every track runs the same way round")
    p.add_argument("--least", type=float, default=0.0, help="leave points less sure than this out of same_windings.json (0 to 1)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    starts = files.points(a.points)
    made = json.dumps([a.scan, a.um, fingerprint(a.weights), fingerprint(a.centre)])
    before = files.saved(starts, made, a.out)
    keep = partial(files.save, starts=starts, made=made, folder=a.out)
    centre = middles(a.centre, starts) if a.centre else None
    tracks = follow(Scan(a.scan), starts, load(a.weights, a.device), a.um, centre, before, keep)
    keep(tracks)
    files.export(tracks, a.out, a.least)
    sure = tracks.sure[np.isfinite(tracks.at).all((1, 2))][:, [4, -4]]
    print(f"{len(sure)} of {len(starts)} points followed" + (f"; near the ends, half the tracks are surer than {np.median(sure):.2f}" if len(sure) else ""))
