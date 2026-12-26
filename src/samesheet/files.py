"""Points in, tracks out."""

import json
import uuid
from pathlib import Path

import numpy as np

from .follow import Tracks


def points(path):
    """x y z in scan voxels: a .npy array, a point collection from the organisers' tools, or lines of text with an optional heading."""
    path = Path(path)
    if path.suffix == ".npy":
        rows = np.load(path)
    elif path.suffix == ".json":
        groups = json.loads(path.read_text())["collections"].values()
        rows = [point["p"] for group in groups for point in group["points"].values()]
    else:
        lines = [line.replace(",", " ").split() for line in path.read_text().splitlines() if line.strip()]
        rows = lines[1:] if any(c.isalpha() for c in lines[0][0]) else lines
    rows = np.array(rows, float)
    if rows.ndim != 2 or rows.shape[1] < 3 or not len(rows):
        raise SystemExit(f"{path} should hold x y z on every line")
    return rows[:, :3]


def collections(tracks, every=4, least=0.0):
    """One same-turn collection a track, as the organisers' fitter reads them. Sureness goes under metadata, one figure a point."""
    out, number = {}, 0
    for i, (at, sure) in enumerate(zip(tracks.at, tracks.sure), 1):
        keep = [j for j in range(0, len(at), every) if np.isfinite(at[j]).all() and sure[j] >= least]
        if len(keep) < 2:
            continue
        ids = [str(number + k + 1) for k in range(len(keep))]
        number += len(keep)
        out[str(i)] = {
            "name": f"track-{i}",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_OID, f"{i} {at[keep].round(2).tolist()}")),
            "points": {n: {"p": at[j].round(2).tolist(), "creation_time": 0} for n, j in zip(ids, keep)},
            "metadata": {"sureness": {n: round(float(sure[j]), 3) for n, j in zip(ids, keep)}},
        }
    return {"vc_pointcollections_json_version": "1", "collections": out}


def save(tracks, starts, made, folder):
    """made: what the tracks depend on besides the starting points, as text."""
    path = Path(folder, "tracks.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name("tracks.part.npz")
    np.savez_compressed(half, at=tracks.at.astype("f4"), sure=tracks.sure.astype("f4"), mm=tracks.mm.astype("f4"), starts=starts, made=made)
    half.replace(path)


def saved(starts, made, folder):
    """Tracks an earlier run left in the folder, if it was the same run."""
    path = Path(folder, "tracks.npz")
    if not path.exists():
        return None
    old = np.load(path)
    if not np.array_equal(old["starts"], starts) or old["made"] != made:
        raise SystemExit(f"{path} was made from other points, or another scan or settings. Choose another folder")
    return Tracks(old["at"].astype(float), old["sure"].astype(float), old["mm"])


def export(tracks, folder, least):
    Path(folder, "same_windings.json").write_text(json.dumps(collections(tracks, least=least)))
