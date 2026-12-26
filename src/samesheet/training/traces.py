"""The organisers' hand-traced sheets of PHerc. 172 and PHerc. 139, one mesh a lap, laid over the scans they're used with."""

import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import requests
import tifffile
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from ..scan import BUCKET

LAPS_0139 = ((23, 34), (51, 59))


class Source(NamedTuple):
    scroll: str
    mesh: str  # the scan the meshes are given in
    volume: str
    um: float
    scale: float  # from the meshes' voxels to the volume's
    laps: tuple  # (first, last) of every run of neighbouring laps
    key: tuple  # tells the sources' random numbers apart


SOURCES = {
    "0172": Source("PHerc0172", "20241024131838-7.91um", "20241024131838-7.910um-53keV-masked.zarr/0", 7.91, 1.0, ((52, 95),), (0, 172)),
    "0139a": Source("PHerc0139", "20250728140407-9.362um", "20250728140407-9.362um-1.2m-113keV-masked.zarr/0", 9.362, 1.0, LAPS_0139, (0, 139)),
    "0139b": Source("PHerc0139", "20251107135911-9.362um", "20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr/0", 9.362, 1.0, LAPS_0139, (1, 139)),
    "0139c": Source("PHerc0139", "20260102150214-2.399um", "20260102150214-2.399um-0.2m-78keV-masked.zarr/2", 9.596, 0.25, LAPS_0139, (2, 139)),
}


class Traces(NamedTuple):
    meshes: list  # (rows, columns, 3), x y z, nan where empty
    angles: list  # (rows, columns), in turns, running on past a whole turn
    laps: np.ndarray
    axis: np.ndarray  # z x y down the middle of the roll


def patient():
    """A session that tries again when the bucket is busy."""
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(6, backoff_factor=1, status_forcelist=(500, 502, 503, 504))))
    return session


def folders(session, prefix):
    page = session.get(BUCKET, params={"list-type": 2, "delimiter": "/", "max-keys": 1000, "prefix": prefix}, timeout=60)
    page.raise_for_status()
    return re.findall(r"<CommonPrefixes><Prefix>([^<]+)", page.text)


def fetch(session, segment, mesh):
    fits = [f for f in folders(session, segment + "mesh/") if re.search(rf"-on-{re.escape(mesh)}(-t2)?\.tifxyz/", f)]
    if not fits:
        return None
    replies = [session.get(f"{BUCKET}{max(fits, key=len)}{c}.tif", timeout=180) for c in "xyz"]
    for reply in replies:
        reply.raise_for_status()
    return np.stack([tifffile.imread(io.BytesIO(r.content)).astype("f4") for r in replies], -1)


def middle(mesh, bands=14):
    """The middle of the roll at a few heights, from the innermost lap."""
    points = mesh[mesh[..., 2] > 0]
    edges = np.linspace(points[:, 2].min(), points[:, 2].max(), bands + 1)
    slabs = [((a + b) / 2, points[(points[:, 2] >= a) & (points[:, 2] < b), :2]) for a, b in zip(edges, edges[1:])]
    return np.array([(z, *(xy.min(0) + xy.max(0)) / 2) for z, xy in slabs if len(xy) > 50])


def angle(points, axis):
    x, y = (np.interp(points[..., 2], axis[:, 0], axis[:, k]) for k in (1, 2))
    return np.arctan2(points[..., 1] - y, points[..., 0] - x) / (2 * np.pi)


def running_angle(mesh, axis):
    """The angle along each row without jumps, and each row tied to the one before it, from the middle row out."""
    on, wrapped = mesh[..., 2] > 0, angle(mesh, axis)
    out, rows = np.full(on.shape, np.nan), np.flatnonzero(on.sum(1) > 10)
    for r in rows:
        out[r, on[r]] = np.unwrap(wrapped[r, on[r]], period=1)
    centre = rows[len(rows) // 2]
    for way in (rows[rows >= centre], rows[rows <= centre][::-1]):
        last = out[centre].copy()
        for r in way[1:]:
            step = (out[r] - last)[np.isfinite(out[r]) & np.isfinite(last)]
            if len(step):
                out[r] -= np.round(np.median(step))
            last = np.where(np.isfinite(out[r]), out[r], last)
    return out


def download(source):
    with patient() as session, ThreadPoolExecutor(8) as pool:
        number = lambda f: int(m[1]) if (m := re.search(r"-w(\d+)", f)) else -1
        found = folders(session, f"{source.scroll}/segments/")
        wanted = [f for first, last in source.laps for f in found if first <= number(f) <= last]
        got = list(pool.map(lambda f: fetch(session, f, source.mesh), wanted))
    meshes, laps = zip(*((m, number(f)) for m, f in zip(got, wanted) if m is not None))
    axis = middle(meshes[int(np.argmin(laps))] * source.scale)
    scaled = [np.where(m[..., 2:] > 0, m * source.scale, 0) for m in meshes]
    angles = [running_angle(m, axis) for m in scaled]
    kept = [np.where(np.isfinite(a)[..., None], m, np.nan).astype("f4") for m, a in zip(scaled, angles)]
    return Traces(kept, [a.astype("f4") for a in angles], np.array(laps), axis)


def traces(name, folder):
    """The traces of one source, downloaded the first time."""
    path = Path(folder, f"traces-{name}.npz")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        t = download(SOURCES[name])
        half = path.with_suffix(".part.npz")
        np.savez(half, laps=t.laps, axis=t.axis, **{f"m{i}": m for i, m in enumerate(t.meshes)}, **{f"a{i}": a for i, a in enumerate(t.angles)})
        half.replace(path)
    d = np.load(path)
    each = range(len(d["laps"]))
    return Traces([d[f"m{i}"] for i in each], [d[f"a{i}"] for i in each], d["laps"], d["axis"])


def inside(traces, lo, hi, step=3.0):
    """Points on the sheets in a box (x y z), about step voxels apart: where, at what angle, on which lap."""
    lo, hi = np.asarray(lo, "f4"), np.asarray(hi, "f4")
    corners = lambda a, r, c: np.stack([a[r, c], a[r + 1, c], a[r, c + 1], a[r + 1, c + 1]], 1)
    out = []
    for mesh, angles, lap in zip(*traces[:3]):
        r, c = np.nonzero(((mesh[:-1, :-1] > lo - 25) & (mesh[:-1, :-1] < hi + 25)).all(-1))
        square, turn = corners(mesh, r, c), corners(angles, r, c)
        whole = np.isfinite(square).all((1, 2)) & (np.ptp(turn, axis=1) < 0.2) if len(r) else np.zeros(0, bool)
        square, turn = square[whole], turn[whole]
        if not len(square):
            continue
        many = max(1, int(np.ceil(np.median(np.linalg.norm(square[:, 2] - square[:, 0], axis=1)) / step)))
        at = (np.arange(many) + 0.5) / many
        weights = np.array([[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b] for a in at for b in at], "f4")
        points = np.einsum("kc,ncd->nkd", weights, square).reshape(-1, 3)
        keep = ((points >= lo) & (points < hi)).all(1)
        out.append((points[keep], (turn @ weights.T).ravel()[keep], np.full(keep.sum(), lap)))
    return tuple(map(np.concatenate, zip(*out))) if out else None
