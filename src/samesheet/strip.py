"""A centimetre of scan pulled straight: heights by stations along the sheets by depth across them.

A guide follows the smoothed sheet direction 5 mm each way from a point. It only has to stay among the right sheets;
the network says which is which."""

from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .directions import CELL

HEIGHTS, STATIONS, DEPTHS = 12, 256, 160
RISE, STRIDE, STEP = 8.0, 4.0, 9.596  # voxels between heights, voxels between stations, and the size of a voxel in um
REACH = (130, 620)  # how far a strip can get from its start, up the roll and round it, in those voxels
TURN = 0.7  # directions that swing further than this from the last are passed over


class Strip(NamedTuple):
    scan: np.ndarray  # (heights, stations, depths), bytes
    base: np.ndarray  # (heights, stations, 3), the middle of the strip in the scan, z y x
    across: np.ndarray  # (stations, 3), unit vectors along depth
    voxel: float  # scan voxels to one strip voxel


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def look(field, at):
    i = np.clip((at / CELL).astype(int), 0, np.array(field.shape[:3]) - 1)
    return field[tuple(i.T)].astype(float)


def facing(v, way):
    return v * np.where((v * way).sum(-1, keepdims=True) < 0, -1, 1)


def outward(field, starts, centre=None):
    """Which way depth runs at each start: away from the roll's middle if that's known, else either way across the sheet."""
    way = look(field, starts) if centre is None else starts - centre
    return unit(way * [0, 1, 1])


def guides(field, starts, out, voxel):
    """Points along the sheets through each start, and the way across there: (starts, stations, 3) each."""
    middle = STATIONS // 2
    points, across = np.zeros((2, len(starts), STATIONS, 3))
    for way in (1, -1):
        at, n = starts.astype(float).copy(), out
        for k in range(middle + 1):
            seen = facing(look(field, at), n)
            seen = np.where((seen * n).sum(1, keepdims=True) < TURN, n, seen)
            n = unit(0.6 * n + 0.4 * seen)
            if 0 <= middle + way * k < STATIONS:
                points[:, middle + way * k], across[:, middle + way * k] = at, n
            at = at + unit(np.stack([0 * n[:, 0], -n[:, 2], n[:, 1]], 1)) * way * STRIDE * voxel
    return gaussian_filter1d(points, 6, axis=1, mode="nearest"), unit(gaussian_filter1d(across, 10, axis=1, mode="nearest"))


def straighten(scan, points, across, voxel):
    along = np.gradient(points, axis=0)
    along = unit(along - (along * across).sum(-1, keepdims=True) * across)
    up = np.cross(along, across)
    up = unit(up * np.sign(up[:, :1]))
    heights = (np.arange(HEIGHTS) - (HEIGHTS - 1) / 2) * RISE * voxel
    depths = (np.arange(DEPTHS) - (DEPTHS - 1) / 2) * voxel
    base = points + heights[:, None, None] * up
    at = base[:, :, None] + depths[:, None] * across[:, None]
    both = (map_coordinates(scan, (at + side * voxel * along[:, None]).reshape(-1, 3).T, order=1, output="f4") for side in (-1, 1))
    return Strip(np.rint(sum(both).reshape(at.shape[:3]) / 2).astype("u1"), base, across, voxel)
