"""Which way is across the sheets, every 4 voxels, from how brightness changes. No network."""

import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter

CELL, TILE, R = 4, 64, 4
WIDE = TILE + 2 * R
WIDTH, SMOOTH = 1.2, 4.0


def air_in(planes):
    """About how bright the air between sheets is."""
    return float(np.percentile(planes[planes > 0][::1000], 20)) if planes.any() else 0.0


def lines():
    """A Gaussian and its derivative, 9 voxels long."""
    t = np.arange(-R, R + 1)
    g = np.exp(-(t**2) / (2 * WIDTH**2))
    g /= g.sum()
    return g.astype("f4"), (t * g / (t * t * g).sum()).astype("f4")


@nb.njit(fastmath=True)
def along(a, line, axis):
    """Correlate with a line, along one axis, losing R at both ends of it."""
    size = list(a.shape)
    size[axis] -= 2 * R
    out = np.zeros((size[0], size[1], size[2]), np.float32)
    dz, dy, dx = int(axis == 0), int(axis == 1), int(axis == 2)
    for i in range(2 * R + 1):
        w = line[i]
        for z in range(size[0]):
            for y in range(size[1]):
                for x in range(size[2]):
                    out[z, y, x] += w * a[z + i * dz, y + i * dy, x + i * dx]
    return out


@nb.njit(parallel=True, fastmath=True, cache=True)
def products(scan, air, g, d):
    """Products of the slopes, summed over papyrus in every cell: zz, yy, xx, zy, zx, yx. Emptiness is filled with air."""
    Z, Y, X = scan.shape
    out = np.zeros((6, Z // CELL, Y // CELL, X // CELL), np.float32)
    tiles = [(z, y, x) for z in range(0, Z, TILE) for y in range(0, Y, TILE) for x in range(0, X, TILE)]
    for n in nb.prange(len(tiles)):
        tz, ty, tx = tiles[n]
        a = np.full((WIDE, WIDE, WIDE), np.float32(air))
        on = np.zeros((TILE, TILE, TILE), np.bool_)
        some = False
        for z in range(WIDE):
            zz = min(max(tz + z - R, 0), Z - 1)
            for y in range(max(R - ty, 0), min(WIDE, Y - ty + R)):
                for x in range(max(R - tx, 0), min(WIDE, X - tx + R)):
                    v = scan[zz, ty + y - R, tx + x - R]
                    if v:
                        a[z, y, x] = v
                        some = True
                        if R <= z < TILE + R and R <= y < TILE + R and R <= x < TILE + R:
                            on[z - R, y - R, x - R] = True
        if not some:
            continue
        flat, steep = along(a, g, 0), along(a, d, 0)
        dz, dy, dx = along(along(steep, g, 1), g, 2), along(along(flat, d, 1), g, 2), along(along(flat, g, 1), d, 2)
        for z in range(min(TILE, Z // CELL * CELL - tz)):
            for y in range(min(TILE, Y // CELL * CELL - ty)):
                for x in range(min(TILE, X // CELL * CELL - tx)):
                    if on[z, y, x]:
                        p, q, r = dz[z, y, x], dy[z, y, x], dx[z, y, x]
                        c = (tz + z) // CELL, (ty + y) // CELL, (tx + x) // CELL
                        for i, v in enumerate((p * p, q * q, r * r, p * q, p * r, q * r)):
                            out[i, c[0], c[1], c[2]] += v / CELL**3
    return out


@nb.njit(parallel=True, fastmath=True, cache=True)
def strongest(J):
    """The main direction of each cell; (0, 0, 1) where there is nothing to go by."""
    _, Z, Y, X = J.shape
    out = np.zeros((Z, Y, X, 3), np.float32)
    for z in nb.prange(Z):
        for y in range(Y):
            for x in range(X):
                zz, yy, xx, zy, zx, yx = J[:, z, y, x]
                if zz + yy + xx < 1:
                    out[z, y, x, 2] = 1
                    continue
                t = 0.5 * np.arctan2(2 * yx, xx - yy)
                a, b, c = 0.02, np.sin(t), np.cos(t)
                for _ in range(12):
                    p, q, r = zz * a + zy * b + zx * c, zy * a + yy * b + yx * c, zx * a + yx * b + xx * c
                    size = np.sqrt(p * p + q * q + r * r) + 1e-20
                    a, b, c = p / size, q / size, r / size
                out[z, y, x] = a, b, c
    return out


def directions(planes):
    """Unit vectors across the sheets, smoothed over about 0.4 mm."""
    slopes = products(planes, air_in(planes), *lines())
    return strongest(np.stack([gaussian_filter(j, SMOOTH, truncate=2.5) for j in slopes]))
