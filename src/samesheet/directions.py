"""Which way is across the sheets, every 4 voxels, from how brightness changes. No network.

A guide only looks at a thousand or so places in a piece of scan, so directions are worked out where they're asked for."""

import numba as nb
import numpy as np

CELL, TILE, R = 4, 64, 4  # voxels: one direction, one piece of work, and how far a slope looks
WIDE = TILE + 2 * R
WIDTH, SMOOTH, REACH = 1.2, 4.0, 10  # blur of a slope in voxels, blur of the directions in cells, and how far that goes


def lines():
    """A Gaussian and its derivative, 9 voxels long."""
    t = np.arange(-R, R + 1)
    g = np.exp(-(t**2) / (2 * WIDTH**2))
    g /= g.sum()
    return g.astype("f4"), (t * g / (t * t * g).sum()).astype("f4")


def bell():
    t = np.arange(-REACH, REACH + 1)
    w = np.exp(-(t**2) / (2 * SMOOTH**2))
    return (w / w.sum()).astype("f4")


def air_in(planes):
    """About how bright the air between sheets is."""
    some = planes[::5, ::10, ::10]
    return float(np.percentile(some[some > 0], 20)) if some.any() else 0.0


@nb.njit(fastmath=True, cache=True)
def add_slopes(scan, air, g, d, corner, out):
    """One tile's products of slopes, summed over the papyrus in every cell: zz, yy, xx, zy, zx, yx. Emptiness counts as air."""
    Z, Y, X = scan.shape
    tz, ty, tx = corner
    a = np.full((WIDE, WIDE, WIDE), np.float32(air))
    on = np.zeros((TILE, TILE, TILE), np.bool_)
    for z in range(WIDE):
        zz = min(max(tz + z - R, 0), Z - 1)
        for y in range(max(R - ty, 0), min(WIDE, Y - ty + R)):
            for x in range(max(R - tx, 0), min(WIDE, X - tx + R)):
                v = scan[zz, ty + y - R, tx + x - R]
                if v:
                    a[z, y, x] = v
                    if R <= z < TILE + R and R <= y < TILE + R and R <= x < TILE + R:
                        on[z - R, y - R, x - R] = True
    if not on.any():
        return
    flat, steep = np.empty((WIDE, WIDE), np.float32), np.empty((WIDE, WIDE), np.float32)
    rows = np.empty((3, WIDE), np.float32)
    for z in range(min(TILE, Z - tz)):
        flat[:], steep[:] = 0, 0
        for i in range(2 * R + 1):
            flat += g[i] * a[z + i]
            steep += d[i] * a[z + i]
        for y in range(min(TILE, Y - ty)):
            rows[:] = 0
            for i in range(2 * R + 1):
                for x in range(WIDE):
                    rows[0, x] += g[i] * steep[y + i, x]
                    rows[1, x] += d[i] * flat[y + i, x]
                    rows[2, x] += g[i] * flat[y + i, x]
            for x in range(min(TILE, X - tx)):
                if on[z, y, x]:
                    p = q = r = np.float32(0)
                    for i in range(2 * R + 1):
                        p += g[i] * rows[0, x + i]
                        q += g[i] * rows[1, x + i]
                        r += d[i] * rows[2, x + i]
                    c = out[:, (tz + z) // CELL, (ty + y) // CELL, (tx + x) // CELL]
                    c[0] += p * p / CELL**3
                    c[1] += q * q / CELL**3
                    c[2] += r * r / CELL**3
                    c[3] += p * q / CELL**3
                    c[4] += p * r / CELL**3
                    c[5] += q * r / CELL**3


@nb.njit(fastmath=True, cache=True)
def strongest(slopes, w, at):
    """The main direction round one cell; (0, 0, 1) where there is nothing to go by."""
    _, Z, Y, X = slopes.shape
    J = np.zeros(6)
    for z in range(max(at[0] - REACH, 0), min(at[0] + REACH + 1, Z)):
        for y in range(max(at[1] - REACH, 0), min(at[1] + REACH + 1, Y)):
            near = w[z - at[0] + REACH] * w[y - at[1] + REACH]
            for x in range(max(at[2] - REACH, 0), min(at[2] + REACH + 1, X)):
                for i in range(6):
                    J[i] += near * w[x - at[2] + REACH] * slopes[i, z, y, x]
    zz, yy, xx, zy, zx, yx = J
    if zz + yy + xx < 1:
        return 0.0, 0.0, 1.0
    t = 0.5 * np.arctan2(2 * yx, xx - yy)
    a, b, c = 0.02, np.sin(t), np.cos(t)
    for _ in range(12):
        p, q, r = zz * a + zy * b + zx * c, zy * a + yy * b + yx * c, zx * a + yx * b + xx * c
        size = np.sqrt(p * p + q * q + r * r) + 1e-20
        a, b, c = p / size, q / size, r / size
    return a, b, c


class Directions:
    """Unit vectors across the sheets of a piece of scan, smoothed over about 0.4 mm."""

    def __init__(self, planes):
        self.planes, self.air, self.lines, self.bell = planes, np.float32(air_in(planes)), lines(), bell()
        self.shape = tuple(n // CELL for n in planes.shape)
        self.slopes = np.zeros((6, *self.shape), "f4")
        self.done, self.known = np.zeros([-(-n // TILE) for n in planes.shape], bool), {}

    def at(self, places):
        """The direction at every place, z y x in voxels."""
        cells = np.clip((places / CELL).astype(int), 0, np.array(self.shape) - 1)
        return np.array([self.cell(tuple(c)) for c in cells.tolist()])

    def cell(self, c):
        if c not in self.known:
            first = [max(i - REACH, 0) * CELL // TILE for i in c]
            last = [min(i + REACH, n - 1) * CELL // TILE for i, n in zip(c, self.shape)]
            for i in np.argwhere(~self.done[tuple(slice(a, b + 1) for a, b in zip(first, last))]) + first:
                add_slopes(self.planes, self.air, *self.lines, tuple(i * TILE), self.slopes)
                self.done[tuple(i)] = True
            self.known[c] = strongest(self.slopes, self.bell, c)
        return self.known[c]
