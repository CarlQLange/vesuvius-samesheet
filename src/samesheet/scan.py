"""A box out of a scan: an uncompressed or compressed zarr v2 level, on disk or on the web."""

import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path

import numcodecs
import numpy as np
import requests

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MISSING = (403, 404)


class Scan:
    def __init__(self, place, workers=24, tries=6):
        self.place = place if Path(place).exists() or "://" in place else BUCKET + place
        self.workers, self.tries = workers, tries

    @cached_property
    def session(self):
        session = requests.Session()
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=self.workers))
        return session

    @cached_property
    def meta(self):
        found = self.fetch(".zarray")
        if found is None:
            raise SystemExit(f"no zarr array at {self.place}. The path should end in a level, such as /2")
        meta = json.loads(found)
        codec = meta.get("compressor")
        return {**meta, "codec": numcodecs.get_codec(codec) if codec else None}

    @property
    def shape(self):
        return tuple(self.meta["shape"])

    def fetch(self, name):
        if "://" not in self.place:
            path = Path(self.place, name)
            return path.read_bytes() if path.exists() else None
        for attempt in range(self.tries):
            try:
                reply = self.session.get(f"{self.place.rstrip('/')}/{name}", timeout=90)
                if reply.status_code in MISSING:
                    return None
                reply.raise_for_status()
                return reply.content
            except requests.RequestException:
                if attempt == self.tries - 1:
                    raise
                time.sleep(2**attempt)

    def chunk(self, index):
        separator = self.meta.get("dimension_separator", ".")
        raw = self.fetch(separator.join(map(str, index)))
        if raw is None:
            return None
        codec = self.meta["codec"]
        return np.frombuffer(codec.decode(raw) if codec else raw, self.meta["dtype"]).reshape(self.meta["chunks"])

    def box(self, lo, hi):
        """Voxels lo to hi (z, y, x). Places outside the scan are 0."""
        lo, hi, side = np.array(lo), np.array(hi), np.array(self.meta["chunks"])
        out = np.zeros(hi - lo, self.meta["dtype"])
        first, last = np.maximum(lo, 0) // side, (np.minimum(hi, self.shape) - 1) // side

        def place(index):
            chunk = self.chunk(index)
            if chunk is None:
                return
            corner = np.array(index) * side
            a, b = np.maximum(corner, lo), np.minimum(corner + side, hi)
            out[tuple(map(slice, a - lo, b - lo))] = chunk[tuple(map(slice, a - corner, b - corner))]

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(place, itertools.product(*(range(a, b + 1) for a, b in zip(first, last)))))
        return out
