"""On a made-up roll, so nothing is downloaded and no weights are needed."""

import json

import numpy as np
import pytest

from samesheet import files
from samesheet.directions import Directions
from samesheet.follow import Tracks, neighbours
from samesheet.scan import Scan
from samesheet.strip import DEPTHS, HEIGHTS, STATIONS, guides, outward, straighten

CENTRE = np.array([100, 700, 100])


@pytest.fixture(scope="module")
def roll():
    """Round sheets, 14 voxels apart."""
    y, x = np.mgrid[:1400, :1400]
    slice_ = 120 + 80 * np.cos(2 * np.pi * np.hypot(y - CENTRE[1], x - CENTRE[2]) / 14)
    return np.broadcast_to(slice_.astype("u1"), (200, 1400, 1400)).copy()


@pytest.mark.parametrize("known", [True, False])
def test_a_strip_follows_a_round_sheet(roll, known):
    start = CENTRE + [[0, 0, 700]]
    field = Directions(roll)
    points, across = guides(field, start, outward(field, start, CENTRE if known else None), 1.0)
    radius = np.hypot(*(points[0] - CENTRE)[:, 1:].T)
    assert abs(radius - 700).max() < 10  # it may drift, as long as its sheet stays in view
    strip = straighten(roll, points[0], across[0], 1.0)
    assert strip.scan.shape == (HEIGHTS, STATIONS, DEPTHS)
    assert np.allclose(np.linalg.norm(across[0], axis=1), 1)


def test_every_point_is_followed_once():
    points = np.random.default_rng(0).uniform(0, 1000, (200, 3))
    lots = np.concatenate(list(neighbours(points, 1.0)))
    assert sorted(lots) == list(range(200))


def test_tracks_go_out_with_ids_that_are_never_reused():
    at = np.random.default_rng(0).uniform(0, 1000, (3, 128, 3))
    at[2] = np.nan
    out = files.collections(Tracks(at, np.ones((3, 128)), np.arange(128)))["collections"]
    ids = [n for track in out.values() for n in track["points"]]
    assert len(out) == 2 and len(ids) == len(set(ids)) == 64


def test_points_come_back_from_every_format(tmp_path):
    want = np.array([[1.0, 2, 3], [4, 5, 6]])
    np.save(tmp_path / "a.npy", want)
    (tmp_path / "b.csv").write_text("x,y,z\n1,2,3\n4,5,6\n")
    (tmp_path / "c.json").write_text(json.dumps({"collections": {"1": {"points": {str(i): {"p": p.tolist()} for i, p in enumerate(want)}}}}))
    for name in ("a.npy", "b.csv", "c.json"):
        assert (files.points(tmp_path / name) == want).all()


def test_only_the_same_run_is_picked_up(tmp_path):
    starts = np.arange(6.0).reshape(2, 3)
    assert files.saved(starts, "a scan", tmp_path) is None
    files.save(Tracks(np.ones((2, 128, 3)), np.ones((2, 128)), np.arange(128)), starts, "a scan", tmp_path)
    assert (files.saved(starts, "a scan", tmp_path).at == 1).all()
    for other in ((starts + 1, "a scan"), (starts, "another scan")):
        with pytest.raises(SystemExit):
            files.saved(*other, tmp_path)


def test_a_wrong_path_says_so(tmp_path):
    with pytest.raises(SystemExit, match="no zarr array"):
        Scan(str(tmp_path)).box((0, 0, 0), (4, 4, 4))


def test_codes_that_match_get_every_answer_right():
    import random

    import torch

    from samesheet.net import GRID
    from samesheet.strip import DEPTHS, HEIGHTS
    from samesheet.training.train import answer, questions

    laps = torch.arange(-60, 61, 20.0)
    depth = laps[:, None, None].expand(-1, HEIGHTS, STATIONS)
    asked = questions(depth, random.Random(0))
    codes = torch.eye(DEPTHS)[None, :, None, None].expand(1, -1, *GRID[:2], -1).contiguous()
    loss, tally = answer(codes, [asked], torch.tensor(3.0))
    assert loss < 1 and (tally[:, 0] == tally[:, 1]).all()
