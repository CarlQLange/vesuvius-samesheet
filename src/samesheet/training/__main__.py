import argparse
from multiprocessing import get_context

from .strips import cut
from .train import train


def main():
    p = argparse.ArgumentParser(prog="python -m samesheet.training", description="Train the network again from public scans and tracings. Stop either part any time: the same command carries on.")
    parts = p.add_subparsers(dest="part", required=True)
    c = parts.add_parser("cut", help="cut strips out of the scans of PHerc. 172 and 139")
    c.add_argument("folder")
    c.add_argument("--workers", type=int, default=12, help="each cuts --boxes boxes")
    c.add_argument("--boxes", type=int, default=40)
    t = parts.add_parser("train", help="train on the strips")
    t.add_argument("folder", help="where the strips are")
    t.add_argument("out", help="folder for samesheet.pt")
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch", type=int, default=24)
    t.add_argument("--parts", type=int, default=1, help="split each batch, if the card runs out of memory")
    a = p.parse_args()
    if a.part == "train":
        return train(a.folder, a.out, a.steps, a.batch, a.parts)
    others = "0139a", "0139b", "0139c"
    jobs = [("0172" if k % 2 else others[k // 2 % 3], k + 10, a.boxes, a.folder) for k in range(a.workers)]
    for name in ("0172", *others):  # one at a time, so no two workers download the same tracing
        cut(name, 0, 0, a.folder)
    with get_context("spawn").Pool(a.workers) as pool:
        pool.starmap(cut, jobs)


if __name__ == "__main__":
    main()
