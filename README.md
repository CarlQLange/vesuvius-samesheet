# samesheet

#### Humans.txt

Here’s the part I, [Carl Lange](https://redfloatplane.lol), actual human being with appendages and blood, wrote. It may contain dangerous hallucinations or unchecked reward hacking.

In connection with [plymatch](https://github.com/CarlQLange/vesuvius-plymatch), samesheet basically tries to solve the same problem but it’s from the side, rather than face-on. That is, how do we know which sheet partial continues on to which next sheet partial through tears, breaks, crushes and so on. Plymatch does this head-on by matching fibres of pages; samesheet does it edge-on, by taking a point and following it as closely as possible around the roll. I’m told it achieves about as good results as the existing best tracer, which isn’t too bad for a couple hours on an L40 to train a u-net and a couple of heuristics around that.

The weights published here were trained for only about 90 minutes and the loss was continuing to descend but I had diminishing returns/human impatience bug. I imagine there is further opportunity here, for example by using synthetic data, or fine-tuning a much larger u-net instead of building one from scratch (good old transfer learning, remember that?). Also just training on more of the existing real data - and cleaning a few of the hand-drawn labels out that appear wrong, but I did not have the hubris to assume I knew any better than the presumably much-esteemed actual-domain-knowledge expert who drew the hand-followings in the first place. I also tried (had Claude try) a couple of different network architectures (imo a deepconv net would be likely as effective as a u-net here) but ultimately ran out of pennies for the GPU rental, and we already have one that’s pretty good.

As with plymatch, here’s the code and weights and so forth, and the setup to retrain. The training data is also on S3 [here](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/samesheet-strips/README.md).

***Claude slop below. It’s readable but be warned.***

---

When you unroll a Herculaneum scroll in software, you follow each sheet of papyrus through the scan. Where the layers are crushed together it's easy to slip from one onto the next. Give samesheet a point, and it follows the sheet that point is on for 5 mm in both directions round the roll. It also tells you how sure it is at every step.

No GPU needed.

![A slice across PHerc. 1667, and a close-up with a starting point on one sheet and 10 numbered sheets further along](docs/problem.jpg)

The white lines are 10 of the sheets, traced by hand, about 4.6 mm along from the start. One of them is the sheet you started on.

## How it works

It's hard to follow a sheet one step at a time, because the first crushed bit can throw you off. samesheet looks at a whole centimetre of the roll at once and asks which places belong to the same sheet as the start.

![The same stretch pulled straight, how alike each place is to the start, and samesheet's track on top of the hand trace](docs/how.jpg)

This is the same start, now with 5 mm on both sides of it. samesheet ends up on number 6 on the right, which is the same sheet as the hand trace. We picked this place because it's crushed and samesheet gets it right.

For each point, samesheet:

1. Follows the average direction of the sheets, worked out from how brightness changes in the scan. On its own that drifts onto other sheets, but it only has to stay close.
2. Pulls that piece of scan straight along the path. You get a strip 1 cm along the sheet, 1.5 mm across the layers, and 0.9 mm up the scroll.
3. Gives every place in the strip a short code with a neural network. It was trained so that places on the same sheet get the same code, and places on other sheets don't. It can tell apart sheets that are 50 um from each other.
4. Takes the place whose code is closest to the start's, at each step along the strip.

How much closer that place is than the others gives the sureness. It isn't a probability, and it means more on some scrolls than others. There's more on that in [docs/results.md](docs/results.md#sureness).

The network was trained on hand-traced sheets from PHerc. 172 and 139. The weights are in the package, and you can [train it again](#training).

## Results

samesheet is level with the Vesuvius team's own [sheet tracer](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/neural_tracing/tracers/sheets) on all three scrolls we tried. That's the closest thing we know of, and it's a trained network too. The tracer needs a 3.5 mm line to start from, and it stops when it's unsure. samesheet only needs a point, and you get an answer the whole way.

samesheet had never seen any of the three scrolls. The tracer learned from other parts of PHerc. 1667.

The full numbers and the caveats are in [docs/results.md](docs/results.md).

How often each tool is still on the right sheet after 4.6 mm:

| Scroll | Tracks | samesheet | Sheet tracer | Tracer stopped early |
|---|---|---|---|---|
| PHerc. 1667 | 300 | 85% | 80% | 25% |
| PHerc. 332 | 177 | 69% | 62% | 54% |
| PHerc. 9B | 240 | 59% | 64% | 43% |

"Right" means within 48 um of the published trace. The tracer's column counts where it would have ended up if we didn't let it stop. On PHerc. 332 its starting lines were a bit off, which explains the gap there.

On the tracks where the tracer stopped early, samesheet was still right two times out of three on PHerc. 1667 and 332, and 44% of the time on PHerc. 9B. Where the tracer carried on, it was right more often than samesheet.

![One square for each of the 177 tracks, by which tool was on the right sheet](docs/every-track.jpg)

These are the 177 tracks on PHerc. 332. samesheet was right on 65 of the 95 where the tracer stopped early, and the tracer would have been right on 43.

If you have a good line to start from and don't mind it stopping, use theirs. If you only have a point, or you want an answer the whole way, use samesheet.

![Three strips from PHerc. 332 with the hand trace, samesheet's track, and the sheet tracer's](docs/tracer.jpg)

Here are three of the 177, drawn with the weights in the package. We shuffled them and took the first of each kind, leaving out any that a single slice can't show properly. In the third, samesheet drops onto the sheet below after 0.6 mm and stays there.

We also compared it with following the sheets without a network, by their average direction or the brightest path. samesheet is 15 to 18 points better than the best of those on PHerc. 1667 and 332. Those numbers are in [docs/results.md](docs/results.md#simpler-ways-of-following-a-sheet).

## Install

```
git clone https://github.com/CarlQLange/vesuvius-samesheet
cd vesuvius-samesheet
uv venv && source .venv/bin/activate
uv pip install --torch-backend cpu .
```

That installs PyTorch without GPU support, which is a much smaller download. If you have a GPU, use `--torch-backend auto` instead. The weights are in the package. You need Python 3.12 or later.

## Try it

```
samesheet PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 examples/starts.csv out --um 9.596
```

The first argument is one resolution level of a zarr scan. It can be a folder, a web address, or a path in the [organisers' bucket](https://scrollprize.org/data) like this one. `--um` is the size of that level's voxels. This scan is 2.399 um at full size, and level 2 is a quarter of that, so 9.596. The network was trained on 7.9 to 9.6 um, so pick the level nearest to that.

`starts.csv` has x, y, z on every line, in that level's voxels. You can pick points on the papyrus in a viewer like VC3D. If you picked them at full size, divide by 4 for level 2. A `.npy` array works too, and so does a point collection saved from VC3D.

The five example points are scattered, so they download about 3.5 GB between them, which isn't kept. That took half a minute on 4 cores with a fast connection. Points that are close together share a piece of scan, so a hundred in one area are much quicker than a hundred all over the scroll. You can stop it any time, and the same command carries on.

You get two files:

- `tracks.npz` has `at` (x, y, z for each start at 128 places along the sheet), `sure` (0 to 1), and `mm` (how far each place is from the start). The line runs about 0.08 mm above or below the start. Starts with no scan around them come out as nan.
- `same_windings.json` has the same tracks as point collections, one per starting point, which the organisers' [spiral fitting tool](https://github.com/ScrollPrize/villa) can read. `--least 0.6` leaves out anything it's less sure of than that.

`mm` is negative one way round the roll and positive the other, and which is which can differ between starts. If you need them to agree, give it `--centre` with a file of x, y, z points down the middle of the roll.

## Training

```
uv pip install --torch-backend auto '.[training]'
python -m samesheet.training cut strips
python -m samesheet.training train strips run
```

`cut` makes about 480 boxes of strips from the public scans and hand-traced sheets of PHerc. 172 and 139. It downloads a few hundred GB, and keeps about 4.5. `train` takes 8,000 steps, about 40 minutes on an L40S, and leaves the weights in `run/samesheet.pt`. Use them with `--weights`. If your card runs out of memory, add `--parts 2`. The weights in the package had those 8,000 steps and then 7,000 more, with the learning rate brought back up to 0.0006 and wound down again. `train` only does the first 8,000. They came from an earlier version of these scripts. We checked that the two give the same losses over the first steps, but we haven't run this version all the way through.

You can skip `cut` by downloading [our strips](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/samesheet-strips/README.md), about 2.2 GB for each scroll. They're the ones the weights in the package learned from.

```
mkdir strips
curl -O https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/samesheet-strips/0139.tar
curl -O https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/samesheet-strips/0172.tar
tar xf 0139.tar -C strips --strip-components 1
tar xf 0172.tar -C strips --strip-components 1
```

## Licence

MIT, weights included. The network was trained on the Vesuvius Challenge's scans and hand-traced sheets, which are [CC BY-NC 4.0](https://scrollprize.org/data). So are the strips, since they're made from the scans.
