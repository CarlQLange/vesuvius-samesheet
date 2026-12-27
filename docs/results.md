# Results

Every test here starts from points on traces the organisers published: whole sheets traced by hand on PHerc. 1667, single fibres on PHerc. 332, and sheets traced mostly by software on PHerc. 9B. We follow each one 4.6 mm and check if it's still within 48 um of the same sheet. samesheet wasn't trained on any of the three. We haven't shown that it makes a whole unrolling better.

There are two versions of the weights. The ones in the package had 7,000 more training steps than the version before, which gained about a point on average. Each section says which version it used.

## Sheet tracer

The Vesuvius team's [sheet tracer](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/neural_tracing/tracers/sheets) needs a 3.5 mm line to start from. We used the weights called `sheet_tracer_7pt_gap60`, and a point counts as "stopped" when the tracer's confidence falls to 0.3 or lower on the way there.

| | Tracks | samesheet | Sheet tracer | Difference, 95% range |
|---|---|---|---|---|
| **PHerc. 1667** | 300 | 254 (85%) | 241 (80%) | -1 to +10 points |
| where the tracer carried on | 224 | 203 (91%) | 214 (96%) | -9 to -1 |
| where it stopped | 76 | 51 (67%) | 27 (36%) | +17 to +46 |
| **PHerc. 9B** | 240 | 142 (59%) | 154 (64%) | -12 to +2 |
| where the tracer carried on | 138 | 97 (70%) | 112 (81%) | -18 to -4 |
| where it stopped | 102 | 45 (44%) | 42 (41%) | -9 to +15 |
| **PHerc. 332** | 177 | 122 (69%) | 109 (62%) | |
| where the tracer carried on | 82 | 57 (70%) | 66 (80%) | |
| where it stopped | 95 | 65 (68%) | 43 (45%) | |

The tracer's figures count its position even where it would have stopped. We call one better on a scroll only when the range for all tracks stays clear of zero, and none of them do.

### PHerc. 1667 and 9B

We wrote down the rule for these two before running either tool. samesheet used the weights in the package. It got one point on the traced sheet, and the tracer got a line of seven points on the same sheet through that point. The line comes from the trace, so it's about as good a start as the tracer could have.

- **PHerc. 1667:** starts are between slices 4668 and 5316, in turns 20 to 37. The tracer learned from this scroll, but its authors say they held back the middle fifth of its height, and this is well inside that. We dropped starts and ends that weren't on papyrus or were within 38 um of the next turn. That took out more of the outer turns, which are harder. By turn, samesheet and the tracer got 95% and 93% (turns 20 to 29, 136 tracks), 85% and 75% (30 to 33, 103 tracks), and 61% and 62% (34 to 37, 61 tracks). The hand tracing is itself a sheet off in some of the tightest places, which counts against both tools.
- **PHerc. 9B:** neither tool was trained on it, going by the tracer's settings file. Its published traces cross or run into each other in places, so we left out any track where another trace disagreed. That was more than half of the ones we tried, and it may leave out harder places. We also left out two traces that we're keeping unseen for another test. That was after scoring, and with them it's 60% against 64% over 278 tracks.

For these two scrolls we first measured the tracer to a single point on the traced sheet, and samesheet to a line running up it. That favoured samesheet, and made it look ahead on PHerc. 1667. We corrected it after scoring, so both are now measured to the line.

A few of the tracer's tracks are sensitive to rounding, so a few could come out differently on another machine.

### PHerc. 332

samesheet used the earlier weights here. The tracer's starting lines sat up to 48 um off the traced sheet, which accounts for its gap over all tracks, so we call the two level.

For the picture in the README we only used tracks where the traced fibre stays at about the same height, because otherwise it leaves the slice you're looking at. We also skipped any where the slice alone didn't show what was scored. samesheet's tracks in it are from the weights in the package.

## sheetstack

[sheetstack](https://github.com/brilliantnodes/sheetstack) publishes finished sheets for PHerc. 332, so we checked the ones it had up on 26 December 2026 from the same starting points, with samesheet's earlier weights. It has put up newer ones since. They do different jobs. sheetstack gives you a whole unrolling, and samesheet follows the one sheet you point at.

| | Tracks | samesheet | sheetstack |
|---|---|---|---|
| Where sheetstack has a sheet | 248 | 65% | 66% |
| Parts it marks as certain, on traced fibres | 96 | 77% | 73% |
| Parts it marks as certain, on hand-traced lines | 59 | 59% | 76% |

It had no sheet at 41% of the starting points. samesheet still gives an answer there, though a less reliable one.

## onesheet

[onesheet](https://github.com/praysimanjuntak/onesheet) follows a sheet out from one point too, for about 2 mm. At that distance both were right 62% of the time on PHerc. 332, with samesheet's earlier weights. That's only 42 track ends, which is too few to tell them apart.

## Not compared

The team's base network, dinovol, also learns a code that's the same along a sheet, from 1.2 mm cubes of scan. We haven't compared the two. We also haven't compared the same-winding points samesheet writes with the team's own fibre traces or winding model as inputs to the spiral fit.

## Simpler ways of following a sheet

We used to follow sheets in two ways without a trained network. One keeps to the average direction of the sheets, and the other also searches for the brightest path. This is the share of tracks still on the right sheet after 4.6 mm, against the better of those two:

| Scroll | Tracks | samesheet | Without a network | samesheet, crushed | Without, crushed |
|---|---|---|---|---|---|
| PHerc. 1667, slices 4608-5376 | 519 | 70% | 54% | 63% | 50% |
| PHerc. 1667, slices 5950-6718 | 827 | 77% | 60% | 64% | 49% |
| PHerc. 1667, slices 7168-7680 | 478 | 49% | 34% | 47% | 33% |
| PHerc. 332, fine scan | 454 | 59% | 41% | | |
| PHerc. 332, ordinary 7.9 um scan (earlier weights) | 341 | 58% | 34% | | |

The first four rows are for the weights in the package.

"Crushed" means the sheet came within 67 um of a neighbour for at least half a millimetre on the way. The hand tracing is hard to trust on slices 7168 to 7680, so go by the difference there and not the level.

The fine scans are 2.4 um, read at a quarter of the size. The ordinary one is `20231117143551-7.910um-53keV-masked.zarr`, and the earlier weights did as well on it as on the fine one. We haven't scored samesheet on a 9.4 um scan of a scroll it hasn't seen.

We scored PHerc. 1667 in other ways too, with the earlier weights, and samesheet was ahead each time. A second scoring, against the traced points themselves instead of a surface filled in between them, put it 10 to 12 points ahead. Our first one only asked which traced sheet was nearest, however far away. By that rule the first two rows are 85% against 69%, and 88% against 76%.

## Sureness

After 4.6 mm, tracks with a sureness of 0.6 or more were on the right sheet about 85% of the time on two sections of PHerc. 1667, less often on a third, and 70% on PHerc. 332. That's with the earlier weights.
