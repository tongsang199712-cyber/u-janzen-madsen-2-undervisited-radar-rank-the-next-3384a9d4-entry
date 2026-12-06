# Undervisited Radar Forecaster

My entry for the make.fun bounty **Undervisited Radar: Rank the Next
Roblox Breakout**. The program is handed one snapshot of game records at
`/input/<id>.in` and answers at `/output/<id>.out` with a ranked list of
at most ten game ids — the games still under 25,000 total visits that I
expect to reach 100,000 total visits within thirty days of the snapshot,
most likely first.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tongsang199712-cyber/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tongsang199712-cyber/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Approach

Each eligible game is reduced to fifteen features. Most of them set what
the game is doing against what a breakout demands: clearing the gap to
100,000 visits in thirty days takes a specific daily pace, so recent
level, opening-day level and final-day level are all expressed relative
to that required pace. The rest describe the shape of the game's
fourteen days — log-growth over the whole window and over the last week,
the acceleration between the two, spike shape, how many days saw any
visits — plus the two noisy staying-power signals the snapshot offers
(favourites per visit and average session length), the game's age and
size, and one feature shared by the whole snapshot: platform drift, the
platform's recent daily total divided by its early one. Drift is what
tells a viral week (everything drifting up) apart from a quiet or dead
one.

A gradient-boosted ensemble of 200 depth-3 trees over quantile-binned
features converts those features into a breakout probability. It was
fitted offline on the kit's twelve public practice snapshots, whose
reference files name every breakout; `fit_model.py` re-runs that fit
and rewrites `model.json`, which holds the bin edges, base score,
learning rate, thresholds and the trees as flat arrays.

Two thresholds shape the answer. Games scoring at or above `tau` are
listed, best first, with ties broken by pace and then recent growth.
But when even the best candidate scores below `tau0`, the snapshot has
the signature of a week in which nothing breaks out — and for such a
week an empty list is the only answer that scores, so the program
returns one. Snapshots with fewer than fifty games (such as the brief's
own two-game worked example) bypass the ensemble and are ranked by raw
log growth instead.

## Usage

```
python3 main.py        # /input/<id>.in  ->  /output/<id>.out
python3 fit_model.py <kit-dir>   # refit model.json from the practice set
```

`main.py` uses only the Python 3 standard library, is fully
deterministic, and needs no network access.
