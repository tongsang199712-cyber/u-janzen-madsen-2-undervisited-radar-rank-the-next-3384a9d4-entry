# Undervisited Radar

A forecaster for the make.fun bounty **Undervisited Radar: Rank the Next
Roblox Breakout**. It reads one snapshot of game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 total visits it expects to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tongsang199712-cyber/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tongsang199712-cyber/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## How it works

For every eligible game the program computes 15 features from the snapshot:
recent visit level against the daily pace a breakout requires, log-growth
slopes over the whole window and the last 7 days, acceleration, spike shape,
favorites share and average session length (the snapshot's noisy staying-
power signals), age, and the whole platform's drift, which separates viral
weeks from quiet and dead ones.

A gradient-boosted tree ensemble (200 depth-3 trees) fitted on the kit's 12
public practice snapshots turns the features into a breakout probability.
The entry lists every game whose probability clears a threshold, best first;
when even the best candidate is weak — the signature of a week where nothing
breaks out — it answers with an empty list, which is the only passing answer
for such a week. The fitted weights live in `model.json`; `fit_model.py`
reproduces them from the practice snapshots.

## Running

```
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

Pure Python 3 standard library, deterministic, no network.
