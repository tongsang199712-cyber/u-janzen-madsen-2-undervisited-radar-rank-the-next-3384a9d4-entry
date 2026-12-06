"""Undervisited Radar: rank the next breakout games from one snapshot.

Reads the snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (total visits under 25,000) to /output/<id>.out:
the games most likely to reach 100,000 total visits within 30 days.

The ranking model is a gradient-boosted tree ensemble fitted offline on the
kit's 12 public practice snapshots (see fit_model.py).  model.json holds the
fitted weights: per-feature quantile bin edges and the trees as flat arrays.
This file is pure standard library and fully deterministic.
"""

import bisect
import json
import math
import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")

ELIGIBLE_CAP = 25000
TARGET = 100000.0


def _slope(points):
    """Least-squares slope of log(value) against day index."""
    if len(points) < 3:
        return 0.0
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(math.log(p[1]) for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    if den <= 0:
        return 0.0
    return sum((p[0] - mx) * (math.log(p[1]) - my) for p in points) / den


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def game_features(game, drift):
    """The 15 model features, in the exact order used when fitting."""
    d = [float(v) for v in game.get("daily_visits", [])]
    if not d:
        d = [0.0]
    active = [(i, v) for i, v in enumerate(d) if v > 0]
    sl = _slope(active)
    last7 = [(7 + i, v) for i, v in enumerate(d[-7:]) if v > 0]
    sl7 = _slope(last7)
    m3 = _mean(d[-3:])
    m7 = _mean(d[-7:])
    last = d[-1]
    visits = float(game.get("visits", 0))
    need = (TARGET - visits) / 30.0
    if need <= 0:
        need = 1.0
    first = active[0][1] if active else 0.0
    fav = float(game.get("favorites", 0)) / max(1.0, visits)
    sess = float(game.get("avg_session_min", 0) or 0)
    age = max(1, int(game.get("days_since_release", 1)))
    return [
        math.log(m3 + 10.0) - math.log(need),
        sl * 10.0,
        sl7 * 10.0,
        (sl7 - sl) * 10.0,
        math.log((m3 + 10.0) / (m7 + 10.0)),
        last / max(1.0, m3),
        fav * 10.0,
        sess / 10.0,
        math.log(age),
        len(active) / 14.0,
        math.log(first + 10.0) - math.log(need),
        math.log(visits + 1.0) / 10.0,
        drift,
        math.log(last + 10.0) - math.log(need),
        1.0,
    ]


def platform_drift(games):
    """Whole-platform trend: mean daily total of the last 3 days over the
    mean of the first 7.  Above 1 the platform is drifting up (viral weeks),
    below 1 it is drifting down (quiet / dead weeks)."""
    if not games:
        return 1.0
    n = max(len(g.get("daily_visits", [])) for g in games)
    if n == 0:
        return 1.0
    totals = [0.0] * n
    for g in games:
        for i, v in enumerate(g.get("daily_visits", [])[:n]):
            totals[i] += float(v)
    head = totals[:7] if n >= 7 else totals
    base = _mean(head)
    if base <= 0:
        return 1.0
    return _mean(totals[-3:]) / base


class Forest:
    def __init__(self, model):
        self.edges = model["edges"]
        self.f0 = model["f0"]
        self.lr = model["lr"]
        self.tau = model["tau"]
        self.tau0 = model["tau0"]
        self.trees = model["trees"]

    def _bin(self, feats):
        return [bisect.bisect_right(self.edges[j], feats[j]) for j in range(len(feats))]

    def probability(self, feats):
        binned = self._bin(feats)
        f = self.f0
        for feat, thr, left, right, val in self.trees:
            node = 0
            while feat[node] != -1:
                node = left[node] if binned[feat[node]] <= thr[node] else right[node]
            f -= self.lr * val[node]
        f = max(-30.0, min(30.0, f))
        return 1.0 / (1.0 + math.exp(-f))


def rank_small_snapshot(games):
    """Fallback for tiny snapshots (the brief's hand-written example has two
    games and 7-day records): rank eligible games by raw log growth and keep
    the ones clearly growing."""
    scored = []
    for g in games:
        if float(g.get("visits", 0)) >= ELIGIBLE_CAP:
            continue
        d = [float(v) for v in g.get("daily_visits", [])]
        active = [(i, v) for i, v in enumerate(d) if v > 0]
        scored.append((_slope(active), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = [gid for s, gid in scored if s > 0.05][:10]
    if not picks and scored and scored[0][0] > 0.15:
        picks = [scored[0][1]]
    return picks


def rank(snapshot, forest):
    games = snapshot.get("games", [])
    if len(games) < 50:
        return rank_small_snapshot(games)
    drift = platform_drift(games)
    scored = []
    for g in games:
        if float(g.get("visits", 0)) >= ELIGIBLE_CAP:
            continue
        feats = game_features(g, drift)
        p = forest.probability(feats)
        scored.append((p, feats[2], g["id"]))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    picks = [gid for p, _sl7, gid in scored if p >= forest.tau][:10]
    if not picks or (scored and scored[0][0] < forest.tau0):
        return []
    return picks


def main():
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    if not names:
        return 1
    name = names[0]
    with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        forest = Forest(json.load(fh))
    picks = rank(snapshot, forest)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
