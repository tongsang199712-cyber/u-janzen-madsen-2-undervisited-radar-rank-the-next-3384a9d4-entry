"""Offline refit of the Undervisited Radar model.

This script is a training tool only; the grader never runs it.  It reads
the twelve public practice snapshots from a competition kit directory,
labels every eligible game by whether the kit's reference outcomes say
it broke out, computes exactly the fifteen features that main.py
computes, and fits a gradient-boosted tree ensemble (200 depth-3 trees
over 25 quantile bins per feature, logistic loss).  The result is
written to model.json in the flat format main.py loads.

Usage:
    python3 fit_model.py <kit-dir> [output-path]

numpy is required here; the shipped main.py is pure standard library.
"""

import glob
import json
import math
import os
import sys

import numpy as np

NUM_BINS = 25
TARGET = 100000.0


# --- feature computation (mirrors main.py, in numpy where handy) -----------

def slope(pairs):
    """Least-squares slope of log(value) against day; 0.0 if unsupported."""
    if len(pairs) < 3:
        return 0.0
    days = np.array([p[0] for p in pairs], dtype=float)
    logs = np.log([p[1] for p in pairs])
    design = np.vstack([days, np.ones_like(days)]).T
    return float(np.linalg.lstsq(design, logs, rcond=None)[0][0])


def features_of(game, drift):
    daily = [float(v) for v in game["daily_visits"]]
    visits = float(game["visits"])
    need = (TARGET - visits) / 30.0
    if need <= 0:
        need = 1.0
    active = [(i, v) for i, v in enumerate(daily) if v > 0]
    whole = slope(active)
    start = len(daily) - len(daily[-7:])
    week = slope([(start + i, v) for i, v in enumerate(daily[-7:]) if v > 0])
    mean3 = float(np.mean(daily[-3:]))
    mean7 = float(np.mean(daily[-7:]))
    first = active[0][1] if active else 0.0
    return [
        math.log(mean3 + 10.0) - math.log(need),
        whole * 10.0,
        week * 10.0,
        (week - whole) * 10.0,
        math.log((mean3 + 10.0) / (mean7 + 10.0)),
        daily[-1] / max(1.0, mean3),
        (float(game["favorites"]) / max(1.0, visits)) * 10.0,
        (float(game.get("avg_session_min", 0) or 0)) / 10.0,
        math.log(max(1, int(game["days_since_release"]))),
        len(active) / 14.0,
        math.log(first + 10.0) - math.log(need),
        math.log(visits + 1.0) / 10.0,
        drift,
        math.log(daily[-1] + 10.0) - math.log(need),
        1.0,
    ]


def snapshot_drift(games):
    totals = [0.0] * 14
    for game in games:
        for i, value in enumerate(game["daily_visits"]):
            totals[i] += float(value)
    early_mean = float(np.mean(totals[:7]))
    if early_mean <= 0:
        return 1.0
    return float(np.mean(totals[-3:]) / early_mean)


def load_training_rows(kit_dir):
    """Collect (features, label) rows from every practice snapshot."""
    rows_x, rows_y = [], []
    pattern = os.path.join(kit_dir, "examples", "input", "p*.in")
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        stem = os.path.basename(path).replace(".in", ".out")
        ref_path = os.path.join(kit_dir, "examples", "reference", stem)
        with open(ref_path, encoding="utf-8") as handle:
            reference = json.load(handle)
        breakout_ids = set(reference["breakouts"])
        drift = snapshot_drift(snapshot["games"])
        for game in snapshot["games"]:
            if float(game["visits"]) >= 25000:
                continue
            rows_x.append(features_of(game, drift))
            rows_y.append(1 if game["id"] in breakout_ids else 0)
    return np.array(rows_x), np.array(rows_y)


# --- the booster ------------------------------------------------------------

class Booster:
    """Small exact-greedy gradient booster over pre-binned features."""

    def __init__(self, rounds=200, rate=0.07, max_depth=3, reg=1.0, min_leaf=25):
        self.rounds = rounds
        self.rate = rate
        self.max_depth = max_depth
        self.reg = reg
        self.min_leaf = min_leaf

    def _grow(self, binned, grad, hess, depth):
        total_g = float(grad.sum())
        total_h = float(hess.sum())
        leaf = {"value": total_g / (total_h + self.reg)}
        count = len(grad)
        if depth == 0 or count < 2 * self.min_leaf:
            return leaf
        best_gain, best_feat, best_bin = None, None, None
        for feat in range(binned.shape[1]):
            column = binned[:, feat]
            g_by_bin = np.bincount(column, weights=grad, minlength=NUM_BINS)
            h_by_bin = np.bincount(column, weights=hess, minlength=NUM_BINS)
            n_by_bin = np.bincount(column, minlength=NUM_BINS)
            run_g = np.cumsum(g_by_bin)
            run_h = np.cumsum(h_by_bin)
            run_n = np.cumsum(n_by_bin)
            for cut in range(NUM_BINS - 1):
                left_n = int(run_n[cut])
                right_n = count - left_n
                if left_n < self.min_leaf or right_n < self.min_leaf:
                    continue
                gl, hl = float(run_g[cut]), float(run_h[cut])
                gr, hr = total_g - gl, total_h - hl
                gain = (
                    gl * gl / (hl + self.reg)
                    + gr * gr / (hr + self.reg)
                    - total_g * total_g / (total_h + self.reg)
                )
                if best_gain is None or gain > best_gain:
                    best_gain, best_feat, best_bin = gain, feat, cut
        if best_gain is None or best_gain <= 1e-9:
            return leaf
        goes_left = binned[:, best_feat] <= best_bin
        return {
            "feature": int(best_feat),
            "bin": int(best_bin),
            "left": self._grow(binned[goes_left], grad[goes_left], hess[goes_left], depth - 1),
            "right": self._grow(binned[~goes_left], grad[~goes_left], hess[~goes_left], depth - 1),
        }

    def _predict_tree(self, tree, binned):
        result = np.empty(binned.shape[0])
        for row_idx, row in enumerate(binned):
            node = tree
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["bin"] else node["right"]
            result[row_idx] = node["value"]
        return result

    def _bin_data(self, matrix):
        columns = [
            np.searchsorted(self.quantiles[:, j], matrix[:, j])
            for j in range(matrix.shape[1])
        ]
        return np.array(columns).T.astype(np.int32)

    def fit(self, matrix, labels):
        cuts = np.linspace(0, 100, NUM_BINS + 1)[1:-1]
        self.quantiles = np.percentile(matrix, cuts, axis=0)
        binned = self._bin_data(matrix)
        base_rate = float(np.clip(labels.mean(), 1e-4, 1 - 1e-4))
        self.initial = math.log(base_rate / (1 - base_rate))
        scores = np.full(len(labels), self.initial)
        self.trees = []
        for _ in range(self.rounds):
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
            grad = probs - labels
            hess = np.maximum(probs * (1.0 - probs), 1e-4)
            tree = self._grow(binned, grad, hess, self.max_depth)
            scores = scores - self.rate * self._predict_tree(tree, binned)
            self.trees.append(tree)
        return self


def flatten_tree(tree):
    """Serialise a nested tree into the five flat arrays model.json uses."""
    feat_arr, bin_arr, left_arr, right_arr, value_arr = [], [], [], [], []

    def emit(node):
        slot = len(value_arr)
        feat_arr.append(-1)
        bin_arr.append(0)
        left_arr.append(-1)
        right_arr.append(-1)
        value_arr.append(0.0)
        if "feature" in node:
            feat_arr[slot] = int(node["feature"])
            bin_arr[slot] = int(node["bin"])
            left_arr[slot] = emit(node["left"])
            right_arr[slot] = emit(node["right"])
        else:
            value_arr[slot] = float(node["value"])
        return slot

    emit(tree)
    return [feat_arr, bin_arr, left_arr, right_arr, [round(v, 6) for v in value_arr]]


def main():
    if len(sys.argv) < 2:
        print("usage: python3 fit_model.py <kit-dir> [output-path]")
        return 2
    kit_dir = sys.argv[1]
    if not os.path.isdir(kit_dir):
        print(f"error: kit directory not found: {kit_dir}")
        return 2
    output_path = sys.argv[2] if len(sys.argv) > 2 else "model.json"
    matrix, labels = load_training_rows(kit_dir)
    if len(labels) == 0:
        print(f"error: no training rows found under {kit_dir}/examples/input/p*.in")
        return 2
    booster = Booster().fit(matrix, labels)
    model = {
        "edges": [
            [round(float(v), 6) for v in booster.quantiles[:, j]]
            for j in range(booster.quantiles.shape[1])
        ],
        "f0": round(float(booster.initial), 6),
        "lr": booster.rate,
        "tau": 0.15,
        "tau0": 0.35,
        "trees": [flatten_tree(tree) for tree in booster.trees],
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(model, handle, separators=(",", ":"))
    print("wrote", output_path, "trees", len(model["trees"]), "rows", len(labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
