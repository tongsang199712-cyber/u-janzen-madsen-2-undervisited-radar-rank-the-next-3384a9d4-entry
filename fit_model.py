"""Refit the ranking model and rewrite model.json.

Offline training script (not run by the grader).  It reads the kit's 12
public practice snapshots and their known outcomes, computes the same 15
features main.py computes, fits a gradient-boosted tree ensemble
(200 depth-3 trees, quantile-binned features, logistic loss), and exports
the result as model.json: per-feature bin edges plus each tree as flat
arrays (feature, bin threshold, left, right, leaf value).

Usage:  python3 fit_model.py <kit-dir> [out-path]
Requires numpy; main.py itself is pure standard library.
"""

import glob
import json
import math
import os
import sys

import numpy as np

NB = 25  # quantile bins per feature


def slope_of(points):
    if len(points) < 3:
        return 0.0
    xs = np.array([p[0] for p in points], float)
    ys = np.log([p[1] for p in points])
    a = np.vstack([xs, np.ones_like(xs)]).T
    return float(np.linalg.lstsq(a, ys, rcond=None)[0][0])


def feats(g, drift):
    d = [float(v) for v in g["daily_visits"]]
    act = [(i, v) for i, v in enumerate(d) if v > 0]
    sl = slope_of(act)
    sl7 = slope_of([(7 + i, v) for i, v in enumerate(d[-7:]) if v > 0])
    m3 = float(np.mean(d[-3:]))
    m7 = float(np.mean(d[-7:]))
    need = (100000.0 - g["visits"]) / 30.0
    first = act[0][1] if act else 0.0
    return [
        math.log(m3 + 10) - math.log(need),
        sl * 10,
        sl7 * 10,
        (sl7 - sl) * 10,
        math.log((m3 + 10) / (m7 + 10)),
        d[-1] / max(1.0, m3),
        (g["favorites"] / max(1, g["visits"])) * 10,
        (g.get("avg_session_min", 0) or 0) / 10,
        math.log(g["days_since_release"]),
        len(act) / 14.0,
        math.log(first + 10) - math.log(need),
        math.log(g["visits"] + 1) / 10,
        drift,
        math.log(d[-1] + 10) - math.log(need),
        1.0,
    ]


def load(kit):
    snaps = []
    for path in sorted(glob.glob(os.path.join(kit, "examples/input/p*.in"))):
        snap = json.load(open(path))
        ref = json.load(open(os.path.join(
            kit, "examples/reference", os.path.basename(path).replace(".in", ".out"))))
        tot = [0.0] * 14
        for g in snap["games"]:
            for i, v in enumerate(g["daily_visits"]):
                tot[i] += v
        drift = float(np.mean(tot[-3:]) / max(1.0, np.mean(tot[:7])))
        bo = set(ref["breakouts"])
        X, y = [], []
        for g in snap["games"]:
            if g["visits"] >= 25000:
                continue
            X.append(feats(g, drift))
            y.append(1 if g["id"] in bo else 0)
        snaps.append((np.array(X), np.array(y)))
    return snaps


class GBM:
    def __init__(self, rounds=200, lr=0.07, depth=3, lam=1.0, minleaf=25):
        self.rounds, self.lr, self.depth = rounds, lr, depth
        self.lam, self.minleaf = lam, minleaf

    def _tree(self, xb, g, h, depth):
        n = len(g)
        G, H = float(g.sum()), float(h.sum())
        node = {"val": G / (H + self.lam)}
        if depth == 0 or n < 2 * self.minleaf:
            return node
        best = None
        for j in range(xb.shape[1]):
            col = xb[:, j]
            gs = np.bincount(col, weights=g, minlength=NB)
            hs = np.bincount(col, weights=h, minlength=NB)
            ns = np.bincount(col, minlength=NB)
            cg, ch, cn = np.cumsum(gs), np.cumsum(hs), np.cumsum(ns)
            for t in range(NB - 1):
                nl = cn[t]
                nr = n - nl
                if nl < self.minleaf or nr < self.minleaf:
                    continue
                gl, hl = float(cg[t]), float(ch[t])
                gr, hr = G - gl, H - hl
                gain = gl * gl / (hl + self.lam) + gr * gr / (hr + self.lam) - G * G / (H + self.lam)
                if best is None or gain > best[0]:
                    best = (gain, j, t)
        if best is None or best[0] <= 1e-9:
            return node
        _, j, thr = best
        m = xb[:, j] <= thr
        node = {"j": j, "thr": int(thr),
                "l": self._tree(xb[m], g[m], h[m], depth - 1),
                "r": self._tree(xb[~m], g[~m], h[~m], depth - 1)}
        return node

    def _apply(self, tree, xb):
        out = np.empty(xb.shape[0])
        for i, row in enumerate(xb):
            t = tree
            while "j" in t:
                t = t["l"] if row[t["j"]] <= t["thr"] else t["r"]
            out[i] = t["val"]
        return out

    def _bin(self, X):
        return np.array([np.searchsorted(self.qs[:, j], X[:, j])
                         for j in range(X.shape[1])]).T.astype(np.int32)

    def fit(self, X, y):
        self.qs = np.percentile(X, np.linspace(0, 100, NB + 1)[1:-1], axis=0)
        xb = self._bin(X)
        p0 = np.clip(y.mean(), 1e-4, 1 - 1e-4)
        self.f0 = math.log(p0 / (1 - p0))
        F = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.rounds):
            p = 1 / (1 + np.exp(-np.clip(F, -30, 30)))
            g = p - y
            h = np.maximum(p * (1 - p), 1e-4)
            t = self._tree(xb, g, h, self.depth)
            F = F - self.lr * self._apply(t, xb)
            self.trees.append(t)
        return self


def flat(tree):
    feat, thr, left, right, val = [], [], [], [], []

    def add(t):
        i = len(val)
        feat.append(-1)
        thr.append(0)
        left.append(-1)
        right.append(-1)
        val.append(0.0)
        if "j" in t:
            feat[i] = int(t["j"])
            thr[i] = int(t["thr"])
            left[i] = add(t["l"])
            right[i] = add(t["r"])
        else:
            val[i] = float(t["val"])
        return i

    add(tree)
    return [feat, thr, left, right, [round(v, 6) for v in val]]


def main():
    kit = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "model.json"
    snaps = load(kit)
    X = np.vstack([s[0] for s in snaps])
    y = np.concatenate([s[1] for s in snaps])
    m = GBM().fit(X, y)
    model = {
        "edges": [[round(float(v), 6) for v in m.qs[:, j]] for j in range(m.qs.shape[1])],
        "f0": round(float(m.f0), 6),
        "lr": m.lr,
        "tau": 0.15,
        "tau0": 0.35,
        "trees": [flat(t) for t in m.trees],
    }
    with open(out, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print("wrote", out, "trees", len(model["trees"]))


if __name__ == "__main__":
    main()
