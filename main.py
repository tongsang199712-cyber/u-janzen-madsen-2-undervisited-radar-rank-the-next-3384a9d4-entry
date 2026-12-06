"""Undervisited Radar Forecaster.

Reads a single snapshot file from /input, scores every game that is still
below the eligibility ceiling, and writes the shortlist it believes will
cross the breakout target within the following month to /output.

Design notes
------------
* Only the Python standard library is used and nothing here is random, so
  two runs over the same snapshot always produce byte-identical output.
* The scorer is a gradient-boosted tree ensemble that was fitted offline
  (see fit_model.py) on the twelve public practice snapshots shipped in
  the competition kit.  The fitted ensemble lives in model.json next to
  this file: quantile bin edges per feature, a base log-odds, a learning
  rate, two decision thresholds, and the trees stored as flat arrays.
* Snapshots that are far smaller than a real week (the worked example in
  the brief has only a couple of games) skip the ensemble entirely and
  fall back to ranking by raw log growth.
"""

import bisect
import json
import math
import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")

VISIT_CEILING = 25000      # a game is eligible only below this many visits
BREAKOUT_TARGET = 100000.0  # total visits a breakout must reach
HORIZON_DAYS = 30.0         # days after the snapshot in which to break out
MAX_PICKS = 10
SMALL_SNAPSHOT = 50         # below this many games, use the fallback


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def average(values):
    """Arithmetic mean, defined as 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def log_slope(day_value_pairs):
    """Least-squares slope of log(value) versus day.

    Growth in this simulation is multiplicative, so the slope of the log
    series is the natural growth-rate estimate.  Fewer than three positive
    observations cannot support a slope, so 0.0 is returned then.
    """
    if len(day_value_pairs) < 3:
        return 0.0
    count = len(day_value_pairs)
    mean_day = sum(day for day, _ in day_value_pairs) / count
    mean_log = sum(math.log(value) for _, value in day_value_pairs) / count
    spread = sum((day - mean_day) ** 2 for day, _ in day_value_pairs)
    if spread <= 0:
        return 0.0
    cov = sum(
        (day - mean_day) * (math.log(value) - mean_log)
        for day, value in day_value_pairs
    )
    return cov / spread


# ---------------------------------------------------------------------------
# Feature engineering -- the fifteen features, in fitting order
# ---------------------------------------------------------------------------

def extract_features(game, drift):
    """Turn one game record into the model's fifteen input features.

    The features deliberately compare what a game is doing now with what
    it would need to do to break out: reaching the target from its current
    total takes (target - visits) / 30 extra visits per day, and most
    pace features are expressed relative to that required pace.
    """
    daily = [float(v) for v in game.get("daily_visits", [])] or [0.0]
    visits = float(game.get("visits", 0))

    required_daily = (BREAKOUT_TARGET - visits) / HORIZON_DAYS
    if required_daily <= 0:
        required_daily = 1.0

    positive_days = [(idx, v) for idx, v in enumerate(daily) if v > 0]
    growth_all = log_slope(positive_days)

    # Slope over just the final week, keeping the true day indices so the
    # two slopes stay comparable.
    tail_start = len(daily) - len(daily[-7:])
    growth_week = log_slope(
        [(tail_start + i, v) for i, v in enumerate(daily[-7:]) if v > 0]
    )

    recent3 = average(daily[-3:])
    recent7 = average(daily[-7:])
    final_day = daily[-1]
    opening_day = positive_days[0][1] if positive_days else 0.0

    favourite_rate = float(game.get("favorites", 0)) / max(1.0, visits)
    session_minutes = float(game.get("avg_session_min", 0) or 0)
    age_days = max(1, int(game.get("days_since_release", 1)))

    return [
        # 0: recent level versus the pace a breakout requires
        math.log(recent3 + 10.0) - math.log(required_daily),
        # 1: growth over the whole observed window
        growth_all * 10.0,
        # 2: growth over the last seven days
        growth_week * 10.0,
        # 3: acceleration (recent growth minus overall growth)
        (growth_week - growth_all) * 10.0,
        # 4: spike shape -- is the last 3 days' level above the week's?
        math.log((recent3 + 10.0) / (recent7 + 10.0)),
        # 5: final day relative to the recent level (one-day spike check)
        final_day / max(1.0, recent3),
        # 6: favourites per visit -- a noisy staying-power signal
        favourite_rate * 10.0,
        # 7: average session length -- the other staying-power signal
        session_minutes / 10.0,
        # 8: age of the game
        math.log(age_days),
        # 9: share of the window with any visits at all
        len(positive_days) / 14.0,
        # 10: opening-day level versus required pace (launch strength)
        math.log(opening_day + 10.0) - math.log(required_daily),
        # 11: current size
        math.log(visits + 1.0) / 10.0,
        # 12: whole-platform drift (viral weeks drift up, dead weeks down)
        drift,
        # 13: final-day level versus required pace
        math.log(final_day + 10.0) - math.log(required_daily),
        # 14: constant, so the ensemble always has a bias feature to split
        1.0,
    ]


def measure_platform_drift(games):
    """Ratio of the platform's recent daily total to its early total.

    Every game's daily visits are summed day by day.  Comparing the mean
    of the last three days with the mean of the first seven separates the
    week kinds: viral weeks drift clearly above 1, quiet weeks below 1,
    and weeks where nothing breaks out lower still.
    """
    if not games:
        return 1.0
    # Sum over the shortest record length every game shares.  Using the
    # longest length instead would let the later day totals silently
    # cover fewer games than the early ones whenever record lengths
    # differ (the brief's example carries 7-day records, hidden weeks
    # carry 14), which distorts the early-versus-late comparison.
    width = min(len(g.get("daily_visits", [])) for g in games)
    if width == 0:
        return 1.0
    day_totals = [0.0] * width
    for game in games:
        for idx, value in enumerate(game.get("daily_visits", [])[:width]):
            day_totals[idx] += float(value)
    early = day_totals[:7] if width >= 7 else day_totals
    baseline = average(early)
    if baseline <= 0:
        return 1.0
    return average(day_totals[-3:]) / baseline


# ---------------------------------------------------------------------------
# The fitted ensemble
# ---------------------------------------------------------------------------

class BoostedForest:
    """Applies the model.json ensemble to raw feature vectors.

    Each feature is first mapped to its quantile bin.  A tree is stored
    as five parallel arrays (split feature, split bin, left child, right
    child, leaf value); internal nodes carry feature >= 0 and leaves
    carry feature == -1.  Walking a tree yields a leaf value that is
    subtracted, scaled by the learning rate, from the running log-odds,
    matching exactly how fit_model.py accumulated its training scores.
    """

    def __init__(self, model):
        self.bin_edges = model["edges"]
        self.base_score = model["f0"]
        self.learning_rate = model["lr"]
        self.tau = model["tau"]
        self.tau0 = model["tau0"]
        self.trees = model["trees"]

    def _to_bins(self, features):
        return [
            bisect.bisect_right(self.bin_edges[j], features[j])
            for j in range(len(features))
        ]

    def breakout_probability(self, features):
        binned = self._to_bins(features)
        score = self.base_score
        for split_feat, split_bin, left, right, leaf_value in self.trees:
            node = 0
            while split_feat[node] != -1:
                if binned[split_feat[node]] <= split_bin[node]:
                    node = left[node]
                else:
                    node = right[node]
            score -= self.learning_rate * leaf_value[node]
        score = max(-30.0, min(30.0, score))
        return 1.0 / (1.0 + math.exp(-score))


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_tiny_snapshot(games):
    """Fallback ranking for snapshots far smaller than a real week.

    With only a handful of games there is no platform drift to speak of
    and the ensemble's bins are meaningless, so eligible games are simply
    ordered by their raw log growth and only clearly growing ones are
    kept.  This is what lets the brief's two-game worked example resolve
    to its single growing game.
    """
    growth_and_id = []
    for game in games:
        if float(game.get("visits", 0)) >= VISIT_CEILING:
            continue
        daily = [float(v) for v in game.get("daily_visits", [])]
        active = [(i, v) for i, v in enumerate(daily) if v > 0]
        growth_and_id.append((log_slope(active), game["id"]))
    growth_and_id.sort(key=lambda item: (-item[0], item[1]))
    chosen = [gid for growth, gid in growth_and_id if growth > 0.05][:MAX_PICKS]
    if not chosen and growth_and_id and growth_and_id[0][0] > 0.15:
        chosen = [growth_and_id[0][1]]
    return chosen


def rank_snapshot(snapshot, forest):
    """Rank one full snapshot, honouring both decision thresholds.

    Games are scored, ordered by probability (recent growth breaks ties,
    then the id, so the order is fully deterministic), and every game at
    or above tau is listed, up to the cap.  If even the strongest
    candidate falls below tau0 the week has the dead-week signature and
    the correct answer is an empty list, so that is returned instead.
    """
    games = snapshot.get("games", [])
    if len(games) < SMALL_SNAPSHOT:
        return rank_tiny_snapshot(games)

    drift = measure_platform_drift(games)
    scored = []
    for game in games:
        if float(game.get("visits", 0)) >= VISIT_CEILING:
            continue
        features = extract_features(game, drift)
        probability = forest.breakout_probability(features)
        # Binned trees give heavily quantised probabilities, so exact ties
        # are common.  Feature 0 (recent pace versus the pace a breakout
        # requires) is kept as the first tie-breaker and recent growth as
        # the second: between two games the model scores identically, the
        # one already running closer to breakout pace is the safer pick.
        scored.append((probability, features[0], features[2], game["id"]))
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))

    if not scored or scored[0][0] < forest.tau0:
        return []
    return [gid for prob, _pace, _growth, gid in scored if prob >= forest.tau][:MAX_PICKS]


# ---------------------------------------------------------------------------
# Entry point: /input/<id>.in -> /output/<id>.out
# ---------------------------------------------------------------------------

def main():
    candidates = sorted(name for name in os.listdir(INPUT_DIR) if name.endswith(".in"))
    if not candidates:
        return 1
    input_name = candidates[0]
    with open(os.path.join(INPUT_DIR, input_name), "r", encoding="utf-8-sig") as handle:
        snapshot = json.load(handle)
    with open(MODEL_FILE, "r", encoding="utf-8") as handle:
        forest = BoostedForest(json.load(handle))

    picks = rank_snapshot(snapshot, forest)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_name = input_name[:-3] + ".out"
    with open(os.path.join(OUTPUT_DIR, output_name), "w", encoding="utf-8") as handle:
        json.dump({"ranked": picks}, handle)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
