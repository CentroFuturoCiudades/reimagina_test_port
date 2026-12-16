"""
composite.py — the math of composite indicators, on the ULI's 0–100 scale.

Indicators are scored against fixed goalposts; composites combine their
(already-scored) children with the weighted Mazziotta-Pareto formula. The tree
that says which indicators feed which composite is ``composite_config.yaml``;
``composite_metric`` turns it into one Lyra node per composite.

The scale is the adjusted MPI (AMPI) of the ULI's 0–100 version (Carl's note
``uli_0_100_scale_and_weights_en.md`` and the manual's recipe R15): a value is
held within its goalposts and placed on 70–130, 70 at the worse goalpost and 130
at the better one; composites are ``mean − SD² / mean`` on 70–130, and every
score is reported as ``(r − 70) / 0.6``, 0 to 100. Here the scores are kept on
0–100 throughout, with the formula relabelled to it, which gives the same result:
``M − 0.6 S² / (70 + 0.6 M)``. The goalposts are fixed, so no element's score
depends on any other's.

    soft_threshold      distance -> 0-1 access score
    stepped_score       distance -> score by a step ladder
    transform_indicator a leaf's transform
    normalize_indicators one indicator -> its 0-100 score
    build_composite     0-100 scores -> Mazziotta-Pareto composite, 0-100
"""

import numpy as np
import pandas as pd

# The AMPI's 70–130 scale: a 0–100 score s is 70 + 0.6 s there.
FLOOR = 70.0
STEP = 0.6

# ---------------------------------------------------------------------------
# Transforms


def soft_threshold(distance, threshold, k=5.0):
    """Distance -> 0-1, half at the threshold. A missing distance (an element not
    measured, such as a block without residents) stays missing."""
    d = pd.to_numeric(distance, errors="coerce").astype("float64")
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(k * (d - threshold) / threshold))


def stepped_score(distance, steps, beyond=0.0):
    """Distance -> the score of the first step it is within, else ``beyond``. A
    missing distance stays missing."""
    d = pd.to_numeric(distance, errors="coerce").astype("float64")
    out = pd.Series(beyond, index=d.index, dtype="float64")
    for limit, value in reversed(steps):
        out[d <= limit] = value
    out[d.isna()] = np.nan
    return out


def transform_indicator(values, transform=None):
    """A leaf's ``transform`` over its values (none: the values, as floats)."""
    x = pd.to_numeric(values, errors="coerce").astype("float64")
    if not transform:
        return x
    if "soft_threshold" in transform:
        return soft_threshold(
            x,
            float(transform["soft_threshold"]),
            float(transform.get("k", 5.0)),
        )
    if "steps" in transform:
        steps = [[float(d), float(s)] for d, s in transform["steps"]]
        return stepped_score(x, steps, float(transform.get("beyond", 0.0)))
    raise ValueError("transform needs 'soft_threshold' or 'steps'.")


# ---------------------------------------------------------------------------
# Indicator scores


def normalize_indicators(values, polarity="positive", transform=None, goalposts=None):
    """Transform one indicator and score it 0–100 against its fixed goalposts
    {min, max}: held within them, 0 at min and 100 at max where more is better
    (``polarity: positive``), reversed where less is (``negative``). Returns a
    Series; a missing value stays missing."""
    if goalposts is None:
        raise ValueError("an indicator needs goalposts {min, max}.")
    lo, hi = float(goalposts["min"]), float(goalposts["max"])
    if not hi > lo:
        raise ValueError("goalposts must have max > min.")
    if polarity not in ("positive", "negative"):
        raise ValueError("polarity must be positive or negative.")
    x = transform_indicator(values, transform).clip(lo, hi)
    score = 100.0 * (x - lo) / (hi - lo)
    return score if polarity == "positive" else 100.0 - score


# ---------------------------------------------------------------------------
# Composite aggregation (Mazziotta-Pareto)


def build_composite(
    indicators,
    weights=None,
    phenomenon="positive",
    min_valid=None,
):
    """Weighted Mazziotta-Pareto over 0–100 Series (Mazziotta & Pareto 2022): the
    weighted mean M less, or plus if ``phenomenon`` is negative, the penalty
    ``0.6 S² / (70 + 0.6 M)``, S the weighted SD; that is ``mean − SD² / mean``
    on the 70–130 scale, reported on 0–100. A weight of 0 leaves a child out.

    Returns DataFrame with columns: index, mean, penalty (all 0–100), n.
    """
    if not indicators:
        raise ValueError("Need at least one indicator.")
    if weights is None:
        weights = [1.0] * len(indicators)
    if len(weights) != len(indicators):
        raise ValueError("weights and indicators must be the same length.")

    frame = pd.concat(indicators, axis=1)
    v = frame.to_numpy(dtype="float64")
    w = np.asarray(weights, dtype="float64")
    valid = ~np.isnan(v)
    n = valid.sum(axis=1)
    raw = np.where(valid, w[None, :], 0.0)
    total = raw.sum(axis=1)
    filled = np.where(valid, v, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = raw / total[:, None]
        mean = (shares * filled).sum(axis=1)
        spread = (shares * (filled - mean[:, None]) ** 2).sum(axis=1)
        penalty = STEP * spread / (FLOOR + STEP * mean)
    if phenomenon == "positive":
        index = mean - penalty
    elif phenomenon == "negative":
        index = mean + penalty
    else:
        raise ValueError("phenomenon must be 'positive' or 'negative'.")
    required = v.shape[1] if min_valid is None else min_valid
    missing = (n < required) | ~(total > 0)
    index[missing] = np.nan
    mean[missing] = np.nan
    penalty[missing] = np.nan
    return pd.DataFrame(
        {"index": index, "mean": mean, "penalty": penalty, "n": n},
        index=frame.index,
    )
