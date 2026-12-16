"""The 0–100 scale against the ULI's test vectors (Carl's manual, recipe R15).

uli_100_test_vectors.csv holds eight areas (Mexicali, Condesa, and the 10th, 50th
and 90th percentile manzanas and Condesa lots): each indicator's area average
(x__<id>) and 0–100 score (s100__<id>), each domain's score (<domain>_100), the
index (uli_100), and the index with each domain doubled (_x2) and removed (_off).
They come from condesa_mexicali_liveability, origin/main 74d3f19, as do the
goalposts, polarities and shares of uli_100_parameters.yaml.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from reimagina_test_port.indicators.composites.composite import (
    build_composite,
    normalize_indicators,
)

HERE = Path(__file__).parent
VECTORS = pd.read_csv(HERE / "uli_100_test_vectors.csv", dtype={"area_id": str})
PARAMETERS = yaml.safe_load((HERE / "uli_100_parameters.yaml").read_text())
INDICATORS = PARAMETERS["indicators"]
DOMAINS = PARAMETERS["domains"]
# The vectors are rounded to six decimals.
TOLERANCE = 1e-4


def scores() -> pd.DataFrame:
    """Each indicator's 0–100 score from its area average (already transformed,
    as the ULI scores an area from its averages)."""
    return pd.DataFrame(
        {
            name: normalize_indicators(
                VECTORS[f"x__{name}"],
                polarity=spec["polarity"],
                goalposts={"min": spec["min"], "max": spec["max"]},
            )
            for name, spec in INDICATORS.items()
        }
    )


def domain_scores(indicator_scores: pd.DataFrame) -> pd.DataFrame:
    """Each domain: its indicators, each counting by its share (weight 1)."""
    result = {}
    for domain in DOMAINS:
        members = [n for n, s in INDICATORS.items() if domain in s["domains"]]
        result[domain] = build_composite(
            [indicator_scores[n] for n in members],
            weights=[INDICATORS[n]["domains"][domain] for n in members],
        )["index"]
    return pd.DataFrame(result)


def index(domains: pd.DataFrame, weights: dict[str, float] | None = None):
    weights = weights or {}
    return build_composite(
        [domains[d] for d in DOMAINS],
        weights=[weights.get(d, 1.0) for d in DOMAINS],
    )["index"]


def test_indicator_scores_match():
    got = scores()
    for name, spec in INDICATORS.items():
        expected = VECTORS[f"s100__{name}"]
        # x__ is rounded too: half a millionth, scaled by the goalposts' range.
        slack = TOLERANCE + 100 * 5e-7 / (spec["max"] - spec["min"])
        assert got[name].to_numpy() == pytest.approx(expected, abs=slack), name


def test_domain_scores_and_the_index_match():
    domains = domain_scores(scores())
    for domain in DOMAINS:
        expected = VECTORS[f"{domain}_100"]
        assert domains[domain].to_numpy() == pytest.approx(expected, abs=TOLERANCE)
    assert index(domains).to_numpy() == pytest.approx(VECTORS["uli_100"], abs=TOLERANCE)


@pytest.mark.parametrize("domain", DOMAINS)
def test_a_domain_doubled_or_removed(domain):
    domains = domain_scores(scores())
    doubled = index(domains, {domain: 2.0})
    removed = index(domains, {domain: 0.0})
    assert doubled.to_numpy() == pytest.approx(
        VECTORS[f"uli_100__{domain}_x2"], abs=TOLERANCE
    )
    assert removed.to_numpy() == pytest.approx(
        VECTORS[f"uli_100__{domain}_off"], abs=TOLERANCE
    )


def test_the_worked_example_safety_domain():
    """R15's median manzana (0200200010184042): safety scores 79.5, with a mean
    of 81.3 and a penalty of 1.8."""
    row = VECTORS.index[VECTORS["area_id"] == "0200200010184042"]
    members = [n for n, s in INDICATORS.items() if "safety" in s["domains"]]
    result = build_composite(
        [scores().loc[row, n] for n in members],
        weights=[INDICATORS[n]["domains"]["safety"] for n in members],
    ).iloc[0]
    assert round(result["mean"], 1) == 81.3
    assert round(result["penalty"], 1) == 1.8
    assert round(result["index"], 1) == 79.5


def test_bounds_and_balance():
    """Held within the goalposts the score stays in 0–100; with no spread it is
    the mean; 100 only when every input is."""
    x = pd.Series([-5.0, 0.0, 0.25, 1.0, 7.0])
    s = normalize_indicators(x, goalposts={"min": 0, "max": 1})
    assert s.tolist() == [0.0, 0.0, 25.0, 100.0, 100.0]
    assert normalize_indicators(
        x, polarity="negative", goalposts={"min": 0, "max": 1}
    ).tolist() == [100.0, 100.0, 75.0, 0.0, 0.0]
    balanced = build_composite([pd.Series([40.0]), pd.Series([40.0])]).iloc[0]
    assert balanced["index"] == 40.0 and balanced["penalty"] == 0.0
    extremes = build_composite([pd.Series([0.0, 100.0]), pd.Series([100.0, 100.0])])
    assert 0.0 <= extremes["index"].iloc[0] < 50.0
    assert extremes["index"].iloc[1] == 100.0
