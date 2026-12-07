"""Diagnostics: profile, comparison, policy checks and exit codes, on tiny snapshots."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analysis_report import Snapshot, write_snapshot
from diagnostics import diagnose, ks_distance, main


def snap(values, extra=None, ids=None):
    ids = ids or [f"e{i}" for i in range(len(values))]
    elements = pd.DataFrame({"id": ids, "type": "thing", "lon": -100.0, "lat": 20.0})
    ind = pd.DataFrame({"id": ids, "type": "thing", "key": "score", "num": values})
    if extra is not None:
        ind = pd.concat([ind, extra])
    return Snapshot(elements=elements, attributes=None, indicators=ind)


BASE = list(np.arange(100, dtype=float))


def variable(report, key="score"):
    return next(v for v in report["comparison"]["variables"] if v["key"] == key)


def test_profile_finds_missing_and_constants():
    values = [1.0, 1.0, np.nan, np.nan]
    report = diagnose(snap(values))
    v = report["profile"]["variables"][0]
    assert v["missing"] == 2 and v["constant"]
    assert {f["code"] for f in report["profile"]["findings"]} >= {
        "high_missing",
        "constant",
    }


def test_identical_is_unchanged_and_passes():
    report = diagnose(snap(BASE), snap(BASE), {"compare": [{"expect": "unchanged"}]})
    assert variable(report)["status"] == "unchanged"
    assert report["summary"]["status"] == "pass"


def test_change_is_measured_and_fails_expectation():
    now = BASE.copy()
    now[:10] = [x + 5 for x in now[:10]]
    report = diagnose(snap(now), snap(BASE), {"compare": [{"expect": "unchanged"}]})
    v = variable(report)
    assert v["changed"] == 10 and v["max_abs_diff"] == 5
    assert report["summary"]["status"] == "fail"


def test_limits_and_tolerance():
    now = [x + 1e-12 for x in BASE]
    assert diagnose(snap(now), snap(BASE))["comparison"]["variables"][0]["changed"] == 0
    now = [x + 0.5 for x in BASE]
    policy = {
        "compare": [
            {"match": {"key": "sc*"}, "max_mean_abs_diff": 0.1, "max_changed_pct": 100}
        ]
    }
    checks = {
        c["rule"]: c["status"]
        for c in diagnose(snap(now), snap(BASE), policy)["checks"]
    }
    assert checks == {"max_mean_abs_diff": "fail", "max_changed_pct": "pass"}


def test_added_removed_and_unmatched_rule():
    now = snap(BASE[:90])
    report = diagnose(
        now,
        snap(BASE),
        {
            "elements": [{"max_removed": 0}],
            "compare": [{"match": {"key": "nope"}, "expect": "unchanged"}],
        },
    )
    assert report["comparison"]["elements"]["thing"]["removed"] == 10
    statuses = sorted((c["severity"], c["status"]) for c in report["checks"])
    assert statuses == [("error", "fail"), ("warn", "fail")]


def test_ks_and_new_removed_variables():
    assert ks_distance(np.arange(10.0), np.arange(10.0)) == 0
    assert ks_distance(np.arange(10.0), np.arange(10.0) + 100) == 1
    extra = pd.DataFrame({"id": ["e0"], "type": "thing", "key": "fresh", "num": [1.0]})
    report = diagnose(snap(BASE, extra), snap(BASE))
    assert variable(report, "fresh")["status"] == "new"


def test_exit_codes(tmp_path):
    write_snapshot(snap(BASE), tmp_path / "a")
    changed = BASE.copy()
    changed[0] = 99.0
    write_snapshot(snap(changed), tmp_path / "b")
    run = lambda *a: main([*map(str, a)])
    assert run(tmp_path / "a", "--baseline", tmp_path / "a", "--expect-unchanged") == 0
    assert run(tmp_path / "b", "--baseline", tmp_path / "a", "--expect-unchanged") == 1
    assert run(tmp_path / "nope") == 2
    assert (tmp_path / "a" / "diagnostics.json").exists()
    with pytest.raises(SystemExit):
        run(tmp_path / "a", "--expect-unchanged")
