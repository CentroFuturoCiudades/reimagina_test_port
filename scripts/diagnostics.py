"""Diagnostics of a project's results, as data: what each variable looks like, how it
differs from an earlier version, and whether that is what was expected. Meant for
tests, CI and quick judgement; analysis_report.py is the visual side of the same
snapshots (see its docstring for the snapshot folder format).

    uv run python scripts/diagnostics.py now/                       # profile
    uv run python scripts/diagnostics.py now/ --baseline before/    # + comparison
    uv run python scripts/diagnostics.py now/ --baseline before/ --expect-unchanged
    uv run python scripts/diagnostics.py now/ --baseline before/ --policy checks.yaml

It writes `diagnostics.json` (everything, for programs; schema below) and optionally
a short Markdown summary, prints the verdict, and exits 0 (all checks pass), 1 (a
check failed) or 2 (unusable input). `--fail-on warn` also fails on warnings.

What it measures
  profile, per variable   elements with a value, missing %, min / max / mean / sd,
                          quantiles, zeros, negatives, non-finite values, outliers,
                          distinct values, constants, a histogram; for categories the
                          labels and their shares. Per element type: counts,
                          duplicate ids, missing or invalid coordinates.
  findings                data-quality notes found without any policy: all values
                          missing, constants, mostly missing, infinities, extreme
                          outliers, duplicate ids, values for unknown elements.
  comparison, per variable  elements compared (present in both versions), values
                          changed (beyond a tolerance), gained or lost (a value
                          appears or disappears), mean / max absolute change, bias
                          (mean signed change), Pearson and Spearman correlation of
                          the two versions, shifts of the mean, median, sd and
                          quantiles, KS distance and PSI between the distributions;
                          for categories the total variation distance and the labels
                          that appeared or vanished. Per type: elements added and
                          removed.

A policy file (YAML or JSON) says what to expect. Every rule applies to the variables
its `match` selects (patterns on scope, type and key; no match selects all) and
produces one check per variable and limit:

    tolerance: {abs_tol: 1e-9, rel_tol: 1e-9}     # |now - before| <= abs + rel*|before|
    thresholds: {high_missing_pct: 50, extreme_outlier_pct: 1}   # for the findings
    compare:
      - match: {type: lot}                        # lots must not change at all
        expect: unchanged
      - match: {type: block, key: "composite_*"}  # may move, within limits
        max_changed_pct: 30
        max_mean_abs_diff: 2
        max_ks: 0.1
        min_spearman: 0.98
        severity: warn                            # error (default) or warn
      - match: {key: new_indicator}
        expect: changed                           # this one must change
    profile:
      - match: {key: "share_*"}
        min_value: 0
        max_value: 1
        max_missing_pct: 5
        not_constant: true
    elements:
      - type: "*"
        max_added: 0
        max_removed: 0

Compare limits: max_changed_pct, min_changed_pct, max_abs_diff, max_mean_abs_diff,
max_abs_mean_diff, max_ks, max_psi, max_mean_shift_rel, max_median_shift_rel,
max_sd_shift_rel, min_spearman, min_pearson, max_missing_pct_increase, max_tvd,
max_gained, max_lost. Profile limits: max_missing_pct, min_count, min_value,
max_value, max_non_finite, max_extreme_outlier_pct, not_constant, allowed_labels.
Element limits: max_added, max_removed, max_added_pct, max_removed_pct, min_count,
max_count. A rule that selects nothing is itself reported (a warning).

Output (`schema` 1): {schema, generated_at, snapshot, baseline, profile: {elements,
variables, findings}, comparison: {elements, variables} | null, checks: [{id, status
(pass|fail|skip), severity, subject, rule, limit, observed, message}], summary:
{status (pass|warn|fail), checks, findings}}.
"""

import argparse
import fnmatch
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from analysis_report import Snapshot, read_snapshot

SCHEMA = 1
QUANTILES = {"min": 0, "p01": 0.01, "p05": 0.05, "p10": 0.1, "p25": 0.25, "median": 0.5,
             "p75": 0.75, "p90": 0.9, "p95": 0.95, "p99": 0.99, "max": 1}  # fmt: skip
TOLERANCE = {"abs_tol": 1e-9, "rel_tol": 1e-9}
THRESHOLDS = {
    "high_missing_pct": 50.0,
    "extreme_outlier_pct": 1.0,
    "max_categories": 50,
}
CATEGORY_LIMIT = 100  # labels kept in full below this many distinct values


def num(value):
    """A float for JSON: nine significant digits, None when not finite."""
    if value is None:
        return None
    value = float(value)
    return float(f"{value:.9g}") if math.isfinite(value) else None


# ----------------------------------------------------------------------- profile
def normalized(frame):
    """A variable table with every column the diagnostics read, even if the snapshot lacks some."""
    frame = (
        pd.DataFrame(columns=["id", "type", "key"]) if frame is None else frame.copy()
    )
    for column in ("num", "text", "json"):
        if column not in frame:
            frame[column] = np.nan if column == "num" else None
    return frame


def grouped(snapshot: Snapshot) -> dict[tuple, pd.DataFrame]:
    """The rows of each variable, keyed by (scope, element type, key)."""
    rows = {}
    for scope, frame in (
        ("attribute", normalized(snapshot.attributes)),
        ("indicator", normalized(snapshot.indicators)),
    ):
        for (etype, key), group in frame.groupby(["type", "key"], sort=True):
            rows[(scope, etype, key)] = group
    return rows


def profile_elements(snapshot: Snapshot) -> dict:
    out = {}
    geometry_ids = (
        None if snapshot.geometries is None else pd.Index(snapshot.geometries.index)
    )
    for etype, g in snapshot.elements.groupby("type"):
        entry = {
            "count": len(g),
            "duplicate_ids": int(g["id"].duplicated().sum()),
            "missing_coordinates": int((g["lon"].isna() | g["lat"].isna()).sum()),
            "invalid_coordinates": int(((g["lat"].abs() > 90) | (g["lon"].abs() > 180)).sum()),
        }  # fmt: skip
        if geometry_ids is not None:
            has = g["id"].isin(geometry_ids)
            entry["missing_geometry"] = (
                int((~has).sum()) if has.any() else 0
            )  # point-only types are fine
        out[etype] = entry
    return out


def profile_variable(
    scope: str, etype: str, key: str, rows: pd.DataFrame, type_ids: pd.Index
) -> dict:
    nums = rows["num"].astype(float)
    text = rows["text"].fillna(rows["json"])
    has_num, has_text = nums.notna(), text.notna()
    present = has_num | has_text
    n = len(type_ids)
    present_ids = int(rows.loc[present, "id"].nunique())
    kind = (
        "mixed" if has_num.any() and has_text.any()
        else "numeric" if has_num.any()
        else "empty" if not has_text.any()
        else "categorical" if text[has_text].nunique() <= THRESHOLDS["max_categories"] else "text"
    )  # fmt: skip
    out = {
        "scope": scope, "type": etype, "key": key, "kind": kind, "rows": len(rows),
        "elements": n, "present": present_ids, "missing": max(n - present_ids, 0),
        "missing_pct": num(100 * max(n - present_ids, 0) / n) if n else None,
        "duplicate_rows": int(rows["id"].duplicated().sum()),
        "unknown_elements": int((~rows["id"].isin(type_ids)).sum()),
    }  # fmt: skip
    if has_num.any():
        finite = nums[np.isfinite(nums)].to_numpy()
        out["non_finite"] = int((has_num & ~np.isfinite(nums)).sum())
        out["numeric_count"] = len(finite)
        if len(finite):
            q = dict(
                zip(
                    QUANTILES,
                    np.quantile(finite, list(QUANTILES.values())),
                    strict=True,
                )
            )
            iqr = q["p75"] - q["p25"]
            out.update(
                mean=num(finite.mean()), sd=num(finite.std()), quantiles={k: num(v) for k, v in q.items()},
                zeros=int((finite == 0).sum()), negatives=int((finite < 0).sum()),
                distinct=len(np.unique(finite)), constant=bool(q["min"] == q["max"]),
                outliers=int(((finite < q["p25"] - 1.5 * iqr) | (finite > q["p75"] + 1.5 * iqr)).sum()),
                extreme_outliers=int(((finite < q["p25"] - 3 * iqr) | (finite > q["p75"] + 3 * iqr)).sum()),
            )  # fmt: skip
            low, high = (
                (q["p01"], q["p99"]) if q["p99"] > q["p01"] else (q["min"], q["max"])
            )
            if high > low:
                edges = np.linspace(low, high, 21)
                counts, _ = np.histogram(np.clip(finite, low, high), bins=edges)
                out["histogram"] = {"edges": [num(e) for e in edges], "counts": counts.tolist(),
                                    "below": int((finite < low).sum()), "above": int((finite > high).sum())}  # fmt: skip
    if has_text.any():
        counts = text[has_text].value_counts()
        out["distinct"] = len(counts)
        out["constant"] = (
            bool(len(counts) == 1) if kind != "mixed" else out.get("constant", False)
        )
        total = int(counts.sum())
        out["top_labels"] = [
            {"label": str(k), "count": int(v), "share": num(v / total)}
            for k, v in counts.head(20).items()
        ]
        p = counts.to_numpy() / total
        out["entropy_bits"] = num(-(p * np.log2(p)).sum())
        if len(counts) <= CATEGORY_LIMIT:
            out["label_counts"] = {str(k): int(v) for k, v in counts.items()}
    return out


def findings(elements: dict, variables: list[dict], thresholds: dict) -> list[dict]:
    """Data-quality notes that need no policy."""
    out = []

    def add(severity, code, message, **subject):
        out.append({"severity": severity, "code": code, "message": message, **subject})

    for etype, e in elements.items():
        for field, severity, text in (
            ("duplicate_ids", "error", "elements share an id"),
            ("missing_coordinates", "error", "elements have no coordinates"),
            (
                "invalid_coordinates",
                "error",
                "elements have coordinates outside the globe",
            ),
            ("missing_geometry", "warn", "elements have no shape"),
        ):
            if e.get(field):
                add(
                    severity,
                    field,
                    f"{e[field]} {etype} {text}",
                    type=etype,
                    count=e[field],
                )
    for v in variables:
        who = {"scope": v["scope"], "type": v["type"], "key": v["key"]}
        name = f"{v['type']}.{v['key']}"
        if v["kind"] == "empty":
            add("warn", "all_missing", f"{name} has no values", **who)
            continue
        if (v["missing_pct"] or 0) >= thresholds["high_missing_pct"]:
            add(
                "warn",
                "high_missing",
                f"{name} is missing for {v['missing_pct']:.1f}% of its elements",
                value=v["missing_pct"],
                **who,
            )
        if v.get("constant") and v["present"] > 1:
            add(
                "warn", "constant", f"{name} has the same value on every element", **who
            )
        if v.get("non_finite"):
            add(
                "error",
                "non_finite",
                f"{name} has {v['non_finite']} infinite values",
                count=v["non_finite"],
                **who,
            )
        pct = (
            100 * v.get("extreme_outliers", 0) / v["numeric_count"]
            if v.get("numeric_count")
            else 0
        )
        if pct > thresholds["extreme_outlier_pct"]:
            add(
                "warn",
                "extreme_outliers",
                f"{name}: {pct:.1f}% of values are extreme outliers (beyond 3 IQR)",
                value=num(pct),
                **who,
            )
        if v["duplicate_rows"]:
            add(
                "warn",
                "duplicate_values",
                f"{name} has {v['duplicate_rows']} elements with more than one value",
                count=v["duplicate_rows"],
                **who,
            )
        if v["unknown_elements"]:
            add(
                "warn",
                "unknown_elements",
                f"{name} has {v['unknown_elements']} values for elements that do not exist",
                count=v["unknown_elements"],
                **who,
            )
        if v["kind"] == "mixed":
            add("warn", "mixed_types", f"{name} has both numbers and text", **who)
    return out


# ----------------------------------------------------------------------- comparison
def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Largest gap between the two empirical distribution functions."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(
        np.abs(
            np.searchsorted(a, grid, "right") / len(a)
            - np.searchsorted(b, grid, "right") / len(b)
        ).max()
    )


def psi(before: np.ndarray, now: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `now` against `before`, over before's deciles."""
    edges = np.unique(np.quantile(before, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if len(np.unique(now)) == 1 and now[0] == edges[0] else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(before, edges)[0] / len(before) + 1e-6
    q = np.histogram(now, edges)[0] / len(now) + 1e-6
    return float(((q - p) * np.log(q / p)).sum())


def shift(now: float | None, before: float | None) -> dict:
    if now is None or before is None:
        return {"abs": None, "rel": None}
    return {
        "abs": num(now - before),
        "rel": num((now - before) / abs(before)) if before else None,
    }


def compare_variable(
    scope, etype, key, a_rows, b_rows, common: pd.Index, pa: dict, pb: dict, tol: dict
) -> dict:
    a, b = (
        a_rows.drop_duplicates("id").set_index("id"),
        b_rows.drop_duplicates("id").set_index("id"),
    )
    an, bn = (
        a["num"].astype(float).reindex(common),
        b["num"].astype(float).reindex(common),
    )
    out = {"scope": scope, "type": etype, "key": key, "compared": len(common)}
    numeric = bool(an.notna().any() or bn.notna().any())
    if numeric:
        gained, lost = (
            int((an.notna() & bn.isna()).sum()),
            int((an.isna() & bn.notna()).sum()),
        )
        both = (an.notna() & bn.notna()).to_numpy()
        x, y = an.to_numpy()[both], bn.to_numpy()[both]
        d = x - y
        beyond = (x != y) & (np.abs(d) > tol["abs_tol"] + tol["rel_tol"] * np.abs(y))
        out.update(
            kind="numeric",
            gained=gained,
            lost=lost,
            changed=int(beyond.sum()) + gained + lost,
        )
        if both.any():
            ad = np.abs(d[np.isfinite(d)])
            out.update(
                max_abs_diff=num(ad.max()) if len(ad) else None, mean_abs_diff=num(ad.mean()) if len(ad) else None,
                p95_abs_diff=num(np.quantile(ad, 0.95)) if len(ad) else None,
                mean_diff=num(d[np.isfinite(d)].mean()) if len(ad) else None,
                abs_mean_diff=num(abs(d[np.isfinite(d)].mean())) if len(ad) else None,
                rmse=num(np.sqrt((d[np.isfinite(d)] ** 2).mean())) if len(ad) else None,
            )  # fmt: skip
            if len(x) > 2 and x.std() > 0 and y.std() > 0:
                out["pearson"] = num(np.corrcoef(x, y)[0, 1])
                out["spearman"] = num(pd.Series(x).rank().corr(pd.Series(y).rank()))
        va = a_rows["num"].astype(float).to_numpy()
        vb = b_rows["num"].astype(float).to_numpy()
        va, vb = va[np.isfinite(va)], vb[np.isfinite(vb)]
        if len(va) and len(vb):
            out["ks"], out["psi"] = num(ks_distance(va, vb)), num(psi(vb, va))
        sa, sb = pa.get("quantiles", {}), pb.get("quantiles", {})
        out["shift"] = {"mean": shift(pa.get("mean"), pb.get("mean")), "sd": shift(pa.get("sd"), pb.get("sd")),
                        **{q: shift(sa.get(q), sb.get(q)) for q in ("min", "p05", "median", "p95", "max")}}  # fmt: skip
        for name in ("mean", "median", "sd"):
            out[f"{name}_shift_rel"] = (
                out["shift"][name]["rel"]
                if out["shift"][name]["rel"] is None
                else abs(out["shift"][name]["rel"])
            )
    else:
        at, bt = (
            a["text"].fillna(a["json"]).reindex(common),
            b["text"].fillna(b["json"]).reindex(common),
        )
        gained, lost = (
            int((at.notna() & bt.isna()).sum()),
            int((at.isna() & bt.notna()).sum()),
        )
        differs = at.fillna("\0") != bt.fillna("\0")
        out.update(
            kind="categorical", gained=gained, lost=lost, changed=int(differs.sum())
        )
        la, lb = pa.get("label_counts"), pb.get("label_counts")
        if la is not None and lb is not None:
            labels = sorted(set(la) | set(lb))
            p = np.array([la.get(k, 0) for k in labels], float)
            q = np.array([lb.get(k, 0) for k in labels], float)
            p, q = p / max(p.sum(), 1), q / max(q.sum(), 1)
            out["tvd"] = num(0.5 * np.abs(p - q).sum())
            out["labels_added"] = sorted(set(la) - set(lb))[:20]
            out["labels_removed"] = sorted(set(lb) - set(la))[:20]
    out["changed_pct"] = (
        num(100 * out["changed"] / len(common)) if len(common) else None
    )
    out["missing_pct_increase"] = num(
        (pa["missing_pct"] or 0) - (pb["missing_pct"] or 0)
    )
    out["status"] = "changed" if out["changed"] else "unchanged"
    return out


def compare_snapshots(
    now, before, groups_now, groups_before, prof_now, prof_before, tol
) -> dict:
    types = sorted(set(now.elements["type"]) | set(before.elements["type"]))
    ids_now = {t: pd.Index(g["id"]) for t, g in now.elements.groupby("type")}
    ids_before = {t: pd.Index(g["id"]) for t, g in before.elements.groupby("type")}
    elements, common = {}, {}
    for t in types:
        a, b = ids_now.get(t, pd.Index([])), ids_before.get(t, pd.Index([]))
        common[t] = a.intersection(b)
        added, removed = a.difference(b), b.difference(a)
        elements[t] = {
            "before": len(b), "now": len(a), "common": len(common[t]),
            "added": len(added), "removed": len(removed),
            "added_pct": num(100 * len(added) / len(b)) if len(b) else None,
            "removed_pct": num(100 * len(removed) / len(b)) if len(b) else None,
            "added_examples": added[:10].tolist(), "removed_examples": removed[:10].tolist(),
        }  # fmt: skip
    variables = []
    pa = {(v["scope"], v["type"], v["key"]): v for v in prof_now}
    pb = {(v["scope"], v["type"], v["key"]): v for v in prof_before}
    for k in sorted(set(groups_now) | set(groups_before)):
        scope, etype, key = k
        if k not in groups_before:
            variables.append(
                {
                    "scope": scope,
                    "type": etype,
                    "key": key,
                    "status": "new",
                    "changed": None,
                    "changed_pct": None,
                }
            )
        elif k not in groups_now:
            variables.append(
                {
                    "scope": scope,
                    "type": etype,
                    "key": key,
                    "status": "removed",
                    "changed": None,
                    "changed_pct": None,
                }
            )
        else:
            variables.append(
                compare_variable(
                    scope,
                    etype,
                    key,
                    groups_now[k],
                    groups_before[k],
                    common[etype],
                    pa[k],
                    pb[k],
                    tol,
                )
            )
    return {"elements": elements, "variables": variables}


# ----------------------------------------------------------------------- checks
COMPARE_LIMITS = {  # rule key: (metric, "max" | "min")
    "max_changed_pct": ("changed_pct", "max"), "min_changed_pct": ("changed_pct", "min"),
    "max_abs_diff": ("max_abs_diff", "max"), "max_mean_abs_diff": ("mean_abs_diff", "max"),
    "max_abs_mean_diff": ("abs_mean_diff", "max"), "max_ks": ("ks", "max"), "max_psi": ("psi", "max"),
    "max_mean_shift_rel": ("mean_shift_rel", "max"), "max_median_shift_rel": ("median_shift_rel", "max"),
    "max_sd_shift_rel": ("sd_shift_rel", "max"), "min_spearman": ("spearman", "min"),
    "min_pearson": ("pearson", "min"), "max_missing_pct_increase": ("missing_pct_increase", "max"),
    "max_tvd": ("tvd", "max"), "max_gained": ("gained", "max"), "max_lost": ("lost", "max"),
}  # fmt: skip
PROFILE_LIMITS = {
    "max_missing_pct": ("missing_pct", "max"), "min_count": ("present", "min"), "min_value": ("quantiles.min", "min"),
    "max_value": ("quantiles.max", "max"), "max_non_finite": ("non_finite", "max"),
}  # fmt: skip
ELEMENT_LIMITS = {
    "max_added": ("added", "max"), "max_removed": ("removed", "max"), "max_added_pct": ("added_pct", "max"),
    "max_removed_pct": ("removed_pct", "max"), "min_count": ("now", "min"), "max_count": ("now", "max"),
}  # fmt: skip


def selects(match: dict | None, subject: dict) -> bool:
    for field in ("scope", "type", "key"):
        patterns = (match or {}).get(field, "*")
        patterns = [patterns] if isinstance(patterns, str) else patterns
        if not any(fnmatch.fnmatchcase(str(subject[field]), p) for p in patterns):
            return False
    return True


def dig(record: dict, path: str):
    for part in path.split("."):
        record = record.get(part) if isinstance(record, dict) else None
    return record


class Checks:
    def __init__(self):
        self.items = []

    def add(self, subject, rule, limit, observed, passed, severity, message):
        self.items.append({
            "id": f"{len(self.items) + 1}", "status": "skip" if passed is None else "pass" if passed else "fail",
            "severity": severity, "subject": subject, "rule": rule, "limit": limit, "observed": observed, "message": message,
        })  # fmt: skip

    def limit(self, subject, rule, metric_value, bound, kind, severity, label):
        if metric_value is None:
            self.add(
                subject, rule, bound, None, None, severity, f"{label}: not applicable"
            )
            return
        ok = metric_value <= bound if kind == "max" else metric_value >= bound
        self.add(
            subject,
            rule,
            bound,
            metric_value,
            ok,
            severity,
            f"{label} {metric_value:g} {'<=' if kind == 'max' else '>='} {bound:g}"
            if ok
            else f"{label} is {metric_value:g}, limit {'<=' if kind == 'max' else '>='} {bound:g}",
        )


def evaluate(policy: dict, profile: dict, comparison: dict | None) -> list[dict]:
    checks = Checks()
    for index, rule in enumerate(policy.get("profile", [])):
        severity, hits = rule.get("severity", "error"), 0
        for v in profile["variables"]:
            if not selects(rule.get("match"), v):
                continue
            hits += 1
            subject = {"scope": v["scope"], "type": v["type"], "key": v["key"]}
            name = f"{v['type']}.{v['key']}"
            for field, (path, kind) in PROFILE_LIMITS.items():
                if field in rule:
                    checks.limit(
                        subject,
                        field,
                        dig(v, path),
                        rule[field],
                        kind,
                        severity,
                        f"{name} {path}",
                    )
            if "max_extreme_outlier_pct" in rule:
                pct = (
                    100 * v.get("extreme_outliers", 0) / v["numeric_count"]
                    if v.get("numeric_count")
                    else None
                )
                checks.limit(
                    subject,
                    "max_extreme_outlier_pct",
                    pct,
                    rule["max_extreme_outlier_pct"],
                    "max",
                    severity,
                    f"{name} extreme outliers %",
                )
            if rule.get("not_constant"):
                constant = v.get("constant")
                checks.add(
                    subject,
                    "not_constant",
                    False,
                    constant,
                    None if constant is None else not constant,
                    severity,
                    f"{name} is not constant"
                    if not constant
                    else f"{name} has the same value everywhere",
                )
            if "allowed_labels" in rule:
                labels = v.get("label_counts")
                stray = (
                    None
                    if labels is None
                    else sorted(set(labels) - set(rule["allowed_labels"]))
                )
                checks.add(
                    subject,
                    "allowed_labels",
                    rule["allowed_labels"],
                    stray,
                    None if stray is None else not stray,
                    severity,
                    f"{name} has only allowed labels"
                    if not stray
                    else f"{name} has labels {stray[:5]}",
                )
        if not hits:
            checks.add(
                {"rule": f"profile[{index}]"},
                "match",
                rule.get("match"),
                0,
                False,
                "warn",
                f"profile rule {index} selects no variable",
            )
    if comparison is None:
        return checks.items
    for index, rule in enumerate(policy.get("compare", [])):
        severity, hits = rule.get("severity", "error"), 0
        for v in comparison["variables"]:
            if not selects(rule.get("match"), v):
                continue
            hits += 1
            subject = {"scope": v["scope"], "type": v["type"], "key": v["key"]}
            name = f"{v['type']}.{v['key']}"
            expect = rule.get("expect", "any")
            if expect == "unchanged":
                ok = v["status"] == "unchanged"
                checks.add(
                    subject,
                    "expect",
                    "unchanged",
                    v["status"]
                    if v["status"] != "changed"
                    else f"{v['changed']} changed ({v['changed_pct']}%)",
                    ok,
                    severity,
                    f"{name} unchanged"
                    if ok
                    else f"{name} is {v['status']}"
                    + (
                        f": {v['changed']} elements changed ({v['changed_pct']}%), largest {v.get('max_abs_diff')}"
                        if v["status"] == "changed"
                        else ""
                    ),
                )
            elif expect == "changed":
                ok = v["status"] in ("changed", "new")
                checks.add(
                    subject,
                    "expect",
                    "changed",
                    v["status"],
                    ok,
                    severity,
                    f"{name} changed as expected" if ok else f"{name} did not change",
                )
            for field, (path, kind) in COMPARE_LIMITS.items():
                if field in rule:
                    checks.limit(
                        subject,
                        field,
                        dig(v, path) if v["status"] not in ("new", "removed") else None,
                        rule[field],
                        kind,
                        severity,
                        f"{name} {path}",
                    )
        if not hits:
            checks.add(
                {"rule": f"compare[{index}]"},
                "match",
                rule.get("match"),
                0,
                False,
                "warn",
                f"compare rule {index} selects no variable",
            )
    for index, rule in enumerate(policy.get("elements", [])):
        severity, hits = rule.get("severity", "error"), 0
        for etype, e in comparison["elements"].items():
            if not fnmatch.fnmatchcase(etype, str(rule.get("type", "*"))):
                continue
            hits += 1
            for field, (path, kind) in ELEMENT_LIMITS.items():
                if field in rule:
                    checks.limit(
                        {"type": etype},
                        field,
                        e.get(path),
                        rule[field],
                        kind,
                        severity,
                        f"{etype} {path}",
                    )
        if not hits:
            checks.add(
                {"rule": f"elements[{index}]"},
                "match",
                rule.get("type"),
                0,
                False,
                "warn",
                f"elements rule {index} selects no element type",
            )
    return checks.items


def summarize(findings_list: list[dict], checks: list[dict]) -> dict:
    failed = [c for c in checks if c["status"] == "fail"]
    errors = [c for c in failed if c["severity"] == "error"] + [
        f for f in findings_list if f["severity"] == "error"
    ]
    warns = [c for c in failed if c["severity"] == "warn"] + [
        f for f in findings_list if f["severity"] == "warn"
    ]
    return {
        "status": "fail" if errors else "warn" if warns else "pass",
        "checks": {
            s: sum(c["status"] == s for c in checks) for s in ("pass", "fail", "skip")
        },
        "failed_errors": len([c for c in failed if c["severity"] == "error"]),
        "failed_warnings": len([c for c in failed if c["severity"] == "warn"]),
        "findings": {
            s: sum(f["severity"] == s for f in findings_list) for s in ("error", "warn")
        },
    }


# ----------------------------------------------------------------------- the whole thing
def diagnose(
    snapshot: Snapshot,
    baseline: Snapshot | None = None,
    policy: dict | None = None,
    *,
    names: dict | None = None,
) -> dict:
    """The diagnostics of `snapshot`, compared with `baseline` when given, against the
    expectations in `policy` (see the module docstring). Returns the output dict."""
    policy = policy or {}
    tol = {**TOLERANCE, **policy.get("tolerance", {})}
    thresholds = {**THRESHOLDS, **policy.get("thresholds", {})}

    def profile_of(snap):
        groups = grouped(snap)
        ids = {t: pd.Index(g["id"]) for t, g in snap.elements.groupby("type")}
        variables = [
            profile_variable(s, t, k, rows, ids.get(t, pd.Index([])))
            for (s, t, k), rows in groups.items()
        ]
        elements = profile_elements(snap)
        return groups, {
            "elements": elements,
            "variables": variables,
            "findings": findings(elements, variables, thresholds),
        }

    groups, profile = profile_of(snapshot)
    comparison = None
    if baseline is not None:
        groups_before, profile_before = profile_of(baseline)
        comparison = compare_snapshots(
            snapshot,
            baseline,
            groups,
            groups_before,
            profile["variables"],
            profile_before["variables"],
            tol,
        )
    checks = evaluate(policy, profile, comparison)
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "snapshot": (names or {}).get("snapshot"),
        "baseline": (names or {}).get("baseline"),
        "tolerance": tol,
        "profile": profile,
        "comparison": comparison,
        "checks": checks,
        "summary": summarize(profile["findings"], checks),
    }


def fingerprint(folder: Path) -> dict:
    """A hash of a snapshot folder's data files, to tell versions apart."""
    h = hashlib.sha256()
    for path in sorted(folder.glob("*.parquet")):
        h.update(path.name.encode())
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return {"path": str(folder), "sha256": h.hexdigest()}


def markdown(report: dict) -> str:
    s, lines = report["summary"], []
    lines += [f"# Diagnostics: {s['status'].upper()}", ""]
    snap = (report["snapshot"] or {}).get("path", "")
    base = (report["baseline"] or {}).get("path")
    lines.append(f"`{snap}`" + (f" against `{base}`" if base else ""))
    lines += ["", f"- checks: {s['checks']['pass']} passed, {s['checks']['fail']} failed, {s['checks']['skip']} skipped",
              f"- findings: {s['findings']['error']} errors, {s['findings']['warn']} warnings", ""]  # fmt: skip
    failed = [c for c in report["checks"] if c["status"] == "fail"]
    if failed:
        lines += ["## Failed checks", "", "| severity | check |", "|---|---|"]
        lines += [f"| {c['severity']} | {c['message']} |" for c in failed[:50]]
        lines += ["" if len(failed) <= 50 else f"… and {len(failed) - 50} more", ""]
    if report["profile"]["findings"]:
        lines += ["## Findings", "", "| severity | finding |", "|---|---|"]
        lines += [
            f"| {f['severity']} | {f['message']} |"
            for f in report["profile"]["findings"][:50]
        ]
        lines.append("")
    comparison = report["comparison"]
    if comparison:
        moved = sorted(
            (v for v in comparison["variables"] if v["status"] == "changed"),
            key=lambda v: -(v["changed_pct"] or 0),
        )
        lines += ["## Comparison", ""]
        el = comparison["elements"]
        lines.append(
            "elements: "
            + ", ".join(
                f"{t} {e['before']}→{e['now']} (+{e['added']}/−{e['removed']})"
                for t, e in el.items()
            )
        )
        counts = {
            k: sum(v["status"] == k for v in comparison["variables"])
            for k in ("unchanged", "changed", "new", "removed")
        }
        lines += [
            "",
            "variables: " + ", ".join(f"{n} {k}" for k, n in counts.items()),
            "",
        ]
        if moved:
            lines += [
                "| variable | changed | % | max abs | mean Δ | KS | Spearman |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for v in moved[:30]:
                lines.append(
                    f"| {v['type']}.{v['key']} | {v['changed']} | {v['changed_pct']} | {v.get('max_abs_diff', '')} | {v.get('mean_diff', '')} | {v.get('ks', '')} | {v.get('spearman', '')} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def load_policy(path: Path | None, expect_unchanged: bool) -> dict:
    policy = yaml.safe_load(path.read_text()) if path else {}
    policy = policy or {}
    if expect_unchanged:
        policy.setdefault("compare", []).append({"match": {}, "expect": "unchanged"})
        policy.setdefault("elements", []).append(
            {"type": "*", "max_added": 0, "max_removed": 0}
        )
    return policy


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("snapshot", type=Path, help="The snapshot folder to diagnose.")
    parser.add_argument(
        "--baseline", type=Path, help="An earlier snapshot to compare with."
    )
    parser.add_argument("--policy", type=Path, help="A YAML/JSON file of expectations.")
    parser.add_argument(
        "--expect-unchanged",
        action="store_true",
        help="Fail unless the baseline's values and elements are all unchanged.",
    )
    parser.add_argument(
        "--fail-on",
        choices=["error", "warn"],
        default="error",
        help="Exit 1 on failed errors (default) or also on warnings.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to write the JSON (default: <snapshot>/diagnostics.json).",
    )
    parser.add_argument(
        "--markdown", type=Path, help="Also write a short summary in Markdown."
    )
    args = parser.parse_args(argv)
    if args.expect_unchanged and not args.baseline:
        parser.error("--expect-unchanged needs --baseline")
    try:
        snapshot = read_snapshot(args.snapshot)
        baseline = read_snapshot(args.baseline) if args.baseline else None
        policy = load_policy(args.policy, args.expect_unchanged)
    except (SystemExit, OSError, yaml.YAMLError) as error:
        print(f"diagnostics: {error}", file=sys.stderr)
        return 2
    report = diagnose(
        snapshot,
        baseline,
        policy,
        names={
            "snapshot": fingerprint(args.snapshot),
            "baseline": fingerprint(args.baseline) if args.baseline else None,
        },
    )
    out = args.out or args.snapshot / "diagnostics.json"
    out.write_text(json.dumps(report, indent=1))
    if args.markdown:
        args.markdown.write_text(markdown(report))
    s = report["summary"]
    print(f"{s['status'].upper()}: {s['checks']['pass']} checks passed, {s['checks']['fail']} failed, "
          f"{s['findings']['error']} finding errors, {s['findings']['warn']} warnings -> {out}")  # fmt: skip
    for c in [c for c in report["checks"] if c["status"] == "fail"][:15]:
        print(f"  [{c['severity']}] {c['message']}")
    status = s["status"]
    return 1 if status == "fail" or (status == "warn" and args.fail_on == "warn") else 0


if __name__ == "__main__":
    sys.exit(main())
