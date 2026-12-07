"""Report data for any project's elements, attributes and indicators, and the one viewer
(analysis_report.html, copied beside the data as index.html) that shows it: what exists,
how each variable is distributed, where it is on a map and, against earlier versions of
the project, what changed and what did not. The viewer holds no data and knows no
project; it loads whichever report data file it is given.

It knows nothing about any one project. It reads *snapshots*: a folder per version of
a project, with these files (all but the first optional):

    elements.parquet    id, type, lon, lat [, area_m2]
                        one row per element; lon/lat (WGS84) is a point inside it
    attributes.parquet  id, type, key, num | text | json
                        what each element is given: one row per element and key, with
                        its value in `num` (a number) or `text` (or `json`)
    indicators.parquet  the same columns: what is computed for each element
    geometries.parquet  id, wkb      each element's shape, WKB in WGS84
    meta.json           {"indicator:<key>": {"description": "...", "unit": "..."},
                         "attribute:<key>": {...}}      shown beside each variable

An element is identified by `id` and a `type` (whatever the project calls them: lots,
sensors, trees, rooms...). A variable is a `key` of a type. To report on a project
that is not in files, write a reader that returns a `Snapshot` (see
analysis_report_reimagina.py for one that reads a database) and call `write_report`.

    uv run python scripts/analysis_report.py --snapshot now/ --name "My project"
    uv run python scripts/analysis_report.py --snapshot now/ --name "My project" \\
        --compare "Last month=before/" --compare "Baseline=baseline/"

Every --compare is an earlier snapshot of the same project: the page shows what
changed and what did not, per variable and element, and can colour the map by change.
Elements are matched by id. Each --compare also writes <name>.vs.<label>.json (what differs,
loaded when picked on the page) and the earlier version as a report of its own.
Serve the folder and open the viewer:

    python3 -m http.server 8770 --directory analysis      # then /index.html

The viewer lists the reports beside it, opens `?data=<file>`, or takes a data file
chosen or dropped on the page (also gzipped).
"""

import argparse
import base64
import gzip
import json
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
for _line in (
    (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []
):
    _key, _, _value = _line.partition("=")  # .env fills only what the shell has not set
    if _key.strip() and not _key.startswith("#"):
        os.environ.setdefault(_key.strip(), _value.strip().strip("'\""))

TEMPLATE = Path(__file__).with_name("analysis_report.html")
SIMPLIFY_DEGREES = 1.5e-5  # shapes are simplified to about 1.5 m
STEP_LIMIT = 32767
VALUE_COLUMNS = ["id", "type", "key", "value_type", "num", "text", "json"]


# ----------------------------------------------------------------------- snapshots
@dataclass
class Snapshot:
    """One version of a project (see the module docstring for the columns)."""

    elements: pd.DataFrame
    attributes: pd.DataFrame
    indicators: pd.DataFrame
    geometries: pd.Series | None = None  # id -> WKB
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("attributes", "indicators"):
            frame = getattr(self, name)
            if frame is None or frame.empty:
                frame = pd.DataFrame(
                    {c: pd.Series(dtype="object") for c in VALUE_COLUMNS}
                )
                frame["num"] = frame["num"].astype(float)
            missing = [c for c in ("id", "type", "key") if c not in frame]
            if missing:
                raise SystemExit(f"{name} needs the columns {missing}")
            for column in ("num", "text", "json"):
                if column not in frame:
                    frame = frame.assign(
                        **{column: np.nan if column == "num" else None}
                    )
            if "value_type" not in frame:
                frame = frame.assign(
                    value_type=np.where(frame["num"].notna(), "number", "text")
                )
            setattr(self, name, frame[VALUE_COLUMNS])
        missing = [c for c in ("id", "type", "lon", "lat") if c not in self.elements]
        if missing:
            raise SystemExit(f"elements needs the columns {missing}")
        if "area_m2" not in self.elements:
            self.elements = self.elements.assign(area_m2=np.nan)


def read_snapshot(folder: str | Path) -> Snapshot:
    folder = Path(folder)
    if not (folder / "elements.parquet").exists():
        raise SystemExit(
            f"{folder} has no elements.parquet: it is not a snapshot folder"
        )

    def table(name):
        path = folder / f"{name}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    geometries = table("geometries")
    meta_path = folder / "meta.json"
    return Snapshot(
        elements=table("elements"),
        attributes=table("attributes"),
        indicators=table("indicators"),
        geometries=None if geometries is None else geometries.set_index("id")["wkb"],
        meta=json.loads(meta_path.read_text()) if meta_path.exists() else {},
    )


def write_snapshot(snapshot: Snapshot, folder: str | Path) -> None:
    """Saves a version of a project, to be reported on or compared with later."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    snapshot.elements.to_parquet(folder / "elements.parquet", index=False)
    snapshot.attributes.to_parquet(folder / "attributes.parquet", index=False)
    snapshot.indicators.to_parquet(folder / "indicators.parquet", index=False)
    if snapshot.geometries is not None:
        snapshot.geometries.rename("wkb").reset_index().to_parquet(
            folder / "geometries.parquet", index=False
        )
    (folder / "meta.json").write_text(json.dumps(snapshot.meta, indent=1))


# ----------------------------------------------------------------------- statistics
def clean(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def stats(values: pd.DataFrame, counts: pd.Series, scope: str, area: str = "all"):
    """Per (element type, key): a summary row, histogram bins and top categories."""
    summary, bins, categories = [], [], []
    for (etype, key), group in values.groupby(["type", "key"], sort=True):
        total = int(counts.get(etype, 0))
        nums = group["num"].dropna().astype(float)
        labels = pd.concat([group["text"].dropna(), group["json"].dropna()])
        present = len(nums) + len(labels)
        where = {"area": area, "scope": scope, "element_type": etype, "key": key}
        row = {
            **where, "value_type": str(group["value_type"].iloc[0]), "elements": total,
            "with_value": present, "missing": max(total - present, 0),
            "missing_pct": 100 * max(total - present, 0) / total if total else None,
        }  # fmt: skip
        if len(nums):
            q = nums.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            row.update(
                mean=nums.mean(), sd=nums.std(ddof=0), min=nums.min(), p05=q[0.05],
                p25=q[0.25], median=q[0.5], p75=q[0.75], p95=q[0.95], max=nums.max(),
                zeros=int((nums == 0).sum()), distinct=int(nums.nunique()),
            )  # fmt: skip
            low, high = q[0.01], q[0.99]
            if high <= low:
                low, high = nums.min(), nums.max()
            if nums.nunique() <= 12:
                for i, (value, n) in enumerate(
                    nums.value_counts().sort_index().items()
                ):
                    bins.append(
                        {
                            **where,
                            "bin": i,
                            "x0": value,
                            "x1": value,
                            "count": int(n),
                            "discrete": True,
                        }
                    )
            else:
                edges = np.linspace(low, high, 31)
                hist, _ = np.histogram(nums.clip(low, high), bins=edges)
                for i, n in enumerate(hist):
                    bins.append(
                        {
                            **where,
                            "bin": i,
                            "x0": edges[i],
                            "x1": edges[i + 1],
                            "count": int(n),
                            "discrete": False,
                        }
                    )
            row["below_p01"], row["above_p99"] = (
                int((nums < low).sum()),
                int((nums > high).sum()),
            )
        if len(labels):
            row["distinct"] = int(labels.nunique())
            top = labels.value_counts()
            for i, (label, n) in enumerate(top.head(15).items()):
                categories.append(
                    {
                        **where,
                        "rank": i,
                        "label": str(label)[:80],
                        "count": int(n),
                        "share": 100 * n / present,
                    }
                )
            if len(top) > 15:
                rest = top.iloc[15:].sum()
                categories.append(
                    {
                        **where,
                        "rank": 15,
                        "label": f"other ({len(top) - 15} values)",
                        "count": int(rest),
                        "share": 100 * rest / present,
                    }
                )
        summary.append(row)

    def tidy(rows):
        return [{k: clean(v) for k, v in r.items()} for r in rows]

    return tidy(summary), tidy(bins), tidy(categories)


def read_areas(elements, name, path, layer, labels):
    """The areas to analyse and, per element, whether its point lies in each: the whole
    project, plus every polygon of a vector file (columns `area_id` and `area_name`
    name them; without, the row number and `name` are used)."""
    areas = [{"id": "all", "name": f"All {name}"}]
    inside = pd.DataFrame(index=elements.index)
    groups = elements["group"].dropna().unique() if "group" in elements else []
    for group in (
        groups if len(groups) > 1 else []
    ):  # a combined report: one area per source
        inside[str(group)] = (elements["group"] == group).to_numpy()
        areas.append(
            {
                "id": str(group),
                "bit": len(areas) - 1,
                "name": labels.get(str(group), str(group)),
            }
        )
    if path:
        polygons = gpd.read_file(path, layer=layer).to_crs(4326)
        for row in polygons.itertuples():
            bit = len(areas) - 1
            area_id = str(getattr(row, "area_id", None) or row.Index)
            title = (
                getattr(row, "area_name", None) or getattr(row, "name", None) or area_id
            )
            inside[area_id] = shapely.contains_xy(
                row.geometry, elements["lon"], elements["lat"]
            )
            areas.append(
                {"id": area_id, "bit": bit, "name": labels.get(area_id, str(title))}
            )
    if len(areas) > 9:
        raise SystemExit("A report can have at most 8 areas besides the whole project.")
    return areas, inside


def combine(parts: dict[str, Snapshot]) -> Snapshot:
    """Several projects as one: each part's elements get a `group` (its label), which the
    page offers as an area, so the results can be seen together or one at a time."""
    elements = pd.concat(
        [s.elements.assign(group=label) for label, s in parts.items()],
        ignore_index=True,
    )
    if elements["id"].duplicated().any():
        raise SystemExit("The projects share element ids; they cannot be combined.")
    frames = {k: pd.concat([getattr(s, k) for s in parts.values()], ignore_index=True)
              for k in ("attributes", "indicators")}  # fmt: skip
    shapes = [s.geometries for s in parts.values() if s.geometries is not None]
    meta = {}
    for s in parts.values():
        meta |= s.meta
    return Snapshot(
        elements=elements, **frames, meta=meta,
        geometries=pd.concat(shapes) if shapes else None,
    )  # fmt: skip


def area_stats(elements, attributes, indicators, areas, inside):
    """Statistics, histograms, categories and element counts of every area."""
    summary, bins, categories, element_rows = [], [], [], []
    for area in areas:
        mine = elements if area["id"] == "all" else elements[inside[area["id"]]]
        counts = mine["type"].value_counts()
        for scope, table in (("attribute", attributes), ("indicator", indicators)):
            rows = table if area["id"] == "all" else table[table["id"].isin(mine["id"])]
            found = stats(rows, counts, scope, area["id"])
            for kept, new in zip((summary, bins, categories), found, strict=True):
                kept += new
        element_rows += [
            {
                "area": area["id"],
                "element_type": t,
                "elements": len(g),
                "area_km2": round(g["area_m2"].sum() / 1e6, 3)
                if g["area_m2"].notna().any()
                else None,
            }
            for t, g in mine.groupby("type")
        ]
    return summary, bins, categories, element_rows


# ----------------------------------------------------------------------- packing
class Packer:
    """Arrays packed one after another into one gzipped, base64-encoded blob."""

    def __init__(self, align: int = 4):
        self.parts, self.offset, self.align = [], 0, align

    def add(self, array: np.ndarray) -> int:
        start = self.offset
        data = array.tobytes()
        data += b"\0" * (-len(data) % self.align)
        self.parts.append(data)
        self.offset += len(data)
        return start

    def blob(self) -> str:
        return base64.b64encode(gzip.compress(b"".join(self.parts), 9)).decode("ascii")


def encode_shapes(
    geoms: np.ndarray, anchor_x: np.ndarray, anchor_y: np.ndarray, to_steps
) -> dict:
    """Polygons (outer rings) and lines of ``geoms`` as small integers: per element
    a kind (0 point, 1 line, 2 polygon) and ring count, per ring its vertex count,
    and each vertex as its step from the previous one (the first from the element's
    anchor), in the steps of the position grid. A polygon's closing vertex is
    left out."""
    n = len(geoms)
    geoms = shapely.simplify(geoms, SIMPLIFY_DEGREES, preserve_topology=True)
    parts, owner = shapely.get_parts(geoms, return_index=True)
    kind_of = shapely.get_type_id(parts)  # 1 line, 3 polygon
    keep = (kind_of == 1) | (kind_of == 3)
    parts, owner, kind_of = parts[keep], owner[keep], kind_of[keep]
    is_polygon = kind_of == 3
    rings = parts.copy()
    rings[is_polygon] = shapely.get_exterior_ring(parts[is_polygon])
    coords, ring_of = shapely.get_coordinates(rings, return_index=True)
    count = np.bincount(ring_of, minlength=len(rings))
    ends = np.cumsum(count) - 1
    closing = np.zeros(len(coords), bool)
    closing[ends[is_polygon & (count > 0)]] = True
    coords, count = coords[~closing], count - is_polygon
    ok = count >= np.where(is_polygon, 3, 2)
    has_polygon = np.bincount(owner[ok & is_polygon], minlength=n) > 0
    has_line = np.bincount(owner[ok & ~is_polygon], minlength=n) > 0
    kind = np.where(has_polygon, 2, np.where(has_line, 1, 0)).astype("u1")
    ok &= is_polygon == (kind[owner] == 2)
    coords = coords[np.repeat(ok, count)]
    owner, count = owner[ok], count[ok]
    element = np.repeat(owner, count)
    qx, qy = to_steps(coords[:, 0], coords[:, 1])
    first = np.ones(len(element), bool)
    first[1:] = element[1:] != element[:-1]
    px, py = np.roll(qx, 1), np.roll(qy, 1)
    px[first], py[first] = anchor_x[element[first]], anchor_y[element[first]]
    dx, dy = qx - px, qy - py
    if len(dx) and max(np.abs(dx).max(), np.abs(dy).max()) > STEP_LIMIT:
        raise SystemExit("A shape has an edge longer than the packed format allows.")
    return {
        "kind": kind,
        "rings": np.bincount(owner, minlength=n).astype("<u2"),
        "ring_points": count.astype("<u2"),
        "dx": dx.astype("<i2"),
        "dy": dy.astype("<i2"),
    }


def area_bits(inside: pd.DataFrame, element_ids: pd.Series, ids) -> list[int]:
    """Per id, a number whose bit i says the element is in the i-th extra area."""
    member = inside.set_axis(pd.Index(element_ids)).reindex(pd.Index(ids))
    return sum(
        (
            member[c].fillna(False).to_numpy(int) << i
            for i, c in enumerate(member.columns)
        ),
        np.zeros(len(member), dtype=int),
    ).tolist()


def packed_ids(elements: pd.DataFrame) -> dict[str, pd.Index]:
    """The order each type's elements are packed in: by id, so two versions of a
    project order the same elements alike."""
    return {t: pd.Index(g["id"]).sort_values() for t, g in elements.groupby("type")}


def pack_points(elements, values, order, inside, geometries) -> dict:
    """Every element as a point (with its shape, if it has one) and each of its
    variables, packed small for the map: positions and numbers as uint16 steps of their
    range (65535: missing), categories as uint8 codes (255: missing)."""
    pack, index = Packer(2), {"types": {}}
    lon0, lon1 = elements["lon"].min(), elements["lon"].max()
    lat0, lat1 = elements["lat"].min(), elements["lat"].max()
    index["bbox"] = [lon0, lat0, lon1, lat1]

    def steps(values: np.ndarray, low: float, high: float) -> np.ndarray:
        span = (high - low) or 1.0
        out = np.round((values - low) / span * 65534)
        return np.where(np.isnan(values), 65535, out).astype("<u2")

    def to_steps(x, y):
        """Longitudes and latitudes on the position grid (uint16 steps of the bbox)."""
        return (
            np.round((x - lon0) / ((lon1 - lon0) or 1.0) * 65534).astype(int),
            np.round((y - lat0) / ((lat1 - lat0) or 1.0) * 65534).astype(int),
        )

    for etype, group in elements.groupby("type"):
        ids = order[etype]
        group = group.set_index("id").loc[ids].reset_index()
        entry = {
            "n": len(ids),
            "x": pack.add(steps(group["lon"].to_numpy(float), lon0, lon1)),
            "y": pack.add(steps(group["lat"].to_numpy(float), lat0, lat1)),
            "vars": [],
        }
        if geometries is not None:
            ax, ay = to_steps(
                group["lon"].to_numpy(float), group["lat"].to_numpy(float)
            )
            wkb = geometries.reindex(ids).astype(object)  # no shape: stays a point
            packed = encode_shapes(
                shapely.from_wkb(wkb.where(wkb.notna(), None).to_numpy()),
                ax,
                ay,
                to_steps,
            )
            entry["shape"] = {
                "kind": pack.add(packed["kind"]),
                "rings": pack.add(packed["rings"]),
                "ring_points": pack.add(packed["ring_points"]),
                "n_rings": len(packed["ring_points"]),
                "dx": pack.add(packed["dx"]),
                "dy": pack.add(packed["dy"]),
                "n_points": len(packed["dx"]),
            }
        mine = values[values["type"] == etype]
        for (scope, key), rows in mine.groupby(["scope", "key"], sort=True):
            rows = rows.drop_duplicates("id").set_index("id").reindex(ids)
            nums = rows["num"].astype(float)
            if nums.notna().any():
                low, high = float(nums.min()), float(nums.max())
                entry["vars"].append({
                    "scope": scope, "key": key, "kind": "num", "min": low, "max": high,
                    "at": pack.add(steps(nums.to_numpy(), low, high)),
                })  # fmt: skip
                continue
            text = rows["text"].fillna(rows["json"])
            labels = text.dropna().value_counts().index.tolist()
            if not labels or len(labels) > 254:
                continue  # free text (names, codes): nothing to colour by
            codes = text.map({label: i for i, label in enumerate(labels)})
            entry["vars"].append({
                "scope": scope, "key": key, "kind": "cat", "labels": labels,
                "at": pack.add(codes.fillna(255).to_numpy().astype("u1")),
            })  # fmt: skip
        if len(inside.columns):
            entry["areas"] = pack.add(
                np.array(area_bits(inside, elements["id"], ids), dtype="u1")
            )
        index["types"][etype] = entry
    index["blob"] = pack.blob()
    return index


# ----------------------------------------------------------------------- versions
def version_record(
    label: str, before: Snapshot, order: dict, values: pd.DataFrame, areas, area_options
):
    """An earlier version of the project, kept for comparison: its own statistics and
    what differs from the current one, per element type and variable: the elements
    added or removed, and for each variable the elements whose value changed (as
    positions in the packed order) with their earlier numbers. Values differ when they
    move by more than one part in a billion."""
    _, inside = read_areas(before.elements, *area_options)
    summary, bins, categories, element_rows = area_stats(
        before.elements, before.attributes, before.indicators, areas, inside
    )
    earlier = pd.concat(
        [
            before.attributes.assign(scope="attribute"),
            before.indicators.assign(scope="indicator"),
        ]
    )
    pack, types = Packer(), {}
    for etype, ids in order.items():
        before_ids = pd.Index(
            before.elements.loc[before.elements["type"] == etype, "id"]
        )
        common = ids.isin(before_ids)
        added = np.flatnonzero(~common)
        removed = before_ids.difference(ids)
        entry = {
            "before": len(before_ids),
            "removed": len(removed),
            "removed_ids": removed[:20].tolist(),
            "added": {"n": len(added), "at": pack.add(added.astype("<u4"))} if len(added) else None,
            "vars": [],
        }  # fmt: skip
        now = values[values["type"] == etype]
        was = {
            k: g for k, g in earlier[earlier["type"] == etype].groupby(["scope", "key"])
        }
        for (scope, key), rows in now.groupby(["scope", "key"], sort=True):
            meta = {"scope": scope, "key": key}
            if (scope, key) not in was:
                entry["vars"].append({**meta, "new_variable": True})
                continue
            a = rows.drop_duplicates("id").set_index("id").reindex(ids)
            b = was.pop((scope, key)).drop_duplicates("id").set_index("id").reindex(ids)
            an, bn = a["num"].astype(float), b["num"].astype(float)
            numeric = bool(an.notna().any() or bn.notna().any())
            if numeric:
                both = an.notna() & bn.notna()
                gap = (an - bn).abs()
                differs = (both & (gap > 1e-9 * np.maximum(1, bn.abs()))) | (
                    an.notna() != bn.notna()
                )
                largest = float(gap[both].max()) if both.any() else 0.0
            else:
                differs = a["text"].fillna(a["json"]).fillna("\0") != b["text"].fillna(
                    b["json"]
                ).fillna("\0")
                largest = None
            changed = np.flatnonzero(differs.to_numpy() & common)
            var = {
                **meta, "kind": "num" if numeric else "text",
                "compared": int(common.sum()), "changed": {"n": len(changed)}, "largest": largest,
            }  # fmt: skip
            if len(changed):
                var["changed"]["at"] = pack.add(changed.astype("<u4"))
                if numeric:
                    var["old"] = pack.add(bn.to_numpy(np.float32)[changed])
            entry["vars"].append(var)
        entry["removed_variables"] = [{"scope": s, "key": k} for s, k in was]
        types[etype] = entry
    for etype in set(before.elements["type"]) - set(order):  # a whole type is gone
        n = int((before.elements["type"] == etype).sum())
        types[etype] = {
            "before": n,
            "removed": n,
            "removed_ids": [],
            "added": None,
            "vars": [],
            "removed_variables": [],
        }
    return {
        "id": "".join(c if c.isalnum() else "_" for c in label.lower()),
        "label": label,
        "summary": summary,
        "histograms": bins,
        "categories": categories,
        "elements": element_rows,
        "types": types,
        "blob": pack.blob(),
    }


# ----------------------------------------------------------------------- the report
def build_data(
    snapshot, previous, *, name, source, note, areas, areas_layer, area_labels
) -> dict:
    elements = snapshot.elements
    if elements.empty:
        raise SystemExit("The snapshot has no elements.")
    area_options = (name, areas, areas_layer, area_labels or {})
    area_list, inside = read_areas(elements, *area_options)
    summary, bins, categories, element_rows = area_stats(
        elements, snapshot.attributes, snapshot.indicators, area_list, inside
    )
    values = pd.concat(
        [
            snapshot.attributes.assign(scope="attribute"),
            snapshot.indicators.assign(scope="indicator"),
        ]
    )
    order = packed_ids(elements)
    points = pack_points(elements, values, order, inside, snapshot.geometries)
    versions = [
        version_record(label, before, order, values, area_list, area_options)
        for label, before in previous
    ]
    return {
        "project": {
            "name": name,
            "source": source,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": note,
        },
        "areas": area_list,
        "elements": element_rows,
        "summary": summary,
        "histograms": bins,
        "categories": categories,
        "points": points,
        "versions": versions,
        "meta": snapshot.meta,
    }


def write_report(
    snapshot: Snapshot,
    out: str | Path,
    *,
    name: str,
    previous=(),
    source: str = "",
    note: str = "",
    areas: str | Path | None = None,
    areas_layer: str | None = None,
    area_labels: dict[str, str] | None = None,
    mapbox_token: str | None = None,
    mapbox_style: str | None = None,
    nested: bool = False,
) -> Path:
    """Writes the report of `snapshot` to `out`. `previous` is a list of
    (label, Snapshot) earlier versions to compare with; `areas` a vector file whose
    polygons are extra areas of analysis; the Mapbox token (and your own style) give
    the map a basemap."""
    previous = list(previous)
    data = build_data(
        snapshot, previous, name=name, source=source, note=note,
        areas=areas, areas_layer=areas_layer, area_labels=area_labels,
    )  # fmt: skip
    if mapbox_token:
        data["config"] = {"token": mapbox_token, "style": mapbox_style}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dump = lambda d: json.dumps(d, separators=(",", ":"), allow_nan=False)
    stem = out.name.removesuffix(".json").removesuffix(".report")
    # What differs from each earlier version is its own file, loaded when picked on the
    # page; the earlier version is also a report in its own right.
    previous = list(previous)
    for version, (label, before) in zip(data["versions"], previous, strict=True):
        vid = version["id"]
        file = f"{stem}.vs.{vid}.json"
        (out.parent / file).write_text(dump(version))
        version.clear()
        version.update(id=vid, label=label, file=file)
        if (
            not nested
        ):  # the earlier version's own report, which compares back with this one
            write_report(
                before, out.parent / f"{vid}.report.json", name=label, previous=[(name, snapshot)],
                source=source, areas=areas, areas_layer=areas_layer, area_labels=area_labels,
                mapbox_token=mapbox_token, mapbox_style=mapbox_style, nested=True,
            )  # fmt: skip
    out.write_text(dump(data))
    # The viewer is the same for every report; reports.json lists the ones beside it.
    (out.parent / "index.html").write_text(TEMPLATE.read_text())
    index = out.parent / "reports.json"
    reports = json.loads(index.read_text()) if index.exists() else []
    reports = [r for r in reports if r["file"] != out.name] + [
        {"name": name, "file": out.name}
    ]
    index.write_text(json.dumps(sorted(reports, key=lambda r: r["name"]), indent=1))
    print(
        f"{out} ({out.stat().st_size / 1e6:.1f} MB); viewer: {out.parent / 'index.html'}"
    )
    return out


def add_report_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", required=True, help="Project name shown on the page.")
    parser.add_argument(
        "--note",
        default="",
        help="A paragraph on how the data was made, shown as 'About this report'.",
    )
    parser.add_argument(
        "--source", default="", help="Where the data comes from, shown under the title."
    )
    parser.add_argument(
        "--areas",
        type=Path,
        help="A vector file (GeoPackage, GeoJSON...) whose polygons are areas to analyse besides the whole project.",
    )
    parser.add_argument("--areas-layer", help="The layer of --areas to read.")
    parser.add_argument(
        "--area-label",
        action="append",
        default=[],
        metavar="ID=LABEL",
        help="Name an area on the page (repeatable).",
    )
    parser.add_argument(
        "--mapbox-token",
        default=os.environ.get("NEXT_PUBLIC_MAPBOX_TOKEN"),
        help="Public Mapbox token for the basemap (default: NEXT_PUBLIC_MAPBOX_TOKEN); it is "
        "written into the page. Without one the map has no basemap.",
    )
    parser.add_argument(
        "--mapbox-style",
        default=os.environ.get("NEXT_PUBLIC_MAPBOX_STYLE"),
        help="Your own Mapbox style (mapbox://styles/<user>/<id>), used as the light map; "
        "Mapbox's Light is the default. A satellite toggle is always there.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to write the report data (default: analysis/<name>.report.json); "
        "index.html, the viewer, is written beside it.",
    )


def report_options(args) -> dict:
    """The keyword arguments of write_report that add_report_options defines."""
    return {
        "name": args.name, "source": args.source, "note": args.note, "areas": args.areas,
        "areas_layer": args.areas_layer, "area_labels": dict(i.split("=", 1) for i in args.area_label),
        "mapbox_token": args.mapbox_token, "mapbox_style": args.mapbox_style,
    }  # fmt: skip


def default_out(args) -> Path:
    return (
        args.out
        or ROOT
        / "analysis"
        / f"{''.join(c if c.isalnum() else '_' for c in args.name.lower())}.report.json"
    )


def parse_compare(specs: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for spec in specs:
        label, _, where = spec.partition("=")
        if not where:
            raise SystemExit(f"--compare takes LABEL=WHERE, not {spec!r}")
        pairs.append((label, where))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--snapshot", required=True, type=Path, help="The snapshot folder to report on."
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="LABEL=FOLDER",
        help="An earlier snapshot of the same project to compare with (repeatable).",
    )
    add_report_options(parser)
    args = parser.parse_args()
    previous = [
        (label, read_snapshot(folder)) for label, folder in parse_compare(args.compare)
    ]
    write_report(
        read_snapshot(args.snapshot),
        default_out(args),
        previous=previous,
        **report_options(args),
    )


if __name__ == "__main__":
    main()
