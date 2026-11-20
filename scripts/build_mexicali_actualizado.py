"""Mexicali today with the "actualizado" lots and blocks: the lake's baseline
(``mexicali_actual/``) under the actualizado scenario without the master plan,
with a street network that leaves out the plan's streets.

    uv run python scripts/export_mexicali_actual.py      # mexicali_actual/
    uv run python scripts/build_mexicali_actualizado.py [--out DIR] [...]

Inputs (``ESQUEMA_PARQUETS.md``): --actual (the lake's baseline), --actualizado
(``PM_V2/mexicali y plan maestro/mexicali`` of plan_maestro_tests: the actualizado
scenario, the plan included), --plan (the plan's lots and blocks, removed from
actualizado by id), --red (the combined network of the city and the plan,
``mexicali_plan_maestro/``), --red-fuente (``PM_V1/Condesa_red_vial.geojson``: the
source of each street around the plan) and --osm (``redes_viales/azure``).

1. Lots and blocks: actualizado's, without the plan's, take priority. Each lake
   lot, by the share of its area they cover: over ``REPLACE_SHARE`` dropped, over
   ``CLIP_SHARE`` clipped, the rest kept; the same for blocks. A lake lot kept
   goes in the final block it overlaps most. Polygonal parts only (``polygonal``).
2. Empty attributes of actualizado's lots, from the lake lot covering at least
   ``MATCH_SHARE`` of them (the largest overlap): ``land_use`` (and then
   ``housing.floor_share`` by the plan's ``porcentaje_vivienda``),
   ``occupancy_rate``, and for residential lots ``housing.unit_size_m2``
   (single-family: its built area, as ``export_mexicali_actual.py``) and
   ``housing.people_per_household`` (default 3). ``cos`` over 1 is capped.
3. Amenities and establishments of the lake: in the lot that covers them (their
   own if it is kept), else the nearest within ``NEAREST_M``, moved to its
   representative point; farther ones are dropped.
4. Streets: the combined network without the segments around the plan that
   ``Condesa_red_vial`` does not mark as OSM (plan streets, connections and the
   segments it lacks). Then the vehicular OSM streets near the removed ones that
   the remaining network does not cover (``BUFFER_M``) are added back, as
   ``merge_red_mexicali.py`` built the combined network: a whole street when it
   only touches the network, else its uncovered pieces of ``MIN_PIECE_M`` or
   more; OSM nodes within ``SNAP_NODE_M`` of an intersection, and cut ends
   within ``SNAP_CUT_M``, take its id; new ids are deterministic uuid5.

Writes ``blocks``, ``lots``, ``amenities``, ``establishments``,
``road_segments``, ``intersections`` .parquet and ``resumen.json`` to --out. Then
``build_mexicali_plan_maestro_streets.py --folder`` builds the H5 and
``right_of_way``.
"""

import argparse
import json
import logging
import time
import uuid
from collections import Counter
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from export_mexicali_actual import (
    COLUMNS,
    OUTPUT,
    PEOPLE_PER_HOUSEHOLD_DEFAULT,
    PLUGIN,
    checks,
    lot_tree_coverage,
    polygonal,
    population,
    write,
)
from merge_mexicali_plan_maestro import (
    CLIP_SHARE,
    METRIC_CRS,
    REPLACE_SHARE,
    clip,
    covered_share,
    plan_cover,
)

from reimagina_test_port.common.rules import MIN_BUILT_M2

TESTS = Path.home() / "Documents/Reimagina/plan_maestro_tests"
MATCH_SHARE = 0.5
NEAREST_M = 50.0
RESIDENTIAL = ("single_family", "multifamily", "mixed_use")

KEY_GRID_M = 0.01  # segments match Condesa_red_vial's when equal at 1 cm
NO_VEHICULAR = {"footway", "path", "steps", "track", "pedestrian", "cycleway"}
ZONE_M = 100.0  # OSM streets this close to a removed segment are candidates
BUFFER_M = 3.0
TOUCH_M = 8.0
MIN_PIECE_M = 10.0
SNAP_NODE_M = 1.0
SNAP_CUT_M = 8.0
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "reimagina/red_vial/mexicali_actualizado")

logger = logging.getLogger("build_mexicali_actualizado")


def read(folder: Path) -> dict[str, gpd.GeoDataFrame]:
    return {t: gpd.read_parquet(folder / f"{n}.parquet") for t, n in OUTPUT.items()}


def metric(table: gpd.GeoDataFrame) -> gpd.GeoSeries:
    return table.geometry.to_crs(METRIC_CRS).make_valid().reset_index(drop=True)


def best_overlap(
    target: gpd.GeoSeries, source: gpd.GeoSeries
) -> tuple[np.ndarray, np.ndarray]:
    """Per ``target`` row, the position in ``source`` of its largest overlap (-1 if
    none) and that overlap's share of the target's area. Both in METRIC_CRS."""
    rows, cols = source.sindex.query(target.to_numpy(), predicate="intersects")
    pieces = shapely.intersection(target.to_numpy()[rows], source.to_numpy()[cols])
    pairs = pd.DataFrame({"row": rows, "col": cols, "area": shapely.area(pieces)})
    best = pairs.loc[pairs.groupby("row")["area"].idxmax()]
    position = np.full(len(target), -1)
    share = np.zeros(len(target))
    position[best["row"]] = best["col"]
    share[best["row"]] = best["area"] / target.area.to_numpy()[best["row"]]
    return position, share


def polygons_only(table: gpd.GeoDataFrame, report: dict, label: str):
    shapes = polygonal(table.geometry)
    report[f"{label} geometries reduced to polygons"] = int(
        ((shapes.geom_type != table.geom_type) & shapes.notna()).sum()
    )
    report[f"{label} without polygon (dropped)"] = int(shapes.isna().sum())
    table = table.assign(geometry=shapes)
    return table[table.geometry.notna()]


def lots_and_blocks(
    lake: dict, actualizado: dict, plan: dict, report: dict
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Step 1: actualizado's lots and blocks without the plan's, over the lake's."""
    plan_ids = set(plan["lot"]["id"]) | set(plan["block"]["id"])
    new = {}
    for t in ("lot", "block"):
        table = actualizado[t][~actualizado[t]["id"].isin(plan_ids)].copy()
        report[f"actualizado {OUTPUT[t]} of the plan removed"] = int(
            len(actualizado[t]) - len(table)
        )
        table["geometry"] = table.geometry.make_valid()
        new[t] = polygons_only(table, report, f"actualizado {t}")
    orphan = ~new["lot"]["parent_id"].isin(new["block"]["id"])
    report["actualizado lots without their block (dropped)"] = int(orphan.sum())
    new["lot"] = new["lot"][~orphan]

    kept = {}
    for t in ("lot", "block"):
        table = lake[t].copy()
        cover = plan_cover(new[t])
        share = covered_share(table, cover)
        replaced = share > REPLACE_SHARE
        clipped = (share > CLIP_SHARE) & ~replaced
        shapes = clip(table, clipped, cover)
        emptied = shapes.isna()
        replaced[emptied[emptied].index] = True
        clipped[emptied[emptied].index] = False
        table.loc[clipped, "geometry"] = shapes[~emptied]
        report[f"lake {OUTPUT[t]} replaced by actualizado"] = int(replaced.sum())
        report[f"lake {OUTPUT[t]} clipped"] = int(clipped.sum())
        report[f"lake {OUTPUT[t]} kept as is"] = int((~replaced & ~clipped).sum())
        table = table[~replaced]
        if t == "lot":
            table.loc[clipped[~replaced], "area"] = (
                table.geometry[clipped[~replaced]].to_crs(METRIC_CRS).area.to_numpy()
            )
        kept[t] = polygons_only(table, report, f"lake {t}")

    blocks = gpd.GeoDataFrame(
        pd.concat([new["block"], kept["block"]], ignore_index=True), crs=4326
    )
    # A lake lot kept goes in the block it overlaps most.
    lake_lots = kept["lot"].copy()
    position, _ = best_overlap(metric(lake_lots), metric(blocks))
    # Those outside every block (their lake block was replaced) get one: the union
    # of them by their lake block, with its id; it overlaps no other block.
    orphan = position < 0
    report["lake lots outside every block, their block kept"] = int(
        (orphan & lake_lots["parent_id"].isin(blocks["id"])).sum()
    )
    orphan &= ~lake_lots["parent_id"].isin(blocks["id"]).to_numpy()
    rebuilt = (
        lake_lots[orphan]
        .dissolve("parent_id")
        .reset_index()[["parent_id", "geometry"]]
        .rename(columns={"parent_id": "id"})
    )
    rebuilt["geometry"] = polygonal(rebuilt.geometry.make_valid())
    rebuilt = rebuilt.merge(
        lake["block"].drop(columns="geometry"), on="id", how="left"
    )[list(blocks.columns)]
    if rebuilt["id"].isin(blocks["id"]).any():
        msg = "a lake block rebuilt from its lots clashes with a kept block"
        raise ValueError(msg)
    # Degenerate lots (no area) make no block: they go.
    degenerate = rebuilt.geometry.isna()
    gone = (
        orphan & lake_lots["parent_id"].isin(rebuilt.loc[degenerate, "id"]).to_numpy()
    )
    report["lake lots without area outside every block (dropped)"] = int(gone.sum())
    rebuilt = rebuilt[~degenerate]
    lake_lots, position, orphan = lake_lots[~gone], position[~gone], orphan[~gone]
    report["lake lots outside every block"] = int(orphan.sum())
    report["lake blocks rebuilt from those lots"] = len(rebuilt)
    blocks = gpd.GeoDataFrame(pd.concat([blocks, rebuilt], ignore_index=True), crs=4326)
    parent = blocks["id"].to_numpy()[np.maximum(position, 0)]
    lake_lots["parent_id"] = np.where(position < 0, lake_lots["parent_id"], parent)
    report["lake lots moved to another block"] = int(
        (lake_lots["parent_id"] != kept["lot"]["parent_id"].loc[lake_lots.index]).sum()
    )
    lake_lots["origin"] = "lake"
    new["lot"]["origin"] = "actualizado"
    lots = gpd.GeoDataFrame(
        pd.concat([new["lot"], lake_lots], ignore_index=True), crs=4326
    )
    return lots, blocks


def fill_from_lake(
    lots: gpd.GeoDataFrame, lake_lots: gpd.GeoDataFrame, floor_share: dict, report: dict
) -> gpd.GeoDataFrame:
    """Step 2: actualizado's empty attributes from the lake lot covering most of it."""
    lots = lots.copy()
    if "occupancy_rate" not in lots:
        lots["occupancy_rate"] = np.nan
    target = lots["origin"] == "actualizado"
    position, share = best_overlap(metric(lots[target]), metric(lake_lots))
    matched = (position >= 0) & (share >= MATCH_SHARE)
    report[f"actualizado lots with a lake lot covering >= {MATCH_SHARE:.0%}"] = int(
        matched.sum()
    )
    source = lake_lots.iloc[np.where(matched, position, 0)].reset_index(drop=True)
    index = lots.index[target]

    def take(column: str, rows: pd.Series) -> None:
        value = source[column].where(pd.Series(matched)).to_numpy()
        empty = lots.loc[index, column].isna().to_numpy() & rows.to_numpy()
        fill = empty & pd.notna(value)
        lots.loc[index[fill], column] = value[fill]
        report[f"lot {column} from lake"] = int(fill.sum())
        report[f"lot {column} still empty"] = int((empty & ~fill).sum())

    everything = pd.Series(True, index=index)
    before = lots.loc[index, "land_use"].copy()
    take("land_use", everything)
    filled_use = before.isna() & lots.loc[index, "land_use"].notna()
    lots.loc[index[filled_use.to_numpy()], "housing.floor_share"] = (
        lots.loc[index[filled_use.to_numpy()], "land_use"]
        .map(floor_share)
        .astype(float)
    )

    residential = lots.loc[index, "land_use"].isin(RESIDENTIAL)
    take("occupancy_rate", residential)

    # A single-family lot is one home of its built area (export_mexicali_actual.py).
    built = lots["area"] * lots["cos"].clip(upper=1) * lots["num_levels"]
    single = (
        target
        & (lots["land_use"] == "single_family")
        & lots["housing.unit_size_m2"].isna()
        & (built > MIN_BUILT_M2)
    )
    lots.loc[single, "housing.unit_size_m2"] = built[single]
    report["lot single_family housing.unit_size_m2 = built area"] = int(single.sum())
    take("housing.unit_size_m2", residential)
    take("housing.people_per_household", residential)
    no_people = target & lots["land_use"].isin(RESIDENTIAL)
    no_people &= lots["housing.people_per_household"].isna()
    lots.loc[no_people, "housing.people_per_household"] = PEOPLE_PER_HOUSEHOLD_DEFAULT
    report["lot housing.people_per_household default 3"] = int(no_people.sum())

    over = lots["cos"] > 1
    lots.loc[over, "cos"] = 1.0
    report["lot cos capped at 1"] = int(over.sum())
    for column in ("area", "cos", "num_levels", "housing.floor_share"):
        empty = lots[column].isna()
        lots.loc[empty, column] = 0.0
        report[f"lot {column} empty -> 0"] = int(empty.sum())
    lots["occupancy_rate"] = lots["occupancy_rate"].astype(float)
    return lots


def place_points(
    points: gpd.GeoDataFrame, lots: gpd.GeoDataFrame, label: str, report: dict
) -> gpd.GeoDataFrame:
    """Step 3: each point in the lot that covers it, else the nearest within
    NEAREST_M (moved to its representative point), else dropped."""
    points = points.copy().reset_index(drop=True)
    shapes = lots.geometry.reset_index(drop=True)
    ids = lots["id"].to_numpy()
    own = lots.reset_index(drop=True).reset_index().set_index("id")["index"]
    parent = points["parent_id"].map(own)
    has_own = parent.notna().to_numpy()
    stays = np.zeros(len(points), dtype=bool)
    stays[has_own] = shapely.covers(
        shapes.to_numpy()[parent[has_own].astype(int)],
        points.geometry.to_numpy()[has_own],
    )
    target = np.full(len(points), -1)
    target[stays] = parent[stays].astype(int)

    rest = np.where(~stays)[0]
    rows, cols = shapes.sindex.query(
        points.geometry.to_numpy()[rest], predicate="within"
    )
    first = pd.Series(cols, index=rows).groupby(level=0).first()
    target[rest[first.index]] = first.to_numpy()
    inside = len(first)

    far = np.where(target < 0)[0]
    metric_lots = shapes.to_crs(METRIC_CRS)
    near_points = points.geometry.iloc[far].to_crs(METRIC_CRS)
    found, found_lots = metric_lots.sindex.nearest(
        near_points.to_numpy(), max_distance=NEAREST_M, return_all=False
    )
    target[far[found]] = found_lots
    moved = far[found]
    points.loc[moved, "geometry"] = (
        metric_lots.iloc[found_lots].representative_point().to_crs(4326).to_numpy()
    )

    report[f"{label} in their own lot"] = int(stays.sum())
    report[f"{label} in the lot that covers them"] = int(inside)
    report[f"{label} moved into the nearest lot (<= {NEAREST_M:.0f} m)"] = len(moved)
    report[f"{label} dropped (no lot near)"] = int((target < 0).sum())
    points["parent_id"] = np.where(target >= 0, ids[np.maximum(target, 0)], None)
    return points[target >= 0]


def segment_keys(lines: gpd.GeoSeries) -> np.ndarray:
    geometry = lines.to_crs(METRIC_CRS).to_numpy()
    return shapely.to_wkb(
        shapely.normalize(shapely.set_precision(geometry, KEY_GRID_M))
    )


def streets(
    red: Path, red_fuente: Path, pm_v2: Path, osm: Path, report: dict
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Step 4: the combined network without the plan's streets, with OSM's back."""
    segments = gpd.read_parquet(red / "road_segments.parquet")
    segments["intersection_ids"] = segments["intersection_ids"].map(list)
    around = gpd.read_parquet(pm_v2 / "road_segments.parquet")
    sources = gpd.read_file(red_fuente)
    sources = sources[sources["capa"] == "tramo"]
    source_of = dict(
        zip(segment_keys(sources.geometry), sources["fuente"], strict=True)
    )
    fuente = (
        pd.Series(segment_keys(around.geometry)).map(source_of).fillna("sin fuente")
    )
    report["segments around the plan by source"] = fuente.value_counts().to_dict()
    removed_ids = set(around.loc[(fuente != "OSM").to_numpy(), "id"])
    if missing := removed_ids - set(segments["id"]):
        msg = f"{len(missing)} segments around the plan are not in --red"
        raise ValueError(msg)
    removed = segments[segments["id"].isin(removed_ids)]
    base = segments[~segments["id"].isin(removed_ids)].reset_index(drop=True)
    report["segments removed (not OSM)"] = len(removed)

    # Intersections: the ends of the remaining segments, at their coordinates.
    lines = base.geometry.to_numpy()
    ends = (
        pd.DataFrame(
            {
                "id": np.r_[
                    base["intersection_ids"].str[0], base["intersection_ids"].str[1]
                ],
                "x": np.r_[
                    shapely.get_x(shapely.get_point(lines, 0)),
                    shapely.get_x(shapely.get_point(lines, -1)),
                ],
                "y": np.r_[
                    shapely.get_y(shapely.get_point(lines, 0)),
                    shapely.get_y(shapely.get_point(lines, -1)),
                ],
            }
        )
        .groupby("id")[["x", "y"]]
        .first()
    )
    nodes_m = gpd.GeoSeries(
        gpd.points_from_xy(ends["x"], ends["y"]), index=ends.index, crs=4326
    ).to_crs(METRIC_CRS)
    node_tree = shapely.STRtree(nodes_m.to_numpy())
    node_ids = nodes_m.index.to_numpy()

    # OSM vehicular streets near the removed segments, one edge per street.
    edges = pd.read_parquet(osm / "osm_02002_a1f6afb531_edges.parquet")
    edges = gpd.GeoDataFrame(
        edges, geometry=gpd.GeoSeries.from_wkb(edges["geometry"]), crs=4326
    )
    edges["key"] = [
        tuple(sorted(p)) for p in zip(edges["from"], edges["to"], strict=True)
    ]
    edges = edges.drop_duplicates("key")
    edges = edges[~edges["highway"].isin(NO_VEHICULAR)].to_crs(METRIC_CRS)
    zone = shapely.union_all(removed.to_crs(METRIC_CRS).buffer(ZONE_M).to_numpy())
    edges = edges[edges.intersects(zone)].reset_index(drop=True)
    osm_nodes = pd.read_parquet(osm / "osm_02002_a1f6afb531_nodes.parquet")
    osm_points = gpd.GeoSeries(
        gpd.points_from_xy(osm_nodes["x"], osm_nodes["y"]),
        index=osm_nodes["id"],
        crs=4326,
    ).to_crs(METRIC_CRS)

    base_m = base.to_crs(METRIC_CRS)
    near = base_m[base_m.intersects(zone.buffer(ZONE_M))]
    cover = shapely.union_all(near.buffer(BUFFER_M).to_numpy())
    shapely.prepare(cover)
    covered = shapely.intersection(edges.geometry.to_numpy(), cover)
    covered_m = shapely.length(covered)
    total = edges.length.to_numpy()
    share = covered_m / total
    kind = np.where(
        (share >= 0.5) & (total - covered_m < MIN_PIECE_M),
        "cubierta",
        np.where((covered_m <= TOUCH_M) & (share < 0.5), "libre", "parcial"),
    )
    report["OSM streets near the removed segments"] = dict(Counter(kind))

    stats: Counter = Counter()
    new_nodes: dict[str, shapely.Point] = {}

    def snap(
        point: shapely.Point, tolerance: float
    ) -> tuple[str, shapely.Point] | None:
        hit = node_tree.query_nearest(point, max_distance=tolerance)
        if len(hit):
            return node_ids[hit[0]], nodes_m.iloc[hit[0]]
        return None

    def osm_node(osm_id: int) -> tuple[str, shapely.Point]:
        point = osm_points[osm_id]
        if found := snap(point, SNAP_NODE_M):
            stats["OSM nodes on an intersection"] += 1
            return found
        node = str(uuid.uuid5(NAMESPACE, f"node/{osm_id}"))
        new_nodes[node] = point
        return node, point

    def cut_node(point: shapely.Point, key: str) -> tuple[str, shapely.Point]:
        if found := snap(point, SNAP_CUT_M):
            stats["cut ends on an intersection"] += 1
            return found
        stats["cut ends as new intersections"] += 1
        node = str(uuid.uuid5(NAMESPACE, f"cut/{key}"))
        new_nodes[node] = point
        return node, point

    added = []

    def add(key: str, name, line, start, end) -> None:
        (u, pu), (v, pv) = start, end
        if u == v:
            stats["loops dropped"] += 1
            return
        coords = list(line.coords)
        coords[0], coords[-1] = (pu.x, pu.y), (pv.x, pv.y)
        added.append(
            {
                "id": str(uuid.uuid5(NAMESPACE, f"edge/{key}")),
                "name": name if isinstance(name, str) else None,
                "intersection_ids": [u, v],
                "geometry": shapely.LineString(coords),
            }
        )

    for row, k in zip(edges.itertuples(index=False), kind, strict=True):
        a, b = row[0], row[1]  # from, to ("from" is not a valid field name)
        key = f"{a}-{b}"
        if k == "cubierta":
            continue
        if k == "libre":
            add(key, row.name, row.geometry, osm_node(a), osm_node(b))
            continue
        rest = shapely.difference(row.geometry, cover)
        parts = [p for p in getattr(rest, "geoms", [rest]) if p.length >= MIN_PIECE_M]
        for j, part in enumerate(parts):
            part = (
                shapely.line_merge(part)
                if part.geom_type == "MultiLineString"
                else part
            )
            if part.geom_type != "LineString":
                stats["non-linear pieces dropped"] += 1
                continue
            sides = []
            for side, q in (
                (0, shapely.Point(part.coords[0])),
                (1, shapely.Point(part.coords[-1])),
            ):
                if q.distance(osm_points[a]) < 0.5:
                    sides.append(osm_node(a))
                elif q.distance(osm_points[b]) < 0.5:
                    sides.append(osm_node(b))
                else:
                    sides.append(cut_node(q, f"{key}/{j}/{side}"))
            add(f"{key}/{j}", row.name, part, *sides)
            stats["partial pieces"] += 1

    new = gpd.GeoDataFrame(added, geometry="geometry", crs=METRIC_CRS).to_crs(4326)
    new.insert(1, "type", "road_segment")
    new.insert(2, "parent_id", None)
    new["access"] = "public"
    new = new[list(base.columns)]
    report["OSM segments added"] = len(new)
    report["OSM merge"] = dict(stats)

    road = gpd.GeoDataFrame(pd.concat([base, new], ignore_index=True), crs=4326)
    used = {i for ids in road["intersection_ids"] for i in ids}
    points = pd.concat([nodes_m, gpd.GeoSeries(new_nodes, crs=METRIC_CRS)]).loc[
        lambda s: s.index.isin(used)
    ]
    points = points[~points.index.duplicated()]
    intersections = gpd.GeoDataFrame(
        {"id": points.index, "type": "intersection", "parent_id": None, "name": None},
        geometry=points.to_crs(4326).to_numpy(),
        crs=4326,
    )
    return road, intersections


def street_checks(road: gpd.GeoDataFrame, intersections: gpd.GeoDataFrame) -> dict:
    ids = set(intersections["id"])
    position = intersections.set_index("id").geometry.to_crs(METRIC_CRS)
    lines = road.geometry.to_crs(METRIC_CRS).to_numpy()
    start = position.loc[road["intersection_ids"].str[0]].to_numpy()
    end = position.loc[road["intersection_ids"].str[1]].to_numpy()
    gap = np.maximum(
        shapely.distance(shapely.get_point(lines, 0), start),
        shapely.distance(shapely.get_point(lines, -1), end),
    )
    graph = nx.Graph()
    graph.add_edges_from(tuple(x) for x in road["intersection_ids"])
    components = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    return {
        "segments with 2 intersections": bool(
            road["intersection_ids"].map(len).eq(2).all()
        ),
        "intersections exist": bool(
            all(i in ids for x in road["intersection_ids"] for i in x)
        ),
        "unique segment and intersection ids": bool(
            pd.concat([road["id"], intersections["id"]]).is_unique
        ),
        "segment ends on their intersections (< 0.5 m)": bool((gap < 0.5).all()),
        "componentes": len(components),
        "nodos en componente mayor": f"{components[0]:,} / {graph.number_of_nodes():,}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--actual", type=Path, default=PLUGIN / "mexicali_actual")
    parser.add_argument(
        "--actualizado", type=Path,
        default=TESTS / "PM_V2/mexicali y plan maestro/mexicali",
    )  # fmt: skip
    parser.add_argument("--plan", type=Path, default=PLUGIN / "plan_maestro")
    parser.add_argument("--red", type=Path, default=PLUGIN / "mexicali_plan_maestro")
    parser.add_argument(
        "--red-fuente", type=Path, default=TESTS / "PM_V1/Condesa_red_vial.geojson"
    )
    parser.add_argument("--osm", type=Path, default=TESTS / "redes_viales/azure")
    parser.add_argument("--out", type=Path, default=PLUGIN / "mexicali_actualizado")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    started = time.time()

    lake, actualizado = read(args.actual), read(args.actualizado)
    plan = read(args.plan)
    plan_summary = json.loads((args.plan / "resumen.json").read_text())
    floor_share = plan_summary["config"]["vivienda"]["porcentaje_vivienda"]
    report: dict = {"lotes y manzanas": {}, "atributos": {}, "puntos": {}, "calles": {}}

    logger.info("1. lots and blocks")
    lots, blocks = lots_and_blocks(lake, actualizado, plan, report["lotes y manzanas"])
    logger.info("2. attributes from the lake")
    lots = fill_from_lake(lots, lake["lot"], floor_share, report["atributos"])
    logger.info("3. amenities and establishments")
    points = {
        t: place_points(lake[t], lots, OUTPUT[t], report["puntos"])
        for t in ("amenity", "establishment")
    }
    logger.info("4. streets")
    road, intersections = streets(
        args.red, args.red_fuente, args.actualizado, args.osm, report["calles"]
    )

    logger.info("5. lot tree_coverage")
    lots["tree_coverage"], report["tree_coverage lotes"] = lot_tree_coverage(lots)

    origin = lots["origin"].value_counts().to_dict()
    columns = {
        t: ["id", "type", "parent_id", "name", *COLUMNS[t], "geometry"] for t in OUTPUT
    }
    tables = {
        "block": blocks.assign(type="block", parent_id=None, name=None),
        "lot": lots.assign(type="lot", name=None),
        **points,
    }
    tables = {
        t: gpd.GeoDataFrame(table[columns[t]], crs=4326) for t, table in tables.items()
    }
    for t in ("amenity", "establishment"):
        tables[t]["num_workers"] = tables[t]["num_workers"].astype("int64")

    result = checks(tables)
    report["calles"]["verificaciones"] = street_checks(road, intersections)
    args.out.mkdir(parents=True, exist_ok=True)
    for t, name in OUTPUT.items():
        write(tables[t], args.out / f"{name}.parquet")
    write(road, args.out / "road_segments.parquet")
    write(intersections, args.out / "intersections.parquet")

    lot_table = tables["lot"]
    summary = {
        "version": "Mexicali actualizado (sin plan maestro) sobre el baseline del lake",
        "criterio": {
            "replace_share": REPLACE_SHARE,
            "clip_share": CLIP_SHARE,
            "match_share": MATCH_SHARE,
            "nearest_m": NEAREST_M,
            "prioridad": "actualizado sobre lake",
        },
        "conteos": {
            **{OUTPUT[t]: len(table) for t, table in tables.items()},
            "road_segments": len(road),
            "intersections": len(intersections),
        },
        "lotes por origen": origin,
        "land_use": lot_table["land_use"]
        .value_counts(dropna=False)
        .rename(index=lambda v: "sin land_use" if pd.isna(v) else v)
        .to_dict(),
        "poblacion": population(lot_table),
        **report,
        "verificaciones": result,
        "minutos": round((time.time() - started) / 60, 1),
    }
    (args.out / "resumen.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=int)
    )
    logger.info(json.dumps(summary, indent=1, ensure_ascii=False, default=int))
    failed = [k for k, v in result.items() if not v]
    failed += [k for k, v in report["calles"]["verificaciones"].items() if v is False]
    if failed:
        logger.warning("Failed checks: %s", failed)


if __name__ == "__main__":
    main()
