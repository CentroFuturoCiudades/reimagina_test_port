"""Merge Mexicali's current baseline with the master plan: the whole city, with the
plan's lots, blocks, amenities and establishments where the plan builds.

    uv run python scripts/export_mexicali_actual.py      # mexicali_actual/
    uv run python scripts/merge_mexicali_plan_maestro.py [--actual DIR] [--plan DIR] [--out DIR]

Both folders follow ``ESQUEMA_PARQUETS.md``. The plan's footprint is the union of
its lots (or blocks) plus its inner streets: the union of its blocks closed by
``CLOSE_M`` (grown and shrunk back), which fills the gaps between them up to
about 2 x ``CLOSE_M`` wide without moving the outer edge. Without the streets,
the strips of a current lot or block lying on the plan's streets survived the
clip. Each current lot, by the share of its area the footprint covers:

- over ``REPLACE_SHARE`` (50 %): replaced, dropped with its amenities and
  establishments;
- over ``CLIP_SHARE`` (1 %): kept without the plan's part (``area`` recomputed,
  its points moved to the clipped lot's representative point);
- the rest (edge slivers): kept as is.

Current blocks the footprint covers over 50 % and that keep no lot are
dropped; the others it covers over 1 % lose that part. A clipped lot or block
keeps only its parts of ``MIN_PART_M2`` or more (no slivers), and a clipped
block with lots only the parts holding them (leftovers along the plan's edge). The plan's tables go in
unchanged (its lots get an empty ``occupancy_rate``: inhabited homes = all).

Writes ``blocks``, ``lots``, ``amenities``, ``establishments`` .parquet and
``resumen.json`` (counts per origin, what was replaced and clipped, population
and the schema's checks) to --out.
"""

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from export_mexicali_actual import (
    OUTPUT,
    PLUGIN,
    checks,
    lot_tree_coverage,
    polygonal,
    population,
    write,
)

METRIC_CRS = "EPSG:32611"  # UTM 11N, Mexicali
REPLACE_SHARE = 0.5
CLIP_SHARE = 0.01
# Closing of the plan's blocks: fills its streets (gaps up to ~20 m) into the
# footprint. 15 m and over start taking current lots next to the plan.
CLOSE_M = 10.0
MIN_PART_M2 = 50.0

logger = logging.getLogger("merge_mexicali_plan_maestro")


def plan_cover(plan_table: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """The plan's shapes in METRIC_CRS: their union is the cover."""
    return plan_table.geometry.to_crs(METRIC_CRS).make_valid().reset_index(drop=True)


def plan_footprint(
    plan_table: gpd.GeoDataFrame, plan_blocks: gpd.GeoDataFrame
) -> gpd.GeoSeries:
    """``plan_cover`` of ``plan_table`` plus the plan's inner streets: what closing
    the union of ``plan_blocks`` by ``CLOSE_M`` adds, as separate pieces."""
    blocks = shapely.union_all(plan_cover(plan_blocks).to_numpy())
    closed = shapely.buffer(
        shapely.buffer(blocks, CLOSE_M, join_style="mitre"),
        -CLOSE_M,
        join_style="mitre",
    )
    streets = gpd.GeoSeries([closed.difference(blocks)], crs=METRIC_CRS)
    streets = streets.explode(index_parts=False).make_valid()
    streets = streets[streets.area > 0]
    return pd.concat([plan_cover(plan_table), streets], ignore_index=True)


def local_cover(metric: gpd.GeoSeries, cover: gpd.GeoSeries) -> gpd.GeoSeries:
    """Per row of ``metric``, the union of the ``cover`` shapes it touches (None if
    none): the same as intersecting with the whole union, without walking all of it
    for every row."""
    rows, pieces = cover.sindex.query(metric.to_numpy(), predicate="intersects")
    local = (
        pd.Series(cover.to_numpy()[pieces])
        .groupby(rows)
        .agg(lambda shapes: shapely.union_all(shapes.to_numpy()))
    )
    out = gpd.GeoSeries([None] * len(metric), index=metric.index, crs=metric.crs)
    out.iloc[local.index.to_numpy()] = local.to_numpy()
    return out


def covered_share(table: gpd.GeoDataFrame, cover: gpd.GeoSeries) -> pd.Series:
    # make_valid: some current lots are invalid and GEOS refuses to intersect them.
    metric = table.geometry.to_crs(METRIC_CRS).make_valid()
    share = pd.Series(0.0, index=table.index)
    local = local_cover(metric, cover)
    hit = local.notna()
    share[hit] = metric[hit].intersection(local[hit]).area / metric[hit].area
    return share


def clip(
    table: gpd.GeoDataFrame,
    rows: pd.Series,
    cover: gpd.GeoSeries,
    min_part_m2: float = 0.0,
) -> gpd.GeoSeries:
    """``rows`` of ``table`` without ``cover``, polygonal, EPSG:4326; with
    ``min_part_m2``, only the parts of at least that area (None if none)."""
    metric = table.geometry[rows].to_crs(METRIC_CRS).make_valid()
    local = local_cover(metric, cover)
    hit = local.notna()
    metric[hit] = metric[hit].difference(local[hit])
    metric = polygonal(metric)
    if min_part_m2 > 0:
        metric = gpd.GeoSeries(
            [_large_parts(g, min_part_m2) for g in metric],
            index=metric.index,
            crs=metric.crs,
        )
    # Valid again in EPSG:4326: clipping and reprojecting leave tiny self-crossings.
    return polygonal(metric.to_crs(4326).make_valid())


def _large_parts(
    geom: shapely.Geometry | None, min_area: float
) -> shapely.Geometry | None:
    if geom is None:
        return None
    parts = [p for p in getattr(geom, "geoms", [geom]) if p.area >= min_area]
    if not parts:
        return None
    # union_all, not MultiPolygon(parts): parts touching at a point stay valid.
    return shapely.union_all(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--actual", type=Path, default=PLUGIN / "mexicali_actual")
    parser.add_argument("--plan", type=Path, default=PLUGIN / "plan_maestro")
    parser.add_argument("--out", type=Path, default=PLUGIN / "mexicali_plan_maestro")
    parser.add_argument(
        "--version",
        default="Mexicali actual + plan maestro",
        help="resumen.json's version (default: %(default)s)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    actual = {
        t: gpd.read_parquet(args.actual / f"{n}.parquet") for t, n in OUTPUT.items()
    }
    plan = {t: gpd.read_parquet(args.plan / f"{n}.parquet") for t, n in OUTPUT.items()}
    report: dict[str, dict[str, int]] = {"actual": {}, "plan_maestro": {}}

    # Lots: replace, clip or keep by the share the plan's lots cover.
    lots = actual["lot"].copy()
    lot_cover = plan_footprint(plan["lot"], plan["block"])
    share = covered_share(lots, lot_cover)
    replaced = share > REPLACE_SHARE
    clipped = (share > CLIP_SHARE) & ~replaced
    new_shapes = clip(lots, clipped, lot_cover, MIN_PART_M2)
    emptied = new_shapes.isna()
    replaced[emptied[emptied].index] = True
    clipped[emptied[emptied].index] = False
    lots.loc[clipped, "geometry"] = new_shapes[~emptied]
    lots.loc[clipped, "area"] = (
        lots.geometry[clipped].to_crs(METRIC_CRS).area.to_numpy()
    )
    report["actual"] |= {
        "lots replaced by the plan": int(replaced.sum()),
        "lots clipped": int(clipped.sum()),
        "lots touching the plan kept as is": int(
            ((share > 0) & (share <= CLIP_SHARE)).sum()
        ),
    }
    lots = lots[~replaced]

    # Points: those of replaced lots go; those of clipped lots move inside them.
    kept_ids = set(lots["id"])
    clipped_centers = (
        lots[lots["id"].isin(set(actual["lot"].loc[clipped, "id"]))]
        .set_index("id")
        .geometry.to_crs(METRIC_CRS)
        .representative_point()
        .to_crs(4326)
    )
    points = {}
    for element_type in ("amenity", "establishment"):
        table = actual[element_type]
        gone = ~table["parent_id"].isin(kept_ids)
        table = table[~gone].copy()
        moved = table["parent_id"].isin(clipped_centers.index)
        table.loc[moved, "geometry"] = clipped_centers.loc[
            table.loc[moved, "parent_id"]
        ].to_numpy()
        report["actual"] |= {
            f"{OUTPUT[element_type]} replaced by the plan": int(gone.sum()),
            f"{OUTPUT[element_type]} moved into a clipped lot": int(moved.sum()),
        }
        points[element_type] = table

    # Blocks: drop the ones the plan covers and that keep no lot, clip the rest.
    blocks = actual["block"].copy()
    block_cover = plan_footprint(plan["block"], plan["block"])
    share = covered_share(blocks, block_cover)
    with_lots = blocks["id"].isin(set(lots["parent_id"]))
    dropped = (share > REPLACE_SHARE) & ~with_lots
    clipped = (share > CLIP_SHARE) & ~dropped
    new_shapes = clip(blocks, clipped, block_cover, MIN_PART_M2)
    emptied = new_shapes.isna()
    if (emptied & with_lots[emptied.index]).any():
        msg = "a block with lots left would be emptied by the plan"
        raise ValueError(msg)
    dropped[emptied[emptied].index] = True
    clipped[emptied[emptied].index] = False
    blocks.loc[clipped, "geometry"] = new_shapes[~emptied]
    # A clipped block with lots keeps only the parts holding them: the rest are
    # leftovers along the plan's edge.
    holding = clipped & with_lots
    lot_shapes = (
        lots[lots["parent_id"].isin(set(blocks.loc[holding, "id"]))]
        .to_crs(METRIC_CRS)
        .groupby("parent_id")
        .geometry.agg(lambda g: shapely.union_all(g.make_valid().to_numpy()))
    )
    metric = blocks.loc[holding].set_index("id").geometry.to_crs(METRIC_CRS)
    kept_parts = []
    for i, g in metric.items():
        parts = [
            p
            for p in getattr(g, "geoms", [g])
            if p.intersection(lot_shapes[i]).area > 1
        ]
        kept_parts.append(shapely.union_all(parts) if parts else g)
    trimmed = gpd.GeoSeries(kept_parts, index=metric.index, crs=METRIC_CRS)
    report["actual"]["block area without lots dropped (m2)"] = round(
        float(metric.area.sum() - trimmed.area.sum())
    )
    blocks.loc[holding, "geometry"] = polygonal(
        trimmed.to_crs(4326).make_valid()
    ).to_numpy()
    report["actual"] |= {
        "blocks replaced by the plan": int(dropped.sum()),
        "blocks clipped": int(clipped.sum()),
    }
    blocks = blocks[~dropped]

    current = {"block": blocks, "lot": lots, **points}
    plan["lot"]["occupancy_rate"] = float("nan")
    report["actual"] |= {f"{OUTPUT[t]}": len(table) for t, table in current.items()}
    report["plan_maestro"] = {OUTPUT[t]: len(table) for t, table in plan.items()}

    columns = {t: list(actual[t].columns) for t in OUTPUT}
    tables = {
        t: gpd.GeoDataFrame(
            pd.concat(
                [current[t][columns[t]], plan[t].reindex(columns=columns[t])],
                ignore_index=True,
            ),
            crs=4326,
        )
        for t in OUTPUT
    }
    for element_type in ("amenity", "establishment"):
        tables[element_type]["num_workers"] = tables[element_type][
            "num_workers"
        ].astype("int64")

    # Recomputed for every lot: the plan's lack it and clipped ones changed shape.
    tree_coverage = None
    if "tree_coverage" in columns["lot"]:
        tables["lot"]["tree_coverage"], tree_coverage = lot_tree_coverage(tables["lot"])

    result = checks(tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for element_type, name in OUTPUT.items():
        write(tables[element_type], args.out / f"{name}.parquet")

    summary = {
        "version": args.version,
        "criterio": {
            "replace_share": REPLACE_SHARE,
            "clip_share": CLIP_SHARE,
            "cobertura": "union de los lotes (y manzanas) del plan maestro, mas sus "
            "calles internas (cierre de sus manzanas)",
            "close_m": CLOSE_M,
            "min_part_m2": MIN_PART_M2,
        },
        "conteos": {OUTPUT[t]: len(table) for t, table in tables.items()},
        "por_origen": report,
        "poblacion": population(tables["lot"]),
        "poblacion_actual_reemplazada": population(
            actual["lot"][~actual["lot"]["id"].isin(kept_ids)]
        ),
        "tree_coverage lotes": tree_coverage,
        "verificaciones": result,
    }
    (args.out / "resumen.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=int)
    )
    logger.info(json.dumps(summary, indent=1, ensure_ascii=False, default=int))
    if not all(result.values()):
        logger.warning("Failed checks: %s", [k for k, v in result.items() if not v])


if __name__ == "__main__":
    main()
