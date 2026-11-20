"""Export Mexicali's current baseline (blocks, lots, amenities, establishments) as
the seed parquets of ``ESQUEMA_PARQUETS.md``.

    uv run python scripts/baseline_counts.py mexicali         # builds .cache/baseline
    uv run python scripts/export_mexicali_actual.py [--elements DIR] [--out DIR]

Reads the tables ``baseline_counts.py`` saves (``<workdir>/mexicali/elements``):
the whole municipality as the pipeline builds it (INEGI urban blocks, the IMIP
cadastre, DENUE and IMIP amenities, with the pipeline's fine categories of
``crosswalk.py``; a cache built before them needs ``reclassify_categories.py``).
Several amenities may share a lot. Names are kept.

What it adds to reach the schema:

- ``type`` per table; ``source_record_ref``, ``scian_sector``, ``capacity`` and
  the lot/block attributes the schema lacks are dropped.
- Lots without ``cos`` or ``num_levels`` (no building) get 0; ``housing.floor_share``
  without a land use, 0.
- A ``single_family`` lot is one home: its ``housing.unit_size_m2`` is its built
  area (area x cos x num_levels) when over ``MIN_BUILT_M2``, as built_form counts
  it and the master plan's files store it. Residential lots without
  ``housing.people_per_household`` get 3.
- Lots keep ``occupancy_rate`` (share of homes inhabited, 0-1, residential lots
  only), a column the schema lacks: population = homes x people per household x
  occupancy rate.
- Polygonal parts only of lots and blocks (a GeometryCollection keeps its
  polygons); a lot left empty is dropped, with its points.
- Amenities of the IMIP file have no SCIAN code or workers: the code is the
  category's of the catalog (``park`` none) and the workers follow the
  master plan's rule (``resumen.json`` ``amenidades.trabajadores``): ``area_m2``
  (parks) or the lot's area over ``m2_por_trabajador``, within
  ``min``/``max``. ``tree_coverage`` of parks is 15.

Writes ``blocks``, ``lots``, ``amenities``, ``establishments`` .parquet and
``resumen.json`` (counts, what was filled in and the schema's checks) to --out.
"""

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from reimagina_test_port.common.rules import LAND_USES, MIN_BUILT_M2
from reimagina_test_port.ingestion import canopy
from reimagina_test_port.ingestion.cities import CITIES
from reimagina_test_port.ingestion.crosswalk import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "data/share/lyra/plugins/reimagina-test-port"
# The canopy raster goes to <this>/canopy (where baseline_counts.py leaves it).
CANOPY_WORKDIR = ROOT / ".cache/baseline/mexicali"

COLUMNS = {
    "block": ["lot.size_m2", "lot.frontage_m"],
    "lot": [
        "land_use", "area", "cos", "num_levels", "housing.floor_share",
        "housing.unit_size_m2", "housing.people_per_household",
        "occupancy_rate",  # not in the schema: share of homes inhabited (0-1)
        "tree_coverage",  # from the canopy raster (lot_tree_coverage)
    ],
    "amenity": [
        "category", "scian_code", "num_workers", "area_m2", "tree_coverage",
    ],
    "establishment": ["category", "scian_code", "num_workers"],
}  # fmt: skip
OUTPUT = {
    "block": "blocks",
    "lot": "lots",
    "amenity": "amenities",
    "establishment": "establishments",
}
# Catalog SCIAN code of the amenity categories the IMIP file brings
# (cities/mexicali.yaml ``amenities.categories``); ``park`` has none.
AMENITY_SCIAN = {"sports": "713992", "cultural_center": "519122"}
# The master plan's workers rule (``amenidades.trabajadores``) names the IMIP
# categories as before the fine categories.
WORKERS_RULE_CATEGORY = {
    "park": "public_space",
    "sports": "sports_recreation",
    "cultural_center": "cultural_facility",
}
TREE_COVERAGE_DEFAULT = 15.0
PEOPLE_PER_HOUSEHOLD_DEFAULT = 3.0

logger = logging.getLogger("export_mexicali_actual")


def polygonal(geometry: gpd.GeoSeries) -> gpd.GeoSeries:
    """Polygon or MultiPolygon parts of each geometry; None when there are none."""

    def keep(geom: shapely.Geometry | None) -> shapely.Geometry | None:
        if geom is None or geom.is_empty:
            return None
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            return geom
        parts = [
            p
            for p in getattr(geom, "geoms", [geom])
            if p.geom_type in ("Polygon", "MultiPolygon")
        ]
        if not parts:
            return None
        merged = shapely.union_all(parts)
        return merged if merged.geom_type in ("Polygon", "MultiPolygon") else None

    return gpd.GeoSeries(
        [keep(g) for g in geometry], index=geometry.index, crs=geometry.crs
    )


def shape(table: gpd.GeoDataFrame, element_type: str) -> gpd.GeoDataFrame:
    """The schema's columns, in order: id, type, parent_id, name, attributes, geometry."""
    frame = pd.DataFrame(
        {
            "id": table["id"].astype(str),
            "type": element_type,
            "parent_id": (
                table["parent_id"]
                .astype(object)
                .where(table["parent_id"].notna(), None)
                if "parent_id" in table
                else None
            ),
            "name": (
                table["name"].astype(object).where(table["name"].notna(), None)
                if "name" in table
                else None
            ),
        }
    )
    for column in COLUMNS[element_type]:
        frame[column] = table[column].to_numpy() if column in table else np.nan
    return gpd.GeoDataFrame(frame, geometry=table.geometry.to_numpy(), crs=4326)


def workers_rule(plan: dict) -> dict:
    return plan["config"]["amenidades"]["trabajadores"]


def fill_amenities(
    amenities: gpd.GeoDataFrame, lot_area: pd.Series, rule: dict, filled: dict
) -> gpd.GeoDataFrame:
    amenities = amenities.copy()
    missing_code = amenities["scian_code"].isna() & amenities["category"].isin(
        AMENITY_SCIAN
    )
    amenities.loc[missing_code, "scian_code"] = amenities.loc[
        missing_code, "category"
    ].map(AMENITY_SCIAN)
    filled["amenity scian_code from catalog"] = int(missing_code.sum())

    missing = amenities["num_workers"].isna()
    public = amenities["category"] == "park"
    base = amenities["parent_id"].map(lot_area)
    base = base.where(~public | amenities["area_m2"].isna(), amenities["area_m2"])
    params = amenities["category"].map(
        lambda c: rule.get(WORKERS_RULE_CATEGORY.get(c, c))
    )
    if unknown := sorted(set(amenities.loc[missing & params.isna(), "category"])):
        msg = f"no workers rule for amenity categories {unknown}"
        raise ValueError(msg)
    workers = [
        int(np.clip(round(b / p["m2_por_trabajador"]), p["min"], p["max"]))
        if pd.notna(b)
        else int(p["min"])
        for b, p in zip(base[missing], params[missing], strict=True)
    ]
    amenities.loc[missing, "num_workers"] = workers
    filled["amenity num_workers by master plan rule"] = int(missing.sum())

    amenities["area_m2"] = amenities["area_m2"].where(public)
    amenities["tree_coverage"] = np.where(public, TREE_COVERAGE_DEFAULT, np.nan)
    amenities.loc[public, "scian_code"] = None
    return amenities


def lot_tree_coverage(lots: gpd.GeoDataFrame) -> tuple[pd.Series, dict]:
    """``tree_coverage`` (0-100) of each lot from Mexicali's canopy raster
    (``sources.tree_canopy``, cached in ``CANOPY_WORKDIR``), and a report: lots
    with and without a value (smaller than a pixel or off the raster) and the
    distribution."""
    values = canopy.tree_coverage(
        lots.geometry, CITIES["mexicali"].tree_canopy, CANOPY_WORKDIR
    )
    quantiles = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1)
    report = {
        "lotes con valor": int(values.notna().sum()),
        "lotes sin valor": int(values.isna().sum()),
        "media": round(float(values.mean()), 1),
        "percentiles": {f"p{round(q * 100)}": float(v) for q, v in quantiles.items()},
        "lotes con 0": int((values == 0).sum()),
        "rango": [float(values.min()), float(values.max())],
    }
    logger.info("lot tree_coverage: %s", report)
    return values, report


def population(lots: gpd.GeoDataFrame) -> dict[str, int]:
    """Homes (built area over unit size, rounded) and residents (homes x people per
    household x occupancy rate, absent = 1) of the residential lots, as built_form."""
    built = lots["area"] * lots["cos"] * lots["num_levels"]
    homes = (built / lots["housing.unit_size_m2"]).round().fillna(0)
    residents = (
        homes * lots["housing.people_per_household"] * lots["occupancy_rate"].fillna(1)
    ).fillna(0)
    return {
        "lotes con vivienda": int((homes > 0).sum()),
        "viviendas": int(homes.sum()),
        "habitantes": round(float(residents.sum())),
        "habitantes sin occupancy_rate": round(
            float((homes * lots["housing.people_per_household"]).fillna(0).sum())
        ),
    }


def write(table: gpd.GeoDataFrame, path: Path) -> None:
    """GeoParquet with text columns as ``large_string``, as the schema has them."""
    table.to_parquet(path, index=False)
    arrow = pq.read_table(path)
    schema = pa.schema(
        [
            field.with_type(pa.large_string()) if field.type == pa.string() else field
            for field in arrow.schema
        ],
        metadata=arrow.schema.metadata,
    )
    pq.write_table(arrow.cast(schema), path)


def checks(tables: dict[str, gpd.GeoDataFrame]) -> dict[str, bool]:
    ids = pd.concat([t["id"] for t in tables.values()])
    lots, blocks = tables["lot"], tables["block"]
    result = {
        "unique ids": bool(ids.is_unique),
        "lots with parent block": bool(lots["parent_id"].isin(blocks["id"]).all()),
        "land_use in catalog": bool(lots["land_use"].dropna().isin(LAND_USES).all()),
        "cos 0-1": bool(lots["cos"].between(0, 1).all()),
        "polygonal lots and blocks": bool(
            all(
                t.geom_type.isin(["Polygon", "MultiPolygon"]).all()
                for t in (lots, blocks)
            )
        ),
    }
    shapes = lots.set_index("id").geometry
    for element_type in ("amenity", "establishment"):
        points = tables[element_type]
        result[f"{element_type} with parent lot"] = bool(
            points["parent_id"].isin(lots["id"]).all()
        )
        holders = shapes.loc[points["parent_id"]].to_numpy()
        result[f"{element_type} in its lot"] = bool(
            shapely.covers(holders, points.geometry.to_numpy()).all()
        )
        result[f"{element_type} categories in catalog"] = bool(
            points["category"].isin(CATEGORIES[element_type]).all()
        )
        result[f"{element_type} num_workers >= 1"] = bool(
            (points["num_workers"] >= 1).all()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--elements", type=Path, default=ROOT / ".cache/baseline/mexicali/elements"
    )
    parser.add_argument("--out", type=Path, default=PLUGIN / "mexicali_actual")
    parser.add_argument(
        "--plan", type=Path, default=PLUGIN / "plan_maestro/resumen.json",
        help="resumen.json whose amenidades.trabajadores rule gives IMIP workers.",
    )  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    source = {t: gpd.read_parquet(args.elements / f"{t}.parquet") for t in OUTPUT}
    report = json.loads((args.elements / "report.json").read_text())
    rule = workers_rule(json.loads(args.plan.read_text()))
    filled: dict[str, int] = {}
    dropped: dict[str, int] = {}

    tables = {t: shape(source[t], t) for t in OUTPUT}

    for element_type in ("block", "lot"):
        table = tables[element_type]
        before = table.geom_type
        table["geometry"] = polygonal(table.geometry)
        changed = (before != table.geom_type) & table.geometry.notna()
        filled[f"{element_type} geometries reduced to polygons"] = int(changed.sum())
        empty = table.geometry.isna()
        dropped[f"{element_type} without polygon"] = int(empty.sum())
        tables[element_type] = table[~empty]

    lots = tables["lot"]
    for column in ("cos", "num_levels"):
        filled[f"lot {column} 0 (no building)"] = int(lots[column].isna().sum())
        lots[column] = lots[column].fillna(0.0).astype(float)
    filled["lot housing.floor_share 0 (no land use)"] = int(
        lots["housing.floor_share"].isna().sum()
    )
    lots["housing.floor_share"] = lots["housing.floor_share"].fillna(0.0).astype(float)
    lots["area"] = lots["area"].astype(float)
    over = lots["cos"] > 1
    filled["lot cos capped at 1"] = int(over.sum())
    lots.loc[over, "cos"] = 1.0

    # A single-family lot is one home, its built area (built_form's rule, and the
    # master plan's files): unit size = built area, so built / unit size = 1.
    built = lots["area"] * lots["cos"] * lots["num_levels"]
    single = (lots["land_use"] == "single_family") & (built > MIN_BUILT_M2)
    filled["lot single_family housing.unit_size_m2 = built area"] = int(single.sum())
    lots.loc[single, "housing.unit_size_m2"] = built[single]
    residential = lots["land_use"].isin(["single_family", "multifamily", "mixed_use"])
    no_people = residential & lots["housing.people_per_household"].isna()
    filled["lot housing.people_per_household default 3"] = int(no_people.sum())
    lots.loc[no_people, "housing.people_per_household"] = PEOPLE_PER_HOUSEHOLD_DEFAULT
    lots["occupancy_rate"] = lots["occupancy_rate"].astype(float)

    for element_type in ("amenity", "establishment"):
        table = tables[element_type]
        orphan = ~table["parent_id"].isin(lots["id"])
        dropped[f"{element_type} of a dropped lot"] = int(orphan.sum())
        tables[element_type] = table[~orphan]

    lot_area = lots.set_index("id")["area"]
    tables["amenity"] = fill_amenities(tables["amenity"], lot_area, rule, filled)
    for element_type in ("amenity", "establishment"):
        table = tables[element_type]
        table["scian_code"] = (
            table["scian_code"].astype(object).where(table["scian_code"].notna(), None)
        )
        table["num_workers"] = table["num_workers"].astype("int64")

    result = checks(tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for element_type, name in OUTPUT.items():
        write(tables[element_type], args.out / f"{name}.parquet")

    summary = {
        "version": "Mexicali actual (baseline del data lake)",
        "conteos": {OUTPUT[t]: len(table) for t, table in tables.items()},
        "categorias": {
            OUTPUT[t]: tables[t]["category"].value_counts().to_dict()
            for t in ("amenity", "establishment")
        },
        "land_use": lots["land_use"]
        .value_counts(dropna=False)
        .rename(index=lambda v: "sin land_use" if pd.isna(v) else v)
        .to_dict(),
        "trabajadores": {
            OUTPUT[t]: int(tables[t]["num_workers"].sum())
            for t in ("amenity", "establishment")
        },
        "poblacion": population(lots),
        "rellenado": filled,
        "descartado": dropped,
        "verificaciones": result,
        "reporte_pipeline": report,
    }
    (args.out / "resumen.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=int)
    )
    logger.info(
        json.dumps({k: summary[k] for k in ("conteos", "verificaciones")}, indent=1)
    )
    if not all(result.values()):
        logger.warning("Failed checks: %s", [k for k, v in result.items() if not v])


if __name__ == "__main__":
    main()
