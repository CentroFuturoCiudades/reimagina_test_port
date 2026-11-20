"""Reclassify the amenities and establishments of ``mexicali_actual/`` and
``plan_maestro/`` from the old categories (``public_space``, ``food_retail``,
``care``...) to the fine ones of ``crosswalk.py`` (PLAN_RECLASIFICACION.md).

    uv run python scripts/reclassify_categories.py [--actual DIR] [--plan DIR]

Rules (PLAN_RECLASIFICACION.md, "Reglas"):

1. DENUE (``source_record_ref = denue:<id>`` in --elements): ``crosswalk.classify``
   of its ``scian_code``. An establishment the crosswalk makes an amenity
   (libraries) moves to amenities, with the id the pipeline gives it
   (``stable_element_uuid(city, "amenity", key)``), its lot, name, code and
   workers. DENUE amenities of categories the pipeline takes from the DENUE but
   the old pipeline left to IMIP (museums) are added from the DENUE CSV, placed
   as ``points.py`` places them.
2. IMIP: by the old category (``IMIP_CATEGORIES``); its assigned ``scian_code``
   is kept.
3. Master plan: ``crosswalk.classify`` of its ``scian_code``, except
   ``PLAN_OVERRIDES`` (and ``public_space``, without a code, is ``park``).

Rewrites the folders' ``amenities`` and ``establishments`` in place and writes
``reclasificacion.csv`` (id, element, old and new category, rule) next to them;
``resumen.json`` gets the new counts, the checks and a ``reclasificacion``
section. Refuses a folder already reclassified.
"""

import argparse
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from export_mexicali_actual import PLUGIN, ROOT, checks, write

from reimagina_test_port.ingestion import crosswalk
from reimagina_test_port.ingestion.cadastral import stable_element_uuid
from reimagina_test_port.ingestion.cities import CITIES
from reimagina_test_port.ingestion.points import _workers, lot_holders, read_denue

CITY = CITIES["mexicali"]
OLD_CATEGORIES = {
    "amenity": {
        "primary_education", "secondary_education", "tertiary_education",
        "primary_healthcare", "medical_clinic", "hospital", "care",
        "community_facility", "cultural_facility", "sports_recreation", "public_space",
    },
    "establishment": {
        "food_retail", "fresh_food", "manufacturing", "basic_household_goods",
        "medicines", "sports_recreation", "cultural_facility", "other",
        "convenience_store", "financial", "petrol_station",
    },
}  # fmt: skip
IMIP_CATEGORIES = {
    "public_space": "park",
    "sports_recreation": "sports",
    "cultural_facility": "cultural_center",
}
# (element, old category, scian_code) -> (element, new category) of the plan.
PLAN_OVERRIDES = {
    ("amenity", "public_space", None): ("amenity", "park"),
    ("amenity", "community_facility", "813210"): ("amenity", "community_center"),
    ("amenity", "sports_recreation", "713992"): ("amenity", "sports"),
    ("establishment", "basic_household_goods", "467111"): (
        "establishment",
        "basic_household_goods",
    ),
}
TABLES = {"amenity": "amenities", "establishment": "establishments"}

logger = logging.getLogger("reclassify_categories")


def read_folder(folder: Path) -> dict[str, gpd.GeoDataFrame]:
    tables = {t: gpd.read_parquet(folder / f"{n}.parquet") for t, n in TABLES.items()}
    for element, table in tables.items():
        if new := sorted(set(table["category"]) - OLD_CATEGORIES[element]):
            msg = f"{folder.name}/{TABLES[element]}: already reclassified ({new})"
            raise SystemExit(msg)
    return tables


def classify(codes: pd.Series) -> pd.DataFrame:
    return crosswalk.classify(codes.astype(str)).set_index(codes.index)


def equivalences(
    tables: dict[str, gpd.GeoDataFrame], new: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """One row per element: id, old element and category, new ones, rule."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "id": tables[t]["id"].to_numpy(),
                    "elemento_anterior": t,
                    "categoria_anterior": tables[t]["category"].to_numpy(),
                    "elemento": new[t]["element"].to_numpy(),
                    "categoria": new[t]["category"].to_numpy(),
                    "regla": new[t]["rule"].to_numpy(),
                }
            )
            for t in TABLES
        ],
        ignore_index=True,
    )


def apply(
    tables: dict[str, gpd.GeoDataFrame], new: dict[str, pd.DataFrame]
) -> dict[str, gpd.GeoDataFrame]:
    """New categories; establishments the crosswalk makes amenities move over
    (pipeline id, no area or tree coverage)."""
    amenities = tables["amenity"].copy()
    amenities["category"] = new["amenity"]["category"].to_numpy()
    if (moved := new["amenity"]["element"] != "amenity").any():
        msg = f"amenities the crosswalk makes establishments: {moved.sum()}"
        raise ValueError(msg)
    establishments = tables["establishment"].copy()
    establishments["category"] = new["establishment"]["category"].to_numpy()
    moving = (new["establishment"]["element"] == "amenity").to_numpy()
    moved = establishments[moving].copy()
    moved["id"] = new["establishment"].loc[moving, "new_id"].to_numpy()
    moved["type"] = "amenity"
    moved["area_m2"] = np.nan
    moved["tree_coverage"] = np.nan
    amenities = pd.concat([amenities, moved[amenities.columns]], ignore_index=True)
    return {
        "amenity": gpd.GeoDataFrame(amenities, crs=4326),
        "establishment": establishments[~moving].reset_index(drop=True),
    }


def actual_rules(
    tables: dict[str, gpd.GeoDataFrame], refs: pd.Series
) -> dict[str, pd.DataFrame]:
    """Rules 1 and 2 for the lake's baseline; ``refs`` maps id -> source_record_ref."""
    file_categories = set(CITY.amenity_file_categories)
    result = {}
    for element, table in tables.items():
        ref = table["id"].map(refs)
        if ref.isna().any():
            msg = f"{element}: {ref.isna().sum()} ids not in --elements"
            raise ValueError(msg)
        imip = ref.str.startswith("IMIP:")
        new = classify(table["scian_code"])
        new["rule"] = "1. DENUE crosswalk"
        new["new_id"] = table["id"]
        if imip.any():
            if element != "amenity":
                raise ValueError("IMIP establishments")
            old = table.loc[imip, "category"]
            if unknown := sorted(set(old) - set(IMIP_CATEGORIES)):
                msg = f"IMIP categories without a rule: {unknown}"
                raise ValueError(msg)
            new.loc[imip, "element"] = "amenity"
            new.loc[imip, "category"] = old.map(IMIP_CATEGORIES)
            new.loc[imip, "rule"] = "2. IMIP category"
        denue = ~imip
        if not ref[denue].str.startswith("denue:").all():
            raise ValueError(f"{element}: sources other than DENUE and IMIP")
        to_amenity = denue & (new["element"] == "amenity")
        if clash := sorted(set(new.loc[to_amenity, "category"]) & file_categories):
            msg = f"{element}: DENUE amenities of IMIP categories {clash}"
            raise ValueError(msg)
        moving = to_amenity & (element == "establishment")
        new.loc[moving, "new_id"] = [
            stable_element_uuid(CITY.key, "amenity", k) for k in ref[moving]
        ]
        new.loc[moving, "rule"] = "1. DENUE crosswalk (to amenity)"
        result[element] = new
    return result


def missing_denue_amenities(
    known_refs: set[str], lots: gpd.GeoDataFrame, denue_csv: Path
) -> gpd.GeoDataFrame:
    """DENUE amenities the pipeline now takes from the DENUE and the baseline lacks
    (museums: the old pipeline left their category to IMIP), placed as points.py."""
    records, _ = read_denue(denue_csv, CITY.denue_municipio, CITY.denue_encoding)
    records = records[
        (records["element"] == "amenity")
        & ~records["category"].isin(CITY.amenity_file_categories)
    ]
    keys = "denue:" + records["id"].astype(str).str.strip()
    records = records[~keys.isin(known_refs)]
    keys = keys[records.index]
    parents = lot_holders(
        records,
        lots,
        metric_crs=CITY.target_crs,
        max_distance_m=CITY.lot_max_distance_m,
    )
    kept = parents.notna()
    logger.info(
        "DENUE amenities missing from the baseline: %s; %d farther than %.0f m",
        records["category"].value_counts().to_dict(),
        int((~kept).sum()),
        CITY.lot_max_distance_m,
    )
    records, keys, parents = records[kept], keys[kept], parents[kept]
    centers = lots.set_index("id").geometry.to_crs(CITY.target_crs)
    centers = centers.representative_point().to_crs(4326)
    name = records["nom_estab"].astype(str).str.strip()
    return gpd.GeoDataFrame(
        {
            "id": [stable_element_uuid(CITY.key, "amenity", k) for k in keys],
            "type": "amenity",
            "parent_id": parents.to_numpy(),
            "name": name.where(name != "").to_numpy(),
            "category": records["category"].to_numpy(),
            "scian_code": records["codigo_act"].astype(str).str.strip().to_numpy(),
            "num_workers": _workers(records["per_ocu"]).astype("int64").to_numpy(),
            "area_m2": np.nan,
            "tree_coverage": np.nan,
        },
        geometry=centers.loc[parents].to_numpy(),
        crs=4326,
    )


def plan_rules(tables: dict[str, gpd.GeoDataFrame]) -> dict[str, pd.DataFrame]:
    """Rule 3 for the master plan."""
    result = {}
    for element, table in tables.items():
        new = classify(table["scian_code"].fillna(""))
        new["rule"] = "3. plan crosswalk"
        new["new_id"] = table["id"]
        code = table["scian_code"].astype(object).where(table["scian_code"].notna())
        for i, old, scian in zip(table.index, table["category"], code, strict=True):
            key = (element, old, None if pd.isna(scian) else str(scian))
            if key in PLAN_OVERRIDES:
                new.loc[i, ["element", "category"]] = PLAN_OVERRIDES[key]
                new.loc[i, "rule"] = "3. plan override"
        if moved := sorted(set(new.loc[new["element"] != element, "category"])):
            msg = f"plan {element}s the crosswalk moves: {moved}"
            raise ValueError(msg)
        result[element] = new
    return result


def counts(eq: pd.DataFrame) -> list[dict]:
    keys = ["elemento_anterior", "categoria_anterior", "elemento", "categoria", "regla"]
    grouped = eq.groupby(keys, dropna=False).size().rename("registros").reset_index()
    return grouped.sort_values(keys).to_dict("records")


def finish(
    folder: Path,
    tables: dict[str, gpd.GeoDataFrame],
    eq: pd.DataFrame,
    extra: dict,
    full_checks: bool,
) -> None:
    for element, table in tables.items():
        bad = ~table["category"].isin(crosswalk.CATEGORIES[element])
        if bad.any():
            msg = f"{element}: categories outside the catalog {set(table.loc[bad, 'category'])}"
            raise ValueError(msg)
        table = table.copy()
        table["scian_code"] = (
            table["scian_code"].astype(object).where(table["scian_code"].notna(), None)
        )
        table["num_workers"] = table["num_workers"].astype("int64")
        tables[element] = table
    summary = json.loads((folder / "resumen.json").read_text())
    section = {
        "plan": "PLAN_RECLASIFICACION.md",
        "equivalencias": "reclasificacion.csv",
        "conteos": counts(eq),
        **extra,
    }
    if full_checks:
        lots = gpd.read_parquet(folder / "lots.parquet")
        blocks = gpd.read_parquet(folder / "blocks.parquet")
        result = checks({"block": blocks, "lot": lots, **tables})
        summary["verificaciones"] = result
        summary["conteos"].update({TABLES[t]: len(x) for t, x in tables.items()})
        summary["categorias"] = {
            TABLES[t]: x["category"].value_counts().to_dict() for t, x in tables.items()
        }
        summary["trabajadores"] = {
            TABLES[t]: int(x["num_workers"].sum()) for t, x in tables.items()
        }
    else:
        section["categorias"] = {
            TABLES[t]: x["category"].value_counts().to_dict() for t, x in tables.items()
        }
        result = {
            f"{t} categories in catalog": bool(
                x["category"].isin(crosswalk.CATEGORIES[t]).all()
            )
            for t, x in tables.items()
        }
        summary["verificaciones"].update(result)
    if failed := [k for k, v in result.items() if not v]:
        msg = f"{folder.name}: failed checks {failed}; nothing written"
        raise ValueError(msg)
    summary["reclasificacion"] = section
    for element, table in tables.items():
        write(table, folder / f"{TABLES[element]}.parquet")
    eq.to_csv(folder / "reclasificacion.csv", index=False)
    (folder / "resumen.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=int)
    )
    logger.info("%s: %s", folder.name, {TABLES[t]: len(x) for t, x in tables.items()})


def reclassify_actual(folder: Path, elements: Path, denue_csv: Path) -> None:
    tables = read_folder(folder)
    refs = pd.concat(
        [
            pd.read_parquet(
                elements / f"{t}.parquet", columns=["id", "source_record_ref"]
            )
            for t in TABLES
        ]
    ).set_index("id")["source_record_ref"]
    # The pipeline's ids, so moved and added amenities get the ones it gives.
    sample = refs.iloc[:5]
    for element in TABLES:
        ids = tables[element]["id"].head(5)
        if not all(stable_element_uuid(CITY.key, element, refs[i]) == i for i in ids):
            raise ValueError(f"{element} ids are not the pipeline's: {sample}")
    new = actual_rules(tables, refs)
    eq = equivalences(tables, new)
    result = apply(tables, new)
    lots = gpd.read_parquet(folder / "lots.parquet", columns=["id", "geometry"])
    added = missing_denue_amenities(set(refs), lots, denue_csv)
    eq = pd.concat(
        [
            eq,
            pd.DataFrame(
                {
                    "id": added["id"],
                    "elemento_anterior": None,
                    "categoria_anterior": None,
                    "elemento": "amenity",
                    "categoria": added["category"],
                    "regla": "1. DENUE amenity added",
                }
            ),
        ],
        ignore_index=True,
    )
    result["amenity"] = gpd.GeoDataFrame(
        pd.concat([result["amenity"], added], ignore_index=True), crs=4326
    )
    # Equivalence ids are the new ones (moved amenities change id).
    moved = new["establishment"]["new_id"] != tables["establishment"]["id"]
    eq.loc[eq["id"].isin(tables["establishment"].loc[moved, "id"]), "id"] = (
        new["establishment"].loc[moved, "new_id"].to_numpy()
    )
    finish(
        folder,
        result,
        eq,
        {
            "amenities movidas desde establishments": int(moved.sum()),
            "amenities del DENUE agregadas": added["category"].value_counts().to_dict(),
        },
        full_checks=True,
    )


def reclassify_plan(folder: Path) -> None:
    tables = read_folder(folder)
    new = plan_rules(tables)
    finish(folder, apply(tables, new), equivalences(tables, new), {}, full_checks=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--actual", type=Path, default=PLUGIN / "mexicali_actual")
    parser.add_argument("--plan", type=Path, default=PLUGIN / "plan_maestro")
    parser.add_argument(
        "--elements", type=Path, default=ROOT / ".cache/baseline/mexicali/elements"
    )
    parser.add_argument(
        "--denue",
        type=Path,
        default=ROOT / ".cache/baseline/mexicali/denue_inegi_02_.csv",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reclassify_actual(args.actual, args.elements, args.denue)
    reclassify_plan(args.plan)


if __name__ == "__main__":
    main()
