"""A city's baseline from the data lake, with exe_reimagina's rules.

Adapted from reimagina-lyra ``ingestion/pipeline.build_elements``: the same
sources, block and lot preparation, building heights and element attributes
(``prep``, ``footprints``, ``elements``, copied unchanged), returned as tables
instead of written. Lot ids come from the cadastral key (``cadastral.lot_keys``)
instead of the shapefile's row number. Amenities (the DENUE by the SCIAN
crosswalk, and the amenities file) and establishments (the rest of the DENUE) are
placed in their lot first (``points``), and each lot's ``land_use`` is classified
from what it holds.
"""

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from reimagina_test_port.common import lake
from reimagina_test_port.ingestion import (
    cadastral,
    canopy,
    footprints,
    points,
    prep,
    raw_amenities,
)
from reimagina_test_port.ingestion.cities import CityPreset
from reimagina_test_port.ingestion.elements import (
    classify_land_use,
    lot_attributes,
    occupancy_rate,
    people_per_household,
)

logger = logging.getLogger(__name__)

Progress = Callable[[str, int, int], None]
STAGES = (
    "download", "blocks", "lots", "footprints", "canopy", "raw_amenities", "points",
    "elements",
)  # fmt: skip
LOT_ATTRIBUTES = [
    "land_use",
    "cos",
    "num_levels",
    "area",
    "housing.unit_size_m2",
    "housing.people_per_household",
    "occupancy_rate",
    "commerce_type",
    "housing.floor_share",
]
# lot.size_m2 and lot.frontage_m are targets: unset when the city is loaded
# bottom-up (urban_fabric.md), so these columns stay empty.
BLOCK_ATTRIBUTES = [
    "vivtot",
    "housing.people_per_household",
    "lot.size_m2",
    "lot.frontage_m",
]


def block_table(blocks: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One row per block: id by CVEGEO, census attributes, EPSG:4326."""
    frame = pd.DataFrame(
        {
            "id": blocks["cvegeo"].map(cadastral.block_id),
            "parent_id": None,
            "source_record_ref": blocks["cvegeo"],
            "vivtot": pd.to_numeric(blocks["vivtot"], errors="coerce"),
            "housing.people_per_household": [
                people_per_household(value) for value in blocks["prom_ocup"]
            ],
            "lot.size_m2": float("nan"),
            "lot.frontage_m": float("nan"),
        }
    )
    return gpd.GeoDataFrame(
        frame, geometry=blocks.geometry.to_crs(4326).to_numpy(), crs=4326
    )


def height_stats(
    lots: gpd.GeoDataFrame,
    tiles: list[Path],
    params: footprints.FootprintParams,
    workdir: Path,
    compute: Callable[[], pd.DataFrame],
) -> tuple[pd.DataFrame, str]:
    """The lots' height statistics, reused from ``workdir`` when nothing they depend
    on changed; returns them and ``cached`` or ``computed``.

    Reading the rasters for every lot is most of a build (~30 min for Mexicali).
    The file is named by a fingerprint of what the statistics depend on: each
    lot's id and geometry, the tiles, the parameters that shape the raster
    reading (not ``average_level_height``, applied afterwards) and the code that
    reads it: a file of older code is not reused, it is computed again.
    """
    digest = hashlib.sha256()
    digest.update(Path(footprints.__file__).read_bytes())
    digest.update(repr(sorted(t.name for t in tiles)).encode())
    digest.update(
        repr(
            (params.presence_threshold, params.height_percentile, params.gsd_pixel)
        ).encode()
    )
    digest.update("\n".join(map(str, lots.index)).encode())
    for wkb in shapely.to_wkb(lots.geometry.to_numpy()):
        digest.update(wkb)
    path = workdir / f"height_stats_{digest.hexdigest()[:16]}.parquet"
    if path.exists():
        stats = pd.read_parquet(path)
        if stats.index.equals(lots.index):
            logger.info("Height stats reused from %s", path.name)
            return stats, "cached"
    stats = compute()
    stats.to_parquet(path)
    return stats, "computed"


def lot_shapes(lots: gpd.GeoDataFrame, city: CityPreset) -> gpd.GeoDataFrame:
    """Each lot's element ``id`` and cadastral ``lot_id``, EPSG:4326: what points
    are placed in."""
    return gpd.GeoDataFrame(
        {
            "id": [cadastral.lot_id(city.key, key) for key in lots["lot_id"]],
            "lot_id": lots["lot_id"].to_numpy(),
        },
        geometry=lots.geometry.to_crs(4326).to_numpy(),
        crs=4326,
    )


def lot_contents(shapes: gpd.GeoDataFrame, *tables: gpd.GeoDataFrame) -> pd.DataFrame:
    """One row per amenity or establishment of ``tables``, by cadastral lot_id."""
    lot_ids = dict(zip(shapes["id"], shapes["lot_id"], strict=True))
    columns = ["category", "scian_code", "num_workers"]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "lot_id": table["parent_id"].map(lot_ids),
                    "element_type": element_type,
                    **{column: table[column] for column in columns},
                }
            )
            for element_type, table in zip(
                ("amenity", "establishment"), tables, strict=True
            )
        ],
        ignore_index=True,
    )


def lot_table(
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    contents: pd.DataFrame,
    city: CityPreset,
) -> gpd.GeoDataFrame:
    """One row per lot, with cadastral ids, land use from ``contents``, its
    ``housing.floor_share`` (the city's by land use) and ``tree_coverage`` (when
    ``lots`` has it), EPSG:4326."""
    missing = sorted(set(lots["cvegeo"].dropna()) - set(blocks["cvegeo"]))
    if missing:
        msg = f"{len(missing)} lot cvegeo without a block, e.g. {missing[:5]}"
        raise ValueError(msg)
    lots = lots.to_crs(epsg=4326)
    zoning = lots["zoning"].astype(str).str.strip().str.lower()
    land_use, unit_size = classify_land_use(
        lots, zoning, contents, mf_min_units=city.mf_min_units
    )
    giro = lots["Giro"] if "Giro" in lots else pd.Series(None, index=lots.index)
    rows = [
        lot_attributes(
            use,
            cos,
            levels,
            area,
            size,
            prom,
            occupancy_rate(inhabited, vivtot),
            activity,
        )
        for use, cos, levels, area, size, prom, inhabited, vivtot, activity in zip(
            land_use,
            lots["cos"],
            lots["num_levels"],
            lots["lot_area"],
            unit_size,
            lots["prom_ocup"],
            lots["tvivparhab"],
            lots["vivtot"],
            giro,
            strict=True,
        )
    ]
    frame = pd.DataFrame(
        {
            "id": [cadastral.lot_id(city.key, key) for key in lots["lot_id"]],
            "parent_id": lots["cvegeo"].map(cadastral.block_id).to_numpy(),
            "source_record_ref": lots["lot_id"].to_numpy(),
        }
    )
    for key in LOT_ATTRIBUTES:
        frame[key] = [row.get(key) for row in rows]
    frame["housing.floor_share"] = frame["land_use"].map(city.floor_share_by_land_use)
    frame["tree_coverage"] = (
        lots["tree_coverage"].to_numpy() if "tree_coverage" in lots else np.nan
    )
    # num_levels is an integer in attribute_catalog: whole floors, rounded as the
    # API's integer decoding does.
    frame["num_levels"] = [
        None if pd.isna(value) else round(value) for value in frame["num_levels"]
    ]
    return gpd.GeoDataFrame(frame, geometry=lots.geometry.to_numpy(), crs=4326)


def park_tree_coverage(
    amenities: gpd.GeoDataFrame, lots: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """``amenities`` with each park's ``tree_coverage``: its lot's, the park being
    a point at its lot's center (the ULI's LPUGS read the park's NDVI; this is the
    canopy instead). Other amenities, and parks of lots without one, have none."""
    coverage = amenities["parent_id"].map(lots.set_index("id")["tree_coverage"])
    return amenities.assign(
        tree_coverage=coverage.where(amenities["category"] == "park").astype("float64")
    )


def build(
    city: CityPreset, workdir: Path, progress: Progress
) -> dict[str, gpd.GeoDataFrame | dict]:
    """``lots``, ``blocks``, ``amenities``, ``establishments`` and a ``report``.

    The report has the cadastral keys (``lots``), whether the height statistics
    were ``cached`` or ``computed`` (``heights``), the lots zoned by the existing
    land use and by the zoning plan (``zoning``), the amenities file's rows per
    category (``amenities_file``) and, for amenities and
    establishments, the source points, the elements kept and those outside
    every lot; for establishments also the DENUE rows of the state and of the
    municipality, those without coordinates, and how many of the municipality's
    the crosswalk made amenities and establishments.
    """
    progress("download", 0, len(STAGES))
    lots_path = lake.download_shapefile(city.lots_uri, workdir / "lots")
    normativa_path = lake.download(city.normativa_uri, workdir)
    existing_path = (
        lake.download(city.existing_land_use_uri, workdir)
        if city.existing_land_use_uri
        else None
    )
    denue_path = lake.download(city.denue_uri, workdir)
    manifests_uri = f"{city.manifests_uri}/{city.year}/manifests"
    manifest_paths = [
        lake.download(f"{manifests_uri}/{name}", workdir / "manifests")
        for name in lake.list_names(manifests_uri)
    ]
    census = lake.read_parquet(city.census_uri, prep.CENSUS_SOURCE_COLUMNS)
    raw_blocks = lake.read_parquet(city.blocks_uri, ["CVEGEO", "geometry"])

    progress("blocks", 1, len(STAGES))
    blocks, block_export = prep.prepare_blocks(
        census, raw_blocks, ent_code=city.ent_code, muni_code=city.muni_code
    )

    progress("lots", 2, len(STAGES))
    source = gpd.read_file(lots_path, engine="pyogrio").to_crs(city.target_crs)
    # prep uses the index as lot_id: index by the unique cadastral key.
    source, keys_report = cadastral.lot_keys(source, city.key_columns)
    logger.info("Cadastral keys: %s", keys_report)
    normativa = gpd.read_file(normativa_path, engine="pyogrio")
    lots = prep.prepare_lots(
        source,
        normativa,
        blocks,
        block_export,
        target_crs=city.target_crs,
        normativa_columns=city.normativa_columns,
        normativa_max_distance=city.normativa_max_distance,
    )
    zoning_report = {"from_zoning_plan": int(lots["zoning"].notna().sum())}
    if existing_path:
        lots["zoning"], zoning_report = prep.assign_existing_land_use(
            lots,
            gpd.read_file(existing_path, engine="pyogrio"),
            column=city.existing_land_use_column,
            target_crs=city.target_crs,
            max_distance=city.existing_land_use_max_distance,
        )

    progress("footprints", 3, len(STAGES))
    tile_names = footprints.tiles_for_lots(manifest_paths, lots)
    tiles = [
        lake.download(f"{city.tiles_uri}/{city.year}/{name}", workdir / "tiles")
        for name in tile_names
    ]
    params = footprints.FootprintParams(
        presence_threshold=city.presence_threshold,
        height_percentile=city.height_percentile,
        average_level_height=city.average_level_height,
        gsd_pixel=city.gsd_pixel,
    )
    height_vrt = footprints.write_vrt(
        tiles, footprints.HEIGHT_BAND, workdir / f"{city.cve_code}_height.vrt"
    )
    presence_vrt = (
        footprints.write_vrt(
            tiles, footprints.PRESENCE_BAND, workdir / f"{city.cve_code}_presence.vrt"
        )
        if params.presence_threshold > 0
        else None
    )
    stats, heights = height_stats(
        lots,
        tiles,
        params,
        workdir,
        lambda: footprints.compute_height_stats(lots, height_vrt, presence_vrt, params),
    )
    lots = footprints.add_urban_metrics(
        lots, stats, average_level_height=params.average_level_height
    )

    progress("canopy", 4, len(STAGES))
    if city.tree_canopy is not None:
        lots["tree_coverage"] = canopy.tree_coverage(
            lots.geometry, city.tree_canopy, workdir
        )

    progress("raw_amenities", 5, len(STAGES))
    amenities_file, file_report = raw_amenities.build(
        city.amenities_normalizer, city.amenities_uri, workdir / "amenities"
    )

    progress("points", 6, len(STAGES))
    shapes = lot_shapes(lots, city)
    denue, denue_report = points.read_denue(
        denue_path, city.denue_municipio, city.denue_encoding
    )
    amenities, amenities_report = points.amenity_table(
        amenities_file, denue, shapes, city
    )
    establishments, establishments_report = points.establishment_table(
        denue, shapes, city
    )

    progress("elements", 7, len(STAGES))
    contents = lot_contents(shapes, amenities, establishments)
    lot_rows = lot_table(lots, blocks, contents, city)
    return {
        "blocks": block_table(blocks),
        "lots": lot_rows,
        "amenities": park_tree_coverage(amenities, lot_rows),
        "establishments": establishments,
        "report": {
            "lots": keys_report,
            "zoning": zoning_report,
            "heights": heights,
            "amenities_file": file_report,
            "amenities": amenities_report,
            "establishments": denue_report | establishments_report,
        },
    }
