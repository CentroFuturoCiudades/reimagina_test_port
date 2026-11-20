"""Street network and right_of_way elements of Mexicali with the master plan, from
a file of road segments that already merges both (``road_segments.parquet``).

    uv run python scripts/build_mexicali_plan_maestro_streets.py [--folder DIR]

The folder is ``mexicali_plan_maestro/`` (``merge_mexicali_plan_maestro.py``): its
``road_segments.parquet`` (ESQUEMA_PARQUETS.md: a LineString per segment between
the two ``intersection_ids``) and its ``lots.parquet``. ``az login`` is needed (OSM
cache, lighting, bike lanes, canopy).

1. Network from the file's own topology, nothing re-noded: a node per
   intersection (the mean of the segment ends that name it; they agree within
   centimetres), an edge per segment with its line and length. Node ids are
   int64 (pandana, ``streets.py``): the first 15 hex digits of the intersection's
   UUID, so they stay the same from run to run.
2. ``highway`` and ``lanes`` from OpenStreetMap (the lake's cache of the city's
   OSM download, as ``reimagina_street_network`` reads it): a segment takes the
   tags of the OSM edge nearest its midpoint within ``MATCH_M`` and running the
   same way (within ``MATCH_ANGLE``). The rest (the plan's new streets, among
   others) has none: ``residential`` with its default lanes, as merged streets.
3. ``vialidades_02002_<hash>.h5`` (``network.save_h5``, named by its contents as
   ``reimagina_street_network_write`` does) and ``intersections.parquet``.
4. ``right_of_way.parquet``: ``streets.build`` over that network, with the city's
   refine, lighting, bike lanes and canopy, the vehicular streets fitted to the
   folder's lots (current and plan) instead of the cadastre's alone.

Uploading the H5 and setting a project's ``road_network_uri``, and writing the
rights of way into a scenario, are left to the user.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from reimagina_test_port.common import lake
from reimagina_test_port.ingestion import network, streets
from reimagina_test_port.ingestion.cities import CITIES

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/share/lyra/plugins/reimagina-test-port/mexicali_plan_maestro"
MATCH_M = 8.0
MATCH_ANGLE = 30.0  # degrees

logger = logging.getLogger("build_mexicali_plan_maestro_streets")


def node_id(uuid: str) -> int:
    return int(uuid.replace("-", "")[:15], 16)


def file_network(
    segments: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Nodes (``id``, ``x``, ``y``), edges (``from``, ``to``, ``length``, ``name``,
    geometry) in the segments' CRS, and the intersections (ESQUEMA_PARQUETS ids)."""
    lines = segments.geometry.to_numpy()
    ends = pd.DataFrame(
        {
            "uuid": np.r_[
                segments["intersection_ids"].str[0], segments["intersection_ids"].str[1]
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
    points = ends.groupby("uuid")[["x", "y"]].mean()
    ids = points.index.map(node_id)
    if not ids.is_unique:
        msg = "two intersections share the first 15 hex digits of their UUID"
        raise ValueError(msg)
    nodes = pd.DataFrame(
        {"id": ids.to_numpy(), "x": points["x"].to_numpy(), "y": points["y"].to_numpy()}
    )
    edges = gpd.GeoDataFrame(
        {
            "from": segments["intersection_ids"].str[0].map(node_id).to_numpy(),
            "to": segments["intersection_ids"].str[1].map(node_id).to_numpy(),
            "length": shapely.length(lines),
            "name": segments["name"].to_numpy(),
            "segment_id": segments["id"].to_numpy(),
        },
        geometry=lines,
        crs=segments.crs,
    )
    intersections = gpd.GeoDataFrame(
        {
            "id": points.index.to_numpy(),
            "type": "intersection",
            "parent_id": None,
            "name": None,
        },
        geometry=gpd.points_from_xy(points["x"], points["y"]),
        crs=segments.crs,
    ).to_crs(4326)
    return nodes, edges, intersections


def bearing(lines: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Direction (0-180 degrees) of each line around ``fraction`` of its length."""
    a = shapely.line_interpolate_point(
        lines, np.clip(fraction - 0.05, 0, 1), normalized=True
    )
    b = shapely.line_interpolate_point(
        lines, np.clip(fraction + 0.05, 0, 1), normalized=True
    )
    angle = np.degrees(
        np.arctan2(
            shapely.get_y(b) - shapely.get_y(a), shapely.get_x(b) - shapely.get_x(a)
        )
    )
    return np.mod(angle, 180.0)


def osm_tags(edges: gpd.GeoDataFrame, city_key: str) -> tuple[pd.DataFrame, dict]:
    """``highway`` and ``lanes`` of the OSM edge matching each edge (see module)."""
    city = CITIES[city_key]
    raw = lake.read_parquet(city.blocks_uri, ["geometry"])
    blocks = gpd.GeoSeries.from_wkb(raw["geometry"], crs="EPSG:4326")
    boundary = None
    if city.streets.boundary_uri:
        raw = lake.read_parquet(city.streets.boundary_uri, ["geometry"])
        boundary = gpd.GeoSeries.from_wkb(raw["geometry"], crs="EPSG:4326")
    osm_nodes, osm_edges = network.osm_network(
        blocks, city.target_crs, city.streets, boundary, cve_code=city.cve_code
    )
    osm = gpd.GeoDataFrame(
        osm_edges[["highway", "lanes"]].reset_index(drop=True),
        geometry=network.shapes(osm_nodes, osm_edges),
        crs=city.target_crs,
    )
    lines = edges.geometry.to_numpy()
    mid = gpd.GeoDataFrame(
        geometry=shapely.line_interpolate_point(lines, 0.5, normalized=True),
        crs=edges.crs,
    )
    near = gpd.sjoin_nearest(
        mid, osm[["geometry"]], max_distance=MATCH_M, distance_col="distance"
    )
    near = near.sort_values("distance", kind="mergesort")
    near = near[~near.index.duplicated()]
    own = bearing(lines[near.index], np.full(len(near), 0.5))
    osm_lines = osm.geometry.to_numpy()[near["index_right"].to_numpy()]
    at = shapely.line_locate_point(osm_lines, near.geometry.to_numpy(), normalized=True)
    theirs = bearing(osm_lines, at)
    diff = np.abs(own - theirs)
    aligned = np.minimum(diff, 180 - diff) <= MATCH_ANGLE
    near = near[aligned]
    tags = pd.DataFrame(index=edges.index, columns=["highway", "lanes"], dtype=object)
    tags.loc[near.index, "highway"] = osm["highway"].to_numpy()[near["index_right"]]
    tags.loc[near.index, "lanes"] = osm["lanes"].to_numpy()[near["index_right"]]
    report = {
        "osm edges": len(osm),
        "segments with a nearby OSM edge": len(aligned),
        "segments matched (same direction)": int(aligned.sum()),
        "highway": tags["highway"]
        .value_counts(dropna=False)
        .rename(index=lambda v: "sin highway" if pd.isna(v) else v)
        .to_dict(),
    }
    return tags, report


def valid_polygons(geometry: gpd.GeoSeries) -> gpd.GeoSeries:
    """Invalid footprints (a self-intersecting fitted strip) made valid, polygonal."""
    bad = ~geometry.is_valid
    if bad.any():
        logger.info("right_of_way: %d invalid polygons made valid", int(bad.sum()))
        fixed = shapely.make_valid(geometry[bad].to_numpy())
        parts = [
            shapely.union_all(
                [
                    p
                    for p in getattr(g, "geoms", [g])
                    if p.geom_type in ("Polygon", "MultiPolygon")
                ]
            )
            for g in fixed
        ]
        geometry = geometry.copy()
        geometry[bad] = parts
    return geometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument(
        "--workdir", type=Path, default=ROOT / ".cache/streets/mexicali_plan_maestro"
    )
    parser.add_argument("--city", default="mexicali", choices=sorted(CITIES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("azure").setLevel(logging.WARNING)
    args.workdir.mkdir(parents=True, exist_ok=True)
    city = CITIES[args.city]
    report: dict = {}
    started = time.monotonic()

    segments = gpd.read_parquet(args.folder / "road_segments.parquet").to_crs(
        city.target_crs
    )
    nodes, edges, intersections = file_network(segments)
    report["red"] = {
        "segments": len(segments),
        "nodes": len(nodes),
        "km": round(float(edges["length"].sum()) / 1000, 1),
    }
    logger.info("Network: %s", report["red"])

    tags, report["osm"] = osm_tags(edges, args.city)
    edges["highway"] = tags["highway"]
    edges["lanes"] = tags["lanes"]
    logger.info("OSM tags: %s", report["osm"])

    h5_nodes = nodes.set_index("id")[["x", "y"]]
    h5_edges = edges[["from", "to", "length"]]
    name = network.h5_name(city.cve_code, h5_nodes, h5_edges)
    network.save_h5(h5_nodes, h5_edges, args.folder / name)
    report["h5"] = {"file": name, "lake_uri": f"{city.streets.output_prefix}/{name}"}
    intersections.to_parquet(args.folder / "intersections.parquet", index=False)
    logger.info("H5: %s", name)

    # The vehicular streets fit between the folder's lots (current and plan), not
    # the cadastre's alone: the plan's streets run between the plan's lots.
    lots = gpd.read_parquet(args.folder / "lots.parquet", columns=["geometry"])
    fit_lots = gpd.GeoSeries(
        shapely.make_valid(lots.geometry.to_crs(city.target_crs).to_numpy()),
        crs=city.target_crs,
    )
    streets.lot_shapes = lambda *_: fit_lots
    table = streets.build(city, nodes, edges, args.workdir)
    table.insert(1, "type", "right_of_way")
    table["geometry"] = valid_polygons(table.geometry)
    table.to_parquet(args.folder / "right_of_way.parquet", index=False)
    report["right_of_way"] = {
        "elements": len(table),
        "fit": table.attrs.get("fit"),
        "footprints": table.attrs.get("footprints"),
        "with streetlights": int(table["streetlights"].notna().sum()),
        "with a bike lane": int(
            table["bands.use"].str.contains("shared_lanes|protected_bike_lane").sum()
        ),
        "with tree_coverage": int(table["tree_coverage"].notna().sum()),
        "geometry": table.geom_type.value_counts().to_dict(),
    }
    report["minutos"] = round((time.monotonic() - started) / 60, 1)
    (args.folder / "resumen_calles.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str)
    )
    logger.info(json.dumps(report, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
