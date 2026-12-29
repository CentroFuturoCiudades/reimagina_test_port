"""A city's streets as ``right_of_way`` elements (urban_fabric.md, *Right of way*),
over its street network (``reimagina_street_network``, ``ingestion/network.py``).

- One element per street of the network: a pair of nodes, whatever the direction,
  keyed ``<lower id>-<higher id>``, around the edge's shape (OSM's way, or the
  straight line between its nodes where the network has none); see the polygons
  below.
- ``sources.street_lighting`` (optional): a file of block faces with a lighting
  answer (its ``column``). A street's ``streetlights`` (0-100) is the share of lit
  faces among the answered ones whose midpoint lies within ``max_distance_m`` of
  it; without one it has no value. Mexicali: INEGI's 2020 housing inventory.
- ``sources.sidewalks`` (optional): the same for ``sidewalks`` (0-100), the share of
  the faces with a sidewalk.
- ``sources.bike_lanes`` (optional): the city's own bike lane lines, matched to a
  street whose midpoint lies within ``max_distance_m`` of one. A protected lane
  (its ``type_column`` in ``protected``) takes a band of its own,
  ``protected_bike_lane``, next to the sidewalk; any other is shared: the street's
  lanes, used by bikes too, so its ``lanes`` band is ``shared_lanes``.
- ``sources.tree_canopy`` (optional): ``tree_coverage`` (0-100), the share of a
  street's polygon (below) under canopy (``ingestion/canopy.py``). A polygon smaller
  than a pixel, or off the raster, gets none.

The traffic lanes are one band, ``lanes``: their total space, not lane by lane.
``bands.use`` and ``bands.share`` are written as JSON lists (Lyra tables have no
list column).

Unrefined (the default), they are a fixed profile. With ``sources.streets.params.
refine``, the vehicular streets (every class but ``pedestrian``) are fitted to the
cadastre's lots (``street_fit``): one right of way per stretch from intersection to
intersection (a dual carriageway is one), its axis centred between the lot fronts and
its bands the measured width's (sidewalk, lanes, median...). The pedestrian ones stay
as above. The fitted streets also change two matches, by their width (``width_m``):

- streetlights and sidewalks: faces within ``max(max_distance_m, width_m / 2 +
  front_tolerance_m)``;
- bike lanes: a street has one if at least ``min_share`` of its axis lies within
  ``max(max_distance_m, width_m / 2)`` of it (protected first), on the side the lane
  is. A shared lane makes that side's ``lanes`` band ``shared_lanes``; a protected
  one takes ``protected_width_m`` (at most half) from it, as a band between it and
  that side's sidewalk.

``width_m``, ``lanes``, ``name`` are used here and not written.

Every street is written as a polygon, lot front to lot front (``footprints``): a
fitted one its axis ± ``width_m / 2`` (``street_fit.footprints``), any other a strip
of its class's default width (``2 × default_half_width_m``; ``residential`` without
``highway``) cut where it overlaps a fitted one. Junctions are cut out and belong to
no street. The axes stay in memory for the matches above.

With ``sources.streets.params.geometry: osm2streets_native`` (no ``refine``; ``build_native``) osm2streets
draws the section as well, over the network's own edges: each street's bands are its
lanes (``lane``, ``bike_lane``, ``parking``, ``sidewalk``, ``median``, one band per
lane, 3 m and 1.5 m as it draws them), ``bands.dir`` says the direction of each, and
``axis``, ``width_m`` and the ``junction`` elements (with their ``kind``) come with
it. The network's ``oneway`` tag shapes the lanes and ``street_geometry.
sidewalk_rules`` keeps complex junctions from filling with sidewalks; a street
osm2streets draws nothing for keeps its class's default strip. The city's bike lanes
still apply: a shared one turns the nearest lane of its side into ``bike_lane``, a
protected one takes ``protected_width_m`` from it as ``protected_bike_lane``. The
sections are not measured against the lots: an intervention changes ``bands.*``, which
share ``width_m``.

``corridor`` (native only; ``corridors``): the streets of one name that meet at a
junction, one after the other, are one corridor (all of Lázaro Cárdenas across
Condesa): each of them has its corridor's ``id`` (``corridor_id``, the same for all
of them) and ``name``, so the app can select the whole of it from any one among the
streets it has loaded.
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
import shapely.ops

from reimagina_test_port.common import lake
from reimagina_test_port.ingestion import (
    canopy,
    divided_roads,
    street_fit,
    street_geometry,
)
from reimagina_test_port.ingestion.cadastral import stable_element_uuid
from reimagina_test_port.ingestion.cities import (
    BikeLanes,
    CityPreset,
    RoadHierarchy,
    Source,
    StreetLighting,
)

logger = logging.getLogger(__name__)

ATTRIBUTES = {
    "bands.use": "json",
    "bands.share": "json",
    "bands.dir": "json",
    "sidewalks": "number",
    "streetlights": "number",
    "major_road": "number",
    "tree_coverage": "number",
    # Only with ``sources.streets.params.geometry: osm2streets_native``.
    "axis": "json",
    "width_m": "number",
    # Only with ``geometry: osm2streets_native``.
    "corridor": "json",
    # Its edges of the street network, so the scenario's network is built from the
    # database (see ``network_attribute``).
    "network": "json",
}
PROFILES = {
    None: (["sidewalk", "lanes", "sidewalk"], [20, 60, 20]),
    "shared_lanes": (["sidewalk", "shared_lanes", "sidewalk"], [20, 60, 20]),
    "protected_bike_lane": (
        ["sidewalk", "protected_bike_lane", "lanes", "sidewalk"],
        [20, 10, 50, 20],
    ),
}


def read(source: Source, workdir: Path, columns: list[str]) -> gpd.GeoDataFrame:
    """A file GDAL reads (``member``: the file inside a .zip; a ``.shp`` comes with its
    sidecar files), from the lake or a local path."""
    path = lake.download_shapefile(source.uri, workdir)
    if source.member:
        path = f"zip://{path}!{source.member}"
    return gpd.read_file(path, columns=columns)


def rows_where(table: gpd.GeoDataFrame, where: Mapping[str, str]) -> gpd.GeoDataFrame:
    """The rows whose columns have the values of ``where``."""
    for column, value in where.items():
        table = table[table[column].astype(str).str.strip() == value]
    return table


def bike_lane_lines(bike: BikeLanes, workdir: Path) -> gpd.GeoDataFrame:
    """The city's bike lane lines (``sources.bike_lanes``), after ``where``."""
    columns = [bike.type_column, *bike.where]
    return rows_where(read(bike.source, workdir / "bike_lanes", columns), bike.where)


def network_streets(
    nodes: pd.DataFrame, edges: pd.DataFrame, crs: str
) -> gpd.GeoSeries:
    """One line per pair of nodes the network joins (both directions are one
    street), in ``crs``, indexed by ``<lower id>-<higher id>``: the edge's
    ``geometry``, or the straight line between its nodes without one."""
    a, b = edges["from"].astype("int64"), edges["to"].astype("int64")
    keep = (
        pd.DataFrame({"lo": np.minimum(a, b), "hi": np.maximum(a, b)})
        .query("lo != hi")
        .drop_duplicates()
    )
    xy = nodes.set_index(nodes["id"].astype("int64"))[["x", "y"]]
    lines = shapely.linestrings(
        np.stack([xy.loc[keep["lo"]].to_numpy(), xy.loc[keep["hi"]].to_numpy()], 1)
    )
    if isinstance(edges, gpd.GeoDataFrame) and edges.crs is not None:
        own = edges.geometry.to_crs(crs).loc[keep.index].to_numpy()
        present = ~(shapely.is_missing(own) | shapely.is_empty(own))
        lines[present] = own[present]
    keys = keep["lo"].astype(str) + "-" + keep["hi"].astype(str)
    return gpd.GeoSeries(lines, index=pd.Index(keys.to_numpy(), name="key"), crs=crs)


def network_attribute(
    keys: pd.Series,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    crs: str,
    road_keys: Mapping[str, Sequence[str]] | None = None,
) -> pd.Series:
    """Each street's edges of the street network, as the ``network`` attribute: JSON
    ``{"edges": [[from, to, length_m], ...], "nodes": [[id, lon, lat], ...]}``.

    ``keys`` are the streets' ``source_record_ref``: ``<lower id>-<higher id>``, or
    ``dual:<a>-<b>|<c>-<d>...`` for a merged divided road (one street, several edges);
    a key shared by several streets has ``#<n>`` after it, which is ignored.
    A fitted street joins several edges and its key names only the first: ``road_keys``
    (``build``'s ``table.attrs["road_keys"]``) has all of them, by the street's key.
    ``length_m`` is the edge's length along the way, as the network measures it, and
    the nodes' coordinates are EPSG:4326 to 1e-7 (a centimetre): the network is built
    again from these (``reimagina_road_network``), whatever the city's CRS."""
    a, b = edges["from"].astype("int64"), edges["to"].astype("int64")
    pairs = pd.DataFrame(
        {
            "lo": np.minimum(a, b).to_numpy(),
            "hi": np.maximum(a, b).to_numpy(),
            "length": edges["distance"].astype("float64").to_numpy(),
        }
    )
    length = pairs.groupby(["lo", "hi"])["length"].min().to_dict()
    ids = nodes["id"].astype("int64").to_numpy()
    lon, lat = pyproj.Transformer.from_crs(crs, 4326, always_xy=True).transform(
        nodes["x"].to_numpy(), nodes["y"].to_numpy()
    )
    at = {
        int(i): [round(float(x), 7), round(float(y), 7)]
        for i, x, y in zip(ids, lon, lat, strict=True)
    }
    out = []
    for key in keys:
        parts = (road_keys or {}).get(key) or (
            key.removeprefix("dual:").split("|") if key.startswith("dual:") else [key]
        )
        street_edges, street_nodes = [], {}
        for part in parts:
            # a key used by several streets carries "#<n>" (street_fit)
            lo, hi = (int(n) for n in part.split("#")[0].split("-"))
            if (lo, hi) not in length or lo not in at or hi not in at:
                continue
            street_edges.append([lo, hi, round(length[lo, hi], 2)])
            street_nodes[lo], street_nodes[hi] = at[lo], at[hi]
        out.append(
            json.dumps(
                {
                    "edges": street_edges,
                    "nodes": [[i, *xy] for i, xy in street_nodes.items()],
                },
                separators=(",", ":"),
            )
            if street_edges
            else None
        )
    return pd.Series(out, index=keys.index, dtype=object)


def streetlights(
    streets: gpd.GeoSeries,
    faces: gpd.GeoDataFrame,
    lighting: StreetLighting,
    widths: np.ndarray | None = None,
) -> pd.Series:
    """Per street: the share (0-100) of the answered faces within
    ``lighting.max_distance_m`` whose ``column`` is in ``lit``. With ``widths`` (a
    fitted street's ``width_m``; NaN for the others), within ``width_m / 2 +
    front_tolerance_m`` if that is farther."""
    faces = rows_where(faces, lighting.where)
    answer = faces[lighting.column].astype(str).str.strip()
    value = answer.map(
        {**dict.fromkeys(lighting.unlit, 0.0), **dict.fromkeys(lighting.lit, 100.0)}
    )
    middles = gpd.GeoDataFrame(
        {"lit": value[value.notna()].to_numpy()},
        geometry=faces[value.notna()]
        .geometry.to_crs(streets.crs)
        .interpolate(0.5, normalized=True)
        .to_numpy(),
        crs=streets.crs,
    )
    reach = np.full(len(streets), lighting.max_distance_m, dtype=float)
    if widths is not None:
        wide = np.asarray(widths, dtype=float) / 2 + lighting.front_tolerance_m
        reach = np.fmax(reach, wide)  # fmax: a NaN width keeps max_distance_m
    near = gpd.GeoDataFrame(
        geometry=shapely.buffer(streets.to_numpy(), reach),
        index=streets.index,
        crs=streets.crs,
    )
    hit = gpd.sjoin(near, middles, predicate="contains")
    return hit.groupby(level=0)["lit"].mean().reindex(streets.index)


def from_block_faces(
    faces: StreetLighting | None,
    streets: gpd.GeoSeries,
    widths: np.ndarray,
    workdir: Path,
) -> pd.Series:
    """``streetlights`` over a city's file of block faces (``sources.street_lighting``
    or ``sources.sidewalks``); no values without one."""
    if faces is None:
        return pd.Series(np.nan, index=streets.index)
    table = read(faces.source, workdir / "block_faces", [faces.column, *faces.where])
    return streetlights(streets, table, faces, widths)


def lane_bands(
    streets: gpd.GeoSeries, lanes: gpd.GeoDataFrame, bike: BikeLanes
) -> pd.Series:
    """Per street: ``shared_lanes``, ``protected_bike_lane`` or None, by the nearest
    lane within ``bike.max_distance_m`` of its midpoint."""
    if streets.empty or lanes.empty:
        return pd.Series(None, index=streets.index, dtype=object)
    middle = streets.interpolate(0.5, normalized=True)
    near = gpd.sjoin_nearest(
        gpd.GeoDataFrame(geometry=middle),
        lanes[[bike.type_column, "geometry"]].to_crs(streets.crs),
        how="left",
        max_distance=bike.max_distance_m,
    )
    near = near[~near.index.duplicated()]
    kind = np.where(
        near[bike.type_column].isin(bike.protected),
        "protected_bike_lane",
        "shared_lanes",
    )
    return pd.Series(kind, index=near.index).where(near["index_right"].notna())


def major_roads(
    streets: gpd.GeoSeries,
    classes: pd.Series,
    major_osm: tuple[str, ...],
    hierarchy: RoadHierarchy | None = None,
    lines: gpd.GeoDataFrame | None = None,
) -> pd.Series:
    """Per street: 1.0 if it is a major road, else 0.0, by one source alone.

    With the city's road hierarchy (``hierarchy`` and its ``lines``): a street is
    major if the nearest line within ``hierarchy.max_distance_m`` of its midpoint
    has a class in ``hierarchy.major``; a street with no line near is not. Without
    it: a street is major if its OpenStreetMap ``classes`` (``street_fit``'s, by
    street key) is in ``major_osm``."""
    if hierarchy is None or lines is None:
        by_osm = classes.reindex(streets.index).isin(major_osm).to_numpy()
        return pd.Series(by_osm.astype("float64"), index=streets.index)
    if streets.empty or lines.empty:
        return pd.Series(0.0, index=streets.index)
    middle = streets.interpolate(0.5, normalized=True)
    near = gpd.sjoin_nearest(
        gpd.GeoDataFrame(geometry=middle),
        lines[[hierarchy.type_column, "geometry"]].to_crs(streets.crs),
        how="left",
        max_distance=hierarchy.max_distance_m,
    )
    near = near[~near.index.duplicated()].reindex(streets.index)
    by_city = near[hierarchy.type_column].isin(hierarchy.major).to_numpy()
    return pd.Series(by_city.astype("float64"), index=streets.index)


def major_roads_of(
    city: CityPreset, streets: gpd.GeoSeries, classes: pd.Series, workdir: Path
) -> pd.Series:
    """``major_roads`` by the city's ``sources.road_hierarchy`` if it has one, else by
    OpenStreetMap's ``sources.streets.params.major_osm``."""
    hierarchy = city.road_hierarchy
    lines = (
        None
        if hierarchy is None
        else read(hierarchy.source, workdir / "road_hierarchy", [hierarchy.type_column])
    )
    major_osm = city.streets.major_osm if city.streets is not None else ()  # ty: ignore
    return major_roads(streets, classes, major_osm, hierarchy, lines)


def roads_from_network(
    nodes: pd.DataFrame, edges: pd.DataFrame, crs: str, *, vehicular: bool = True
) -> gpd.GeoDataFrame:
    """The vehicular streets of the network as ``street_fit``'s roads
    (``street_fit.ROAD_COLUMNS``) in ``crs``: one per pair of nodes (the network
    holds each way both ways), keyed ``<lower id>-<higher id>`` as ``network_streets``.

    Vehicular: every class but ``pedestrian`` (with ``vehicular=False``, those too). An edge without ``highway`` (the
    network's own, from merged streets) is ``residential``; a tag ``street_fit`` does
    not know (``track``...) is not vehicular. Each line starts at its ``from_node``.
    """
    a, b = edges["from"].astype("int64"), edges["to"].astype("int64")
    pairs = (
        pd.DataFrame({"lo": np.minimum(a, b), "hi": np.maximum(a, b)})
        .query("lo != hi")
        .drop_duplicates()
    )
    own = edges.loc[pairs.index]

    def tag(name: str) -> pd.Series:
        if name in own:
            return own[name]
        return pd.Series(None, index=own.index, dtype=object)

    highway = tag("highway")
    road_type = highway.map(street_fit.ROAD_CLASS_BY_HIGHWAY).where(
        highway.notna(), "residential"
    )
    keep = road_type.notna()
    if vehicular:
        keep &= road_type != "pedestrian"
    keep = keep.to_numpy()
    pairs, own, road_type = pairs[keep], own[keep], road_type[keep]
    if pairs.empty:
        return gpd.GeoDataFrame(
            {column: [] for column in [*street_fit.ROAD_COLUMNS, "oneway"]},
            geometry=[],
            crs=crs,
        )
    xy = nodes.set_index(nodes["id"].astype("int64"))[["x", "y"]]
    lo_xy, hi_xy = xy.loc[pairs["lo"]].to_numpy(), xy.loc[pairs["hi"]].to_numpy()
    lines = shapely.linestrings(np.stack([lo_xy, hi_xy], 1))
    if isinstance(edges, gpd.GeoDataFrame) and edges.crs is not None:
        shapes = edges.geometry.to_crs(crs).loc[pairs.index].to_numpy()
        present = ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))
        lines[present] = shapes[present]
    # Starts where its geometry does: at the lower node, unless nearer the higher.
    start = shapely.get_point(lines, 0)
    flipped = shapely.distance(start, shapely.points(hi_xy)) < shapely.distance(
        start, shapely.points(lo_xy)
    )
    lanes_tagged = tag("lanes").map(_lanes)
    names = tag("name")
    keys = pairs["lo"].astype(str) + "-" + pairs["hi"].astype(str)
    return gpd.GeoDataFrame(
        {
            "road_key": keys.to_numpy(),
            "from_node": np.where(flipped, pairs["hi"], pairs["lo"]),
            "to_node": np.where(flipped, pairs["lo"], pairs["hi"]),
            "road_type": road_type.to_numpy(),
            "name": names.where(names.notna(), None).to_numpy(),
            "lanes": [
                int(t) if pd.notna(t) else street_fit.DEFAULT_LANES[c]
                for t, c in zip(lanes_tagged, road_type, strict=True)
            ],
            "lanes_tagged": lanes_tagged.notna().to_numpy(),
            "lane_width_m": road_type.map(street_fit.LANE_WIDTH_M).to_numpy(),
            # osmnx's tag; the line is already in the sense of travel (the network
            # keeps a one-way street's edge as drawn).
            "oneway": tag("oneway")
            .astype("string")
            .str.lower()
            .isin(["true", "yes", "1"])
            .to_numpy(dtype=bool),
        },
        geometry=shapely.force_2d(lines),
        crs=crs,
    )


def _lanes(value: object) -> float:
    """OSM's ``lanes`` tag as a number; NaN when missing or not one."""
    try:
        return float(int(float(str(value))))
    except ValueError:
        return np.nan


def lot_shapes(city: CityPreset, workdir: Path) -> gpd.GeoSeries:
    """The cadastre's lots, geometry only, valid, in ``city.target_crs``: what the
    vehicular streets are fitted between."""
    path = lake.download_shapefile(city.lots_uri, workdir / "lots")
    lots = gpd.read_file(path, engine="pyogrio", columns=[]).to_crs(city.target_crs)
    return gpd.GeoSeries(
        shapely.make_valid(lots.geometry.to_numpy()), crs=city.target_crs
    )


def refined_lane_bands(
    axes: gpd.GeoSeries, widths: np.ndarray, lanes: gpd.GeoDataFrame, bike: BikeLanes
) -> pd.DataFrame:
    """Per fitted street (``axes``, in metres, and their ``width_m``): its bike lane
    (``kind``: ``protected_bike_lane``, ``shared_lanes`` or None) and its ``side``
    (``left`` or ``right`` of the axis, walking from its first vertex). It has one if
    at least ``bike.min_share`` of its axis lies within ``max(max_distance_m,
    width_m / 2)`` of the lanes of that kind; protected first."""
    out = pd.DataFrame({"kind": None, "side": None}, index=axes.index, dtype=object)
    if lanes.empty or axes.empty:
        return out
    lines = lanes[[bike.type_column, "geometry"]].to_crs(axes.crs)
    lines = lines[lines.geometry.notna() & ~lines.geometry.is_empty]
    geoms = lines.geometry.to_numpy()
    protected = lines[bike.type_column].isin(bike.protected).to_numpy()
    axis = axes.to_numpy()
    reach = np.maximum(bike.max_distance_m, np.asarray(widths, dtype=float) / 2)
    street, lane = shapely.STRtree(geoms).query(
        shapely.buffer(axis, reach), predicate="intersects"
    )
    for i in np.unique(street):
        near = lane[street == i]
        for kind, of_kind in (
            ("protected_bike_lane", protected[near]),
            ("shared_lanes", ~protected[near]),
        ):
            if not of_kind.any():
                continue
            ways = shapely.union_all(geoms[near[of_kind]])
            covered = axis[i].intersection(ways.buffer(reach[i]))
            if covered.length >= bike.min_share * axis[i].length:
                out.iloc[i] = [kind, side_of(axis[i], covered, ways)]
                break
    return out


def side_of(
    axis: shapely.LineString, covered: shapely.Geometry, ways: shapely.Geometry
) -> str:
    """``left`` or ``right``: where ``ways`` are from ``axis``, at the middle of its
    longest ``covered`` stretch (the sign of the cross product of the axis's
    direction and the vector to the nearest way). A way along the axis: right."""
    piece = max(shapely.get_parts(covered), key=lambda g: g.length)
    at = axis.project(piece.interpolate(0.5, normalized=True))
    a = axis.interpolate(max(at - 1, 0))
    b = axis.interpolate(min(at + 1, axis.length))
    middle = axis.interpolate(at)
    _, way = shapely.ops.nearest_points(middle, ways)
    cross = (b.x - a.x) * (way.y - middle.y) - (b.y - a.y) * (way.x - middle.x)
    return "left" if cross > 1e-9 else "right"


def with_bike_lane(
    use: list[str],
    share: list[float],
    kind: str | None,
    side: str | None,
    width_m: float,
    protected_width_m: float,
) -> tuple[list[str], list[float]]:
    """A fitted street's bands with its bike lane on ``side``: that side's ``lanes``
    band is ``shared_lanes``, or gives ``protected_width_m`` (at most half of it) to
    a ``protected_bike_lane`` between it and its sidewalk. Bands left to right; the
    shares still sum 100."""
    use, share = list(use), list(share)
    if not isinstance(kind, str) or "lanes" not in use:  # None, or pandas' NaN
        return use, share
    at = (
        use.index("lanes")
        if side == "left"
        else len(use) - 1 - use[::-1].index("lanes")
    )
    if kind == "shared_lanes":
        use[at] = "shared_lanes"
        return use, share
    wanted = 100 * protected_width_m / width_m if width_m > 0 else share[at]
    lane = round(min(wanted, share[at] / 2), 2)
    share[at] = round(share[at] - lane, 2)
    where = at if side == "left" else at + 1
    use.insert(where, "protected_bike_lane")
    share.insert(where, lane)
    return use, share


def classes_of(edges: pd.DataFrame, keys: pd.Index) -> pd.Series:
    """Per street key (``<lower id>-<higher id>``): its ``street_fit`` class, by OSM's
    ``highway``; ``residential`` without one, None if ``street_fit`` doesn't know it."""
    a, b = edges["from"].astype("int64"), edges["to"].astype("int64")
    key = np.minimum(a, b).astype(str) + "-" + np.maximum(a, b).astype(str)
    highway = (
        edges["highway"]
        if "highway" in edges
        else pd.Series(None, index=edges.index, dtype=object)
    )
    kind = highway.map(street_fit.ROAD_CLASS_BY_HIGHWAY).where(
        highway.notna(), "residential"
    )
    by_key = pd.Series(kind.to_numpy(), index=key.to_numpy())
    by_key = by_key[~by_key.index.duplicated()]
    return by_key.reindex(keys)


def footprints(
    streets: gpd.GeoSeries,
    classes: pd.Series,
    fitted: gpd.GeoDataFrame | None,
    roads: gpd.GeoDataFrame | None,
    params: dict,
    nodes: pd.DataFrame | None = None,
) -> tuple[gpd.GeoSeries, dict]:
    """Every street (``streets``: the fitted axes first, then the network's lines) as
    a polygon, and how many were left ``inside`` a junction or ``simplified``.

    The fitted ones: ``street_fit.footprints``. The rest: a strip of their class's
    default width, trimmed at their ends as those are (``street_fit.cut_junctions``;
    ``nodes`` places the nodes), then cut where they overlap a fitted one (a strip
    left with nothing keeps its own)."""
    p = street_fit.params_of(params)
    n = 0 if fitted is None else len(fitted)
    shapes: list = []
    taken = shapely.Polygon()
    inside, simplified = 0, 0
    if n:
        own = street_fit.footprints(fitted, roads, params)
        shapes += list(own)
        taken = shapely.union_all(own.to_numpy())
        inside += len(own.attrs["inside"])
        simplified += len(own.attrs["simplified"])
    rest = streets.iloc[n:]
    if len(rest):
        widths = [
            2 * street_fit.half_width(kind if isinstance(kind, str) else "", p)
            for kind in classes.reindex(rest.index)
        ]
        members = [set(key.split("-")) for key in rest.index]
        if nodes is not None:
            xy = {
                str(i): (x, y)
                for i, x, y in zip(nodes["id"], nodes["x"], nodes["y"], strict=True)
            }
        else:
            xy = {}
        axes = list(rest)
        ends = street_fit.end_nodes(axes, members, xy)
        out = street_fit.cut_junctions(axes, widths, members, ends)
        inside += len(out["inside"])
        simplified += len(out["simplified"])
        for shape in out["shapes"]:
            cut = (
                street_fit.largest(shape.difference(taken))
                if not taken.is_empty
                else shape
            )
            shapes.append(cut if not cut.is_empty else shape)
    polygons = gpd.GeoSeries(shapes, index=streets.index, crs=streets.crs)
    return polygons, {"inside": inside, "simplified": simplified}


def fit_streets(
    city: CityPreset,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    workdir: Path,
    roads: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """The network's vehicular streets (``roads``, from ``roads_from_network`` unless
    given) as rights of way (``street_fit.fit``), indexed by their key, in
    ``city.target_crs``."""
    if roads is None:
        roads = roads_from_network(nodes, edges, city.target_crs)
    if roads.empty:
        return street_fit.empty(city.target_crs).set_index("key")
    fitted = street_fit.fit(
        roads,
        lot_shapes(city, workdir),
        dict(city.streets.fit),  # ty: ignore
    )
    lost = set(roads["road_key"]) - {k for keys in fitted["road_keys"] for k in keys}
    if lost:
        logger.warning("Streets: %d vehicular edges are in no right of way", len(lost))
    return fitted.set_index("key")


def build(
    city: CityPreset, nodes: pd.DataFrame, edges: pd.DataFrame, workdir: Path
) -> gpd.GeoDataFrame:
    """The city's ``right_of_way`` elements over its network's ``nodes`` and
    ``edges`` (in its metric CRS), EPSG:4326.

    With ``city.streets.refine``, the vehicular streets are fitted to the lots and
    the rest are as ever (see the module's docstring); ``table.attrs["fit"]`` says
    how many of each."""
    if city.streets is not None and city.streets.geometry == "osm2streets_native":  # ty: ignore
        return build_native(city, nodes, edges, workdir)
    streets = network_streets(nodes, edges, city.target_crs)
    classes = classes_of(edges, streets.index)
    fitted, roads = None, None
    params = dict(city.streets.fit) if city.streets is not None else {}  # ty: ignore
    if city.streets is not None and city.streets.refine:
        roads = roads_from_network(nodes, edges, city.target_crs)
        fitted = fit_streets(city, nodes, edges, workdir, roads)
        streets = streets.drop(
            [k for keys in fitted["road_keys"] for k in keys], errors="ignore"
        )
        streets = pd.concat([fitted.geometry, streets])
        streets = gpd.GeoSeries(streets, crs=city.target_crs)
    widths = np.full(len(streets), np.nan)
    if fitted is not None:
        widths[: len(fitted)] = fitted["width_m"].to_numpy(dtype=float)
    lit = from_block_faces(city.street_lighting, streets, widths, workdir)
    walks = from_block_faces(city.sidewalks, streets, widths, workdir)
    # A fitted street takes its highest class of the roads it joins.
    street_classes = classes
    if fitted is not None:
        street_classes = pd.concat(
            [
                pd.Series(
                    [
                        max(
                            classes.reindex(keys).dropna(),
                            key=lambda k: (
                                street_fit.RANK.index(k) if k in street_fit.RANK else 0
                            ),
                            default=None,
                        )
                        for keys in fitted["road_keys"]
                    ],
                    index=fitted.index,
                    dtype=object,
                ),
                classes,
            ]
        )
        street_classes = street_classes[~street_classes.index.duplicated()]
    major = major_roads_of(city, streets, street_classes, workdir)
    lanes = pd.Series(None, index=streets.index, dtype=object)
    sides = pd.Series(None, index=streets.index, dtype=object)
    if (bike := city.bike_lanes) is not None:
        lines = bike_lane_lines(bike, workdir)
        n = 0 if fitted is None else len(fitted)
        if n:
            found = refined_lane_bands(streets.iloc[:n], widths[:n], lines, bike)
            lanes.iloc[:n], sides.iloc[:n] = found["kind"], found["side"]
        rest = streets.iloc[n:]
        lanes.iloc[n:] = lane_bands(rest, lines, bike).reindex(rest.index).to_numpy()
    n = 0 if fitted is None else len(fitted)
    protected_width = bike.protected_width_m if bike is not None else 0.0
    bands = (
        [
            with_bike_lane(use, share, kind, side, width, protected_width)
            for use, share, kind, side, width in zip(
                fitted["bands.use"],
                fitted["bands.share"],
                lanes.iloc[:n],
                sides.iloc[:n],
                widths[:n],
                strict=True,
            )
        ]
        if n
        else []
    )
    bands += [PROFILES[None if pd.isna(lane) else lane] for lane in lanes.iloc[n:]]
    frame = pd.DataFrame(
        {
            "id": [
                stable_element_uuid(city.key, "right_of_way", k) for k in streets.index
            ],
            "parent_id": None,
            "source_record_ref": streets.index.to_numpy(),
            "bands.use": [json.dumps(use) for use, _ in bands],
            "bands.share": [json.dumps(share) for _, share in bands],
            "bands.dir": None,
            "sidewalks": walks.to_numpy(),
            "streetlights": lit.to_numpy(),
            "major_road": major.to_numpy(),
        }
    )
    polygons, report = footprints(
        streets,
        classes,
        None if fitted is None else fitted.reset_index(),
        roads,
        params,
        nodes,
    )
    # No axis, width or corridor, and no junctions (only ``osm2streets_native`` has
    # them): the columns of the declaration, empty (the writer leaves them out).
    frame["axis"] = None
    frame["width_m"] = np.nan
    frame["corridor"] = None
    junctions = None
    # Over the polygons: the axes have no area. Same index as ``streets``.
    frame["tree_coverage"] = (
        canopy.tree_coverage(polygons, city.tree_canopy, workdir).to_numpy()
        if city.tree_canopy is not None
        else np.nan
    )
    # As the declaration: axis, width_m and corridor last.
    last = ["axis", "width_m", "corridor"]
    frame = frame[[*frame.columns.drop(last), *last]]
    table = gpd.GeoDataFrame(frame, geometry=in_4326(polygons), crs=4326)
    table.attrs["footprints"] = report
    table.attrs["junctions"] = junctions
    # The edges of each fitted street (``network_attribute``).
    table.attrs["road_keys"] = (
        {} if fitted is None else {k: list(v) for k, v in fitted["road_keys"].items()}
    )
    table.attrs["fit"] = {
        "fitted": n,
        "both_sides": 0
        if fitted is None
        else int((fitted["measured_sides"] == 2).sum()),
        "unfitted": len(streets) - n,
    }
    return table


def in_4326(polygons: gpd.GeoSeries) -> np.ndarray:
    """``polygons`` in EPSG:4326, 2D and valid (reprojecting may leave one slightly
    invalid)."""
    shapes = shapely.force_2d(polygons.to_crs(4326).to_numpy())
    bad = ~shapely.is_valid(shapes)
    shapes[bad] = [street_geometry.areas_only(g) for g in shapes[bad]]
    return shapes


def junction_table(
    city: CityPreset, junctions: gpd.GeoDataFrame, streets: set[str]
) -> gpd.GeoDataFrame:
    """``junction`` elements (EPSG:4326) from ``street_geometry``'s junctions: keyed
    by their network nodes (``source_record_ref``), ``arms`` the ids of the
    ``right_of_way`` elements meeting there (those among ``streets``), as JSON."""
    keys = junctions["key"].astype(str).to_numpy() if len(junctions) else []
    return gpd.GeoDataFrame(
        {
            "id": [stable_element_uuid(city.key, "junction", k) for k in keys],
            "parent_id": None,
            "source_record_ref": list(keys),
            "arms": [
                json.dumps(
                    [
                        stable_element_uuid(city.key, "right_of_way", a)
                        for a in arms
                        if a in streets
                    ]
                )
                for arms in junctions["arms"]
            ],
            "kind": list(junctions["kind"]) if "kind" in junctions else None,
        },
        geometry=in_4326(junctions.geometry) if len(junctions) else [],
        crs=4326,
    )


def corridor_id(city: str, members: list[str]) -> str:
    """A corridor's id: short (every street carries it), the same while its streets
    are."""
    text = city + ":" + "|".join(sorted(members))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


CORRIDOR_BRIDGE_M = 30.0  # a street without a name this short doesn't end a corridor


def streets_at_nodes(roads: gpd.GeoDataFrame, keys: pd.Index) -> list[list[str]]:
    """The streets (among ``keys``; a merged divided road for its carriageways) at
    each of the network's nodes, a street without a name shorter than
    ``CORRIDOR_BRIDGE_M`` taken as a node (a link inside a crossing)."""
    owner = {
        part: key
        for key in keys
        if key.startswith("dual:")
        for part in key.removeprefix("dual:").split("|")
    }
    known = set(keys)
    up: dict[int, int] = {}

    def node(x: int) -> int:
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    names = roads["name"] if "name" in roads else pd.Series(None, index=roads.index)
    short = (names.isna() & (roads.geometry.length < CORRIDOR_BRIDGE_M)).to_numpy()
    ends = list(zip(roads["from_node"].astype(int), roads["to_node"].astype(int)))
    for (a, b), bridge in zip(ends, short, strict=True):
        if bridge:
            up[node(a)] = node(b)
    at: dict[int, set[str]] = {}
    for key, (a, b) in zip(roads["road_key"], ends, strict=True):
        street = owner.get(key, key)
        if street in known:
            at.setdefault(node(a), set()).add(street)
            at.setdefault(node(b), set()).add(street)
    return [sorted(v) for v in at.values() if len(v) > 1]


def corridors(
    keys: list[str], names: dict[str, str | None], arms: list[list[str]]
) -> dict[str, tuple[str, list[str]]]:
    """Per street of a corridor: its name (the most common spelling) and its
    streets' keys. A corridor is two or more streets of one name (compared as
    ``divided_roads.street_name``) that meet where ``arms`` say (the streets at each
    node). A merged divided road's (``dual:``) name is its carriageways'. Streets
    without a name, or with one that names nothing (``Calle``, ``X``), are in none."""
    own: dict[str, str | None] = {}
    for key in keys:
        parts = (
            key.removeprefix("dual:").split("|") if key.startswith("dual:") else [key]
        )
        found = Counter(n for n in (names.get(k) for k in parts) if n)
        own[key] = found.most_common(1)[0][0] if found else None
    norm = {k: divided_roads.street_name(n) for k, n in own.items()}
    for k, n in norm.items():
        if n is not None and (len(n) < 2 or n in divided_roads.STREET_WORDS):
            norm[k] = None
    up = {k: k for k in keys}

    def root(x: str) -> str:
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for at in arms:
        by_name: dict[str, str] = {}
        for k in at:
            if k not in up or not norm[k]:
                continue
            first = by_name.setdefault(norm[k], k)
            up[root(k)] = root(first)
    groups: dict[str, list[str]] = {}
    for k in keys:
        if norm[k]:
            groups.setdefault(root(k), []).append(k)
    out = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        name = Counter(own[k] for k in members).most_common(1)[0][0]
        for k in members:
            out[k] = (name, sorted(members))
    return out


def empty_junctions() -> gpd.GeoDataFrame:
    """No junctions: a city whose streets osm2streets doesn't draw."""
    return gpd.GeoDataFrame(
        {"id": [], "parent_id": [], "source_record_ref": [], "arms": [], "kind": []},
        geometry=[],
        crs=4326,
    )


def native_bike_lane(
    use: list[str],
    share: list[float],
    direction: list[str],
    kind: str | None,
    side: str | None,
    width_m: float,
    protected_width_m: float,
) -> tuple[list[str], list[float], list[str]]:
    """A street's bands (left to right) with its bike lane on ``side`` (left or right
    of its axis): the outermost ``lane`` of that side becomes ``bike_lane`` (a shared
    lane), or gives ``protected_width_m`` (at most half of it) to a
    ``protected_bike_lane`` between it and the sidewalk. The shares still sum 100."""
    use, share, direction = list(use), list(share), list(direction)
    if not isinstance(kind, str) or "lane" not in use:  # None, or pandas' NaN
        return use, share, direction
    at = use.index("lane") if side == "left" else len(use) - 1 - use[::-1].index("lane")
    if kind == "shared_lanes":
        use[at] = "bike_lane"
        return use, share, direction
    wanted = 100 * protected_width_m / width_m if width_m > 0 else share[at]
    lane = round(min(wanted, share[at] / 2), 2)
    share[at] = round(share[at] - lane, 2)
    where = at if side == "left" else at + 1
    use.insert(where, "protected_bike_lane")
    share.insert(where, lane)
    direction.insert(where, "")
    return use, share, direction


def link_keys(edges: pd.DataFrame) -> set[str]:
    """The street keys (``<lower id>-<higher id>``) of OSM's ``*_link`` roads."""
    if "highway" not in edges:
        return set()
    return keys_where(edges, edges["highway"].astype("string").str.endswith("_link"))


def service_keys(edges: pd.DataFrame) -> set[str]:
    """The street keys of OSM's ``service`` roads (parking aisles, private streets)."""
    if "highway" not in edges:
        return set()
    return keys_where(edges, edges["highway"].astype("string") == "service")


def keys_where(edges: pd.DataFrame, which: pd.Series) -> set[str]:
    which = which.fillna(False).to_numpy(bool)
    a = edges["from"].astype("int64")[which]
    b = edges["to"].astype("int64")[which]
    return set(np.minimum(a, b).astype(str) + "-" + np.maximum(a, b).astype(str))


def merge_divided(
    drawn: street_geometry.NativeStreets,
    roads: gpd.GeoDataFrame,
    edges: pd.DataFrame,
    lots: gpd.GeoSeries | None,
    streets: gpd.GeoSeries,
    classes: pd.Series,
    polygons: gpd.GeoSeries,
) -> tuple[
    street_geometry.NativeStreets, gpd.GeoSeries, pd.Series, gpd.GeoSeries, dict
]:
    """``merge_divided``: each simple divided road's carriageways become one street
    (``divided_roads.merge``), in osm2streets' drawing and in ``streets`` (its axis),
    ``classes`` (its first carriageway's) and ``polygons`` (its contour); and the
    report."""
    result = divided_roads.merge(
        drawn, roads, lots, link_keys(edges), service_keys(edges)
    )
    if not result.members:
        return result.streets, streets, classes, polygons, result.report
    gone = [k for keys in result.members.values() for k in keys]
    new = list(result.members)
    streets = pd.concat(
        [
            streets.drop(gone),
            gpd.GeoSeries(
                [result.streets.axes[k] for k in new],
                index=pd.Index(new, name=streets.index.name),
                crs=streets.crs,
            ),
        ]
    )
    classes = pd.concat(
        [
            classes.drop(gone, errors="ignore"),
            pd.Series(
                [classes.get(keys[0]) for keys in result.members.values()], index=new
            ),
        ]
    )
    polygons = pd.concat(
        [
            polygons.drop(gone),
            gpd.GeoSeries(
                [result.streets.contours[k] for k in new],
                index=pd.Index(new, name=polygons.index.name),
                crs=polygons.crs,
            ),
        ]
    )
    return result.streets, streets, classes, polygons, result.report


def build_native(
    city: CityPreset, nodes: pd.DataFrame, edges: pd.DataFrame, workdir: Path
) -> gpd.GeoDataFrame:
    """``build`` with ``geometry: osm2streets_native`` (see the module's docstring):
    every street of the network, drawn and sectioned by osm2streets."""
    streets = network_streets(nodes, edges, city.target_crs)
    classes = classes_of(edges, streets.index)
    params = dict(city.streets.fit) if city.streets is not None else {}  # ty: ignore
    p = street_fit.params_of(params)
    roads = roads_from_network(nodes, edges, city.target_crs, vehicular=False)
    lots = lot_shapes(city, workdir)
    drawn = street_geometry.build_native(roads, lots)

    # Streets osm2streets draws nothing for (it trims a few short stretches into
    # nothing, and the classes street_fit doesn't know are not roads) keep their
    # class's default strip, axis and bands.
    polygons, report = footprints(streets, classes, None, None, params, nodes)
    if city.streets is not None and city.streets.merge_divided:  # ty: ignore
        drawn, streets, classes, polygons, report["divided"] = merge_divided(
            drawn, roads, edges, lots, streets, classes, polygons
        )
    got = polygons.index.isin(list(drawn.contours))
    polygons = polygons.copy()
    polygons.loc[got] = [drawn.contours[k] for k in polygons.index[got]]
    report["osm2streets"] = int(got.sum())
    report["lost"] = len(polygons) - int(got.sum())
    if report["lost"]:
        logger.warning(
            "Streets: osm2streets drew no polygon for %d (kept their own): %s",
            report["lost"],
            ", ".join(polygons.index[~got][:10]),
        )
    default = np.array(
        [
            2 * street_fit.half_width(kind if isinstance(kind, str) else "", p)
            for kind in classes.reindex(streets.index)
        ]
    )
    widths = np.array([drawn.widths.get(k, w) for k, w in zip(streets.index, default)])
    measured = np.array([k in drawn.widths for k in streets.index])
    axes = gpd.GeoSeries(
        [drawn.axes.get(k, line) for k, line in streets.items()],
        index=streets.index,
        crs=city.target_crs,
    )
    # A street osm2streets drew nothing for: its own lanes and sense (``roads``); 2
    # lanes both ways where it has no road (a merged pair's key, say).
    own = {
        k: (int(n), bool(o))
        for k, n, o in zip(
            roads["road_key"], roads["lanes"], roads["oneway"], strict=True
        )
    }
    bands = [
        drawn.bands[k]
        if k in drawn.bands
        else street_geometry.default_native_bands(*own.get(k, (2, False)))
        for k in streets.index
    ]  # (use, share, dir) left to right

    road_names = (
        {
            k: (None if pd.isna(n) else str(n))
            for k, n in zip(roads["road_key"], roads["name"], strict=True)
        }
        if "name" in roads
        else {}
    )
    along = corridors(
        list(streets.index), road_names, streets_at_nodes(roads, streets.index)
    )
    drawn_widths = np.where(measured, widths, np.nan)
    lit = from_block_faces(city.street_lighting, streets, drawn_widths, workdir)
    walks = from_block_faces(city.sidewalks, streets, drawn_widths, workdir)
    if (bike := city.bike_lanes) is not None:
        lines = bike_lane_lines(bike, workdir)
        found = refined_lane_bands(axes, widths, lines, bike)
        bands = [
            native_bike_lane(
                use, share, direction, kind, side, width, bike.protected_width_m
            )
            for (use, share, direction), kind, side, width in zip(
                bands, found["kind"], found["side"], widths, strict=True
            )
        ]
    frame = pd.DataFrame(
        {
            "id": [
                stable_element_uuid(city.key, "right_of_way", k) for k in streets.index
            ],
            "parent_id": None,
            "source_record_ref": streets.index.to_numpy(),
            "bands.use": [json.dumps(use) for use, _, _ in bands],
            "bands.share": [json.dumps(share) for _, share, _ in bands],
            "bands.dir": [json.dumps(direction) for _, _, direction in bands],
            "sidewalks": walks.to_numpy(),
            "streetlights": lit.to_numpy(),
            "major_road": major_roads_of(city, axes, classes, workdir).to_numpy(),
            "tree_coverage": canopy.tree_coverage(
                polygons, city.tree_canopy, workdir
            ).to_numpy()
            if city.tree_canopy is not None
            else np.nan,
            "axis": [
                json.dumps(shapely.geometry.mapping(g))
                for g in shapely.set_precision(
                    shapely.force_2d(axes.to_crs(4326).to_numpy()), 1e-7
                )
            ],
            "width_m": np.round(widths, 2),
            "corridor": [
                json.dumps(
                    {"id": corridor_id(city.key, along[k][1]), "name": along[k][0]},
                    ensure_ascii=False,
                )
                if k in along
                else None
                for k in streets.index
            ],
        }
    )
    table = gpd.GeoDataFrame(frame, geometry=in_4326(polygons), crs=4326)
    table.attrs["footprints"] = report
    table.attrs["corridors"] = len({tuple(m) for _, m in along.values()})
    table.attrs["junctions"] = junction_table(city, drawn.junctions, set(streets.index))
    table.attrs["fit"] = {"fitted": 0, "both_sides": 0, "unfitted": len(streets)}
    return table
