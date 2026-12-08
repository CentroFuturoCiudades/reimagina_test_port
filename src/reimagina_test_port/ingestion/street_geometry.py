"""Streets and junctions drawn by osm2streets (A/B Street, Apache-2.0), end to end
(``sources.streets.params.geometry: osm2streets_native``).

osm2streets decides each street's section as well as its contour and builds the
polygon of each junction. It runs once, when the baseline is loaded: an intervention
changes how a street's width is shared among its bands, never its contour or its
junctions.

1. ``native_osm``: the network as OSM XML, one way per road (``ref:road_key``), with
   only the tags osm2streets needs (``highway``, ``name``, ``lanes``, ``oneway``, the
   ``sidewalk`` of ``sidewalk_rules``).
2. ``run``: osm2streets (npm ``osm2streets-js``, pinned in ``osm2streets/
   package.json``) in Node (``osm2streets/run.mjs``). The package is found at
   ``$OSM2STREETS_JS``, else ``osm2streets/node_modules/osm2streets-js`` (``npm
   install`` there), else npm's global folder.
3. ``build_native``: per right of way, its contour, axis and bands; per intersection
   where two or more rights of way meet, a junction (its polygon, arms and kind). A
   right of way osm2streets leaves without a polygon is ``lost``.
"""

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

HERE = Path(__file__).parent / "osm2streets"
RUNNER = HERE / "run.mjs"
PACKAGE = "osm2streets-js"
ENV = "OSM2STREETS_JS"
# How long osm2streets may take on a city's network before the job gives up (seconds);
# ``OSM2STREETS_TIMEOUT_S`` overrides it.
TIMEOUT_S = 1800.0

LANE_M = 3.0  # osm2streets' driving lane
HIGHWAY = {"pedestrian": "footway"}
CURB_M = 0.5  # between a median's kerb and the lanes
# Closes the gaps between a street's pieces (a median is ``CURB_M`` off its lanes).
SEAM_M = CURB_M + 0.1


class Osm2StreetsError(RuntimeError):
    """osm2streets could not be found or run."""


# ------------------------------------------------------------------- the engine


def package_dir() -> Path:
    """Where ``osm2streets-js`` is (see the module's docstring)."""
    candidates = []
    if os.environ.get(ENV):
        candidates.append(Path(os.environ[ENV]))
    candidates.append(HERE / "node_modules" / PACKAGE)
    npm = shutil.which("npm")
    if npm:
        root = subprocess.run(
            [npm, "root", "-g"], capture_output=True, text=True, check=False
        ).stdout.strip()
        if root:
            candidates.append(Path(root) / PACKAGE)
    for path in candidates:
        if (path / "osm2streets_js_bg.wasm").exists():
            return path
    msg = (
        f"{PACKAGE} not found (${ENV}, {HERE / 'node_modules'}, npm root -g): "
        f"run `npm install` in {HERE}"
    )
    raise Osm2StreetsError(msg)


def run(osm: str, *, native: bool = False) -> dict:
    """osm2streets on ``osm`` (OSM XML): ``{"plain": GeoJSON, "lanes": GeoJSON}``;
    with ``native``, ``{"plain", "roads", "intersections"}`` (``osm2streets/run.mjs``)."""
    node = shutil.which("node")
    if node is None:
        msg = "node not found: osm2streets runs in Node.js"
        raise Osm2StreetsError(msg)
    timeout = float(os.environ.get("OSM2STREETS_TIMEOUT_S", TIMEOUT_S))
    try:
        done = subprocess.run(
            [node, str(RUNNER), str(package_dir()), *(["native"] if native else [])],
            input=osm,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        msg = f"osm2streets took more than {timeout:.0f} s (OSM2STREETS_TIMEOUT_S)"
        raise Osm2StreetsError(msg) from error
    if done.returncode != 0:
        msg = f"osm2streets failed: {done.stderr.strip()[-2000:]}"
        raise Osm2StreetsError(msg)
    return json.loads(done.stdout)


def available() -> bool:
    """Whether ``run`` can work here (Node and the package)."""
    try:
        package_dir()
    except Osm2StreetsError:
        return False
    return shutil.which("node") is not None


# ------------------------------------------------------------------ the network


@dataclass
class Network:
    """``to_osm``'s answer: the XML and how to read osm2streets' ids back."""

    osm: str
    # OSM way id -> road_key; OSM node id -> the network's node.
    way_keys: dict[int, str] = field(default_factory=dict)
    node_keys: dict[int, object] = field(default_factory=dict)


def areas_only(g: shapely.Geometry) -> shapely.Geometry:
    """The polygons of ``g`` (a Polygon if one, else a MultiPolygon)."""
    # make_valid may answer a collection holding a MultiPolygon: flatten twice.
    parts = [
        p
        for p in shapely.get_parts(shapely.get_parts(shapely.make_valid(g)))
        if p.geom_type == "Polygon" and not p.is_empty
    ]
    if not parts:
        return shapely.Polygon()
    if len(parts) == 1:
        return parts[0]
    return shapely.MultiPolygon(parts)


# ---------------------------------------------------------------------- native
#
# ``build_native`` (``geometry: osm2streets_native``): osm2streets decides each
# street's section as well as its contour. It draws lanes of 3 m and sidewalks of 1.5 m whatever the street is; the
# app lets the user change them. ``build`` above is the hybrid, over ``street_fit``'s
# measured sections.

# osm2streets' lane type -> a ``bands.use`` of the app.
NATIVE_USE = {
    "Sidewalk": "sidewalk",
    "Footway": "sidewalk",
    "SharedUse": "sidewalk",
    "Shoulder": "sidewalk",
    "Driving": "lane",
    "Bus": "lane",
    "SharedLeftTurn": "lane",
    "Construction": "lane",
    "LightRail": "lane",
    "Biking": "bike_lane",
    "Parking": "parking",
    "Buffer": "median",
}
# Sidewalk rules (``sidewalk_rules``): where osm2streets' sidewalks only fill a
# complex junction with polygons on top of each other.
PAIR_M = 30.0  # how far across to look for a carriageway alongside
PARALLEL = 0.85  # |cos| of the angle between two roads alongside each other
MEDIAN_LOTS = 0.15  # less than this of the strip between them in lots: a median
CONNECTOR_M = 50.0  # a one-way road shorter than this between two junctions: a link
LINK_REACH_M = 12.0  # ... if lots cover little within this reach (not a short block)
FIT_TOLERANCE_M = 0.5  # how far osm2streets' plane may be from ours after the fit


@dataclass
class NativeStreets:
    """``build_native``'s answer, in the roads' CRS. Per road key:"""

    contours: dict[str, shapely.Geometry]
    axes: dict[str, shapely.LineString]  # osm2streets' centre line, trimmed
    # (``use``, ``share`` (0-100, summing 100), ``dir`` (fwd / back, "" off the
    # roadway)), left to right.
    bands: dict[str, tuple[list[str], list[float], list[str]]]
    widths: dict[str, float]  # the bands' total, metres
    junctions: gpd.GeoDataFrame  # ``key``, ``arms``, ``kind``, geometry
    lost: list[str] = field(default_factory=list)  # nothing drawn: no entry above
    # The osm2streets intersection (its id) at each network node (``from_node`` /
    # ``to_node``), and every intersection's ``kind`` and polygon
    # (``divided_roads`` reads them).
    node_at: dict[str, int] = field(default_factory=dict)
    intersections: dict[int, tuple[str, shapely.Geometry]] = field(default_factory=dict)


def sidewalk_rules(
    roads: gpd.GeoDataFrame, lots: gpd.GeoSeries | None
) -> list[str | None]:
    """Per road, the ``sidewalk`` tag osm2streets gets (None: it infers one), so that
    complex junctions don't fill with sidewalks:

    - no sidewalk on a side facing another carriageway alongside (within ``PAIR_M``,
      parallel) with almost no lots between them: a median;
    - none on a one-way road shorter than ``CONNECTOR_M`` between two junctions with
      almost no lots within ``LINK_REACH_M`` (a link or slip lane, not a short block).

    Without ``lots`` there are no rules."""
    if lots is None or roads.empty:
        return [None] * len(roads)
    lots_a = shapely.make_valid(lots.to_numpy())
    lot_tree = shapely.STRtree(lots_a)
    vehicular = (roads["road_type"] != "pedestrian").to_numpy()
    lines = roads.geometry.to_numpy()
    tree = shapely.STRtree(lines)
    degree = pd.concat([roads["from_node"], roads["to_node"]]).value_counts()
    oneway = (
        roads["oneway"].to_numpy(bool)
        if "oneway" in roads
        else np.zeros(len(roads), bool)
    )

    def lot_length(strip) -> float:
        hit = lot_tree.query(strip)
        if not len(hit):
            return 0.0
        return float(shapely.length(shapely.intersection(strip, lots_a[hit])).sum())

    def lot_share_of_area(area) -> float:
        hit = lot_tree.query(area)
        if not len(hit):
            return 0.0
        return float(
            shapely.area(shapely.intersection(area, lots_a[hit])).sum() / area.area
        )

    out: list[str | None] = []
    for i, (g, from_node, to_node) in enumerate(
        zip(lines, roads["from_node"], roads["to_node"], strict=True)
    ):
        if not vehicular[i] or g.length <= 0:
            out.append(None)
            continue
        if (
            oneway[i]
            and g.length < CONNECTOR_M
            and degree.get(from_node, 0) >= 3
            and degree.get(to_node, 0) >= 3
            and lot_share_of_area(g.buffer(LINK_REACH_M)) < MEDIAN_LOTS
        ):
            out.append("no")
            continue
        votes = {1: 0, -1: 0}
        for t in (0.25, 0.5, 0.75):
            p = g.interpolate(t, normalized=True)
            a = g.interpolate(max(t - 0.05, 0), normalized=True)
            b = g.interpolate(min(t + 0.05, 1), normalized=True)
            d = np.array([b.x - a.x, b.y - a.y])
            d /= np.linalg.norm(d) + 1e-9
            for side in (1, -1):
                n = np.array([-d[1], d[0]]) * side
                ray = shapely.LineString(
                    [(p.x, p.y), (p.x + n[0] * PAIR_M, p.y + n[1] * PAIR_M)]
                )
                best = None
                for j in tree.query(ray):
                    if j == i or not vehicular[j]:
                        continue
                    hit = ray.intersection(lines[j])
                    if hit.is_empty:
                        continue
                    other = lines[j]
                    at = other.project(hit.centroid)
                    q0 = other.interpolate(max(at - 2, 0))
                    q1 = other.interpolate(min(at + 2, other.length))
                    e = np.array([q1.x - q0.x, q1.y - q0.y])
                    if abs(d @ e) / (np.linalg.norm(e) + 1e-9) < PARALLEL:
                        continue
                    dist = p.distance(hit)
                    if best is None or dist < best:
                        best = dist
                if best is None or best < 1:
                    continue
                strip = shapely.LineString(
                    [(p.x, p.y), (p.x + n[0] * best, p.y + n[1] * best)]
                )
                if lot_length(strip) / best < MEDIAN_LOTS:
                    votes[side] += 1
        left, right = votes[1] < 2, votes[-1] < 2
        out.append(
            None if left and right else "left" if left else "right" if right else "no"
        )
    return out


def native_osm(
    roads: gpd.GeoDataFrame, rules: list[str | None] | None = None
) -> Network:
    """``roads`` (``streets.roads_from_network(vehicular=False)``, in a metric CRS,
    each line in its sense of travel) as OSM XML with only ``highway``, ``name``,
    ``lanes`` (when OSM tags them), ``oneway`` and the ``sidewalk`` of ``rules``:
    osm2streets decides the rest."""
    to_ll = Transformer.from_crs(roads.crs, 4326, always_xy=True)
    ids: dict = {}
    nodes: list[str] = []
    out = Network(osm="")

    def node(key, x, y) -> int:
        if key not in ids:
            ids[key] = len(ids) + 1
            lon, lat = to_ll.transform(x, y)
            nodes.append(f'<node id="{ids[key]}" lat="{lat:.8f}" lon="{lon:.8f}"/>')
            if key[0] == "n":
                out.node_keys[ids[key]] = key[1]
        return ids[key]

    oneway = (
        roads["oneway"].to_numpy(bool)
        if "oneway" in roads
        else np.zeros(len(roads), bool)
    )
    ways = []
    for w, r in enumerate(roads.itertuples(index=False), 1):
        xy = shapely.get_coordinates(r.geometry)
        refs = [node(("n", r.from_node), *xy[0])]
        refs += [node(("v", w, i), *c) for i, c in enumerate(xy[1:-1])]
        refs.append(node(("n", r.to_node), *xy[-1]))
        tags = {"highway": HIGHWAY.get(r.road_type, r.road_type)}
        if isinstance(r.name, str) and r.name:
            tags["name"] = r.name
        if r.lanes_tagged and r.lanes and r.lanes > 0:
            tags["lanes"] = str(int(r.lanes))
        if oneway[w - 1]:
            tags["oneway"] = "yes"
        if rules is not None and isinstance(rules[w - 1], str):
            tags["sidewalk"] = rules[w - 1]
        tags["ref:road_key"] = r.road_key
        out.way_keys[w] = r.road_key
        ways.append(
            f'<way id="{w}">'
            + "".join(f'<nd ref="{n}"/>' for n in refs)
            + "".join(
                f"<tag k={quoteattr(k)} v={quoteattr(str(v))}/>"
                for k, v in tags.items()
            )
            + "</way>"
        )
    w, s, e, n = roads.to_crs(4326).total_bounds
    out.osm = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="reimagina">'
        f'<bounds minlat="{s:.7f}" minlon="{w:.7f}" maxlat="{n:.7f}" maxlon="{e:.7f}"/>'
        + "".join(nodes)
        + "".join(ways)
        + "</osm>"
    )
    return out


def place_in_crs(answer_roads: list[dict], network: Network, roads: gpd.GeoDataFrame):
    """A function taking points in osm2streets' plane to the roads' CRS.

    osm2streets lays lon/lat on its plane linearly (an equirectangular projection
    around its bounds), so the plane is fitted to lon/lat by least squares over the
    reference line of each road (the same points as the way's) and then taken to the
    CRS exactly: no error grows with the extent. The fit is checked in metres."""
    line_of = dict(zip(roads["road_key"], roads.geometry, strict=True))
    to_ll = Transformer.from_crs(roads.crs, 4326, always_xy=True)
    back = Transformer.from_crs(4326, roads.crs, always_xy=True)
    src, dst, metric = [], [], []
    for r in answer_roads:
        ids = r["osm_ids"]
        if len(ids) != 1 or ids[0] not in network.way_keys:
            continue
        line = line_of[network.way_keys[ids[0]]]
        if len(r["reference"]) != len(line.coords):
            continue
        xy = np.array(line.coords)
        src += r["reference"]
        dst += list(zip(*to_ll.transform(xy[:, 0], xy[:, 1]), strict=True))
        metric += list(map(tuple, xy))
    if len(src) < 3:
        msg = "osm2streets' plane could not be fitted: no road came back whole"
        raise Osm2StreetsError(msg)
    a = np.c_[np.array(src), np.ones(len(src))]
    m = np.linalg.lstsq(a, np.array(dst), rcond=None)[0]

    def place(points) -> np.ndarray:
        p = np.asarray(points, dtype=float)
        ll = np.c_[p, np.ones(len(p))] @ m
        x, y = back.transform(ll[:, 0], ll[:, 1])
        return np.c_[x, y]

    error = float(np.abs(place(src) - np.array(metric)).max())
    if error > FIT_TOLERANCE_M:
        msg = f"osm2streets' plane fits ours only to {error:.2f} m"
        raise Osm2StreetsError(msg)
    return place


def native_bands(lanes: list[dict]) -> tuple[list[str], list[float], list[str], float]:
    """One road's lanes (osm2streets, left to right) as ``bands.use``, ``bands.share``
    (0-100, summing 100), ``bands.dir`` (``fwd`` / ``back`` for a lane or bike lane,
    empty for the rest) and the total width in metres."""
    width = sum(lane["width"] for lane in lanes)
    use = [NATIVE_USE.get(lane["lt"], "lane") for lane in lanes]
    share = [round(100 * lane["width"] / width, 2) for lane in lanes]
    share[-1] = round(share[-1] + 100 - sum(share), 2)
    # A direction only means something for what is ridden on.
    direction = [
        str(lane["dir"]).lower() if kind in ("lane", "bike_lane") else ""
        for kind, lane in zip(use, lanes, strict=True)
    ]
    return use, share, direction, width


def default_native_bands(
    lanes: int, oneway: bool
) -> tuple[list[str], list[float], list[str]]:
    """A road osm2streets drew nothing for: a sidewalk, ``lanes`` lanes of 3 m and a
    sidewalk (one-way: all the same way)."""
    lanes = max(int(lanes), 1)
    dirs = (
        ["fwd"] * lanes
        if oneway
        else ["back" if i < lanes / 2 else "fwd" for i in range(lanes)]
    )
    widths = [1.5, *([LANE_M] * lanes), 1.5]
    total = sum(widths)
    share = [round(100 * w / total, 2) for w in widths]
    share[-1] = round(share[-1] + 100 - sum(share), 2)
    return ["sidewalk", *(["lane"] * lanes), "sidewalk"], share, ["", *dirs, ""]


def build_native(
    roads: gpd.GeoDataFrame,
    lots: gpd.GeoSeries | None = None,
    engine=None,
) -> NativeStreets:
    """Contours, axes, bands and junctions of ``roads`` (vehicular and pedestrian,
    keyed by ``road_key``; ``oneway`` column, lines in their sense of travel), all
    drawn by osm2streets. ``lots`` (valid geometries) lets ``sidewalk_rules`` apply.
    ``engine``: ``run(osm, native=True)`` or a stand-in."""
    if engine is None:

        def engine(osm: str) -> dict:
            return run(osm, native=True)

    crs = roads.crs
    network = native_osm(roads, sidewalk_rules(roads, lots))
    answer = engine(network.osm)
    plain = gpd.GeoDataFrame.from_features(answer["plain"]["features"], crs=4326)
    plain = plain.to_crs(crs)
    place = place_in_crs(answer["roads"], network, roads)
    kind_of = {i["id"]: i["kind"] for i in answer["intersections"]}

    owner = {k: k for k in roads["road_key"]}
    pieces: dict[str, list] = {key: [] for key in owner}
    axes: dict[str, shapely.LineString] = {}
    bands: dict[str, tuple[list[str], list[float], list[str]]] = {}
    widths: dict[str, float] = {}
    meeting: dict[int, set[str]] = {}
    for r in answer["roads"]:
        keys = [network.way_keys[w] for w in r["osm_ids"] if w in network.way_keys]
        if not keys or not r["lanes"]:
            continue
        key = keys[0]
        use, share, direction, width = native_bands(r["lanes"])
        bands[key], widths[key] = (use, share, direction), round(width, 2)
        axis = place(r["center"])
        if len(axis) >= 2:
            axes[key] = shapely.LineString(axis)
        for i in (r["src_i"], r["dst_i"]):
            meeting.setdefault(int(i), set()).add(key)
    road_polygon = {
        int(r.id): r.geometry for r in plain[plain["type"] == "road"].itertuples()
    }
    way_of_road = {
        int(r["id"]): network.way_keys[r["osm_ids"][0]]
        for r in answer["roads"]
        if r["osm_ids"] and r["osm_ids"][0] in network.way_keys
    }
    for rid, geometry in road_polygon.items():
        if rid in way_of_road:
            pieces[way_of_road[rid]].append(geometry)

    junction_rows = []
    intersections = {}
    node_at = {}
    for r in plain[plain["type"] == "intersection"].itertuples(index=False):
        kind = kind_of.get(int(r.id), "Intersection")
        intersections[int(r.id)] = (
            kind if isinstance(kind, str) else "Intersection",
            r.geometry,
        )
        for n in getattr(r, "osm_node_ids", None) or []:
            if n in network.node_keys:
                node_at[str(network.node_keys[n])] = int(r.id)
        at = meeting.get(int(r.id), set())
        if len(at) == 1:
            # A bend, a dead end, a stretch's own seam: part of the street.
            pieces[next(iter(at))].append(r.geometry)
        elif len(at) >= 2:
            nodes = sorted(
                str(network.node_keys[n])
                for n in getattr(r, "osm_node_ids", [])
                if n in network.node_keys
            )
            if not nodes:
                continue
            junction_rows.append(
                {
                    "key": "+".join(nodes),
                    "arms": sorted(at),
                    "kind": intersections[int(r.id)][0],
                    "geometry": r.geometry,
                }
            )

    contours, lost = {}, []
    for key in owner:
        parts = [g for g in pieces[key] if g is not None and not g.is_empty]
        if not parts or key not in bands or key not in axes:
            lost.append(key)
            continue
        shape = shapely.union_all(shapely.make_valid(np.array(parts, dtype=object)))
        shape = shape.buffer(SEAM_M, join_style="mitre").buffer(
            -SEAM_M, join_style="mitre"
        )
        shape = areas_only(shape)
        if shape.is_empty:
            lost.append(key)
            continue
        contours[key] = shape
    for key in lost:
        bands.pop(key, None)
        axes.pop(key, None)
        widths.pop(key, None)

    junctions = gpd.GeoDataFrame(
        pd.DataFrame(junction_rows, columns=["key", "arms", "kind", "geometry"]),
        geometry="geometry",
        crs=crs,
    )
    if len(junctions):
        junctions["geometry"] = [areas_only(g) for g in junctions.geometry]
        junctions = junctions[~junctions.geometry.is_empty]
        junctions = junctions.drop_duplicates("key").reset_index(drop=True)
    return NativeStreets(
        contours=contours,
        axes=axes,
        bands=bands,
        widths=widths,
        junctions=junctions,
        lost=lost,
        node_at=node_at,
        intersections=intersections,
    )
