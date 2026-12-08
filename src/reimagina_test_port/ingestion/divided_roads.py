"""The two carriageways of a simple divided road as one right of way.

With ``geometry: osm2streets_native`` and ``merge_divided``, a boulevard whose two
senses OSM maps as two one-way roads with a median between them becomes one street:
its bands are the left carriageway's, a ``median`` and the right one's, so the app can
take the median out (for bike lanes, another lane...). Only simple ones; the rest
(laterals, links, a median that comes and goes) keep osm2streets' drawing.

Pairs (``pairs``): two one-way roads in opposite senses, parallel, at most ``PAIR_M``
apart, not sharing a node (a U-turn beside a carriageway), with less than
``MEDIAN_LOTS`` of the strip between them in lots (``open_lots``: not counting lots a
street runs through, the cadastre over a road). Pairs sharing a carriageway are one
divided road (``groups``), kept to its own carriageways (``refined``): those of its
main name, if it has one, and the pairs at about its usual gap (turn bays, ramps and
laterals caught in it are left out). Its carriageways fall on two sides (``sides``).
It is merged only when it is simple (``why_not``); the limits grow with the gap
between the carriageways' axes (a wide median is wide everywhere):

- each side runs as one line of at most ``MAX_CHAIN`` carriageways (the streets
  reaching it split it), at least ``MIN_LENGTH_M`` long (shorter: a piece inside a
  complex crossing), of one section (the longest one's roadway, sidewalks aside,
  within ``ROADWAY_TOLERANCE_M``; others at most ``MAX_OTHER_SECTION`` of the side);
- each side runs beside at least ``MIN_COVER`` of the other (or misses no more than
  the stagger allowed at both ends), at a steady gap (25th-75th percentiles within
  ``MAX_SPREAD_M`` or ``SPREAD_GAP`` of the gap; or so around the straight line the
  gaps follow along the road, if it narrows by ``MAX_TAPER`` at most) that leaves at
  least ``MIN_MEDIAN_M`` of median;
- no ``*_link`` among them, and not all of them ``service`` roads (parking aisles,
  private streets);
- at each end both sides reach an osm2streets junction of a kind in ``END_KINDS``,
  the same one or two joined by a short crossing (or touching), their ends at most
  ``MAX_STAGGER_M`` or ``STAGGER_GAP`` × the gap apart along the road.

The merged street (``merged``): its axis halfway between the two (only where the gap
is steady), carried on straight as far as either reaches (at most ``MAX_STAGGER_M``
past where both do: the longer one's remnant stays in the right of way, one
carriageway wide) and moved so it is the section's centre; its bands the left
carriageway's, the median (with any sidewalk osm2streets left beside it) and the
right one's, turned round; its width their sum;
its polygon the carriageways', the strip between them and its own ribbon, the
junctions cut out. Its key is ``dual:`` and the carriageways' keys, sorted, joined by
``|``; the junctions' arms point to it.
"""

import logging
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace

import geopandas as gpd
import numpy as np
import shapely
import shapely.ops

from reimagina_test_port.ingestion.street_geometry import NativeStreets, areas_only

logger = logging.getLogger(__name__)

PAIR_M = 35.0  # how far across to look for the carriageway of the other sense
PARALLEL = 0.85  # |cos| of the angle between the two
OPPOSITE = -0.5  # cos of the angle between their senses: at most this
MEDIAN_LOTS = 0.15  # share of the strip between them in lots: less is a median
MIN_VOTES = 2  # of the six rays (three points, both sides) finding the other
MIN_COVER = 0.8
MAX_SPREAD_M = 1.5
SPREAD_GAP = 0.12  # or this share of the gap (a wide median may taper a little)
MAX_TAPER = 0.03  # a median narrowing evenly: at most this many metres per metre
MIN_MEDIAN_M = 0.5
MAX_STAGGER_M = 8.0
# Or this many times the gap (a crossing at an angle, a T on one side).
STAGGER_GAP = 1.5
GAP_TOLERANCE_M = 3.0  # a pair at a divided road's usual gap: within this
GAP_TOLERANCE = 0.12  # or this share of it
OTHER_NAME_WEIGHT = 0.25  # a pair of two names (or none) counts this much for the gap
LOT_INSET_M = 3.0  # a street this far inside a lot...
LOT_CROSSED_M = 10.0  # ...for more than this runs through it
CROSSING_EXTRA_M = 12.0  # a crossing joining the two ends: at most the gap + this
TOUCH_M = 1.0  # two junctions this close are one crossing
STEP_M = 3.0
MIDLINE_TOLERANCE_M = 1.0  # midpoints where the gap is this close to its trend
CARRY_FROM_M = 8.0  # the axis' ends run on the way its last this many metres do
GUIDE_M = 60.0  # how far a side's line is carried on to measure its ends
MAX_OTHER_SECTION = 0.25
MIN_LENGTH_M = 20.0
MAX_CHAIN = 8
ROADWAY_TOLERANCE_M = 0.5  # two carriageways this close in roadway are of one section
# osm2streets' junction kinds a divided road may end at: a crossing, or a Fork (no
# conflicting turns: a T on a one-way carriageway). Not Terminus, MapEdge or a
# Connection (where the two carriageways become one road).
END_KINDS = {"Intersection", "Fork"}
REASONS = (
    "chain",  # a side's carriageways don't run one after the other
    "short",  # a side shorter than MIN_LENGTH_M
    "link",  # a *_link among them
    "service",  # all of them service roads
    "sections",  # a side's carriageways of different sections
    "cover",  # they run beside each other too little
    "spread",  # the gap varies
    "narrow",  # no room for a median
    "end_kind",  # an end at a junction of another kind (or none)
    "end_apart",  # the two sides end at junctions not joined by a crossing
    "stagger",  # their ends too far apart along the road
)

Bands = tuple[list[str], list[float], list[str]]


@dataclass
class Merged:
    """``merge``'s answer."""

    streets: NativeStreets  # the merged streets in, their carriageways out
    members: dict[str, list[str]] = field(default_factory=dict)  # key -> its keys
    report: dict = field(default_factory=dict)
    # A carriageway of a divided road that was not merged -> why (``REASONS``).
    why: dict[str, str] = field(default_factory=dict)


@dataclass
class Found:
    """A divided road's two sides, each its carriageways in their order of travel
    and their axes joined in one line; side ``b`` runs against ``a``."""

    a: list[str]
    b: list[str]
    line_a: shapely.LineString
    line_b: shapely.LineString
    gaps: np.ndarray = field(default_factory=lambda: np.array([]))


def tangent(line: shapely.LineString, t: float) -> np.ndarray:
    """Unit direction of ``line`` at ``t`` (0-1 of its length)."""
    s = t * line.length
    a = line.interpolate(max(s - 2, 0))
    b = line.interpolate(min(s + 2, line.length))
    d = np.array([b.x - a.x, b.y - a.y])
    return d / (np.linalg.norm(d) or 1)


def extended(line: shapely.LineString, by: float) -> shapely.LineString:
    """``line`` carried on straight ``by`` metres past each end."""
    c = list(line.coords)

    def carry(p0, p1):
        d = np.subtract(p1, p0)
        return tuple(np.add(p1, d / (np.linalg.norm(d) or 1) * by))

    return shapely.LineString([carry(c[1], c[0]), *c, carry(c[-2], c[-1])])


def pairs(
    axes: dict[str, shapely.LineString],
    oneway: dict[str, bool],
    lots: gpd.GeoSeries | None,
) -> dict[tuple[str, str], float]:
    """Carriageways of one divided road: (key, key) sorted -> the gap between their
    axes. Without ``lots`` the strip between them is not checked."""
    keys = [k for k, line in axes.items() if oneway.get(k) and line.length > 0]
    lines = [axes[k] for k in keys]
    tree = shapely.STRtree(lines)
    lot_shapes = (
        shapely.make_valid(lots.to_numpy()) if lots is not None else np.array([])
    )
    lot_tree = shapely.STRtree(lot_shapes) if len(lot_shapes) else None

    def in_lots(strip) -> float:
        if lot_tree is None:
            return 0.0
        hit = lot_tree.query(strip)
        if not len(hit):
            return 0.0
        inside = shapely.union_all(shapely.intersection(strip, lot_shapes[hit]))
        return float(inside.length)

    found: dict[tuple[str, str], list[float]] = {}
    for n, k in enumerate(keys):
        line = lines[n]
        for t in (0.25, 0.5, 0.75):
            p = line.interpolate(t, normalized=True)
            d = tangent(line, t)
            for side in (1, -1):
                normal = np.array([-d[1], d[0]]) * side
                ray = shapely.LineString(
                    [(p.x, p.y), (p.x + normal[0] * PAIR_M, p.y + normal[1] * PAIR_M)]
                )
                best = None
                for m in tree.query(ray):
                    if m == n:
                        continue
                    hit = ray.intersection(lines[m])
                    if hit.is_empty:
                        continue
                    hit = hit if hit.geom_type == "Point" else hit.centroid
                    e = tangent(lines[m], lines[m].project(hit, normalized=True))
                    cos = float(d @ e)
                    if abs(cos) < PARALLEL or cos > OPPOSITE:
                        continue
                    dist = p.distance(hit)
                    if dist > 1 and (best is None or dist < best[0]):
                        best = (dist, m)
                if best is None:
                    continue
                dist, m = best
                strip = shapely.LineString(
                    [(p.x, p.y), (p.x + normal[0] * dist, p.y + normal[1] * dist)]
                )
                if in_lots(strip) / dist < MEDIAN_LOTS:
                    key = tuple(sorted((k, keys[m])))
                    found.setdefault(key, []).append(dist)
    return {key: float(np.median(v)) for key, v in found.items() if len(v) >= MIN_VOTES}


def groups(found: dict[tuple[str, str], float]) -> list[list[tuple[str, str]]]:
    """The pairs by divided road: joined through the carriageways they share."""
    up: dict[str, str] = {}

    def root(x: str) -> str:
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for i, j in found:
        up[root(i)] = root(j)
    out: dict[str, list[tuple[str, str]]] = {}
    for i, j in found:
        out.setdefault(root(i), []).append((i, j))
    return list(out.values())


# Words a street's name may start with or not ("Calle Diluvio" and "Diluvio").
STREET_WORDS = {
    "av",
    "avenida",
    "blvd",
    "boulevard",
    "bulevar",
    "calle",
    "calz",
    "calzada",
    "carretera",
    "privada",
}


def street_name(name: object) -> str | None:
    """A street's name to compare: lowercase, without accents, punctuation or its
    first word if that is the kind of street (``STREET_WORDS``)."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    text = unicodedata.normalize("NFKD", str(name).lower())
    text = "".join(
        c if c.isalnum() else " " for c in text if not unicodedata.combining(c)
    )
    words = text.split()
    if len(words) > 1 and words[0] in STREET_WORDS:
        words = words[1:]
    return " ".join(words) or None


def same_name(
    group: list[tuple[str, str]],
    names: dict[str, str | None],
    lines: dict[str, shapely.LineString],
    unnamed: bool = True,
) -> list[tuple[str, str]]:
    """A divided road's pairs without a carriageway of another name than its main
    one (the one more than half its length has; without ``unnamed``, none without a
    name either), or all of them when it has none."""
    keys = {k for pair in group for k in pair}
    length: dict[str, float] = {}
    for k in keys:
        if names.get(k):
            length[names[k]] = length.get(names[k], 0.0) + lines[k].length
    if not length:
        return group
    main = max(length, key=lambda n: length[n])
    if length[main] <= 0.5 * sum(lines[k].length for k in keys):
        return group
    allowed = {main, None} if unnamed else {main}
    return [(i, j) for i, j in group if {names.get(i), names.get(j)} <= allowed]


def refined(
    group: list[tuple[str, str]],
    found: dict[tuple[str, str], float],
    lines: dict[str, shapely.LineString],
    names: dict[str, str | None],
    unnamed: bool = True,
) -> list[list[tuple[str, str]]]:
    """A divided road kept to its own carriageways: its main name's pairs
    (``same_name``), and of those the ones at about its usual gap (the one most of
    its length is at, pairs of one name counting more), as divided roads again."""
    group = same_name(group, names, lines, unnamed)
    if not group:
        return []
    weight = {
        (i, j): min(lines[i].length, lines[j].length)
        * (1.0 if names.get(i) and names.get(i) == names.get(j) else OTHER_NAME_WEIGHT)
        for i, j in group
    }

    def near(gap: float, usual: float) -> bool:
        return abs(gap - usual) <= max(GAP_TOLERANCE_M, GAP_TOLERANCE * usual)

    usual = max(
        (found[p] for p in group),
        key=lambda u: sum(w for q, w in weight.items() if near(found[q], u)),
    )
    return groups({p: found[p] for p in group if near(found[p], usual)})


def open_lots(lots: gpd.GeoSeries, lines: list[shapely.LineString]) -> gpd.GeoSeries:
    """The lots no street runs through (``LOT_INSET_M`` inside them, for more than
    ``LOT_CROSSED_M``): a lot a carriageway crosses is the cadastre over a road, not
    what lies between two carriageways."""
    if not len(lots) or not lines:
        return lots
    inset = shapely.buffer(shapely.make_valid(lots.to_numpy()), -LOT_INSET_M)
    streets = np.array(lines, dtype=object)
    lot_i, line_i = shapely.STRtree(streets).query(inset, predicate="intersects")
    crossed = shapely.length(shapely.intersection(inset[lot_i], streets[line_i]))
    bad = np.unique(lot_i[crossed > LOT_CROSSED_M])
    return lots.drop(lots.index[bad])


def sides(group: list[tuple[str, str]]) -> tuple[list[str], list[str]] | None:
    """The two sides of a divided road (each pair joins one carriageway of each),
    or None when its pairs don't split in two."""
    links: dict[str, list[str]] = {}
    for i, j in group:
        links.setdefault(i, []).append(j)
        links.setdefault(j, []).append(i)
    first = min(links)
    color = {first: 0}
    stack = [first]
    while stack:
        k = stack.pop()
        for m in links[k]:
            if m not in color:
                color[m] = 1 - color[k]
                stack.append(m)
            elif color[m] == color[k]:
                return None
    return (
        sorted(k for k, c in color.items() if c == 0),
        sorted(k for k, c in color.items() if c == 1),
    )


def chained(
    side: list[str], axes: dict[str, shapely.LineString]
) -> tuple[list[str], shapely.LineString] | None:
    """A side's carriageways in their order of travel and their axes as one line, or
    None when they don't run one after the other the same way."""
    longest = max(side, key=lambda k: axes[k].length)
    guide = extended(axes[longest], 500.0)
    order = sorted(side, key=lambda k: guide.project(shapely.Point(axes[k].coords[0])))
    coords: list = []
    for n, k in enumerate(order):
        a = axes[k]
        u = guide.project(shapely.Point(a.coords[0]))
        v = guide.project(shapely.Point(a.coords[-1]))
        if v <= u:
            return None
        if n and u < guide.project(shapely.Point(coords[-1])) - 1.0:
            return None
        coords += list(a.coords)
    return order, shapely.LineString(coords)


def trend(at: np.ndarray, gaps: np.ndarray) -> tuple[np.ndarray, float]:
    """How far each gap is from the straight line that fits them along the road, and
    that line's slope (metres of median per metre of road): a median that narrows
    evenly (two straight carriageways at a slight angle) is still steady."""
    if len(gaps) < 3 or np.ptp(at) == 0:
        return gaps - np.median(gaps), 0.0
    slope, intercept = np.polyfit(at, gaps, 1)
    return gaps - (slope * at + intercept), float(slope)


def gaps_along(a: shapely.LineString, b: shapely.LineString) -> np.ndarray:
    """Distance from ``a`` to ``b`` every ``STEP_M`` along ``a``, where ``a`` runs
    beside ``b`` (its nearest point on ``b`` is not one of ``b``'s ends)."""
    out = []
    for s in np.arange(STEP_M / 2, a.length, STEP_M):
        p = a.interpolate(s)
        t = b.project(p)
        if 0.5 < t < b.length - 0.5:
            out.append(p.distance(b))
    return np.array(out)


def gap_profile(
    a: shapely.LineString, b: shapely.LineString
) -> tuple[np.ndarray, np.ndarray]:
    """``gaps_along`` both ways, each gap with where it is along ``a``."""
    at, gaps = [], []
    for here, there in ((a, b), (b, a)):
        for s in np.arange(STEP_M / 2, here.length, STEP_M):
            p = here.interpolate(s)
            t = there.project(p)
            if 0.5 < t < there.length - 0.5:
                at.append(a.project(p))
                gaps.append(p.distance(there))
    return np.array(at), np.array(gaps)


def cover(a: shapely.LineString, b: shapely.LineString) -> float:
    """Share of ``a`` beside ``b`` (between the projections of ``b``'s ends)."""
    s = sorted(a.project(shapely.Point(c)) for c in (b.coords[0], b.coords[-1]))
    return (s[1] - s[0]) / max(a.length, 1e-9)


def dominant(side: list[str], axes: dict[str, shapely.LineString]) -> str:
    """A side's longest carriageway: its section is the side's."""
    return max(side, key=lambda k: axes[k].length)


@dataclass
class Context:
    """What ``why_not`` and ``merged`` read: osm2streets' drawing, and per drawn
    road its network line (in its sense of travel), the osm2streets intersections
    at its two nodes (None: not one of them) and its length outside junctions."""

    native: NativeStreets
    lines: dict[str, shapely.LineString]
    ends: dict[str, tuple[int | None, int | None]]
    inner: dict[str, float]


def crossing(ja: int, jb: int, gap: float, ctx: Context) -> bool:
    """Whether junctions ``ja`` and ``jb`` are one crossing: a short street joins
    them (over the median), or they are less than the gap between the carriageways'
    axes apart (facing each other across the median; how far apart along the road
    is ``MAX_STAGGER_M``'s business)."""
    for key, ends in ctx.ends.items():
        if set(ends) == {ja, jb} and ctx.lines[key].length <= gap + CROSSING_EXTRA_M:
            return True
    shapes = ctx.native.intersections
    return shapes[ja][1].distance(shapes[jb][1]) < max(gap, TOUCH_M)


def roadway(key: str, native: NativeStreets) -> float:
    """A carriageway's width without its sidewalks: what makes two of one section."""
    use, share, _ = native.bands[key]
    return sum(p for u, p in zip(use, share, strict=True) if u != "sidewalk") * (
        native.widths[key] / 100
    )


def why_not(
    group: list[tuple[str, str]],
    ctx: Context,
    links: set[str],
    service: set[str] | frozenset[str] = frozenset(),
) -> tuple[str | None, Found | None]:
    """Why a divided road is not simple (one of ``REASONS``), or None; and its two
    sides when they run as two lines."""
    lines = ctx.lines
    split = sides(group)
    if split is None or max(len(split[0]), len(split[1])) > MAX_CHAIN:
        return "chain", None
    ca, cb = chained(split[0], lines), chained(split[1], lines)
    if ca is None or cb is None:
        return "chain", None
    found = Found(a=ca[0], b=cb[0], line_a=ca[1], line_b=cb[1])
    a, b = found.line_a, found.line_b
    if min(sum(ctx.inner[k] for k in side) for side in (found.a, found.b)) < (
        MIN_LENGTH_M
    ):
        return "short", found
    if links & {*found.a, *found.b}:
        return "link", found
    if {*found.a, *found.b} <= service:
        return "service", found
    for side in (found.a, found.b):
        main = roadway(dominant(side, lines), ctx.native)
        other = sum(
            lines[k].length
            for k in side
            if abs(roadway(k, ctx.native) - main) > ROADWAY_TOLERANCE_M
        )
        if other > MAX_OTHER_SECTION * sum(lines[k].length for k in side):
            return "sections", found
    at, found.gaps = gap_profile(a, b)
    if len(found.gaps) < 3:
        return "cover", found
    med = float(np.median(found.gaps))
    off, slope = trend(at, found.gaps)
    spread = max(MAX_SPREAD_M, SPREAD_GAP * med)
    steady = np.subtract(*np.percentile(found.gaps, [75, 25])) <= spread
    narrowing = np.subtract(*np.percentile(off, [75, 25])) <= spread

    stagger = max(MAX_STAGGER_M, STAGGER_GAP * med)
    for here, there in ((a, b), (b, a)):
        share = cover(here, there)
        if share < MIN_COVER and (1 - share) * here.length > 2 * stagger:
            return "cover", found
    if not steady and not (narrowing and abs(slope) <= MAX_TAPER):
        return "spread", found
    # The roadways, not the whole carriageways: a sidewalk osm2streets left beside
    # the median is median.
    wa = roadway(dominant(found.a, lines), ctx.native)
    wb = roadway(dominant(found.b, lines), ctx.native)
    if med - wa / 2 - wb / 2 < MIN_MEDIAN_M:
        return "narrow", found
    # a's start meets b's end (b runs against a), and the other way round.
    guide = extended(a, GUIDE_M)
    kinds = ctx.native.intersections
    for at, ja, jb, pb in (
        (0.0, ctx.ends[found.a[0]][0], ctx.ends[found.b[-1]][1], b.coords[-1]),
        (a.length, ctx.ends[found.a[-1]][1], ctx.ends[found.b[0]][0], b.coords[0]),
    ):
        if (
            ja is None
            or jb is None
            or kinds[ja][0] not in END_KINDS
            or kinds[jb][0] not in END_KINDS
        ):
            return "end_kind", found
        if ja != jb and not crossing(ja, jb, max(med, stagger), ctx):
            return "end_apart", found
        if abs(guide.project(shapely.Point(pb)) - (at + GUIDE_M)) > stagger:
            return "stagger", found
    return None, found


def midline(a: shapely.LineString, b: shapely.LineString) -> shapely.LineString:
    """The line halfway between ``a`` and ``b`` (``b`` against ``a``), along ``a``:
    midpoints only where the two run beside each other at about their usual gap (not
    where they turn into a junction), carried on straight as far as either reaches,
    but at most ``MAX_STAGGER_M`` past where both do."""
    guide = extended(a, GUIDE_M)
    points, gaps = [], []
    for here, there in ((a, b), (b, a)):
        for s in np.arange(0, here.length + 1e-9, STEP_M / 2):
            p = here.interpolate(s)
            t = there.project(p)
            if not 0.5 < t < there.length - 0.5:
                continue
            q = there.interpolate(t)
            m = shapely.Point((p.x + q.x) / 2, (p.y + q.y) / 2)
            points.append((guide.project(m), m.x, m.y))
            gaps.append(p.distance(q))
    off, _ = trend(np.array([x[0] for x in points]), np.array(gaps))
    steady = [
        x for x, d in zip(points, off, strict=True) if abs(d) <= MIDLINE_TOLERANCE_M
    ]
    points = sorted(steady if len(steady) >= 2 else points)
    line = shapely.LineString([(x, y) for _, x, y in points]).simplify(1.0)
    sa, sb = (
        sorted(guide.project(shapely.Point(c)) for c in (g.coords[0], g.coords[-1]))
        for g in (a, b)
    )
    lo = max(sa[0], sb[0]) - min(abs(sa[0] - sb[0]), MAX_STAGGER_M)
    hi = min(sa[1], sb[1]) + min(abs(sa[1] - sb[1]), MAX_STAGGER_M)
    before = max(points[0][0] - lo, 0.0)
    after = max(hi - points[-1][0], 0.0)
    # Each end carried on the way the line runs over its last CARRY_FROM_M (its
    # last few points may already turn into the junction).
    reach = min(CARRY_FROM_M, line.length / 2)
    middle = shapely.ops.substring(line, reach, line.length - reach)
    coords = (
        list(middle.coords) if middle.geom_type == "LineString" else list(line.coords)
    )

    def carry(p0, p1, by):
        d = np.subtract(p1, p0)
        return tuple(np.add(p1, d / (np.linalg.norm(d) or 1) * by))

    first = carry(
        line.interpolate(2 * reach).coords[0],
        line.interpolate(reach).coords[0],
        reach + before,
    )
    last = carry(
        line.interpolate(line.length - 2 * reach).coords[0],
        line.interpolate(line.length - reach).coords[0],
        reach + after,
    )
    return shapely.LineString([first, *coords, last])


def flipped(bands: Bands) -> Bands:
    """A carriageway's bands seen walking the other way: reversed, senses swapped."""
    use, metres, direction = bands
    swap = {"fwd": "back", "back": "fwd"}
    return (
        use[::-1],
        metres[::-1],
        [swap.get(d, d) for d in direction[::-1]],
    )


def in_metres(key: str, native: NativeStreets) -> Bands:
    use, share, direction = native.bands[key]
    width = native.widths[key]
    return list(use), [s * width / 100 for s in share], list(direction)


def merged(
    found: Found, ctx: Context
) -> tuple[shapely.LineString, Bands, float, float]:
    """A simple divided road's axis (trimmed at the junctions at its ends), bands
    (shares), width and median width."""
    native = ctx.native
    a, b = found.line_a, found.line_b
    ka, kb = dominant(found.a, ctx.lines), dominant(found.b, ctx.lines)
    mid = midline(a, b)
    # Which carriageway is on the left of the midline (walking a's way)?
    p = mid.interpolate(0.5, normalized=True)
    q = mid.interpolate(min(mid.project(p) + 1, mid.length))
    d = np.array([q.x - p.x, q.y - p.y])
    c = a.interpolate(a.project(p))
    left_is_a = d[0] * (c.y - p.y) - d[1] * (c.x - p.x) > 0
    ba, bb = in_metres(ka, native), flipped(in_metres(kb, native))
    left, right = (ba, bb) if left_is_a else (bb, ba)
    wl, wr = sum(left[1]), sum(right[1])
    median_m = float(np.median(found.gaps)) - wl / 2 - wr / 2
    # A sidewalk osm2streets left beside the median is median.
    while left[0] and left[0][-1] == "sidewalk":
        median_m += left[1][-1]
        left = (left[0][:-1], left[1][:-1], left[2][:-1])
    while right[0] and right[0][0] == "sidewalk":
        median_m += right[1][0]
        right = (right[0][1:], right[1][1:], right[2][1:])
    use = [*left[0], "median", *right[0]]
    metres = [*left[1], median_m, *right[1]]
    direction = [*left[2], "", *right[2]]
    width = sum(metres)
    share = [round(100 * m / width, 2) for m in metres]
    share[-1] = round(share[-1] + 100 - sum(share), 2)
    # The section's centre: its left edge is gap/2 + wl/2 left of the midline, its
    # right edge gap/2 + wr/2 right of it.
    shift = (wl - wr) / 4
    axis = mid.offset_curve(shift) if abs(shift) > 0.02 else mid
    if axis.geom_type != "LineString" or axis.is_empty:
        axis = mid
    at_ends = {
        ctx.ends[found.a[0]][0],
        ctx.ends[found.a[-1]][1],
        ctx.ends[found.b[0]][0],
        ctx.ends[found.b[-1]][1],
    } - {None}
    corners = shapely.union_all(
        shapely.make_valid(
            np.array([native.intersections[j][1] for j in at_ends], dtype=object)
        )
    )
    parts = [
        g
        for g in shapely.get_parts(shapely.line_merge(axis.difference(corners)))
        if g.geom_type == "LineString"
    ]
    if parts:
        axis = max(parts, key=lambda g: g.length)
    return axis, (use, share, direction), round(width, 2), round(median_m, 2)


def merge(
    native: NativeStreets,
    roads: gpd.GeoDataFrame,
    lots: gpd.GeoSeries | None = None,
    links: set[str] | frozenset[str] = frozenset(),
    service: set[str] | frozenset[str] = frozenset(),
) -> Merged:
    """``native`` with each simple divided road as one street (see the module's
    docstring). ``roads``: what ``native`` was drawn from (``road_key``,
    ``from_node``, ``to_node``, ``oneway``, lines in their sense of travel; and
    ``name``, if it has it); ``links``: the keys of ``*_link`` roads; ``service``: of ``service`` ones.

    The carriageways are found and measured on the network's lines, not on
    osm2streets' axes: osm2streets joins and splits roads, and trims them."""
    cut = shapely.union_all(native.junctions.geometry.to_numpy())
    drawn = roads[roads["road_key"].isin(list(native.contours))]
    lines = dict(zip(drawn["road_key"], drawn.geometry, strict=True))
    ctx = Context(
        native=native,
        lines=lines,
        ends={
            k: (native.node_at.get(str(a)), native.node_at.get(str(b)))
            for k, a, b in zip(
                drawn["road_key"], drawn["from_node"], drawn["to_node"], strict=True
            )
        },
        inner={k: line.difference(cut).length for k, line in lines.items()},
    )
    oneway = dict(zip(drawn["road_key"], drawn["oneway"].astype(bool), strict=True))
    if lots is not None:
        lots = open_lots(lots, list(roads.geometry))
    nodes = {
        k: {a, b}
        for k, a, b in zip(
            drawn["road_key"], drawn["from_node"], drawn["to_node"], strict=True
        )
    }
    found_pairs = {
        (i, j): gap
        for (i, j), gap in pairs(lines, oneway, lots).items()
        if not nodes[i] & nodes[j]
    }
    names = (
        {
            k: street_name(v)
            for k, v in zip(drawn["road_key"], drawn["name"], strict=True)
        }
        if "name" in drawn
        else {}
    )
    groups_found = [
        sub
        for group in groups(found_pairs)
        for sub in refined(group, found_pairs, lines, names)
    ]
    found_groups = len(groups_found)
    rejected: Counter = Counter()
    why: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    contours = dict(native.contours)
    axes = dict(native.axes)
    bands = dict(native.bands)
    widths = dict(native.widths)
    medians = []
    while groups_found:
        group = groups_found.pop(0)
        reason, found = why_not(group, ctx, set(links), set(service))
        if reason == "chain" and any(names.get(k) is None for p in group for k in p):
            # A turn bay or a ramp without a name beside a carriageway: once more
            # without the carriageways that have none.
            again = refined(group, found_pairs, lines, names, unnamed=False)
            if again and again != [group]:
                groups_found[:0] = again
                continue
        if reason is not None or found is None:
            rejected[reason] += 1
            why.update(dict.fromkeys((k for p in group for k in p), str(reason)))
            continue
        keys = [*found.a, *found.b]
        key = "dual:" + "|".join(sorted(keys))
        axis, own_bands, width, median_m = merged(found, ctx)
        if median_m < MIN_MEDIAN_M:  # no sidewalk of theirs on the median's side
            rejected["narrow"] += 1
            why.update(dict.fromkeys(keys, "narrow"))
            continue
        ribbon = axis.buffer(width / 2, cap_style="flat")
        shape = shapely.union_all(
            shapely.make_valid(
                np.array([*(native.contours[k] for k in keys), ribbon], dtype=object)
            )
        )
        shape = areas_only(shape.difference(cut))
        if shape.is_empty:
            rejected["empty"] += 1
            why.update(dict.fromkeys(keys, "empty"))
            continue
        for k in keys:
            for table in (contours, axes, bands, widths):
                table.pop(k, None)
        contours[key], axes[key], bands[key], widths[key] = (
            shape,
            axis,
            own_bands,
            width,
        )
        members[key] = keys
        medians.append(median_m)

    owner = {k: key for key, keys in members.items() for k in keys}
    junctions = native.junctions.copy()
    if len(junctions):
        arms = [sorted({owner.get(k, k) for k in at}) for at in junctions["arms"]]
        # A junction between two carriageways of one side, nothing else, is now
        # the merged street's seam.
        seam = np.array(
            [
                len(before) >= 2 and len(at) == 1 and at[0] in members
                for before, at in zip(junctions["arms"], arms, strict=True)
            ],
            bool,
        )
        for at, g, is_seam in zip(arms, junctions.geometry, seam, strict=True):
            if is_seam:
                contours[at[0]] = areas_only(shapely.union(contours[at[0]], g))
        junctions["arms"] = arms
        junctions = junctions[~seam].reset_index(drop=True)
    report = {
        "pairs": len(found_pairs),
        "divided_roads": found_groups,
        "merged": len(members),
        "carriageways": sum(len(v) for v in members.values()),
        "rejected": dict(sorted(rejected.items())),
        "median_mean_m": round(float(np.mean(medians)), 2) if medians else 0.0,
    }
    logger.info(
        "Divided roads: %d pairs in %d roads, %d merged (%d carriageways, median "
        "%.2f m on average); rejected: %s",
        report["pairs"],
        report["divided_roads"],
        report["merged"],
        report["carriageways"],
        report["median_mean_m"],
        report["rejected"],
    )
    return Merged(
        streets=replace(
            native,
            contours=contours,
            axes=axes,
            bands=bands,
            widths=widths,
            junctions=junctions,
        ),
        members=members,
        report=report,
        why=why,
    )
