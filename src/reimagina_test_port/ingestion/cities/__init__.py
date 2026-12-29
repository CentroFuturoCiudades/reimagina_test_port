"""City presets, one YAML per city in this folder (``<city>.yaml``).

The layout is reimagina_pipelines_lab's ``pipelines/ingestion/cities``: the
city's codes and CRS, its ``sources`` (a URI and its ``params`` each) and the
builders' ``params``. Values come from exe_reimagina's
``src/pipeline/cities/*.toml``; see exe_reimagina ``doc/CITIES.md`` for the
meaning of each parameter. Source URIs point at the CFC data lake.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reimagina_test_port.common.rules import LAND_USES

FOLDER = Path(__file__).parent
# Relative source paths are files of the package (its data/ folder ships with it).
PACKAGE = FOLDER.parents[1]


class CityConfigError(ValueError):
    """A city YAML lacks a value or has one this preset does not know."""


# The only street source: OpenStreetMap through Overpass (osmnx).
OSM_STREETS_URI = "osm://overpass"
# street_fit's road classes (ingestion/street_fit.py ``RANK``), the values of
# ``sources.streets.params.major_osm``.
OSM_ROAD_CLASSES = frozenset(
    {
        "pedestrian",
        "service",
        "residential",
        "tertiary",
        "secondary",
        "primary",
        "trunk",
        "motorway",
    }
)


@dataclass(frozen=True)
class NetworkParams:
    """``sources.streets.params`` of a city YAML."""

    # osmnx network type: walk (every way two-way), drive (streets for cars, one-way
    # where OSM says so), all, ...
    network_type: str = "walk"
    # Overpass filter of the ways kept; None: the network type's own.
    custom_filter: str | None = None
    # Keep pieces not connected to the rest (gated communities).
    retain_all: bool = True
    # Metres of OSM fetched around the blocks.
    margin_m: float = 500.0
    # Lake folder the H5 is uploaded to.
    output_prefix: str = ""
    # (Geo)Parquet of the polygon OSM is fetched within (the municipality); None:
    # the blocks' hull alone.
    boundary_uri: str | None = None
    # merge_streets: a new street end within snap_m of a network node is that node.
    snap_m: float = 15.0
    # merge_streets: a loose end within split_max_m of a network edge splits it.
    split_max_m: float = 60.0
    # merge_streets: gaps up to this length between pieces are bridged.
    connector_max_m: float = 5.0
    # merge_streets: line ends this close are one node.
    precision_m: float = 0.1
    # reimagina_baseline_streets: fit the vehicular streets to the cadastre's lots
    # (ingestion/street_fit.py). ``fit`` overrides street_fit.DEFAULTS.
    refine: bool = False
    fit: dict[str, Any] = field(default_factory=dict)
    # reimagina_baseline_streets: how a right_of_way's polygon is drawn. ``polygon``:
    # its axis ± width_m / 2, junctions cut out (street_fit.footprints).
    # ``osm2streets_native``: osm2streets draws the street and its section (its
    # lanes, one band each; no ``refine`` or measured widths) and the junctions
    # (ingestion/street_geometry.py); writes ``axis``, ``width_m``, ``bands.dir``,
    # ``corridor`` and ``junction`` elements (with their ``kind``).
    geometry: str = "polygon"
    # Only with ``osm2streets_native``: the two carriageways of a simple divided road
    # (two one-way roads with a median, between two crossings) become one
    # right_of_way with a ``median`` band (ingestion/divided_roads.py).
    merge_divided: bool = False
    # right_of_way ``major_road`` without ``sources.road_hierarchy``: OpenStreetMap's
    # classes (``street_fit``'s, links included) of the major roads.
    major_osm: tuple[str, ...] = (
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
    )


@dataclass(frozen=True)
class Source:
    """A file: an ``az://`` URI or a local path, relative to the package
    (``data/...``) unless absolute; ``member``, the file inside a .zip."""

    uri: str
    member: str | None = None


@dataclass(frozen=True)
class StreetLighting:
    """Block faces with a lighting answer (``sources.street_lighting``), matched to
    the streets within ``max_distance_m`` of their midpoint. ``sources.sidewalks``
    too: ``lit`` is then its ``present`` and ``unlit`` its ``absent``."""

    source: Source
    # The answer's column and its values meaning lit / not lit; others don't count.
    column: str
    lit: tuple[str, ...]
    unlit: tuple[str, ...]
    # Rows kept: column -> value (a national file's municipality, say).
    where: dict[str, str] = field(default_factory=dict)
    max_distance_m: float = 25.0
    # A refined street's fronts are width/2 from its axis: faces within
    # max(max_distance_m, width/2 + front_tolerance_m) count.
    front_tolerance_m: float = 5.0


@dataclass(frozen=True)
class BikeLanes:
    """The city's bike lane lines (``sources.bike_lanes``)."""

    source: Source
    type_column: str
    # Lane types that are protected (segregated).
    protected: tuple[str, ...]
    # Rows kept: column -> value (the lanes in operation, say).
    where: dict[str, str] = field(default_factory=dict)
    # A street whose midpoint is this close to a lane has it.
    max_distance_m: float = 15.0
    # A refined street has a lane if at least this share (0-1] of its axis lies
    # within max(max_distance_m, width/2) of one.
    min_share: float = 0.5
    # A refined street's protected lane takes this width (at most half its lanes').
    protected_width_m: float = 2.0


@dataclass(frozen=True)
class RoadHierarchy:
    """The city's own road hierarchy lines (``sources.road_hierarchy``, IMIP's
    ``evial``): a street takes the class of the nearest line within
    ``max_distance_m`` of its midpoint, and is a major road if it is in ``major``; a
    street with no line near is not. Without this source, OpenStreetMap's class
    decides (``NetworkParams.major_osm``)."""

    source: Source
    type_column: str
    # Hierarchy values that are major roads.
    major: tuple[str, ...]
    max_distance_m: float = 20.0


@dataclass(frozen=True)
class TreeCanopy:
    """The city's canopy height raster (``sources.tree_canopy``), with heights in
    metres. ``scripts/canopy_raster.py`` cuts it from Meta's map. A pixel at least
    ``min_height_m`` tall is canopy (ingestion/canopy.py)."""

    uri: str
    min_height_m: float = 2.0


@dataclass(frozen=True)
class TransitStops:
    """The city's own public transport stops (``sources.transit_stops``,
    ingestion/transit.py)."""

    uri: str
    # The layer's source name, its id column, the column of its kind, the kinds
    # kept (all when empty) and those taken as stations; its name column.
    source_name: str = "IMIP"
    id_column: str = "OBJECTID"
    column: str = "TIPO"
    include: tuple[str, ...] = ()
    stations: tuple[str, ...] = ()
    name_column: str | None = None


@dataclass(frozen=True)
class CityPreset:
    name: str
    # Lot id city key: uuid5(NS, f"{key}:lot:{cadastral key}").
    key: str
    ent_code: str
    muni_code: str
    # Metric CRS used for areas, distances and the height rasters.
    target_crs: str
    blocks_uri: str
    census_uri: str
    lots_uri: str
    # Cadastral columns joined with "-" into each lot's key.
    key_columns: tuple[str, ...]
    normativa_uri: str
    # Normativa source column -> internal name (zoning, max_cos, max_cus, ...).
    normativa_columns: dict[str, str]
    # Open Buildings 2.5D temporal tiles and their manifests.
    tiles_uri: str
    manifests_uri: str
    year: str
    # Folder of the city's raw amenity layers, and the raw_amenities normalizer
    # that turns them into the amenities file (raw_amenities.NORMALIZERS). None:
    # no such layers, every amenity comes from the DENUE.
    amenities_uri: str | None
    amenities_normalizer: str
    # Amenity categories taken from the amenities file only; every other category
    # comes from the DENUE only. One source per kind, so no amenity is loaded twice.
    amenity_file_categories: tuple[str, ...]
    # Raw INEGI DENUE of the state, filtered to the municipality: amenities and
    # establishments by the SCIAN crosswalk.
    denue_uri: str
    denue_municipio: str
    denue_encoding: str = "latin-1"
    # Existing land use (sources.existing_land_use), in the zoning plan's
    # vocabulary: each lot's zoning, the plan's only where it has none. The plan
    # still gives the limits (max_cos...). None: the plan alone.
    existing_land_use_uri: str | None = None
    existing_land_use_column: str = ""
    existing_land_use_max_distance: float = 3.0
    normativa_max_distance: float = 3.0
    presence_threshold: float = 0.5
    height_percentile: float = 95.0
    average_level_height: float = 2.7
    gsd_pixel: float = 0.5
    mf_min_units: float = 1.5
    default_capacity: float = 1.0
    # Placement distance (urban_fabric.md): farther from every lot, not loaded.
    lot_max_distance_m: float = 50.0
    # Space allocation by lot type: land_use -> housing.floor_share (0-100), until
    # the allocation is computed per lot. A land use not listed has no value.
    floor_share_by_land_use: dict[str, float] = field(default_factory=dict)
    # sources.streets: OpenStreetMap's network (ingestion/network.py). None: the
    # city has no street network step.
    streets: NetworkParams | None = None
    # right_of_way elements over that network (ingestion/streets.py): their
    # streetlights, sidewalks and bike lanes. None: not loaded.
    street_lighting: StreetLighting | None = None
    sidewalks: StreetLighting | None = None
    bike_lanes: BikeLanes | None = None
    # right_of_way ``major_road``, from the city's road hierarchy alone. None: from
    # OpenStreetMap's classes alone.
    road_hierarchy: RoadHierarchy | None = None
    # tree_coverage of lots and rights of way. None: not loaded.
    tree_canopy: TreeCanopy | None = None
    # bus_stop and station elements (ingestion/transit.py): the city's own stops
    # and OpenStreetMap's (sources.osm_transit_stops, scripts/osm_transit.py's
    # extract). None: not loaded.
    transit_stops: TransitStops | None = None
    osm_transit_uri: str | None = None

    @property
    def cve_code(self) -> str:
        return f"{self.ent_code}{self.muni_code}"


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        msg = f"{where} must be a mapping"
        raise CityConfigError(msg)
    return dict(value)


class _Section:
    """A YAML mapping read key by key; ``done`` rejects keys nobody read."""

    def __init__(self, value: Any, where: str) -> None:
        self.values = _mapping(value, where)
        self.where = where

    def required(self, key: str) -> Any:
        if self.values.get(key) is None:
            msg = f"{self.where}: {key} is required"
            raise CityConfigError(msg)
        return self.values.pop(key)

    def optional(self, key: str, default: Any) -> Any:
        value = self.values.pop(key, None)
        return default if value is None else value

    def section(self, key: str) -> "_Section":
        return _Section(self.values.pop(key, None), f"{self.where}.{key}")

    def done(self) -> None:
        if self.values:
            msg = f"{self.where}: unknown keys {sorted(self.values)}"
            raise CityConfigError(msg)


GEOMETRIES = ("polygon", "osm2streets_native")


def _geometry_of(value: object, name: str) -> str:
    if value not in GEOMETRIES:
        msg = (
            f"{name}: sources.streets.params.geometry: polygon or "
            f"osm2streets_native, not {value!r}"
        )
        raise CityConfigError(msg)
    return str(value)


def _fit_params(value: Any, name: str) -> dict[str, Any]:
    """``sources.streets.params.fit``: overrides of ``street_fit.DEFAULTS``; an
    unknown key is an error."""
    fit = _mapping(value, f"{name}: sources.streets.params.fit")
    # Imported here: street_fit needs geopandas, the presets do not.
    from reimagina_test_port.ingestion.street_fit import DEFAULTS

    if unknown := sorted(set(fit) - set(DEFAULTS)):
        msg = f"{name}: sources.streets.params.fit: unknown keys {unknown}"
        raise CityConfigError(msg)
    return fit


def from_yaml(path: Path) -> CityPreset:
    """The preset of one city YAML; missing or unknown keys raise ``CityConfigError``."""
    config = _Section(yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
    sources, params = config.section("sources"), config.section("params")
    defaults = CityPreset.__dataclass_fields__

    def source(name: str) -> tuple[str, _Section]:
        entry = sources.section(name)
        uri = str(entry.required("uri"))
        options = entry.section("params")
        entry.done()
        return uri, options

    def default(field: str) -> Any:
        return defaults[field].default

    blocks_uri, blocks = source("blocks")
    census_uri, census = source("census")
    lots_uri, parcels = source("parcels")
    normativa_uri, zoning = source("zoning")
    tiles_uri, heights = source("heights")
    amenities_uri, raw_amenities = (
        source("amenities")
        if "amenities" in sources.values
        else (None, _Section(None, "amenities"))
    )
    denue_uri, denue = source("denue")
    existing_uri, existing = (
        source("existing_land_use")
        if "existing_land_use" in sources.values
        else (None, _Section(None, "existing_land_use"))
    )
    streets_uri, streets = (
        source("streets")
        if "streets" in sources.values
        else (None, _Section(None, "streets"))
    )
    if streets_uri not in (None, OSM_STREETS_URI):
        msg = f"{path.name}: sources.streets: uri must be {OSM_STREETS_URI}"
        raise CityConfigError(msg)
    refine = bool(streets.optional("refine", False))
    geometry = _geometry_of(streets.optional("geometry", "polygon"), path.name)
    merge_divided = bool(streets.optional("merge_divided", False))
    major_osm = tuple(
        map(
            str,
            streets.optional(
                "major_osm", NetworkParams.__dataclass_fields__["major_osm"].default
            ),
        )
    )
    if unknown_osm := sorted(set(major_osm) - OSM_ROAD_CLASSES):
        msg = (
            f"{path.name}: sources.streets.params.major_osm: unknown classes "
            f"{unknown_osm} (one of {sorted(OSM_ROAD_CLASSES)})"
        )
        raise CityConfigError(msg)
    # Combinations that would be silently ignored.
    if refine and geometry == "osm2streets_native":
        msg = (
            f"{path.name}: sources.streets.params: refine does not apply with "
            "geometry: osm2streets_native (osm2streets draws the sections)"
        )
        raise CityConfigError(msg)
    if merge_divided and geometry != "osm2streets_native":
        msg = (
            f"{path.name}: sources.streets.params: merge_divided needs "
            "geometry: osm2streets_native"
        )
        raise CityConfigError(msg)
    network = (
        NetworkParams(
            network_type=str(streets.optional("network_type", "walk")),
            custom_filter=streets.optional("custom_filter", None),
            retain_all=bool(streets.optional("retain_all", True)),
            output_prefix=str(streets.required("output_prefix")).rstrip("/"),
            refine=refine,
            fit=_fit_params(streets.optional("fit", None), path.name),
            geometry=geometry,
            boundary_uri=streets.optional("boundary_uri", None),
            merge_divided=merge_divided,
            major_osm=major_osm,
            **{
                name: float(
                    streets.optional(
                        name, NetworkParams.__dataclass_fields__[name].default
                    )
                )
                for name in (
                    "margin_m",
                    "snap_m",
                    "split_max_m",
                    "connector_max_m",
                    "precision_m",
                )
            },
        )
        if streets_uri
        else None
    )

    def file(name: str) -> tuple[Source, _Section] | None:
        if name not in sources.values:
            return None
        uri, options = source(name)
        member = options.optional("member", None)
        if "://" not in uri and not Path(uri).is_absolute():
            uri = str(PACKAGE / uri)
        return Source(uri, None if member is None else str(member)), options

    def rows_kept(options: _Section) -> dict[str, str]:
        where = _mapping(options.optional("where", None), "where")
        return {str(k): str(v) for k, v in where.items()}

    def block_faces(name: str, yes: str, no: str) -> StreetLighting | None:
        if (entry := file(name)) is None:
            return None
        faces_source, options = entry
        faces = StreetLighting(
            faces_source,
            column=str(options.required("column")),
            lit=tuple(map(str, options.required(yes))),
            unlit=tuple(map(str, options.required(no))),
            where=rows_kept(options),
            max_distance_m=float(options.optional("max_distance_m", 25.0)),
            front_tolerance_m=float(options.optional("front_tolerance_m", 5.0)),
        )
        options.done()
        return faces

    lighting = block_faces("street_lighting", "lit", "unlit")
    sidewalks = block_faces("sidewalks", "present", "absent")
    bike_lanes = None
    if (entry := file("bike_lanes")) is not None:
        lanes_source, options = entry
        bike_lanes = BikeLanes(
            lanes_source,
            type_column=str(options.required("type_column")),
            protected=tuple(map(str, options.optional("protected", []))),
            where=rows_kept(options),
            max_distance_m=float(options.optional("max_distance_m", 15.0)),
            min_share=float(options.optional("min_share", 0.5)),
            protected_width_m=float(options.optional("protected_width_m", 2.0)),
        )
        if not 0 < bike_lanes.min_share <= 1:
            msg = f"{path.name}: sources.bike_lanes: min_share must be in (0, 1]"
            raise CityConfigError(msg)
        if bike_lanes.protected_width_m <= 0:
            msg = f"{path.name}: sources.bike_lanes: protected_width_m must be > 0"
            raise CityConfigError(msg)
        options.done()
    hierarchy = None
    if (entry := file("road_hierarchy")) is not None:
        hierarchy_source, options = entry
        hierarchy = RoadHierarchy(
            hierarchy_source,
            type_column=str(options.required("type_column")),
            major=tuple(map(str, options.required("major"))),
            max_distance_m=float(options.optional("max_distance_m", 20.0)),
        )
        if not hierarchy.major:
            msg = f"{path.name}: sources.road_hierarchy: major must not be empty"
            raise CityConfigError(msg)
        if hierarchy.max_distance_m <= 0:
            msg = f"{path.name}: sources.road_hierarchy: max_distance_m must be > 0"
            raise CityConfigError(msg)
        options.done()
    canopy = None
    if (entry := file("tree_canopy")) is not None:
        canopy_source, options = entry
        canopy = TreeCanopy(
            canopy_source.uri,
            min_height_m=float(options.optional("min_height_m", 2.0)),
        )
        options.done()
    transit = None
    if "transit_stops" in sources.values:
        transit_uri, options = source("transit_stops")
        name_column = options.optional("name_column", None)
        transit = TransitStops(
            transit_uri,
            source_name=str(options.optional("source_name", "IMIP")),
            id_column=str(options.optional("id_column", "OBJECTID")),
            column=str(options.optional("column", "TIPO")),
            include=tuple(map(str, options.optional("include", []))),
            stations=tuple(map(str, options.optional("stations", []))),
            name_column=None if name_column is None else str(name_column),
        )
        options.done()
    osm_transit_uri = None
    if "osm_transit_stops" in sources.values:
        osm_transit_uri, options = source("osm_transit_stops")
        options.done()
    if (lighting or sidewalks or bike_lanes or hierarchy) and network is None:
        msg = (
            f"{path.name}: street_lighting, sidewalks, bike_lanes and "
            "road_hierarchy need sources.streets"
        )
        raise CityConfigError(msg)
    lots, amenities, points, space_allocation = (
        params.section("lots"),
        params.section("amenities"),
        params.section("points"),
        params.section("space_allocation"),
    )
    shares = {
        str(use): float(share)
        for use, share in _mapping(
            space_allocation.required("housing.floor_share"),
            "space_allocation.housing.floor_share",
        ).items()
    }
    if unknown := sorted(set(shares) - set(LAND_USES)):
        msg = f"{path.name}: space_allocation: unknown land uses {unknown}"
        raise CityConfigError(msg)
    if not all(0 <= share <= 100 for share in shares.values()):
        msg = f"{path.name}: space_allocation: housing.floor_share must be 0-100"
        raise CityConfigError(msg)
    preset = CityPreset(
        name=str(config.required("name")),
        key=str(config.required("city")),
        ent_code=str(config.required("ent_code")),
        muni_code=str(config.required("muni_code")),
        target_crs=str(config.required("crs")),
        blocks_uri=blocks_uri,
        census_uri=census_uri,
        lots_uri=lots_uri,
        key_columns=tuple(map(str, parcels.required("key_columns"))),
        normativa_uri=normativa_uri,
        normativa_columns={
            str(k): str(v)
            for k, v in _mapping(zoning.required("columns"), "columns").items()
        },
        normativa_max_distance=float(
            zoning.optional("max_distance_m", default("normativa_max_distance"))
        ),
        tiles_uri=tiles_uri,
        manifests_uri=str(heights.required("manifests_uri")),
        year=str(heights.required("year")),
        amenities_uri=amenities_uri,
        amenities_normalizer=(
            str(raw_amenities.required("normalizer")) if amenities_uri else ""
        ),
        amenity_file_categories=(
            tuple(map(str, raw_amenities.required("categories")))
            if amenities_uri
            else ()
        ),
        denue_uri=denue_uri,
        denue_municipio=str(denue.required("municipio")),
        denue_encoding=str(denue.optional("encoding", default("denue_encoding"))),
        existing_land_use_uri=existing_uri,
        existing_land_use_column=(
            str(existing.required("column")) if existing_uri else ""
        ),
        existing_land_use_max_distance=float(
            existing.optional(
                "max_distance_m", default("existing_land_use_max_distance")
            )
        ),
        default_capacity=float(
            amenities.optional("default_capacity", default("default_capacity"))
        ),
        floor_share_by_land_use=shares,
        streets=network,
        street_lighting=lighting,
        sidewalks=sidewalks,
        bike_lanes=bike_lanes,
        road_hierarchy=hierarchy,
        tree_canopy=canopy,
        transit_stops=transit,
        osm_transit_uri=osm_transit_uri,
        lot_max_distance_m=float(
            points.optional("lot_max_distance_m", default("lot_max_distance_m"))
        ),
        **{
            field: float(lots.optional(field, default(field)))
            for field in (
                "presence_threshold",
                "height_percentile",
                "average_level_height",
                "gsd_pixel",
                "mf_min_units",
            )
        },
    )
    for section in (
        blocks, census, parcels, zoning, heights, raw_amenities, denue, existing,
        streets, lots, amenities, points, space_allocation, sources, params, config,
    ):  # fmt: skip
        section.done()
    # Imported here: raw_amenities needs geopandas, the presets do not.
    from reimagina_test_port.ingestion.raw_amenities import NORMALIZERS

    if amenities_uri and preset.amenities_normalizer not in NORMALIZERS:
        msg = (
            f"{path.name}: sources.amenities: unknown normalizer "
            f"{preset.amenities_normalizer!r}; known: {sorted(NORMALIZERS)}"
        )
        raise CityConfigError(msg)
    from reimagina_test_port.ingestion.crosswalk import AMENITY_CATEGORIES

    if unknown := sorted(set(preset.amenity_file_categories) - set(AMENITY_CATEGORIES)):
        msg = f"{path.name}: sources.amenities: unknown categories {unknown}"
        raise CityConfigError(msg)
    if preset.key != path.stem:
        msg = f"{path.name}: city is {preset.key!r}, the file must be {preset.key}.yaml"
        raise CityConfigError(msg)
    return preset


def load(folder: Path = FOLDER) -> dict[str, CityPreset]:
    """Every ``*.yaml`` preset of ``folder``, by city key."""
    return {path.stem: from_yaml(path) for path in sorted(folder.glob("*.yaml"))}


CITIES = load()
