"""Lyra nodes that build a city's baseline from the data lake and write it into a
Reimagina baseline scenario: reimagina_baseline, reimagina_baseline_elements and
reimagina_baseline_write; reimagina_baseline_append adds to an existing one. The
elements are blocks, lots, amenities, establishments, rights of way (reimagina_baseline_streets, over the street
network) and public transport stops (reimagina_baseline_transit_stops). Its street network: reimagina_street_network,
reimagina_street_network_tables and reimagina_street_network_write
(ingestion/network.py)."""

from typing import Literal

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
import shapely
from lyra.contracts.errors import MetricInputError
from lyra.sdk import Dependency, MetricParameters, RunContext, metric
from pydantic import Field

from reimagina_test_port.common.nodes import (
    CRS,
    DATABASE,
    DATABASE_AND_LAKE,
    LAKE,
    as_declared,
    table_schema,
    timed,
)
from reimagina_test_port.common.schema import UNITS, identity_columns
from reimagina_test_port.indicators.accessibility.nodes import (
    EDGES_DECLARATION,
    NODES_DECLARATION,
)
from reimagina_test_port.ingestion.cities import CITIES
from reimagina_test_port.ingestion.points import (
    AMENITY_ATTRIBUTES,
    ESTABLISHMENT_ATTRIBUTES,
)

# One per YAML in ingestion/cities.
CityName = Literal[tuple(CITIES)]  # ty: ignore[invalid-type-form]


class BaselineParameters(MetricParameters):
    """City whose baseline is built from the data lake."""

    city: CityName = Field(description="City preset (ingestion/cities/<city>.yaml).")
    network_uri: str | None = Field(
        default=None,
        description=(
            "Optional GeoParquet of street lines (az:// or a path) used as the whole "
            "network instead of OpenStreetMap: from and to (integer node ids), "
            "highway, name, lanes and oneway (text), one-way streets drawn in their "
            "sense of travel. Nothing is downloaded; refresh_osm does not apply."
        ),
    )


def point_declaration(attributes: dict[str, str]) -> pa.DataFrameSchema:
    """Identity, amenity or establishment attributes and EPSG:4326 points."""
    units = {
        "capacity": "count",
        "num_workers": "count",
        "area_m2": "m**2",
        "tree_coverage": "percent",
    }
    return table_schema(
        columns=[
            *identity_columns(),
            *(
                pa.Column(
                    "str" if kind == "text" else "float64",
                    name=key,
                    nullable=True,
                    description=key.replace("_", " "),
                    metadata={"unit": None if kind == "text" else units[key]},
                )
                for key, kind in attributes.items()
            ),
        ],
        geometry="geometry",
    )


RIGHT_OF_WAY_DECLARATION = table_schema(
    columns=[
        *identity_columns(),
        pa.Column(
            "str",
            name="bands.use",
            nullable=True,
            description="The street's bands, left to right, as a JSON list: sidewalk, lanes "
            "(all traffic lanes), shared_lanes (the lanes, shared with bikes), "
            "protected_bike_lane (its own band), median.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="bands.share",
            nullable=True,
            description="Each band's share (0-100) of the width, as a JSON list.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="bands.dir",
            nullable=True,
            description="Each band's direction of travel (fwd or back, along its axis), as a "
            "JSON list; only with sources.streets.params.geometry: osm2streets_native.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="sidewalks",
            nullable=True,
            description="Share of its block faces with a sidewalk.",
            metadata={"unit": "percent"},
        ),
        pa.Column(
            "float64",
            name="streetlights",
            nullable=True,
            description="Share of its block faces with street lighting.",
            metadata={"unit": "percent"},
        ),
        pa.Column(
            "float64",
            name="major_road",
            nullable=True,
            description="1 if the street is a major road, else 0: by the city's road hierarchy "
            "(sources.road_hierarchy, IMIP's) if it has one, else by OpenStreetMap's class "
            "(sources.streets.params.major_osm).",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="tree_coverage",
            nullable=True,
            description="Share of its area under tree canopy (Meta's canopy height); only a "
            "street drawn as a polygon has one.",
            metadata={"unit": "percent"},
        ),
        pa.Column(
            "str",
            name="axis",
            nullable=True,
            description="Its axis, a GeoJSON LineString (EPSG:4326) as JSON; only with "
            "sources.streets.params.geometry: osm2streets_native.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="width_m",
            nullable=True,
            description="Its width, lot front to lot front, that its bands share; only with "
            "sources.streets.params.geometry: osm2streets_native.",
            metadata={"unit": "m"},
        ),
        pa.Column(
            "str",
            name="corridor",
            nullable=True,
            description="The corridor it is part of (the streets of its name joined at "
            'junctions), as JSON: {"id": ..., "name": ...}, the id the same for '
            "all its streets; only with sources.streets.params.geometry: "
            "osm2streets_native.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="network",
            nullable=True,
            description='Its edges of the street network, as JSON: {"edges": [[from, to, '
            'length_m], ...], "nodes": [[id, lon, lat], ...]} (EPSG:4326). A scenario\'s '
            "road network is built from them.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)
JUNCTION_DECLARATION = table_schema(
    columns=[
        *identity_columns(),
        pa.Column(
            "str",
            name="arms",
            nullable=True,
            description="Ids of the right_of_way elements meeting there, as a JSON list.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="kind",
            nullable=True,
            description="What osm2streets made of it (Intersection, Fork, Connection, Terminus, "
            "MapEdge); only with sources.streets.params.geometry: osm2streets_native.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)
TRANSIT_DECLARATION = table_schema(
    columns=[
        *identity_columns(),
        pa.Column(
            "str",
            name="element_type",
            nullable=True,
            description="bus_stop or station.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="source",
            nullable=True,
            description="Where the stop comes from: IMIP, OSM.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="name",
            nullable=True,
            description="The stop's name, when its source has one.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)
AMENITY_DECLARATION = point_declaration(AMENITY_ATTRIBUTES)
ESTABLISHMENT_DECLARATION = point_declaration(ESTABLISHMENT_ATTRIBUTES)


def baseline_declaration(*, blocks: bool) -> pa.DataFrameSchema:
    """Identity, element attributes and EPSG:4326 geometry."""
    identity = identity_columns()
    if blocks:
        attributes = [
            pa.Column(
                "float64",
                name="vivtot",
                nullable=True,
                description="Census dwellings of the block.",
                metadata={"unit": "count"},
            ),
            pa.Column(
                "float64",
                name="housing.people_per_household",
                nullable=True,
                description="Census average occupants per inhabited dwelling.",
                metadata={"unit": "count"},
            ),
            pa.Column(
                "float64",
                name="lot.size_m2",
                nullable=True,
                description="Target area of each lot it is subdivided into (unset when loaded).",
                metadata={"unit": "m**2"},
            ),
            pa.Column(
                "float64",
                name="lot.frontage_m",
                nullable=True,
                description="Target lot frontage (unset when loaded).",
                metadata={"unit": "m"},
            ),
        ]
    else:
        units = {
            "housing.unit_size_m2": "m**2",
            "housing.people_per_household": "count",
            "occupancy_rate": "dimensionless",
            "housing.floor_share": "percent",
            "tree_coverage": "percent",
        }
        attributes = [
            pa.Column(
                "str" if key in TEXT_ATTRIBUTES else "float64",
                name=key,
                nullable=True,
                description=key.replace("_", " "),
                metadata={
                    "unit": None if key in TEXT_ATTRIBUTES else (units | UNITS)[key]
                },
            )
            for key in BASELINE_LOT_ATTRIBUTES
        ]
    return table_schema(columns=[*identity, *attributes], geometry="geometry")


TEXT_ATTRIBUTES = {"land_use", "commerce_type"}
BASELINE_LOT_ATTRIBUTES = [
    "land_use",
    "cos",
    "num_levels",
    "area",
    "housing.unit_size_m2",
    "housing.people_per_household",
    "occupancy_rate",
    "commerce_type",
    "housing.floor_share",
    "tree_coverage",
]


@metric(
    private=True,
    code_revision="1",
    name="reimagina_baseline",
    origins=(LAKE,),
    description=(
        "Build a city's baseline elements from the CFC data lake with "
        "exe_reimagina's rules: INEGI blocks and census, cadastral lots, "
        "normativa, Open Buildings heights, Meta's canopy height (each lot's "
        "tree_coverage), the city's amenity layers (normalized "
        "into the amenities file) and the DENUE. "
        "Blocks are keyed by CVEGEO; lots by their cadastral key. Each DENUE "
        "record is an amenity or an establishment by the SCIAN crosswalk; with "
        "the amenities file's, they go to the nearest lot within 50 m as a point "
        "at its center, and each lot's land use follows from what it holds."
    ),
    outputs={
        "reimagina_baseline_lots": baseline_declaration(blocks=False),
        "reimagina_baseline_blocks": baseline_declaration(blocks=True),
        "reimagina_baseline_amenities": AMENITY_DECLARATION,
        "reimagina_baseline_establishments": ESTABLISHMENT_DECLARATION,
    },
)
def baseline_dataset(
    parameters: BaselineParameters, context: RunContext
) -> dict[str, gpd.GeoDataFrame]:
    """Download the sources into the job's scratch folder and build the tables."""
    # rasterio only where the baseline is built.
    from reimagina_test_port.ingestion import baseline

    def progress(stage: str, current: int, total: int) -> None:
        context.report_progress(stage=stage, current=current, total=total)

    result = baseline.build(CITIES[parameters.city], context.temp_dir, progress)
    context.logger.info("Baseline: %s", result["report"])
    return {
        "reimagina_baseline_lots": as_declared(
            result["lots"], baseline_declaration(blocks=False)
        ),
        "reimagina_baseline_blocks": as_declared(
            result["blocks"], baseline_declaration(blocks=True)
        ),
        "reimagina_baseline_amenities": as_declared(
            result["amenities"], AMENITY_DECLARATION
        ),
        "reimagina_baseline_establishments": as_declared(
            result["establishments"], ESTABLISHMENT_DECLARATION
        ),
    }


@metric(
    code_revision="1",
    name="reimagina_baseline_streets",
    origins=(LAKE,),
    description=(
        "A city's streets as right_of_way elements, one per street of its street "
        "network (reimagina_street_network), with streetlights and sidewalks from the "
        "block faces "
        "near each street and a bike lane band where the street's midpoint lies "
        "near one of the city's bike lanes (sources.street_lighting, "
        "sources.sidewalks, sources.bike_lanes), and whether each is a major road "
        "(sources.road_hierarchy or, without it, OpenStreetMap's class). With "
        "sources.streets.params.refine, the vehicular "
        "streets are fitted to the cadastre's lots instead: one right of way per "
        "stretch from intersection to intersection, centred between the lot fronts, "
        "with bands of the measured width and the lighting and bike lane matches "
        "scaled to it; pedestrian streets stay as above. With "
        "sources.streets.params.geometry: osm2streets_native, osm2streets draws "
        "every street of the network, its section and the junctions between them "
        "(junction elements; empty otherwise), and each street has its axis, width "
        "and the direction of each band."
    ),
    inputs={
        "nodes": Dependency(
            "reimagina_street_network_nodes", producer="reimagina_street_network"
        ),
        "edges": Dependency(
            "reimagina_street_network_edges", producer="reimagina_street_network"
        ),
    },
    outputs={
        "reimagina_baseline_right_of_way": RIGHT_OF_WAY_DECLARATION,
        "reimagina_baseline_junctions": JUNCTION_DECLARATION,
    },
)
def baseline_streets(
    parameters: BaselineParameters,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    context: RunContext,
) -> dict[str, gpd.GeoDataFrame]:
    """Download the lighting and bike lane files into the job's scratch folder and
    build the tables."""
    from reimagina_test_port.ingestion import streets

    city = CITIES[parameters.city]
    # Lyra declares one CRS, so the edges carry their shapes in EPSG:4326 and, for
    # the street fit, exactly as built in the city's CRS (shape_wkb).
    edges = gpd.GeoDataFrame(
        edges.drop(columns=["geometry", "shape_wkb"]),
        geometry=gpd.GeoSeries.from_wkb(edges["shape_wkb"]),
        crs=city.target_crs,
    )
    table = streets.build(city, nodes, edges, context.temp_dir)
    table["network"] = streets.network_attribute(
        table["source_record_ref"],
        nodes,
        edges,
        city.target_crs,
        table.attrs.pop("road_keys", None),
    )
    junctions = table.attrs.pop("junctions", None)
    if not isinstance(junctions, gpd.GeoDataFrame):
        junctions = streets.empty_junctions()
    junctions = as_declared(junctions, JUNCTION_DECLARATION)
    drawn = table.attrs.get("footprints", {})
    if "osm2streets" in drawn:
        context.logger.info(
            "osm2streets: %d streets drawn, %d kept their own polygon, %d junctions",
            drawn["osm2streets"],
            drawn["lost"],
            len(junctions),
        )
    if divided := drawn.get("divided"):
        context.logger.info(
            "Divided roads: %d pairs in %d roads, %d merged into one right of way "
            "(%d carriageways); rejected: %s",
            divided["pairs"],
            divided["divided_roads"],
            divided["merged"],
            divided["carriageways"],
            divided["rejected"],
        )
    fit = table.attrs.get("fit")
    if fit and fit["fitted"]:
        context.logger.info(
            "Streets fitted to the lots: %d (both sides measured: %d), as ever: %d",
            fit["fitted"],
            fit["both_sides"],
            fit["unfitted"],
        )
    context.logger.info(
        "Streets: %d, with streetlights %d, with sidewalks %d, with a bike lane %d",
        len(table),
        int(table["streetlights"].notna().sum()),
        int(table["sidewalks"].notna().sum()),
        int(table["bands.use"].str.contains("shared_lanes|bike_lane").sum()),
    )
    return {
        "reimagina_baseline_right_of_way": table,
        "reimagina_baseline_junctions": junctions,
    }


@metric(
    private=True,
    code_revision="1",
    name="reimagina_baseline_transit_stops",
    origins=(LAKE,),
    description=(
        "A city's public transport stops as bus_stop and station elements, as the "
        "ULI's pt_any: its own layer (sources.transit_stops; Mexicali: IMIP's "
        "equipment category transp without the freight terminals) pooled with "
        "OpenStreetMap's stops by GHSCI's tags (sources.osm_transit_stops, "
        "extracted by scripts/osm_transit.py), each at its own point. Empty "
        "without either source."
    ),
    outputs={"reimagina_baseline_transit_stops": TRANSIT_DECLARATION},
)
def baseline_transit_stops(
    parameters: BaselineParameters, context: RunContext
) -> gpd.GeoDataFrame:
    """Download the sources into the job's scratch folder and build the table."""
    from reimagina_test_port.ingestion import transit

    table = transit.build(CITIES[parameters.city], context.temp_dir / "transit")
    context.logger.info(
        "Transit stops: %s",
        table.groupby(["source", "element_type"]).size().to_dict(),
    )
    return table


BASELINE_INPUTS = {
    "lots": Dependency("reimagina_baseline_lots", producer="reimagina_baseline"),
    "blocks": Dependency("reimagina_baseline_blocks", producer="reimagina_baseline"),
    "amenities": Dependency(
        "reimagina_baseline_amenities", producer="reimagina_baseline"
    ),
    "establishments": Dependency(
        "reimagina_baseline_establishments", producer="reimagina_baseline"
    ),
    "right_of_way": Dependency(
        "reimagina_baseline_right_of_way", producer="reimagina_baseline_streets"
    ),
    "junctions": Dependency(
        "reimagina_baseline_junctions", producer="reimagina_baseline_streets"
    ),
    "transit_stops": Dependency(
        "reimagina_baseline_transit_stops", producer="reimagina_baseline_transit_stops"
    ),
}


@metric(
    code_revision="1",
    name="reimagina_baseline_elements",
    description=(
        "Return a city's baseline lots, blocks, amenities, establishments, "
        "streets, junctions and transit stops as built from the data lake "
        "(reimagina_baseline, reimagina_baseline_streets, "
        "reimagina_baseline_transit_stops). Nothing is written to Reimagina's database."
    ),
    inputs=BASELINE_INPUTS,
    outputs={
        "reimagina_baseline_elements_lots": baseline_declaration(blocks=False),
        "reimagina_baseline_elements_blocks": baseline_declaration(blocks=True),
        "reimagina_baseline_elements_amenities": AMENITY_DECLARATION,
        "reimagina_baseline_elements_establishments": ESTABLISHMENT_DECLARATION,
        "reimagina_baseline_elements_right_of_way": RIGHT_OF_WAY_DECLARATION,
        "reimagina_baseline_elements_junctions": JUNCTION_DECLARATION,
        "reimagina_baseline_elements_transit_stops": TRANSIT_DECLARATION,
    },
)
def baseline_elements(
    parameters: BaselineParameters,
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    amenities: gpd.GeoDataFrame,
    establishments: gpd.GeoDataFrame,
    right_of_way: gpd.GeoDataFrame,
    junctions: gpd.GeoDataFrame,
    transit_stops: gpd.GeoDataFrame,
) -> dict[str, gpd.GeoDataFrame]:
    """The datasets' tables."""
    return {
        "reimagina_baseline_elements_lots": lots,
        "reimagina_baseline_elements_blocks": blocks,
        "reimagina_baseline_elements_amenities": amenities,
        "reimagina_baseline_elements_establishments": establishments,
        "reimagina_baseline_elements_right_of_way": right_of_way,
        "reimagina_baseline_elements_junctions": junctions,
        "reimagina_baseline_elements_transit_stops": transit_stops,
    }


UUID_PATTERN = (
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


class BaselineWriteParameters(BaselineParameters):
    """Baseline scenario to fill, created beforehand in the API."""

    project_id: str = Field(pattern=UUID_PATTERN, description="Project UUID.")
    scenario_id: str = Field(
        pattern=UUID_PATTERN,
        description="Baseline scenario UUID of the project, without forks.",
    )
    dry_run: bool = Field(
        default=False, description="Compute and count the rows, then roll back."
    )


BASELINE_ATTRIBUTES = {
    "lot": {
        key: "text" if key in TEXT_ATTRIBUTES else "number"
        for key in BASELINE_LOT_ATTRIBUTES
    },
    "block": {
        "vivtot": "number",
        "housing.people_per_household": "number",
        "lot.size_m2": "number",
        "lot.frontage_m": "number",
    },
    "amenity": AMENITY_ATTRIBUTES,
    "establishment": ESTABLISHMENT_ATTRIBUTES,
    "right_of_way": {
        "bands.use": "json",
        "bands.share": "json",
        "bands.dir": "json",
        "sidewalks": "number",
        "streetlights": "number",
        "major_road": "number",
        "tree_coverage": "number",
        # Only with sources.streets.params.geometry: osm2streets_native (``baseline_write``
        # leaves them out otherwise).
        "axis": "json",
        "width_m": "number",
        "corridor": "json",
        # Its edges of the street network: a scenario's road network is built from them.
        "network": "json",
    },
    "junction": {"arms": "json", "kind": "text"},
    # Public transport stops (ingestion/transit.py).
    "bus_stop": {"source": "text", "name": "text"},
    "station": {"source": "text", "name": "text"},
    # Fraccionamientos (gated subdivisions) and their accesses: the frontend draws
    # the wall from the outline, its height and the gates.
    "neighborhood": {"name": "text", "source_fid": "number", "wall_height_m": "number"},
    "gate": {"source_id": "number"},
}
TRANSIT_TYPES = ("bus_stop", "station")
# Element type -> column of the write summary with its elements in the scenario.
# The right_of_way attributes only osm2streets_native fills.
NATIVE_ATTRIBUTES = ("axis", "width_m", "corridor", "bands.dir")


def baseline_attributes(
    right_of_way: pd.DataFrame, junctions: pd.DataFrame
) -> dict[str, dict[str, str]]:
    """``BASELINE_ATTRIBUTES`` for ``baseline_write``: a right_of_way's
    ``NATIVE_ATTRIBUTES`` and a junction's only when some element has them (drawn by
    osm2streets_native), so a polygon city adds no catalog rows for them. The rest
    always: an empty ``streetlights`` (a city without street_lighting) is still an
    attribute the app edits."""
    attributes = dict(BASELINE_ATTRIBUTES)
    attributes["right_of_way"] = {
        key: kind
        for key, kind in BASELINE_ATTRIBUTES["right_of_way"].items()
        if key not in NATIVE_ATTRIBUTES
        or (key in right_of_way and right_of_way[key].notna().any())
    }
    attributes["junction"] = {
        key: kind
        for key, kind in BASELINE_ATTRIBUTES["junction"].items()
        if key in junctions and junctions[key].notna().any()
    }
    return attributes


WRITTEN_COLUMNS = {
    "block": "blocks",
    "lot": "lots",
    "amenity": "amenities",
    "establishment": "establishments",
    "right_of_way": "rights_of_way",
    "junction": "junctions",
    "bus_stop": "bus_stops",
    "station": "stations",
    "neighborhood": "neighborhoods",
    "gate": "gates",
}
BASELINE_WRITE_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "int64",
            name=name,
            nullable=False,
            description=description,
            metadata={"unit": "count"},
        )
        for name, description in (
            (
                "elements",
                "Blocks, lots, amenities, establishments, streets, junctions, stops written.",
            ),
            ("elements_created", "Elements new to the database."),
            ("attribute_values", "Attribute values written."),
            ("elements_removed", "Scenario elements no longer in the baseline."),
            ("attributes_added", "attribute_catalog rows added (missing before)."),
            ("indicators_added", "indicator_catalog rows added (missing before)."),
            *(
                (name, f"{name.capitalize()} in the scenario after the write.")
                for name in WRITTEN_COLUMNS.values()
            ),
        )
    ]
    + [
        pa.Column(
            "bool",
            name="dry_run",
            nullable=False,
            description="Whether the changes were rolled back.",
            metadata={"unit": None},
        )
    ]
)


@metric(
    code_revision="1",
    name="reimagina_baseline_write",
    origins=(DATABASE,),
    description=(
        "Build a city's baseline from the data lake (reimagina_baseline) and write "
        "it into an existing baseline scenario of a project: elements, state and "
        "attribute values of blocks, lots, amenities, establishments, streets "
        "(right_of_way, from reimagina_baseline_streets; left out when the city "
        "has none), junctions (junction, from reimagina_baseline_streets; left out "
        "when it has none) and transit stops (bus_stop and station, from "
        "reimagina_baseline_transit_stops; left out when the city has none), in "
        "one transaction. Existing elements are reused "
        "unchanged; running it again replaces the scenario's rows. Missing "
        "attribute_catalog and indicator_catalog rows are added first; existing "
        "ones are left as they are and must be active. Compute indicators "
        "afterwards with reimagina_scenario_write."
    ),
    inputs=BASELINE_INPUTS,
    outputs={"reimagina_baseline_write": BASELINE_WRITE_DECLARATION},
)
def baseline_write(
    parameters: BaselineWriteParameters,
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    amenities: gpd.GeoDataFrame,
    establishments: gpd.GeoDataFrame,
    right_of_way: gpd.GeoDataFrame,
    junctions: gpd.GeoDataFrame,
    transit_stops: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Final node: one summary row."""
    from reimagina_test_port.ingestion import baseline_writer

    tables = {
        "block": blocks,
        "lot": lots,
        "amenity": amenities,
        "establishment": establishments,
        "right_of_way": right_of_way,
    }
    # A city without streets writes none, so its database needs no right_of_way type.
    if right_of_way.empty:
        del tables["right_of_way"]
    # Likewise junctions (only with osm2streets_native).
    if not junctions.empty:
        tables["junction"] = junctions
    attributes = baseline_attributes(right_of_way, junctions)
    # Likewise a city without stops needs no bus_stop or station type.
    for element_type in TRANSIT_TYPES:
        stops = transit_stops[transit_stops["element_type"] == element_type]
        if not stops.empty:
            tables[element_type] = stops
    try:
        counts = baseline_writer.write_baseline(
            parameters.project_id,
            parameters.scenario_id,
            tables,
            attributes,
            dry_run=parameters.dry_run,
        )
    except baseline_writer.BaselineScenarioError as exc:
        raise MetricInputError(
            "reimagina_baseline_write", "parameters.scenario_id", str(exc)
        ) from exc
    by_type = counts.pop("by_type")
    written = {name: by_type.get(t, 0) for t, name in WRITTEN_COLUMNS.items()}
    return pd.DataFrame([{**counts, **written, "dry_run": parameters.dry_run}])


# ------------------------------------------------------------------------ append

APPEND_TYPES = ("amenity", "establishment", *TRANSIT_TYPES)
AppendType = Literal[APPEND_TYPES]  # ty: ignore[invalid-type-form]
# Its inputs without the streets: appending needs no street fit.
APPEND_INPUTS = {
    name: dependency
    for name, dependency in BASELINE_INPUTS.items()
    if name not in ("right_of_way", "junctions")
}


class BaselineAppendParameters(BaselineParameters):
    """What to add to an existing baseline scenario, forks or not."""

    project_id: str = Field(pattern=UUID_PATTERN, description="Project UUID.")
    scenario_id: str = Field(
        pattern=UUID_PATTERN,
        description="Baseline scenario UUID of the project; it may have forks.",
    )
    element_types: list[AppendType] = Field(
        default=[],
        description=(
            "Element types whose missing elements are inserted: amenity, "
            "establishment, bus_stop, station."
        ),
    )
    categories: list[str] | None = Field(
        default=None,
        description=(
            "Only amenities and establishments of these categories (e.g. "
            "police_station, fire_station); all when unset."
        ),
    )
    update_attributes: list[str] = Field(
        default=[],
        description=(
            "Attributes added or updated on the elements the baseline already has, "
            "as <element_type>.<key> (e.g. amenity.tree_coverage, a park's canopy)."
        ),
    )
    dry_run: bool = Field(
        default=False, description="Compute and count the rows, then roll back."
    )


APPEND_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "str",
            name="element_type",
            nullable=False,
            description="Element type.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="attribute",
            nullable=True,
            description="The attribute updated; empty for inserted elements.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="outcome",
            nullable=False,
            description="Elements: inserted, already_present (the baseline has it), "
            "missing_parent (the baseline lacks its lot: left out), "
            "parent_deleted_in_fork (inserted, on a lot a fork deleted). "
            "Attributes: added, updated, unchanged, absent (the baseline lacks "
            "the element).",
            metadata={"unit": None},
        ),
        pa.Column(
            "int64",
            name="count",
            nullable=False,
            description="Rows.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "str",
            name="examples",
            nullable=False,
            description="Up to five of their source_record_ref, comma-separated.",
            metadata={"unit": None},
        ),
        pa.Column(
            "bool",
            name="dry_run",
            nullable=False,
            description="Whether the changes were rolled back.",
            metadata={"unit": None},
        ),
    ]
)


def _append_error(field: str, message: str) -> MetricInputError:
    return MetricInputError("reimagina_baseline_append", f"parameters.{field}", message)


def _of_categories(
    table: gpd.GeoDataFrame, categories: list[str] | None
) -> gpd.GeoDataFrame:
    if categories is None:
        return table
    return table[table["category"].isin(categories)]


@metric(
    code_revision="1",
    name="reimagina_baseline_append",
    origins=(DATABASE,),
    description=(
        "Add to an existing baseline scenario, with forks or not, from the same "
        "build as reimagina_baseline_write (reimagina_baseline and "
        "reimagina_baseline_transit_stops; not the streets): insert the elements "
        "of element_types (amenities and establishments of categories, if given) "
        "it lacks, with their state and attributes, and add or update "
        "update_attributes on the elements it has. Nothing else is changed; forks "
        "see the new elements through the baseline. Elements whose lot the "
        "baseline lacks are left out. One row per element type, attribute and "
        "outcome. Compute indicators afterwards with reimagina_scenario_write, "
        "the baseline first."
    ),
    inputs=APPEND_INPUTS,
    outputs={"reimagina_baseline_append": APPEND_DECLARATION},
)
def baseline_append(
    parameters: BaselineAppendParameters,
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    amenities: gpd.GeoDataFrame,
    establishments: gpd.GeoDataFrame,
    transit_stops: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Final node: the outcomes."""
    from reimagina_test_port.ingestion import baseline_writer
    from reimagina_test_port.ingestion.crosswalk import CATEGORIES

    known = {c for categories in CATEGORIES.values() for c in categories}
    if unknown := sorted(set(parameters.categories or []) - known):
        raise _append_error("categories", f"Unknown categories {unknown}.")
    available = {
        "block": blocks,
        "lot": lots,
        "amenity": amenities,
        "establishment": establishments,
        **{
            element_type: transit_stops[transit_stops["element_type"] == element_type]
            for element_type in TRANSIT_TYPES
        },
    }
    tables = {}
    for element_type in parameters.element_types:
        table = available[element_type]
        if element_type in ("amenity", "establishment"):
            table = _of_categories(table, parameters.categories)
        if not table.empty:
            tables[element_type] = table
    updates: dict[str, tuple[gpd.GeoDataFrame, list[str]]] = {}
    for name in parameters.update_attributes:
        element_type, _, key = name.partition(".")
        if element_type not in available or not key:
            raise _append_error(
                "update_attributes",
                f"{name!r} is not <element_type>.<key> of {sorted(available)}.",
            )
        updates.setdefault(element_type, (available[element_type], []))[1].append(key)
    if not tables and not updates:
        raise _append_error(
            "element_types", "Nothing to add: give element_types or update_attributes."
        )
    try:
        result = baseline_writer.append_baseline(
            parameters.project_id,
            parameters.scenario_id,
            tables,
            BASELINE_ATTRIBUTES,
            updates=updates,
            dry_run=parameters.dry_run,
        )
    except baseline_writer.BaselineScenarioError as exc:
        raise _append_error("scenario_id", str(exc)) from exc
    context.logger.info(
        "Catalog rows added: %d attributes, %d indicators",
        result["attributes_added"],
        result["indicators_added"],
    )
    rows = pd.DataFrame(
        result["outcomes"],
        columns=["element_type", "attribute", "outcome", "count", "examples"],
    )
    for row in rows.itertuples():
        context.logger.info(
            "%s %s %s: %d (%s)",
            row.element_type,
            row.attribute or "",
            row.outcome,
            row.count,
            ", ".join(row.examples),
        )
    return rows.assign(
        examples=rows["examples"].map(", ".join), dry_run=parameters.dry_run
    )


# ------------------------------------------------------------------ street network


class NetworkParameters(BaselineParameters):
    """City whose street network is built, and an optional file of streets."""

    streets_uri: str | None = Field(
        default=None,
        description=(
            "Optional (Geo)Parquet or vector file of street lines (az:// or a path) "
            "that replaces the OpenStreetMap network inside its zone."
        ),
    )
    zone_uri: str | None = Field(
        default=None,
        description=(
            "Optional polygon file of the zone streets_uri replaces; without it, "
            "the streets' convex hull."
        ),
    )
    refresh_osm: bool = Field(
        default=False,
        description=(
            "Download OpenStreetMap again instead of reading the copy saved in the "
            "lake by an earlier run, and replace that copy."
        ),
    )


# The road network's edges with each street's shape (EPSG:4326),
# plus OpenStreetMap's highway, name and lanes (text), which refine fits the streets
# with (ingestion/street_fit.py); none where the network added the edge.
STREET_EDGES_DECLARATION = table_schema(
    columns=[
        *EDGES_DECLARATION.columns.values(),
        pa.Column(
            "str",
            name="highway",
            nullable=True,
            description="OpenStreetMap's highway tag (its first, if several).",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="name",
            nullable=True,
            description="OpenStreetMap's street name.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="lanes",
            nullable=True,
            description="OpenStreetMap's lanes tag, as text (both directions).",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="oneway",
            nullable=True,
            description="OpenStreetMap's oneway tag, as text ('True' / 'False'): the sense of "
            "travel of the streets of a network read from a file or from OSM.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="shape_wkb",
            nullable=False,
            description="The street's shape in the city's metric CRS (its preset's crs), as "
            "hex WKB: geometry is EPSG:4326.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)


def _network_input_error(field: str, message: str) -> MetricInputError:
    return MetricInputError("reimagina_street_network", f"parameters.{field}", message)


@metric(
    private=True,
    code_revision="1",
    name="reimagina_street_network",
    origins=(LAKE,),
    description=(
        "Build a city's street network from scratch: OpenStreetMap's ways over "
        "the convex hull of the city's blocks plus a margin, within its "
        "municipality (sources.streets.boundary_uri), with the city's filter (Mexicali: the "
        "ULI's pedestrian network), in its metric CRS. With streets_uri, those "
        "streets replace the network inside their zone (zone_uri, or their "
        "convex hull) and are sewn to it, as exe_reimagina's Condesa network. "
        "The OpenStreetMap download is saved in the lake beside the H5s and read "
        "from there by later runs (refresh_osm downloads it again). With "
        "network_uri, a file of street lines is the network instead (no download)."
    ),
    outputs={
        "reimagina_street_network_nodes": NODES_DECLARATION,
        "reimagina_street_network_edges": STREET_EDGES_DECLARATION,
    },
)
def street_network(
    parameters: NetworkParameters, context: RunContext
) -> dict[str, pd.DataFrame]:
    """Nodes and edges in the tables reimagina_road_network returns."""
    from reimagina_test_port.common import lake
    from reimagina_test_port.ingestion import network

    city = CITIES[parameters.city]
    if city.streets is None:
        raise _network_input_error(
            "city", f"{city.name} has no sources.streets in its YAML."
        )
    if parameters.network_uri:
        with timed("network file", context.logger):
            nodes, edges = network.read_network(
                lake.download(parameters.network_uri, context.temp_dir / "network"),
                city.target_crs,
            )
    else:
        with timed("blocks", context.logger):
            raw = lake.read_parquet(city.blocks_uri, ["geometry"])
            blocks = gpd.GeoSeries.from_wkb(raw["geometry"], crs="EPSG:4326")
        with timed("OpenStreetMap", context.logger):
            boundary = None
            if city.streets.boundary_uri:
                raw = lake.read_parquet(city.streets.boundary_uri, ["geometry"])
                boundary = gpd.GeoSeries.from_wkb(raw["geometry"], crs="EPSG:4326")
            try:
                nodes, edges = network.osm_network(
                    blocks,
                    city.target_crs,
                    city.streets,
                    boundary,
                    cve_code=city.cve_code,
                    workdir=context.temp_dir / "osm",
                    refresh=parameters.refresh_osm,
                )
            except network.StaleOsmCacheError as error:
                raise _network_input_error("refresh_osm", str(error)) from error
    if parameters.streets_uri:
        folder = context.temp_dir / "streets"
        lines = network.read_geometries(
            lake.download(parameters.streets_uri, folder),
            city.target_crs,
            ("LineString", "MultiLineString"),
        )
        zone = None
        if parameters.zone_uri:
            polygons = network.read_geometries(
                lake.download(parameters.zone_uri, folder),
                city.target_crs,
                ("Polygon", "MultiPolygon"),
            )
            zone = shapely.union_all(polygons.to_numpy())
        with timed("streets merge", context.logger):
            nodes, edges, report = network.merge_streets(
                nodes, edges, lines, city.streets, zone
            )
        context.logger.info("Streets merged: %s", report)
    elif parameters.zone_uri:
        raise _network_input_error("zone_uri", "zone_uri needs streets_uri.")
    lines = network.shapes(nodes, edges)
    return {
        "reimagina_street_network_nodes": nodes.reset_index(),
        "reimagina_street_network_edges": as_declared(
            gpd.GeoDataFrame(
                edges[["from", "to"]]
                .assign(distance=edges["length"], two_way=True)
                .join(edges.reindex(columns=list(network.OSM_TAGS)))
                .assign(shape_wkb=shapely.to_wkb(lines, hex=True)),
                geometry=lines,
                crs=city.target_crs,
            ).to_crs(CRS),
            STREET_EDGES_DECLARATION,
        ),
    }


NETWORK_INPUTS = {
    "nodes": Dependency(
        "reimagina_street_network_nodes", producer="reimagina_street_network"
    ),
    "edges": Dependency(
        "reimagina_street_network_edges", producer="reimagina_street_network"
    ),
}


@metric(
    code_revision="1",
    name="reimagina_street_network_tables",
    description=(
        "Return a city's street network as built (reimagina_street_network), to "
        "inspect it. Nothing is uploaded or written to Reimagina's database."
    ),
    inputs=NETWORK_INPUTS,
    outputs={
        "reimagina_street_network_tables_nodes": NODES_DECLARATION,
        "reimagina_street_network_tables_edges": STREET_EDGES_DECLARATION,
    },
)
def street_network_tables(
    parameters: NetworkParameters, nodes: pd.DataFrame, edges: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """The dataset's tables."""
    return {
        "reimagina_street_network_tables_nodes": nodes,
        "reimagina_street_network_tables_edges": edges,
    }


class NetworkWriteParameters(NetworkParameters):
    """Project whose road_network_uri gets the new network."""

    project_id: str = Field(pattern=UUID_PATTERN, description="Project UUID.")
    dry_run: bool = Field(
        default=False,
        description=(
            "Build the H5 and report, without uploading it or changing the project."
        ),
    )


NETWORK_WRITE_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "int64",
            name="nodes",
            nullable=False,
            description="Network nodes.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "int64",
            name="edges",
            nullable=False,
            description="Network edges.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "str",
            name="road_network_uri",
            nullable=False,
            description="Where the H5 is (or would be, on a dry run).",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="previous_road_network_uri",
            nullable=True,
            description="The project's road_network_uri before this run.",
            metadata={"unit": None},
        ),
        pa.Column(
            "bool",
            name="dry_run",
            nullable=False,
            description="Whether nothing was uploaded or changed.",
            metadata={"unit": None},
        ),
    ]
)


def h5_tables(
    nodes: pd.DataFrame, edges: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The network's tables (reimagina_street_network) as the H5 takes them."""
    return (
        nodes.set_index("id")[["x", "y"]],
        edges.rename(columns={"distance": "length"})[["from", "to", "length"]],
    )


def h5_uri(city_name: str, nodes: pd.DataFrame, edges: pd.DataFrame) -> str:
    """Where reimagina_street_network_write puts this network (``h5_tables``):
    the city's output_prefix and a name from its contents."""
    from reimagina_test_port.ingestion import network

    city = CITIES[city_name]
    if city.streets is None:
        msg = f"{city.name} has no sources.streets in its YAML."
        raise ValueError(msg)
    return (
        f"{city.streets.output_prefix}/{network.h5_name(city.cve_code, nodes, edges)}"
    )


@metric(
    code_revision="1",
    name="reimagina_street_network_write",
    origins=(DATABASE_AND_LAKE,),
    description=(
        "Save a city's street network (reimagina_street_network) as the pandana "
        "H5 the indicators read, upload it to the city's output_prefix in the "
        "lake, named by its contents (an existing file is never overwritten), and "
        "set the project's road_network_uri to it. Recompute indicators "
        "afterwards with reimagina_scenario_write."
    ),
    inputs=NETWORK_INPUTS,
    outputs={"reimagina_street_network_write": NETWORK_WRITE_DECLARATION},
)
def street_network_write(
    parameters: NetworkWriteParameters,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Final node: one summary row."""
    from reimagina_test_port.common import lake
    from reimagina_test_port.ingestion import network

    nodes, edges = h5_tables(nodes, edges)
    uri = h5_uri(parameters.city, nodes, edges)
    path = network.save_h5(nodes, edges, context.temp_dir / uri.rsplit("/", 1)[-1])
    if not parameters.dry_run:
        try:
            lake.upload(path, uri)
        except FileExistsError:
            context.logger.info("%s is already in the lake: the same network", uri)
    try:
        previous = network.set_road_network_uri(
            parameters.project_id, uri, dry_run=parameters.dry_run
        )
    except network.ProjectNotFoundError as exc:
        raise MetricInputError(
            "reimagina_street_network_write", "parameters.project_id", str(exc)
        ) from exc
    context.logger.info("road_network_uri: %s -> %s", previous, uri)
    return pd.DataFrame(
        [
            {
                "nodes": len(nodes),
                "edges": len(edges),
                "road_network_uri": uri,
                "previous_road_network_uri": previous,
                "dry_run": parameters.dry_run,
            }
        ]
    )
