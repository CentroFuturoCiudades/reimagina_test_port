"""Lyra nodes over a Reimagina scenario: reimagina_scenario (its lots and blocks),
reimagina_scenario_pois and reimagina_road_network (accessibility inputs),
reimagina_scenario_rights_of_way (streets input), and the writes
reimagina_scenario_indicators, reimagina_scenario_accessibility,
reimagina_scenario_population_access, reimagina_scenario_poi_diversity,
reimagina_scenario_land_use,
reimagina_scenario_streets, reimagina_scenario_composites and
reimagina_scenario_write."""

import inspect
import logging
from collections.abc import Callable, Mapping
from typing import Any

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.contracts.errors import MetricInputError
from lyra.sdk import Dependency, MetricParameters, RunContext, metric
from pydantic import Field

from reimagina_test_port.common.nodes import (
    DATABASE,
    as_declared,
    table_schema,
    timed,
)
from reimagina_test_port.common.schema import (
    ATTRIBUTES,
    NUMERIC_ATTRIBUTES,
    UNITS,
    source_declaration,
)
from reimagina_test_port.common.vocabulary import DESTINATION_TYPES
from reimagina_test_port.indicators.accessibility import network
from reimagina_test_port.indicators.accessibility.nodes import (
    ACCESSIBILITY_KEYS,
    EDGES_DECLARATION,
    NODES_DECLARATION,
    POIS_DECLARATION,
    SCORE_KEYS,
)
from reimagina_test_port.indicators.land_use.calculation import KEYS as LAND_USE_KEYS
from reimagina_test_port.indicators.population_access.nodes import (
    DIVERSITY_KEYS,
    REACHABLE_JOBS_KEY,
    PoiType,
)
from reimagina_test_port.indicators.public_space.calculation import (
    KEYS as PUBLIC_SPACE_KEYS,
)
from reimagina_test_port.indicators.streets.calculation import KEYS as STREETS_KEYS
from reimagina_test_port.indicators.streets.calculation import SHARE_KEYS, lane_flags
from reimagina_test_port.indicators.walkability.calculation import (
    KEYS as WALKABILITY_KEYS,
)
from reimagina_test_port.scenario import revisions, source, street_network, writer

logger = logging.getLogger(__name__)

# The destinations, plus the category that gives their diversity subcategory, the
# element type and workers of the reachable jobs, and the lot of the job diversity.
# The scenario's tables, as the indicator factories read them.
LOTS = Dependency("reimagina_scenario_lots", producer="reimagina_scenario")
BLOCKS = Dependency("reimagina_scenario_blocks", producer="reimagina_scenario_blocks")
# Lots without their attributes: for what reads only where lots are.
LOT_GEOMETRY = Dependency(
    "reimagina_scenario_lot_geometry", producer="reimagina_scenario_lot_geometry"
)
POIS = Dependency("reimagina_scenario_pois", producer="reimagina_scenario_pois")
NETWORK_NODES = Dependency(
    "reimagina_road_network_nodes", producer="reimagina_road_network"
)
NETWORK_EDGES = Dependency(
    "reimagina_road_network_edges", producer="reimagina_road_network"
)

SCENARIO_POIS_DECLARATION = table_schema(
    columns=[
        *POIS_DECLARATION.columns.values(),
        pa.Column(
            "str",
            name="category",
            nullable=True,
            description="The element's category; missing without one.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="element_type",
            nullable=False,
            description="amenity or establishment.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="num_workers",
            nullable=True,
            description="The element's workers; missing without a value.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "float64",
            name="area_m2",
            nullable=True,
            description="The element's area (a public space's); missing without a value.",
            metadata={"unit": "m**2"},
        ),
        pa.Column(
            "float64",
            name="tree_coverage",
            nullable=True,
            description="The element's canopy (0-100, a public space's); missing without a value.",
            metadata={"unit": "percent"},
        ),
        pa.Column(
            "str",
            name="parent_id",
            nullable=True,
            description="The element's lot; missing without one.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)


class ScenarioParameters(MetricParameters):
    """Select a Reimagina scenario; forks fall back to their baseline."""

    scenario_id: str = Field(
        pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
        description="Reimagina scenario UUID.",
    )


def node_parameters(
    name: str,
    inputs: Mapping[str, Dependency] | None = None,
    base: type[MetricParameters] | None = None,
) -> type[MetricParameters]:
    """``base`` (ScenarioParameters) with the revisions of the groups node
    ``name`` depends on (scenario.revisions): the scenario graph's Parameters."""
    return revisions.parameters(name, base or ScenarioParameters, inputs)


scenario_revisions = revisions.revisions_metric(ScenarioParameters)


def scenario_error(message: str) -> MetricInputError:
    """Attach source-node and parameter context to scenario failures."""
    return MetricInputError("reimagina_scenario", "parameters.scenario_id", message)


def read_scenario(scenario_id: str) -> dict[str, gpd.GeoDataFrame]:
    """Read effective lots and blocks in the snapshot table contract."""
    try:
        tables = source.read_scenario(scenario_id, ATTRIBUTES)
    except source.ScenarioNotFoundError as exc:
        raise scenario_error(str(exc)) from exc
    if tables["lot"].empty and tables["block"].empty:
        raise scenario_error(f"No block or lot elements for scenario {scenario_id!r}")
    lots = tables["lot"]
    lots[NUMERIC_ATTRIBUTES] = lots[NUMERIC_ATTRIBUTES].astype("float64")
    return {
        "reimagina_scenario_lots": as_declared(lots, source_declaration()),
        "reimagina_scenario_blocks": as_declared(
            tables["block"], source_declaration(blocks=True)
        ),
    }


LOT_VALUES_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "str", name="id", nullable=False, description="Lot ID.",
            metadata={"unit": None},
        ),
        *(
            column
            for name, column in source_declaration().columns.items()
            if name in ATTRIBUTES
        ),
    ]
)  # fmt: skip


_KINDS = {"lots": "lot", "blocks": "block"}


def group_reader(group: str, name: str, output: pa.DataFrameSchema):
    """``name``: a scenario's effective ``group`` (its baseline's rows with its
    own on top), versioned by ``<group>_revision``."""
    kind = _KINDS.get(group, "lot")

    def handler(parameters, context: RunContext):
        with timed(f"read {group.replace('_', ' ')}", context.logger):
            try:
                if group == "lot_attributes":
                    table = source.read_lot_values(parameters.scenario_id, ATTRIBUTES)
                else:
                    table = source.read_geometry(parameters.scenario_id, (kind,))[kind]
            except source.ScenarioNotFoundError as exc:
                raise scenario_error(str(exc)) from exc
        if group == "lot_attributes":
            table[NUMERIC_ATTRIBUTES] = table[NUMERIC_ATTRIBUTES].astype("float64")
        elif kind == "block" and table.empty:
            raise scenario_error(
                f"No block elements for scenario {parameters.scenario_id!r}"
            )
        return as_declared(table, output)

    handler.__annotations__["parameters"] = node_parameters(name)
    what = {
        "lots": "lots (identity, block and geometry, without attributes)",
        "lot_attributes": "lot attribute values",
        "blocks": "blocks",
    }[group]
    return metric(
        private=True,
        code_revision="1",
        name=name,
        description=f"Acquire a scenario's effective {what} from Reimagina.",
        outputs={name: output},
    )(handler)


GROUP_READERS = [
    group_reader(
        "lots", "reimagina_scenario_lot_geometry", source_declaration(blocks=True)
    ),
    group_reader(
        "lot_attributes", "reimagina_scenario_lot_attributes", LOT_VALUES_DECLARATION
    ),
    group_reader(
        "blocks", "reimagina_scenario_blocks", source_declaration(blocks=True)
    ),
]


@metric(
    private=True,
    code_revision="1",
    name="reimagina_scenario",
    description="A scenario's effective lots: their geometry and attributes.",
    inputs={
        "lots": LOT_GEOMETRY,
        "values": Dependency(
            "reimagina_scenario_lot_attributes",
            producer="reimagina_scenario_lot_attributes",
        ),
    },
    outputs={"reimagina_scenario_lots": source_declaration()},
)
def scenario_dataset(
    parameters: node_parameters("reimagina_scenario"),
    lots: gpd.GeoDataFrame,
    values: pd.DataFrame,
) -> gpd.GeoDataFrame:
    """The lot geometry with its attributes, by id."""
    table = source.with_values(lots, values, ATTRIBUTES)
    table[NUMERIC_ATTRIBUTES] = table[NUMERIC_ATTRIBUTES].astype("float64")
    return as_declared(table, source_declaration())


@metric(
    private=True,
    code_revision="1",
    name="reimagina_scenario_pois",
    description=(
        "Acquire a scenario's present amenities and establishments, one row per "
        "active poi_catalog type whose rule they meet."
    ),
    outputs={"reimagina_scenario_pois": SCENARIO_POIS_DECLARATION},
)
def scenario_pois(
    parameters: node_parameters("reimagina_scenario_pois"), context: RunContext
) -> gpd.GeoDataFrame:
    """Destinations of the accessibility model, with baseline fallback."""
    try:
        with timed("read pois", context.logger):
            return as_declared(
                source.read_pois(parameters.scenario_id), SCENARIO_POIS_DECLARATION
            )
    except source.ScenarioNotFoundError as exc:
        raise MetricInputError(
            "reimagina_scenario_pois", "parameters.scenario_id", str(exc)
        ) from exc


@metric(
    private=True,
    code_revision="1",
    name="reimagina_road_network",
    description=(
        "Build the scenario's road network, as node and edge tables, from its streets "
        "(right_of_way): the edges each stores (network), plus the streets a fork "
        "added or moved, sewn to them by their axis. A baseline whose streets store "
        "none (older) falls back to the H5 of its project (projects.road_network_uri)."
    ),
    outputs={
        "reimagina_road_network_nodes": NODES_DECLARATION,
        "reimagina_road_network_edges": EDGES_DECLARATION,
    },
)
def road_network(
    parameters: node_parameters("reimagina_road_network"), context: RunContext
) -> dict[str, pd.DataFrame]:
    """From the database; else download into the job's scratch folder and read the
    H5."""

    def error(message: str) -> MetricInputError:
        return MetricInputError(
            "reimagina_road_network", "parameters.scenario_id", message
        )

    try:
        with timed("read streets", context.logger):
            streets = source.read_street_network(parameters.scenario_id)
    except source.ScenarioNotFoundError as exc:
        raise error(str(exc)) from exc
    if any(row[1] is not None for row in streets):
        with timed("road network", context.logger):
            nodes, edges, report = street_network.build(
                streets,
                source.read_own_gates(parameters.scenario_id),
                source.read_walls(parameters.scenario_id),
            )
        context.logger.info("Road network from the streets: %s", report)
        return {
            "reimagina_road_network_nodes": nodes,
            "reimagina_road_network_edges": edges,
        }
    try:
        uri = source.read_road_network_uri(parameters.scenario_id)
    except source.ScenarioNotFoundError as exc:
        raise error(str(exc)) from exc
    if uri is None:
        raise error(
            f"The streets of scenario {parameters.scenario_id} store no network and "
            "its project has no road_network_uri."
        )
    context.logger.warning(
        "The streets store no network: reading the project's H5 (%s).", uri
    )
    with timed("road network", context.logger):
        tables = network.read_network(network.download(uri, context.temp_dir))
    return {
        "reimagina_road_network_nodes": tables["nodes"],
        "reimagina_road_network_edges": tables["edges"],
    }


RIGHTS_OF_WAY_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "str",
            name="id",
            nullable=False,
            description="Element ID.",
            metadata={"unit": None},
        ),
        pa.Column(
            "boolean",
            name="bike_lane",
            nullable=True,
            description="Whether the right_of_way's bands.use has shared_lanes, a bike_lane or "
            "a protected_bike_lane.",
            metadata={"unit": None},
        ),
        pa.Column(
            "boolean",
            name="protected_bike_lane",
            nullable=True,
            description="Whether the right_of_way's bands.use has a protected_bike_lane.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="streetlights",
            nullable=True,
            description="Share (0-100) of the right_of_way's length with street lighting.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="tree_coverage",
            nullable=True,
            description="Share (0-100) of the right_of_way's area under tree canopy.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="sidewalks",
            nullable=True,
            description="Share (0-100) of the right_of_way's block faces with a sidewalk.",
            metadata={"unit": None},
        ),
        pa.Column(
            "float64",
            name="major_road",
            nullable=True,
            description="1 if the right_of_way is a major road, else 0; null in a baseline from "
            "before the attribute.",
            metadata={"unit": None},
        ),
    ],
    geometry="geometry",
)


def read_elements(
    node: str, scenario_id: str, element_types: list[str], keys: list[str]
) -> gpd.GeoDataFrame:
    try:
        return source.read_elements(scenario_id, element_types, keys)
    except source.ScenarioNotFoundError as exc:
        raise MetricInputError(node, "parameters.scenario_id", str(exc)) from exc


@metric(
    private=True,
    code_revision="1",
    name="reimagina_scenario_rights_of_way",
    description=(
        "Acquire a scenario's present streets (right_of_way): whether their "
        "bands.use has a bike lane and a protected one, and their streetlights, "
        "tree_coverage, sidewalks and whether they are major roads."
    ),
    outputs={"reimagina_scenario_rights_of_way": RIGHTS_OF_WAY_DECLARATION},
)
def scenario_rights_of_way(
    parameters: node_parameters("reimagina_scenario_rights_of_way"), context: RunContext
) -> gpd.GeoDataFrame:
    """Streets (polygons; an older baseline's, lines), with baseline fallback; a list column has no Lyra type, so
    bands.use leaves as two flags."""
    with timed("read streets", context.logger):
        streets = read_elements(
            "reimagina_scenario_rights_of_way",
            parameters.scenario_id,
            ["right_of_way"],
            ["bands.use", *SHARE_KEYS.values(), "major_road"],
        )
    table = streets[["id"]].join(lane_flags(streets["bands.use"]))
    for key in SHARE_KEYS.values():
        table[key] = pd.to_numeric(streets[key]).astype("float64")
    table["major_road"] = pd.to_numeric(streets["major_road"]).astype("float64")
    return as_declared(
        gpd.GeoDataFrame(table, geometry=streets.geometry), RIGHTS_OF_WAY_DECLARATION
    )


class WriteParameters(ScenarioParameters):
    """Scenario to write, with exe_reimagina's job options."""

    dry_run: bool = Field(
        default=False,
        description="Compute and count the changes, then roll them back.",
    )
    job_run_id: str | None = Field(
        default=None,
        description=(
            "UUID of the Reimagina job_run that requested this run; recorded on "
            "written values when that job_run exists."
        ),
    )
    full: bool = Field(
        default=False,
        description=(
            "Send every value instead of only those a fork may have changed. "
            "Slower; for after the baseline's values were computed another way."
        ),
    )


WRITE_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "int64",
            name="elements",
            nullable=False,
            description="Blocks and lots of the scenario.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "int64",
            name="values_written",
            nullable=False,
            description="Values inserted or changed; unchanged values are not rewritten.",
            metadata={"unit": "count"},
        ),
        pa.Column(
            "int64",
            name="values_cleared",
            nullable=False,
            description="Scenario values removed because they match the baseline, are "
            "empty in a baseline scenario, or belong to an absent element.",
            metadata={"unit": "count"},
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
BUILT_FORM_KEYS = dict.fromkeys(UNITS, "number")
ACCESSIBILITY_WRITE_KEYS = {
    key: "text" if key == "farthest_amenity" else "number" for key in ACCESSIBILITY_KEYS
}
# accessibility_<type> is a percentile rank among all blocks: a change anywhere
# shifts every block in between by ~1/blocks. A fork keeps the baseline's value
# where its own differs by less than this, so it stores the blocks that changed.
ACCESSIBILITY_SCORE_TOLERANCE = 0.001
ACCESSIBILITY_WRITE_TOLERANCES = dict.fromkeys(
    SCORE_KEYS, ACCESSIBILITY_SCORE_TOLERANCE
)


def write_group(
    parameters: WriteParameters,
    tables: dict[str, gpd.GeoDataFrame],
    keys: dict[str, str],
    *,
    node: str,
    prepare: Callable[[Any], Any] | None = None,
    tolerances: dict[str, float] | None = None,
    log: Any = logger,
) -> pd.DataFrame:
    """Write one group of keys (built-form or accessibility) in its own transaction.

    ``tables`` maps each element type written (``lot``, ``block``) to its values.
    On that transaction, before the catalog check, the keys' missing
    ``indicator_catalog`` rows are added (``catalogs.register_indicators``: a key
    new to the plugin needs no new baseline), then ``prepare`` runs.
    """
    from reimagina_test_port.ingestion import catalogs

    def register(cur: Any) -> Any:
        added = catalogs.register_indicators(cur, keys, tables)
        if added:
            log.info("indicator_catalog rows added: %d", added)
        return prepare(cur) if prepare is not None else added

    with timed("prepare values", log):
        values = pd.concat(
            [
                writer.long_values(table, element_type, keys)
                for element_type, table in tables.items()
            ],
            ignore_index=True,
        )
    try:
        written, cleared = writer.write_indicators(
            parameters.scenario_id,
            values,
            keys,
            tolerances=tolerances,
            full=parameters.full,
            job_run_id=parameters.job_run_id,
            dry_run=parameters.dry_run,
            prepare=register,
            log=log,
        )
    except writer.ScenarioNotFoundError as exc:
        raise MetricInputError(node, "parameters.scenario_id", str(exc)) from exc
    return pd.DataFrame(
        [
            {
                "elements": sum(len(table) for table in tables.values()),
                "values_written": written,
                "values_cleared": cleared,
                "dry_run": parameters.dry_run,
            }
        ]
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_indicators",
    origins=(DATABASE,),
    description=(
        "Compute a scenario's built-form indicators and write them to Reimagina's "
        "element_state_indicator_value. Only keys active in indicator_catalog are "
        "written; a fork stores only values that differ from its baseline; "
        "unchanged values are not rewritten, so repeating it changes nothing. "
        "Accessibility values are not touched."
    ),
    inputs={
        "lots": Dependency(
            "reimagina_built_form_lots", producer="reimagina_built_form"
        ),
        "blocks": Dependency(
            "reimagina_built_form_blocks", producer="reimagina_built_form"
        ),
    },
    outputs={"reimagina_scenario_indicators": WRITE_DECLARATION},
)
def scenario_indicators(
    parameters: node_parameters("reimagina_scenario_indicators", base=WriteParameters),
    lots: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Built-form values, in their own transaction."""
    return write_group(
        parameters,
        {"lot": lots, "block": blocks},
        BUILT_FORM_KEYS,
        node="reimagina_scenario_indicators",
        log=context.logger,
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_accessibility",
    origins=(DATABASE,),
    description=(
        "Compute a scenario's accessibility and write it to Reimagina's "
        "element_state_indicator_value, under the same rules as "
        "reimagina_scenario_indicators. Only blocks are written: a lot's "
        "accessibility is its block's. A fork keeps the baseline's "
        "accessibility_<type> where its own differs by less than 0.001. "
        "Built-form values are not touched."
    ),
    inputs={
        "blocks": Dependency(
            "reimagina_accessibility_blocks", producer="reimagina_accessibility"
        )
    },
    outputs={"reimagina_scenario_accessibility": WRITE_DECLARATION},
)
def scenario_accessibility(
    parameters: node_parameters(
        "reimagina_scenario_accessibility", base=WriteParameters
    ),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Block accessibility values, in their own transaction."""
    return write_group(
        parameters,
        {"block": blocks},
        ACCESSIBILITY_WRITE_KEYS,
        node="reimagina_scenario_accessibility",
        tolerances=ACCESSIBILITY_WRITE_TOLERANCES,
        log=context.logger,
    )


class PopulationAccessWriteParameters(WriteParameters):
    """Scenario to write, and the poi_catalog types to write."""

    poi_types: list[PoiType] | None = Field(
        default=None, description="Types to write; all when omitted."
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_population_access",
    origins=(DATABASE,),
    description=(
        "Compute a scenario's population access and write it to Reimagina's "
        "element_state_indicator_value, under the same rules as "
        "reimagina_scenario_indicators. Only blocks are written, and only the keys "
        "of poi_types, so a partial run keeps the stored values of the other types."
    ),
    inputs={
        "blocks": Dependency(
            "reimagina_population_access_blocks", producer="reimagina_population_access"
        )
    },
    outputs={"reimagina_scenario_population_access": WRITE_DECLARATION},
)
def scenario_population_access(
    parameters: node_parameters(
        "reimagina_scenario_population_access", base=PopulationAccessWriteParameters
    ),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Block values of the requested types, in their own transaction."""
    poi_types = (
        DESTINATION_TYPES if parameters.poi_types is None else parameters.poi_types
    )
    keys = {
        f"{prefix}{poi_type}": "number"
        for poi_type in poi_types
        for prefix in ("distance_m_", "population_with_access_")
    }
    return write_group(
        parameters,
        {"block": blocks},
        keys,
        node="reimagina_scenario_population_access",
        log=context.logger,
    )


def block_description(what: str) -> str:
    return (
        f"Compute a scenario's {what} and write it to Reimagina's "
        "element_state_indicator_value, under the same rules as "
        "reimagina_scenario_indicators. Only blocks are written; other indicators "
        "are not touched."
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_land_use",
    origins=(DATABASE,),
    description=block_description(
        "net residential density, commercial land share and land use mix"
    ),
    inputs={
        "blocks": Dependency("reimagina_land_use_blocks", producer="reimagina_land_use")
    },
    outputs={"reimagina_scenario_land_use": WRITE_DECLARATION},
)
def scenario_land_use(
    parameters: node_parameters("reimagina_scenario_land_use", base=WriteParameters),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(LAND_USE_KEYS, "number"),
        node="reimagina_scenario_land_use",
        log=context.logger,
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_streets",
    origins=(DATABASE,),
    description=block_description(
        "bike lane and street lighting coverage and street connectivity"
    ),
    inputs={
        "blocks": Dependency("reimagina_streets_blocks", producer="reimagina_streets")
    },
    outputs={"reimagina_scenario_streets": WRITE_DECLARATION},
)
def scenario_streets(
    parameters: node_parameters("reimagina_scenario_streets", base=WriteParameters),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(STREETS_KEYS, "number"),
        node="reimagina_scenario_streets",
        log=context.logger,
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_public_space",
    origins=(DATABASE,),
    description=block_description("LPUGS land-area shares"),
    inputs={
        "blocks": Dependency(
            "reimagina_public_space_blocks", producer="reimagina_public_space"
        )
    },
    outputs={"reimagina_scenario_public_space": WRITE_DECLARATION},
)
def scenario_public_space(
    parameters: node_parameters(
        "reimagina_scenario_public_space", base=WriteParameters
    ),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(PUBLIC_SPACE_KEYS, "number"),
        node="reimagina_scenario_public_space",
        log=context.logger,
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_walkability",
    origins=(DATABASE,),
    description=block_description("walkability and its components"),
    inputs={
        "blocks": Dependency(
            "reimagina_walkability_blocks", producer="reimagina_walkability"
        )
    },
    outputs={"reimagina_scenario_walkability": WRITE_DECLARATION},
)
def scenario_walkability(
    parameters: node_parameters("reimagina_scenario_walkability", base=WriteParameters),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(WALKABILITY_KEYS, "number"),
        node="reimagina_scenario_walkability",
        log=context.logger,
    )


def composite_values(tables: dict[str, gpd.GeoDataFrame]) -> pd.DataFrame:
    """One row per element of any composite (``id``, ``parent_id``) and one
    column per composite, ``composite_<name>``: its index there, or missing."""
    from reimagina_test_port.indicators.composites.composite_metric import (
        composite_key,
    )

    rows = pd.concat([table[["id", "parent_id"]] for table in tables.values()])
    result = rows.drop_duplicates("id").reset_index(drop=True)
    ids = result["id"].astype(str)
    for name, table in tables.items():
        index = pd.Series(table["index"].to_numpy(), index=table["id"].astype(str))
        result[composite_key(name)] = index.reindex(ids).to_numpy()
    return result


def composites_write():
    """reimagina_scenario_composites: every composite of composite_config.yaml,
    its index under composite_<name>, in its own transaction. The composites'
    catalog rows are registered from the tree first, in that transaction."""
    from reimagina_test_port.indicators.composites import catalog
    from reimagina_test_port.indicators.composites.composite_metric import (
        ELEMENT_TYPES,
        composite_key,
        composite_outputs,
        output_name,
    )

    element, names = composite_outputs()
    key = {name: composite_key(name) for name in names}
    inputs = {
        key[n]: Dependency(output_name(n, element), producer=f"reimagina_composite_{n}")
        for n in names
    }
    keys = dict.fromkeys(inputs, "number")

    def handler(**arguments: Any) -> pd.DataFrame:
        tables = {name: arguments[key[name]] for name in names}
        return write_group(
            arguments["parameters"],
            {ELEMENT_TYPES[element]: composite_values(tables)},
            keys,
            node="reimagina_scenario_composites",
            prepare=catalog.register,
            log=arguments["context"].logger,
        )

    # Lyra binds dependencies by argument name: one per composite.
    handler.__signature__ = inspect.Signature(
        [
            inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY)
            for key in ["parameters", *inputs, "context"]
        ]
    )
    handler.__annotations__ = {
        "parameters": node_parameters(
            "reimagina_scenario_composites", base=WriteParameters
        ),
        "context": RunContext,
    }
    return metric(
        code_revision="1",
        name="reimagina_scenario_composites",
        origins=(DATABASE,),
        description=(
            "Compute a scenario's composite indicators and write each one's index "
            f"to Reimagina's element_state_indicator_value as composite_<name> "
            f"({', '.join(sorted(keys))}), on {element}, under the same rules as "
            "reimagina_scenario_indicators. Elements outside the composites' "
            "boundary get none. Other indicators are not touched. Their "
            "indicator_catalog and indicator_input rows are registered from the "
            "tree first, in the same transaction. The index is the published one: "
            "every domain weighs 1."
        ),
        inputs=inputs,
        outputs={"reimagina_scenario_composites": WRITE_DECLARATION},
    )(handler)


@metric(
    code_revision="1",
    name="reimagina_scenario_poi_diversity",
    origins=(DATABASE,),
    description=(
        "Compute a scenario's diversity of each set of destinations and write it "
        "and its reachable jobs to Reimagina's element_state_indicator_value as "
        "diversity_<set> and reachable_jobs, under "
        "the same rules as reimagina_scenario_indicators. Only blocks are written."
    ),
    inputs={
        "blocks": Dependency(
            "reimagina_poi_diversity_blocks", producer="reimagina_poi_diversity"
        )
    },
    outputs={"reimagina_scenario_poi_diversity": WRITE_DECLARATION},
)
def scenario_poi_diversity(
    parameters: node_parameters(
        "reimagina_scenario_poi_diversity", base=WriteParameters
    ),
    blocks: gpd.GeoDataFrame,
    context: RunContext,
) -> pd.DataFrame:
    """Block values, in their own transaction."""
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys([*DIVERSITY_KEYS, REACHABLE_JOBS_KEY], "number"),
        node="reimagina_scenario_poi_diversity",
        log=context.logger,
    )


@metric(
    code_revision="1",
    name="reimagina_scenario_write",
    origins=(DATABASE,),
    description=(
        "Compute and write a scenario's built-form indicators, accessibility, "
        "population access, POI diversity, land use, streets, public space, "
        "walkability and composites: "
        "reimagina_scenario_indicators, reimagina_scenario_accessibility, "
        "reimagina_scenario_population_access, reimagina_scenario_poi_diversity, "
        "reimagina_scenario_land_use, reimagina_scenario_streets, "
        "reimagina_scenario_public_space, reimagina_scenario_walkability and "
        "reimagina_scenario_composites, each in its own transaction. The result "
        "adds up all of them."
    ),
    inputs={
        "indicators": Dependency(
            "reimagina_scenario_indicators", producer="reimagina_scenario_indicators"
        ),
        "accessibility": Dependency(
            "reimagina_scenario_accessibility",
            producer="reimagina_scenario_accessibility",
        ),
        "population_access": Dependency(
            "reimagina_scenario_population_access",
            producer="reimagina_scenario_population_access",
        ),
        "poi_diversity": Dependency(
            "reimagina_scenario_poi_diversity",
            producer="reimagina_scenario_poi_diversity",
        ),
        "land_use": Dependency(
            "reimagina_scenario_land_use", producer="reimagina_scenario_land_use"
        ),
        "streets": Dependency(
            "reimagina_scenario_streets", producer="reimagina_scenario_streets"
        ),
        "public_space": Dependency(
            "reimagina_scenario_public_space",
            producer="reimagina_scenario_public_space",
        ),
        "walkability": Dependency(
            "reimagina_scenario_walkability",
            producer="reimagina_scenario_walkability",
        ),
        "composites": Dependency(
            "reimagina_scenario_composites", producer="reimagina_scenario_composites"
        ),
    },
    outputs={"reimagina_scenario_write": WRITE_DECLARATION},
)
def scenario_write(
    parameters: node_parameters("reimagina_scenario_write", base=WriteParameters),
    indicators: pd.DataFrame,
    accessibility: pd.DataFrame,
    population_access: pd.DataFrame,
    poi_diversity: pd.DataFrame,
    land_use: pd.DataFrame,
    streets: pd.DataFrame,
    public_space: pd.DataFrame,
    walkability: pd.DataFrame,
    composites: pd.DataFrame,
) -> pd.DataFrame:
    """Final node: the writes' summary in one row."""
    writes = pd.concat(
        [
            indicators,
            accessibility,
            population_access,
            poi_diversity,
            land_use,
            streets,
            public_space,
            walkability,
            composites,
        ]
    )
    return pd.DataFrame(
        [
            {
                "elements": int(indicators["elements"].iloc[0]),
                "values_written": int(writes["values_written"].sum()),
                "values_cleared": int(writes["values_cleared"].sum()),
                "dry_run": parameters.dry_run,
            }
        ]
    )
