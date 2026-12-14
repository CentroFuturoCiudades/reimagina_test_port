"""Lyra nodes over a Reimagina scenario: reimagina_scenario (its lots and blocks),
reimagina_scenario_pois and reimagina_road_network (accessibility inputs),
reimagina_scenario_rights_of_way (streets input), and the writes
reimagina_scenario_indicators, reimagina_scenario_accessibility,
reimagina_scenario_population_access, reimagina_scenario_poi_diversity,
reimagina_scenario_land_use,
reimagina_scenario_streets, reimagina_scenario_composites and
reimagina_scenario_write; and reimagina_composite_calibration, the composites'
project calibration, which reimagina_scenario_composite_calibration saves."""

import hashlib
import inspect
import json
import logging
from collections.abc import Callable
from typing import Any

import geopandas as gpd
import pandas as pd
from lyra.contracts.errors import MetricInputError
from lyra.sdk import Dependency, MetricParameters, RunContext, metric
from pydantic import Field

from reimagina_test_port.common import lake
from reimagina_test_port.common.nodes import (
    TableColumn,
    TableOutput,
    Unit,
    as_declared,
    column,
    timed,
)
from reimagina_test_port.common.revision import (
    CODE_REVISION,
    DATABASE,
    DATABASE_AND_LAKE,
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
from reimagina_test_port.indicators.streets.calculation import KEYS as STREETS_KEYS
from reimagina_test_port.indicators.streets.calculation import lane_flags
from reimagina_test_port.scenario import source, writer

logger = logging.getLogger(__name__)

# The destinations, plus the category that gives their diversity subcategory, the
# element type and workers of the reachable jobs, and the lot of the job diversity.
SCENARIO_POIS_DECLARATION = TableOutput(
    columns=[
        *POIS_DECLARATION.columns.values(),
        TableColumn(
            name="category",
            nullable=True,
            type="string",
            unit=None,
            description="The element's category; missing without one.",
        ),
        TableColumn(
            name="element_type",
            type="string",
            unit=None,
            description="amenity or establishment.",
        ),
        column(
            "num_workers",
            "number",
            Unit.COUNT,
            "The element's workers; missing without a value.",
        ),
        column("parent_id", "string", None, "The element's lot; missing without one."),
    ],
    geometry="geometry",
)


class ScenarioParameters(MetricParameters):
    """Select a Reimagina scenario; forks fall back to their baseline."""

    scenario_id: str = Field(
        pattern=r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
        description="Reimagina scenario UUID.",
    )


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


@metric(
    private=True,
    name="reimagina_scenario",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description="Acquire a scenario's effective lots and blocks from Reimagina.",
    outputs={
        "reimagina_scenario_lots": source_declaration(),
        "reimagina_scenario_blocks": source_declaration(blocks=True),
    },
)
def scenario_dataset(
    parameters: ScenarioParameters, context: RunContext
) -> dict[str, gpd.GeoDataFrame]:
    """Acquire both tables once per graph invocation."""
    with timed("read scenario", context.logger):
        return read_scenario(parameters.scenario_id)


@metric(
    private=True,
    name="reimagina_scenario_pois",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "Acquire a scenario's present amenities and establishments, one row per "
        "active poi_catalog type whose rule they meet."
    ),
    outputs={"reimagina_scenario_pois": SCENARIO_POIS_DECLARATION},
)
def scenario_pois(
    parameters: ScenarioParameters, context: RunContext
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
    name="reimagina_road_network",
    code_revision=CODE_REVISION,
    origins=(DATABASE_AND_LAKE,),
    description=(
        "Acquire the road network H5 of the scenario's project "
        "(projects.road_network_uri) as node and edge tables."
    ),
    outputs={
        "reimagina_road_network_nodes": NODES_DECLARATION,
        "reimagina_road_network_edges": EDGES_DECLARATION,
    },
)
def road_network(
    parameters: ScenarioParameters, context: RunContext
) -> dict[str, pd.DataFrame]:
    """Download into the job's scratch folder and read the H5."""

    def error(message: str) -> MetricInputError:
        return MetricInputError(
            "reimagina_road_network", "parameters.scenario_id", message
        )

    try:
        uri = source.read_road_network_uri(parameters.scenario_id)
    except source.ScenarioNotFoundError as exc:
        raise error(str(exc)) from exc
    if uri is None:
        raise error(
            f"The project of scenario {parameters.scenario_id} has no road_network_uri."
        )
    with timed("road network", context.logger):
        tables = network.read_network(network.download(uri, context.temp_dir))
    return {
        "reimagina_road_network_nodes": tables["nodes"],
        "reimagina_road_network_edges": tables["edges"],
    }


RIGHTS_OF_WAY_DECLARATION = TableOutput(
    columns=[
        TableColumn(name="id", type="string", unit=None, description="Element ID."),
        column(
            "bike_lane",
            "boolean",
            None,
            "Whether the right_of_way's bands.use has shared_lanes, a bike_lane or "
            "a protected_bike_lane.",
        ),
        column(
            "protected_bike_lane",
            "boolean",
            None,
            "Whether the right_of_way's bands.use has a protected_bike_lane.",
        ),
        column(
            "streetlights",
            "number",
            None,
            "Share (0-100) of the right_of_way's length with street lighting.",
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
    name="reimagina_scenario_rights_of_way",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "Acquire a scenario's present streets (right_of_way): whether their "
        "bands.use has a bike lane and a protected one, and their streetlights."
    ),
    outputs={"reimagina_scenario_rights_of_way": RIGHTS_OF_WAY_DECLARATION},
)
def scenario_rights_of_way(
    parameters: ScenarioParameters, context: RunContext
) -> gpd.GeoDataFrame:
    """Streets (polygons; an older baseline's, lines), with baseline fallback; a list column has no Lyra type, so
    bands.use leaves as two flags."""
    with timed("read streets", context.logger):
        streets = read_elements(
            "reimagina_scenario_rights_of_way",
            parameters.scenario_id,
            ["right_of_way"],
            ["bands.use", "streetlights"],
        )
    table = streets[["id"]].join(lane_flags(streets["bands.use"]))
    table["streetlights"] = pd.to_numeric(streets["streetlights"]).astype("float64")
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


WRITE_DECLARATION = TableOutput(
    columns=[
        TableColumn(
            name="elements",
            type="integer",
            unit=Unit.COUNT,
            description="Blocks and lots of the scenario.",
        ),
        TableColumn(
            name="values_written",
            type="integer",
            unit=Unit.COUNT,
            description=(
                "Values inserted or changed; unchanged values are not rewritten."
            ),
        ),
        TableColumn(
            name="values_cleared",
            type="integer",
            unit=Unit.COUNT,
            description=(
                "Scenario values removed because they match the baseline, are "
                "empty in a baseline scenario, or belong to an absent element."
            ),
        ),
        TableColumn(
            name="dry_run",
            type="boolean",
            unit=None,
            description="Whether the changes were rolled back.",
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
    name="reimagina_scenario_indicators",
    code_revision=CODE_REVISION,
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
    parameters: WriteParameters,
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
    name="reimagina_scenario_accessibility",
    code_revision=CODE_REVISION,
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
    parameters: WriteParameters,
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
    name="reimagina_scenario_population_access",
    code_revision=CODE_REVISION,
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
    parameters: PopulationAccessWriteParameters,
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
    name="reimagina_scenario_land_use",
    code_revision=CODE_REVISION,
    description=block_description(
        "net residential density, commercial land share and land use mix"
    ),
    inputs={
        "blocks": Dependency("reimagina_land_use_blocks", producer="reimagina_land_use")
    },
    outputs={"reimagina_scenario_land_use": WRITE_DECLARATION},
)
def scenario_land_use(
    parameters: WriteParameters, blocks: gpd.GeoDataFrame, context: RunContext
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(LAND_USE_KEYS, "number"),
        node="reimagina_scenario_land_use",
        log=context.logger,
    )


@metric(
    name="reimagina_scenario_streets",
    code_revision=CODE_REVISION,
    description=block_description(
        "bike lane and street lighting coverage and street connectivity"
    ),
    inputs={
        "blocks": Dependency("reimagina_streets_blocks", producer="reimagina_streets")
    },
    outputs={"reimagina_scenario_streets": WRITE_DECLARATION},
)
def scenario_streets(
    parameters: WriteParameters, blocks: gpd.GeoDataFrame, context: RunContext
) -> pd.DataFrame:
    return write_group(
        parameters,
        {"block": blocks},
        dict.fromkeys(STREETS_KEYS, "number"),
        node="reimagina_scenario_streets",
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


def composite_calibration():
    """reimagina_composite_calibration: on a baseline, each leaf's reference,
    compress stats and count goalposts over its elements (composites/
    calibration.py); on a fork, its project's, read from the JSON the baseline's
    scenario_file row points to, never computed. A fork whose project has none
    fails: it would be scored against another city."""
    from reimagina_test_port.indicators.composites import calibration as calibrations
    from reimagina_test_port.indicators.composites.composite_metric import (
        BOUNDARY,
        CALIBRATION,
        check_tree,
        leaf_sources,
        load_config,
        tree_leaves,
    )

    element, composites, boundary = check_tree(load_config())
    sources = leaf_sources(composites, element)
    leaves = tree_leaves(composites)
    inputs = sources | (
        {"boundary": Dependency(BOUNDARY, producer=BOUNDARY)} if boundary else {}
    )

    def error(field: str, message: str) -> MetricInputError:
        return MetricInputError(CALIBRATION, field, message)

    def handler(**arguments: Any) -> pd.DataFrame:
        scenario_id = arguments["parameters"].scenario_id
        log = arguments["context"].logger
        try:
            _, parent = source.read_project(scenario_id)
            if parent is None:
                tables = {key: arguments[key] for key in sources}
                with timed("composite calibration", log):
                    values = calibrations.calibrate(
                        leaves, tables, arguments.get("boundary")
                    )
                return calibrations.to_table(values, calibrations.COMPUTED)
            uri = source.read_project_file(scenario_id, calibrations.KIND)
        except source.ScenarioNotFoundError as exc:
            raise error("parameters.scenario_id", str(exc)) from exc
        if uri is None:
            raise error(
                "scenario_file",
                f"The project of scenario {scenario_id} has no composite "
                f"calibration (scenario_file kind {calibrations.KIND}): run "
                "reimagina_scenario_composite_calibration on its baseline first.",
            )
        try:
            values = calibrations.from_document(json.loads(lake.read_text(uri)))
        except (OSError, ValueError, TypeError) as exc:
            raise error("scenario_file", f"{uri}: {exc}") from exc
        log.info("composite calibration: %s", uri)
        return calibrations.to_table(values, uri)

    # Lyra binds dependencies by argument name: one per source the leaves read.
    handler.__signature__ = inspect.Signature(
        [
            inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY)
            for key in ["parameters", *inputs, "context"]
        ]
    )
    handler.__annotations__ = {"parameters": ScenarioParameters, "context": RunContext}
    return metric(
        name=CALIBRATION,
        code_revision=CODE_REVISION,
        origins=(DATABASE_AND_LAKE,),
        description=(
            "The composites' calibration of a scenario's project: on a baseline, "
            "each leaf's AMPI reference (its transformed average), compress stats "
            "and, for counts, goalposts, over its "
            f"{element}{' inside the boundary' if boundary else ''}; on a fork, "
            "the baseline's, read from the JSON its scenario_file row "
            f"(kind {calibrations.KIND}) points to; a fork whose project has "
            "none fails."
        ),
        inputs=inputs,
        outputs={CALIBRATION: calibrations.DECLARATION},
    )(handler)


CALIBRATION_WRITE_DECLARATION = TableOutput(
    columns=[
        TableColumn(
            name="uri",
            nullable=True,
            type="string",
            unit=None,
            description="The project's calibration JSON; missing without one.",
        ),
        TableColumn(
            name="leaves", type="integer", unit=Unit.COUNT, description="Leaves set."
        ),
        TableColumn(
            name="saved",
            type="boolean",
            unit=None,
            description="Whether this run uploaded it and pointed scenario_file at it.",
        ),
        TableColumn(
            name="dry_run",
            type="boolean",
            unit=None,
            description="Whether nothing was uploaded or written.",
        ),
    ]
)


def composite_calibration_write():
    """reimagina_scenario_composite_calibration: a baseline's calibration saved
    as the project's JSON in the lake (overwritten) and its scenario_file row; a
    fork saves nothing. The composites' write depends on it: if the upload
    fails, so does the job."""
    from reimagina_test_port.indicators.composites import calibration as calibrations
    from reimagina_test_port.indicators.composites.composite_metric import (
        CALIBRATION,
        composite_outputs,
    )

    element, _ = composite_outputs()
    node = "reimagina_scenario_composite_calibration"

    @metric(
        name=node,
        code_revision=CODE_REVISION,
        origins=(DATABASE_AND_LAKE,),
        description=(
            "Save a baseline's composite calibration (reimagina_composite_"
            "calibration) as its project's JSON in the lake, overwriting it, and "
            "point the baseline's scenario_file row (kind "
            f"{calibrations.KIND}) at it. A fork saves nothing: it reads its "
            "project's. A dry run saves nothing either."
        ),
        inputs={"calibration": Dependency(CALIBRATION, producer=CALIBRATION)},
        outputs={node: CALIBRATION_WRITE_DECLARATION},
    )
    def handler(
        parameters: WriteParameters, calibration: pd.DataFrame, context: RunContext
    ) -> pd.DataFrame:
        try:
            project_id, parent = source.read_project(parameters.scenario_id)
        except source.ScenarioNotFoundError as exc:
            raise MetricInputError(node, "parameters.scenario_id", str(exc)) from exc
        values = calibrations.from_table(calibration)
        saved = parent is None and not parameters.dry_run
        if parent is None:
            uri = calibrations.calibration_uri(project_id)
        else:
            origins = calibration["origin"].dropna()
            uri = origins.iloc[0] if len(origins) and origins.iloc[0] else None
        if saved:
            document = calibrations.document(
                values, project_id, parameters.scenario_id, element
            )
            text = json.dumps(document, indent=2, sort_keys=True)
            path = context.temp_dir / f"{project_id}.json"
            path.write_text(text, encoding="utf-8")
            with timed("upload composite calibration", context.logger):
                lake.upload(path, uri, overwrite=True)
            writer.write_scenario_file(
                parameters.scenario_id,
                calibrations.KIND,
                uri,
                content_hash=hashlib.sha256(text.encode()).hexdigest(),
                job_run_id=parameters.job_run_id,
            )
            context.logger.info("composite calibration saved: %s", uri)
        return pd.DataFrame(
            [
                {
                    "uri": uri,
                    "leaves": len(values),
                    "saved": saved,
                    "dry_run": parameters.dry_run,
                }
            ]
        )

    return handler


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
    # Only so that a failed save of the calibration fails the write.
    inputs["calibration"] = Dependency(
        "reimagina_scenario_composite_calibration",
        producer="reimagina_scenario_composite_calibration",
    )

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
    handler.__annotations__ = {"parameters": WriteParameters, "context": RunContext}
    return metric(
        name="reimagina_scenario_composites",
        code_revision=CODE_REVISION,
        description=(
            "Compute a scenario's composite indicators and write each one's index "
            f"to Reimagina's element_state_indicator_value as composite_<name> "
            f"({', '.join(sorted(keys))}), on {element}, under the same rules as "
            "reimagina_scenario_indicators. Elements outside the composites' "
            "boundary get none. Other indicators are not touched. Their "
            "indicator_catalog and indicator_input rows are registered from the "
            "tree first, in the same transaction. Runs after the project's "
            "calibration is saved (reimagina_scenario_composite_calibration)."
        ),
        inputs=inputs,
        outputs={"reimagina_scenario_composites": WRITE_DECLARATION},
    )(handler)


@metric(
    name="reimagina_scenario_poi_diversity",
    code_revision=CODE_REVISION,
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
    parameters: WriteParameters,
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
    name="reimagina_scenario_write",
    code_revision=CODE_REVISION,
    origins=(DATABASE,),
    description=(
        "Compute and write a scenario's built-form indicators, accessibility, "
        "population access, POI diversity, land use, streets and composites: "
        "reimagina_scenario_indicators, reimagina_scenario_accessibility, "
        "reimagina_scenario_population_access, reimagina_scenario_poi_diversity, "
        "reimagina_scenario_land_use, reimagina_scenario_streets and "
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
        "composites": Dependency(
            "reimagina_scenario_composites", producer="reimagina_scenario_composites"
        ),
    },
    outputs={"reimagina_scenario_write": WRITE_DECLARATION},
)
def scenario_write(
    parameters: WriteParameters,
    indicators: pd.DataFrame,
    accessibility: pd.DataFrame,
    population_access: pd.DataFrame,
    poi_diversity: pd.DataFrame,
    land_use: pd.DataFrame,
    streets: pd.DataFrame,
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
