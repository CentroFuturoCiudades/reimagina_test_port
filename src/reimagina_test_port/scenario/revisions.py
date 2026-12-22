"""Revisions of a scenario's data, by group, so Lyra reuses what did not change.

Lyra keys a node's saved result by its name, ``code_revision``, parameters and
inputs, before reading any data: it cannot tell that a scenario changed in
Postgres. So each reader takes, besides ``scenario_id``, the revision of the
group of data it reads (``<group>_revision``), and every node takes the revisions
of the groups it depends on (``NODE_GROUPS``), which Lyra forwards by name from
the node that consumes it. Editing a lot's attributes changes
``lot_attributes_revision`` only: Lyra computes again the nodes that depend on
them and reuses the rest, from this run or an earlier one.

A revision fingerprints the rows of its group in the scenario and its baseline:
their count and last ``updated_at``, per scenario (``read_revisions``). Whoever
starts a run reads them first, with ``reimagina_scenario_revisions`` or
``revision_parameters``, and passes them as parameters. A revision left out takes a
value of that run alone, so whatever depends on its group is computed again: a
caller that knows nothing of revisions never gets a stale result. ``reuse=False``
(Lyra) computes everything again whatever the revisions.

The writers are not reused: what they write depends on what Reimagina already
stores (``element_state_indicator_value``), which no revision follows. They run
every time, over reused results, and write only the differences.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Any
from uuid import uuid4

import pandas as pd
import pandera.pandas as pa
import psycopg
from lyra.sdk import Dependency, MetricParameters, RunContext, metric
from psycopg import sql
from pydantic import Field, create_model

from reimagina_test_port.common.nodes import DATABASE, table_schema, timed
from reimagina_test_port.scenario import source

# The groups of a scenario's data, each read by its own node.
GROUPS = (
    "lots",  # lot elements: identity, parent block and geometry
    "lot_attributes",  # lot attribute values
    "blocks",  # block elements and their attributes
    "pois",  # amenities, establishments, transit stops and poi_catalog
    "rights_of_way",  # streets
    "accesses",  # gates and the neighborhoods they belong to
    "network",  # the project's road network H5
)
# Element types -> the group their element_state and attribute rows belong to.
ELEMENT_GROUPS = {
    "lot": ("lots", "lot_attributes"),
    "block": ("blocks", "blocks"),
    "amenity": ("pois", "pois"),
    "establishment": ("pois", "pois"),
    "bus_stop": ("pois", "pois"),
    "station": ("pois", "pois"),
    "right_of_way": ("rights_of_way", "rights_of_way"),
    "gate": ("accesses", "accesses"),
    "neighborhood": ("accesses", "accesses"),
}

# The road network is built from the streets and the gates, or read from the H5.
_ROAD_NETWORK = {"network", "rights_of_way", "accesses"}

_READERS = {
    "reimagina_scenario_lot_geometry": {"lots"},
    "reimagina_scenario_lot_attributes": {"lot_attributes"},
    "reimagina_scenario_blocks": {"blocks"},
    "reimagina_scenario_pois": {"pois"},
    "reimagina_road_network": _ROAD_NETWORK,
    "reimagina_scenario_rights_of_way": {"rights_of_way"},
}
_LOTS = {"lots", "lot_attributes"}
_BUILT_FORM = _LOTS | {"blocks"}
_ENTRIES = {"lots"} | _ROAD_NETWORK
_DISTANCES = _ENTRIES | {"pois"}
_ALL = set(GROUPS)
# Each node of the scenario graph -> the groups it depends on, its own reads and
# its inputs'. Composites, whose names come from composite_config.yaml, take
# their inputs' (``parameters``). tests/test_revisions.py checks it against the
# graph.
NODE_GROUPS: dict[str, frozenset[str]] = {
    name: frozenset(groups)
    for name, groups in {
        **_READERS,
        "reimagina_scenario": _LOTS,
        "reimagina_lot_built_form": _LOTS,
        "reimagina_built_form": _BUILT_FORM,
        "reimagina_land_use": _BUILT_FORM,
        "reimagina_lot_entries": _ENTRIES,
        "reimagina_nearest_poi_distance": _DISTANCES,
        "reimagina_accessibility": _BUILT_FORM | {"pois"} | _ROAD_NETWORK,
        "reimagina_poi_diversity": _BUILT_FORM | _DISTANCES,
        "reimagina_population_access": _BUILT_FORM | _DISTANCES,
        "reimagina_access_scores": _BUILT_FORM | _DISTANCES,
        "reimagina_walkability": _BUILT_FORM | _DISTANCES,
        "reimagina_public_space": _BUILT_FORM | _DISTANCES,
        "reimagina_streets": {"blocks"} | _ROAD_NETWORK,
        "reimagina_scenario_indicators": _BUILT_FORM,
        "reimagina_scenario_land_use": _BUILT_FORM,
        "reimagina_scenario_accessibility": _BUILT_FORM | {"pois"} | _ROAD_NETWORK,
        "reimagina_scenario_poi_diversity": _BUILT_FORM | _DISTANCES,
        "reimagina_scenario_population_access": _BUILT_FORM | _DISTANCES,
        "reimagina_scenario_walkability": _BUILT_FORM | _DISTANCES,
        "reimagina_scenario_public_space": _BUILT_FORM | _DISTANCES,
        "reimagina_scenario_streets": {"blocks"} | _ROAD_NETWORK,
        # Every composite, and so every group.
        "reimagina_scenario_composites": _ALL,
        "reimagina_scenario_write": _ALL,
        # The config's boundary is no scenario data.
        "reimagina_composite_boundary": set(),
    }.items()
}


def field(group: str) -> str:
    return f"{group}_revision"


def fields_of(groups: Iterable[str]) -> list[str]:
    """The parameters that version ``groups``: each one's revision."""
    return [field(g) for g in sorted(set(groups))]


def _unknown_revision() -> str:
    """A revision no other run has. Lyra fills it in the node that is run and
    forwards it, so all the nodes of the run share it."""
    return f"unknown-{uuid4().hex}"


def _revision(description: str) -> tuple[type, Any]:
    return (
        str,
        Field(
            default_factory=_unknown_revision,
            min_length=1,
            description=(
                f"Revision of {description} (reimagina_scenario_revisions): Lyra "
                "reuses results computed with the same revision. Left out, "
                "everything that depends on it is computed again."
            ),
        ),
    )


def _fields(groups: Iterable[str]) -> dict[str, Any]:
    return {
        field(group): _revision(f"the scenario's {group.replace('_', ' ')}")
        for group in sorted(groups)
    }


@cache
def parameters_for(
    groups: frozenset[str], base: type[MetricParameters]
) -> type[MetricParameters]:
    """``base`` with the parameters that version ``groups`` (``fields_of``)."""
    unknown = groups - set(GROUPS)
    if unknown:
        msg = f"Unknown revision groups: {sorted(unknown)}"
        raise ValueError(msg)
    fields = _fields(groups)
    suffix = "".join(g.title().replace("_", "") for g in sorted(groups)) or "None"
    return create_model(f"{base.__name__}{suffix}", __base__=base, **fields)


def groups_of(
    name: str, inputs: Mapping[str, Dependency] | None = None
) -> frozenset[str]:
    """The groups node ``name`` depends on: ``NODE_GROUPS``'s, or else its
    ``inputs``' producers', together (then recorded for its consumers)."""
    if name not in NODE_GROUPS:
        producers = {dependency.producer for dependency in (inputs or {}).values()}
        unknown = sorted(
            producer for producer in producers if producer not in NODE_GROUPS
        )
        if unknown or not producers:
            msg = (
                f"No revision groups for node {name!r}: add it to NODE_GROUPS "
                f"(inputs from {unknown or 'no node'})."
            )
            raise KeyError(msg)
        NODE_GROUPS[name] = frozenset().union(*(NODE_GROUPS[p] for p in producers))
    return NODE_GROUPS[name]


def parameters(
    name: str,
    base: type[MetricParameters],
    inputs: Mapping[str, Dependency] | None = None,
) -> type[MetricParameters]:
    """``base`` with the revisions of the groups node ``name`` depends on."""
    return parameters_for(groups_of(name, inputs), base)


# ---------------------------------------------------------------------- reading

_S = {
    name: sql.Identifier(source.SCHEMA, name)
    for name in (
        "elements",
        "element_state",
        "element_state_attribute_value",
        "attribute_catalog",
        "poi_catalog",
        "scenarios",
        "projects",
    )
}
_STATES = sql.SQL(
    """
    SELECT e.type::text, es.scenario_id::text, count(*), max(es.updated_at)::text,
           count(es.deleted_at), max(e.updated_at)::text
    FROM {element_state} es JOIN {elements} e ON e.id = es.element_id
    WHERE es.scenario_id = ANY(%(ids)s::uuid[])
    GROUP BY 1, 2
    """
).format(**_S)
_VALUES = sql.SQL(
    """
    SELECT ac.element_type::text, v.scenario_id::text, count(*),
           max(v.updated_at)::text
    FROM {element_state_attribute_value} v
    JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
    WHERE v.scenario_id = ANY(%(ids)s::uuid[])
    GROUP BY 1, 2
    """
).format(**_S)
_CATALOG = sql.SQL(
    "SELECT count(*), max(updated_at)::text, "
    "count(*) FILTER (WHERE status = 'active') FROM {poi_catalog}"
).format(**_S)
_NETWORK = sql.SQL(
    "SELECT p.road_network_uri FROM {scenarios} s "
    "JOIN {projects} p ON p.id = s.project_id WHERE s.id = %(scenario)s::uuid"
).format(**_S)


def fingerprint(parts: object) -> str:
    """A short, stable hash of ``parts`` (JSON)."""
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def revisions_from(
    scenario_id: str,
    baseline_id: str | None,
    states: Iterable[tuple],
    values: Iterable[tuple],
    catalog: tuple,
    network_uri: str | None,
) -> dict[str, str]:
    """The revision parameters (``fields_of`` every group) from the rows
    ``read_revisions`` reads."""
    parts: dict[str, list] = {group: [] for group in GROUPS}
    for kind, rows, column in (("state", states, 0), ("values", values, 1)):
        for element_type, scenario, *row in rows:
            if element_type in ELEMENT_GROUPS:
                group = ELEMENT_GROUPS[element_type][column]
                parts[group].append([kind, element_type, scenario, *row])
    parts["pois"].append(["poi_catalog", *catalog])
    parts["network"].append(["uri", network_uri])
    return {
        field(group): fingerprint([scenario_id, baseline_id, sorted(rows, key=str)])
        for group, rows in parts.items()
    }


def read_revisions(scenario_id: str) -> dict[str, str]:
    """``scenario_id``'s revision parameters, from Postgres."""
    with psycopg.connect(source.resolve_dsn()) as conn, conn.cursor() as cur:
        baseline = source.baseline_id(cur, scenario_id)
        ids = [scenario_id] + ([baseline] if baseline else [])
        # The two scans, each on its own connection, at the same time.
        with ThreadPoolExecutor(2) as pool:
            states, values = pool.map(
                lambda query: _fetch_all(query, {"ids": ids}), (_STATES, _VALUES)
            )
        cur.execute(_CATALOG)
        catalog = cur.fetchone()
        cur.execute(_NETWORK, {"scenario": scenario_id})
        row = cur.fetchone()
    return revisions_from(
        scenario_id, baseline, states, values, catalog, row and row[0]
    )


def _fetch_all(query: sql.Composed, params: dict[str, Any]) -> list[tuple]:
    with psycopg.connect(source.resolve_dsn()) as conn, conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def revision_parameters(
    scenario_id: str, node: str = "reimagina_scenario_write", **others: Any
) -> dict[str, Any]:
    """Parameters to run ``node`` over ``scenario_id``: its id, the revisions of
    the groups it depends on, read now, and ``others``. Composites are known
    once the plugin is built."""
    wanted = fields_of(groups_of(node))
    read = read_revisions(scenario_id)
    return {"scenario_id": scenario_id, **{k: read[k] for k in wanted}, **others}


REVISIONS_OUTPUT = "reimagina_scenario_revisions"
REVISIONS_DECLARATION = table_schema(
    columns=[
        pa.Column(
            "str",
            name="parameter",
            nullable=False,
            description="The parameter to pass: <group>_revision.",
            metadata={"unit": None},
        ),
        pa.Column(
            "str",
            name="revision",
            nullable=False,
            description="Its value for this scenario, now.",
            metadata={"unit": None},
        ),
    ]
)


def revisions_metric(parameters_type: type[MetricParameters]):
    """``reimagina_scenario_revisions``: read live, never reused."""

    def handler(parameters, context: RunContext) -> pd.DataFrame:
        with timed("read revisions", context.logger):
            revisions = read_revisions(parameters.scenario_id)
        return pd.DataFrame(
            {"parameter": list(revisions), "revision": list(revisions.values())}
        )

    handler.__annotations__["parameters"] = parameters_type
    return metric(
        code_revision="1",
        name="reimagina_scenario_revisions",
        origins=(DATABASE,),
        description=(
            "The revision of each group of a scenario's data (lots, lot "
            "attributes, blocks, POIs, rights of way, accesses, road network): pass them, "
            "with scenario_id, to reimagina_scenario_write, so Lyra computes "
            "again only what depends on a group that changed."
        ),
        outputs={REVISIONS_OUTPUT: REVISIONS_DECLARATION},
    )(handler)


def as_parameters(table: pd.DataFrame) -> Mapping[str, str]:
    """``reimagina_scenario_revisions``'s table as parameters."""
    return dict(zip(table["parameter"], table["revision"], strict=True))
