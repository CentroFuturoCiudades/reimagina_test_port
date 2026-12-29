"""Effective scenario lots and blocks from Reimagina's Postgres (EAV schema).

Ported from reimagina-lyra ``store.py``: a fork stores only what differs from its
baseline, so each element, geometry and attribute comes from the scenario's own row
when it has one (even an empty one) and from the baseline otherwise.
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import geopandas as gpd
import pandas as pd
import psycopg
from psycopg import sql

from reimagina_test_port.common import conditions
from reimagina_test_port.common.vocabulary import (
    DESTINATION_TYPES,
    DIVERSITY_ONLY_CATEGORIES,
)

logger = logging.getLogger(__name__)

DSN_ENV_VAR = "REIMAGINA_POSTGRES_DSN"
SCHEMA = "reimagina_urbano"
CRS = "EPSG:4326"
# A public space's area and canopy (read_pois), for its land (public_space).
AREA_KEYS = ("area_m2", "tree_coverage")

_TABLES = {
    name: sql.Identifier(SCHEMA, name)
    for name in (
        "projects",
        "scenarios",
        "elements",
        "element_state",
        "attribute_catalog",
        "element_state_attribute_value",
        "poi_catalog",
    )
}

# Present elements: the scenario's own rows, else the baseline's.
_STATES = """
    WITH states AS (
        SELECT es.element_id, es.parent_element_id, es.geometry
        FROM {element_state} es
        WHERE es.scenario_id = %(scenario)s::uuid AND es.deleted_at IS NULL
        UNION ALL
        SELECT b.element_id, b.parent_element_id, b.geometry
        FROM {element_state} b
        WHERE b.scenario_id = %(baseline)s::uuid AND b.deleted_at IS NULL
          AND NOT EXISTS (
              SELECT 1 FROM {element_state} o
              WHERE o.scenario_id = %(scenario)s::uuid AND o.element_id = b.element_id
          )
    )
"""

_ELEMENTS_QUERY = sql.SQL(
    _STATES
    + """
    SELECT
        st.element_id::text AS id,
        COALESCE(st.parent_element_id, e.parent_element_id)::text AS parent_id,
        e.source_record_ref,
        e.type::text AS type,
        ST_AsBinary(st.geometry) AS geometry
    FROM states st
    JOIN {elements} e ON e.id = st.element_id
    WHERE e.deleted_at IS NULL AND e.type::text = ANY(%(types)s)
    ORDER BY e.type, st.element_id
    """
).format(**_TABLES)

# The lot attributes read, by id: the values come back by id, not by key.
_LOT_ATTRIBUTES_QUERY = sql.SQL(
    """
    SELECT id, key, value_type::text
    FROM {attribute_catalog}
    WHERE element_type = 'lot' AND key = ANY(%(keys)s)
    """
).format(**_TABLES)

# Scenario row first, so an all-NULL scenario row hides the baseline value. One row
# per element, its values in arrays: a tenth of the rows of one per value.
_ATTRIBUTES_QUERY = sql.SQL(
    """
    SELECT element_id::text, array_agg(attribute_id), array_agg(value_num),
           array_agg(value_text), array_agg(value_json)
    FROM (
        SELECT DISTINCT ON (v.element_id, v.attribute_id)
            v.element_id, v.attribute_id, v.value_num, v.value_text, v.value_json
        FROM {element_state_attribute_value} v
        WHERE v.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
          AND v.attribute_id = ANY(%(attributes)s)
        ORDER BY v.element_id, v.attribute_id,
                 (v.scenario_id = %(scenario)s::uuid) DESC
    ) effective
    GROUP BY element_id
    """
).format(**_TABLES)

# Accessibility destinations: the poi_catalog rules of the active types. read_pois
# evaluates them (common.conditions) over the present amenity, establishment and
# transit stop elements, with the effective values of the keys the rules read.
_POI_RULES_QUERY = sql.SQL(
    "SELECT poi_type, rule_criteria FROM {poi_catalog} "
    "WHERE status = 'active' ORDER BY poi_type"
).format(**_TABLES)

_POI_COVERAGE_QUERY = sql.SQL(
    "SELECT poi_type, (params ->> 'coverage_m')::float FROM {poi_catalog} "
    "WHERE status = 'active' AND params ->> 'coverage_m' IS NOT NULL"
).format(**_TABLES)

# read_pois' and read_elements' query, for point and line elements (%(types)s).
# Starts from those attribute values and only then looks up their state, instead
# of resolving every element of the scenario first. Capacity stays NULL, as
# before: the model counts each destination once. One row per element, its values
# in arrays: read apart, the elements' lookup of the values took the primary key
# instead of (attribute_id, scenario_id), 0.9 s against 0.02 s in Mexicali.
_POI_QUERY = sql.SQL(
    """
    WITH value AS (
        SELECT element_id, array_agg(key) AS keys,
               array_agg(value_type) AS value_types, array_agg(value_num) AS nums,
               array_agg(value_text) AS texts, array_agg(value_json) AS jsons
        FROM (
            SELECT DISTINCT ON (v.element_id, v.attribute_id)
                   v.element_id, ac.key, ac.value_type::text AS value_type,
                   v.value_num, v.value_text, v.value_json
            FROM {element_state_attribute_value} v
            JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
            WHERE v.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
              AND ac.element_type::text = ANY(%(types)s)
              AND ac.key = ANY(%(keys)s)
            ORDER BY v.element_id, v.attribute_id,
                     (v.scenario_id = %(scenario)s::uuid) DESC
        ) effective
        GROUP BY element_id
    ),
    state AS (
        SELECT DISTINCT ON (es.element_id)
               es.element_id, es.parent_element_id, es.geometry, es.deleted_at
        FROM {element_state} es
        WHERE es.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
          AND es.element_id IN (SELECT element_id FROM value)
        ORDER BY es.element_id, (es.scenario_id = %(scenario)s::uuid) DESC
    )
    SELECT st.element_id::text AS id, e.type::text AS type,
           COALESCE(st.parent_element_id, e.parent_element_id)::text AS parent_id,
           ST_AsBinary(st.geometry) AS geometry,
           v.keys, v.value_types, v.nums, v.texts, v.jsons
    FROM state st
    JOIN {elements} e ON e.id = st.element_id
    JOIN value v ON v.element_id = st.element_id
    WHERE st.deleted_at IS NULL AND e.deleted_at IS NULL
    ORDER BY 1
    """
).format(**_TABLES)

_ROAD_NETWORK_QUERY = sql.SQL(
    "SELECT NULLIF(p.road_network_uri, '') FROM {scenarios} s "
    "JOIN {projects} p ON p.id = s.project_id "
    "WHERE s.id = %s::uuid AND s.deleted_at IS NULL"
).format(**_TABLES)

# read_street_network's query: the present streets' ``network`` and ``axis``, each the
# scenario's own value or else the baseline's, whether the axis is the scenario's own
# (a fork stores a value only where it differs from its baseline's; a baseline's
# values are the network, none is its own) and the baseline's axis, to tell a moved
# street from one whose axis only changed by a rounding.
_STREET_NETWORK_QUERY = sql.SQL(
    """
    WITH value AS (
        SELECT v.element_id, ac.key, v.value_json::text AS value,
               (%(baseline)s::uuid IS NOT NULL
                AND v.scenario_id = %(scenario)s::uuid) AS own
        FROM {element_state_attribute_value} v
        JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
        WHERE v.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
          AND ac.element_type::text = 'right_of_way'
          AND ac.key IN ('network', 'axis')
    ),
    state AS (
        SELECT DISTINCT ON (es.element_id) es.element_id, es.deleted_at
        FROM {element_state} es
        WHERE es.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
          AND es.element_id IN (SELECT element_id FROM value)
        ORDER BY es.element_id, (es.scenario_id = %(scenario)s::uuid) DESC
    )
    SELECT st.element_id::text,
           coalesce(max(v.value) FILTER (WHERE v.key = 'network' AND v.own),
                    max(v.value) FILTER (WHERE v.key = 'network' AND NOT v.own)),
           coalesce(max(v.value) FILTER (WHERE v.key = 'axis' AND v.own),
                    max(v.value) FILTER (WHERE v.key = 'axis' AND NOT v.own)),
           bool_or(v.own) FILTER (WHERE v.key = 'axis'),
           max(v.value) FILTER (WHERE v.key = 'axis' AND NOT v.own)
    FROM state st
    JOIN {elements} e ON e.id = st.element_id
    JOIN value v ON v.element_id = st.element_id
    WHERE st.deleted_at IS NULL AND e.deleted_at IS NULL
    GROUP BY st.element_id
    """
).format(**_TABLES)

# The accesses (``gate``) a fork added or moved. A fork holds a state row for any gate
# it edited (the API copies the baseline's on any edit), so a gate counts only if the
# baseline has none for it or the fork's is more than ``GATE_MOVED_M`` away. A gate
# that exists is open. A baseline's own gates are not read: its streets already reach
# them. Each comes with the outline of its fraccionamiento (the parent, as the fork sees
# it, GeoJSON), or none if it has no parent: that gate joins nothing.
GATE_MOVED_M = 0.5
_OWN_GATES_QUERY = sql.SQL(
    """
    SELECT es.element_id::text,
           ST_X(ST_PointOnSurface(es.geometry)), ST_Y(ST_PointOnSurface(es.geometry)),
           ST_AsGeoJSON(coalesce(pst.geometry, pbase.geometry))
    FROM {element_state} es
    JOIN {elements} e ON e.id = es.element_id
    LEFT JOIN {element_state} pst
           ON pst.scenario_id = es.scenario_id
          AND pst.element_id = coalesce(es.parent_element_id, e.parent_element_id)
          AND pst.deleted_at IS NULL
    LEFT JOIN {element_state} pbase
           ON pbase.scenario_id = %(baseline)s::uuid
          AND pbase.element_id = coalesce(es.parent_element_id, e.parent_element_id)
          AND pbase.deleted_at IS NULL AND pst.element_id IS NULL
    LEFT JOIN {element_state} base
           ON base.scenario_id = %(baseline)s::uuid AND base.element_id = es.element_id
    WHERE es.scenario_id = %(scenario)s::uuid
      AND %(baseline)s::uuid IS NOT NULL
      AND e.type::text = 'gate'
      AND es.deleted_at IS NULL AND e.deleted_at IS NULL
      AND es.geometry IS NOT NULL
      AND (base.element_id IS NULL OR base.geometry IS NULL
           OR NOT ST_DWithin(es.geometry::geography, base.geometry::geography,
                             %(moved_m)s))
    """
).format(**_TABLES)

# The walls a drawn street can't go through: the present fraccionamientos (the
# ``neighborhood``s loaded from a city's layer, which carry ``source_fid``; not the
# macroblocks drawn in the app) and the present accesses, all as the scenario sees
# them.
_WALLS_QUERY = sql.SQL(
    """
    WITH element AS (
        SELECT e.id, e.type::text AS type
        FROM {elements} e
        WHERE e.deleted_at IS NULL
          AND e.id IN (
              SELECT es.element_id FROM {element_state} es
              JOIN {elements} el ON el.id = es.element_id
              WHERE es.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
                AND el.type::text IN ('neighborhood', 'gate'))
          AND (e.type::text = 'gate' OR EXISTS (
              SELECT 1 FROM {element_state_attribute_value} v
              JOIN {attribute_catalog} ac ON ac.id = v.attribute_id
              WHERE v.element_id = e.id AND ac.key = 'source_fid'))
    ),
    state AS (
        SELECT DISTINCT ON (es.element_id) es.element_id, es.geometry, es.deleted_at
        FROM {element_state} es
        WHERE es.scenario_id IN (%(scenario)s::uuid, %(baseline)s::uuid)
          AND es.element_id IN (SELECT id FROM element)
        ORDER BY es.element_id, (es.scenario_id = %(scenario)s::uuid) DESC
    )
    SELECT element.type, ST_AsGeoJSON(state.geometry),
           ST_X(ST_PointOnSurface(state.geometry)),
           ST_Y(ST_PointOnSurface(state.geometry))
    FROM state
    JOIN element ON element.id = state.element_id
    WHERE state.deleted_at IS NULL AND state.geometry IS NOT NULL
    """
).format(**_TABLES)

_BASELINE_QUERY = sql.SQL(
    "SELECT parent_scenario_id::text FROM {scenarios} "
    "WHERE id = %s::uuid AND deleted_at IS NULL"
).format(**_TABLES)


class ScenarioNotFoundError(LookupError):
    """The scenario does not exist or was deleted."""


_TOUCH_SCENARIO = sql.SQL(
    "UPDATE {} SET updated_at = now() WHERE id = %s::uuid"
).format(sql.Identifier(SCHEMA, "scenarios"))


def touch_scenario(cur: psycopg.Cursor, scenario_id: str) -> None:
    """Mark the scenario as changed (``scenarios.updated_at``), in the caller's
    transaction. The API caches a baseline's responses under a version that
    includes ``updated_at`` (its ``base_cache``): a write that does not touch it is
    served stale until the cache expires."""
    cur.execute(_TOUCH_SCENARIO, (scenario_id,))


def resolve_dsn() -> str:
    """Read the DSN secret; TLS is required unless the DSN sets ``sslmode``."""
    dsn = os.environ.get(DSN_ENV_VAR)
    if not dsn:
        msg = f"{DSN_ENV_VAR} is not set on this worker."
        raise RuntimeError(msg)
    if "sslmode=" not in dsn:
        dsn += ("&" if urlparse(dsn).query else "?") + "sslmode=require"
    return dsn


def decode_value(value_type: str, num: Any, text: Any, js: Any) -> Any:
    """Python value of one EAV row (exe_reimagina ``eav.decode_value``)."""
    if value_type in ("number", "integer"):
        if num is None:
            return None
        return round(num) if value_type == "integer" else float(num)
    if value_type in ("text", "enum"):
        return None if text is None else str(text)
    if value_type == "json":
        return json.loads(js) if isinstance(js, str) else js
    msg = f"Unknown value_type: {value_type!r}"
    raise ValueError(msg)


def baseline_id(cur: psycopg.Cursor, scenario_id: str) -> str | None:
    """The baseline of fork ``scenario_id``; None for a baseline."""
    cur.execute(_BASELINE_QUERY, (scenario_id,))
    row = cur.fetchone()
    if row is None:
        msg = f"Scenario {scenario_id!r} does not exist."
        raise ScenarioNotFoundError(msg)
    return row[0]


def _geometry(values: pd.Series) -> gpd.GeoSeries:
    return gpd.GeoSeries.from_wkb(values.map(bytes, na_action="ignore"), crs=CRS)


def _destination_rules(cur: psycopg.Cursor) -> dict[str, dict[str, Any]]:
    """Rules of the active poi_catalog types the model has outputs for."""
    cur.execute(_POI_RULES_QUERY)
    rules = {}
    for poi_type, rule in cur.fetchall():
        if poi_type not in DESTINATION_TYPES:
            logger.warning(
                "poi_catalog type without accessibility outputs: %s", poi_type
            )
            continue
        rules[poi_type] = json.loads(rule) if isinstance(rule, str) else rule
    return rules


def _matches(rules: dict[str, dict[str, Any]], element: dict[str, Any]) -> list[str]:
    matched = []
    for poi_type, rule in rules.items():
        try:
            if conditions.evaluate(rule, element):
                matched.append(poi_type)
        except conditions.ConditionError as exc:
            logger.error("poi_catalog rule of %s is malformed: %s", poi_type, exc)
    return matched


def poi_types(
    rules: dict[str, dict[str, Any]], values: dict[str, Any], element_type: str
) -> list[str | None]:
    """The poi_catalog types an element meets. A hospital or a specialist clinic,
    which meets none, still counts in the diversity of health: one row without
    poi_type (the models that read poi_type leave it out)."""
    matched: list[str | None] = [*_matches(rules, {**values, "type": element_type})]
    if not matched and values.get("category") in DIVERSITY_ONLY_CATEGORIES:
        matched.append(None)
    return matched


def _elements(
    cur: psycopg.Cursor, params: dict[str, Any]
) -> tuple[list[tuple[str, str, str | None, Any]], dict[str, dict[str, Any]]]:
    """``_POI_QUERY``: (id, type, parent_id, geometry) per element and its values
    by key."""
    cur.execute(_POI_QUERY, params)
    elements, attributes = [], {}
    for element_id, element_type, parent_id, geometry, *values in cur.fetchall():
        elements.append((element_id, element_type, parent_id, geometry))
        attributes[element_id] = {
            key: decode_value(value_type, num, text, js)
            for key, value_type, num, text, js in zip(*values, strict=True)
        }
    return elements, attributes


def read_pois(scenario_id: str) -> gpd.GeoDataFrame:
    """Present amenities, establishments and transit stops (bus_stop, station),
    one row per poi_catalog type whose rule they meet (hospitals and specialist
    clinics, which meet none, one row without poi_type, for the diversity of
    health): id, poi_type, capacity,
    category, element_type, num_workers, area_m2, tree_coverage, parent_id (its
    lot), geometry."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        params = {
            "scenario": scenario_id,
            "baseline": baseline_id(cur, scenario_id),
            "types": ["amenity", "establishment", "bus_stop", "station"],
        }
        rules = _destination_rules(cur)
        own: set[str] = set()
        for poi_type, rule in rules.items():
            rule_keys, parent_keys = conditions.keys(rule)
            own |= rule_keys - {"type"}
            if parent_keys:
                # Only the element's own values are read; parent keys are missing.
                logger.warning(
                    "%s reads its parent's %s", poi_type, sorted(parent_keys)
                )
        # category also gives the subcategory of the diversity sets, num_workers
        # the reachable jobs, area_m2 and tree_coverage a public space's land
        # (public_space); a transit stop has no category, only its source.
        params["keys"] = sorted(own | {"category", "num_workers", *AREA_KEYS, "source"})
        elements, attributes = _elements(cur, params)
    rows = [
        (
            element_id,
            poi_type,
            values.get("category"),
            element_type,
            values.get("num_workers"),
            *(values.get(key) for key in AREA_KEYS),
            parent_id,
            geometry,
        )
        for element_id, element_type, parent_id, geometry in elements
        for values in [attributes.get(element_id, {})]
        for poi_type in poi_types(rules, values, element_type)
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "id",
            "poi_type",
            "category",
            "element_type",
            "num_workers",
            *AREA_KEYS,
            "parent_id",
            "geometry",
        ],
    )
    for key in ("num_workers", *AREA_KEYS):
        frame[key] = pd.to_numeric(frame[key]).astype("float64")
    frame.insert(2, "capacity", pd.Series(dtype="float64", index=frame.index))
    return gpd.GeoDataFrame(
        frame.drop(columns="geometry"), geometry=_geometry(frame["geometry"]), crs=CRS
    )


def read_elements(
    scenario_id: str, element_types: list[str], keys: list[str]
) -> gpd.GeoDataFrame:
    """Present elements of ``element_types`` with a value for any of ``keys``:
    id, type, one column per key (missing when unset), geometry."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        params = {
            "scenario": scenario_id,
            "baseline": baseline_id(cur, scenario_id),
            "types": element_types,
            "keys": keys,
        }
        rows, attributes = _elements(cur, params)
    elements = pd.DataFrame(rows, columns=["id", "type", "parent_id", "geometry"])
    table = elements[["id", "type"]].copy()
    for key in keys:
        table[key] = pd.Series(
            [attributes.get(i, {}).get(key) for i in elements["id"]], dtype=object
        )
    return gpd.GeoDataFrame(table, geometry=_geometry(elements["geometry"]), crs=CRS)


def read_coverage_m() -> dict[str, float]:
    """Coverage distance, in metres, of the active poi_catalog types that have one."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        cur.execute(_POI_COVERAGE_QUERY)
        return dict(cur.fetchall())


def read_road_network_uri(scenario_id: str) -> str | None:
    """The scenario's ``projects.road_network_uri``, or None when it is empty."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        baseline_id(cur, scenario_id)
        cur.execute(_ROAD_NETWORK_QUERY, (scenario_id,))
        row = cur.fetchone()
    return None if row is None else row[0]


def read_street_network(
    scenario_id: str,
) -> list[tuple[str, str | None, str | None, bool | None, str | None]]:
    """The scenario's present streets as ``(id, network, axis, axis_is_own,
    baseline_axis)``: the JSON text of their ``network`` and ``axis`` values, whether
    the axis is the scenario's own and the baseline's axis (see
    ``scenario.street_network``). Empty when no street has either: an older
    baseline."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        baseline = baseline_id(cur, scenario_id)
        cur.execute(
            _STREET_NETWORK_QUERY, {"scenario": scenario_id, "baseline": baseline}
        )
        return cur.fetchall()


def read_own_gates(
    scenario_id: str,
) -> list[tuple[str, float, float, str | None]]:
    """The accesses the scenario added or moved, as ``(id, lon, lat, outline)``: the
    outline of the gate's fraccionamiento (GeoJSON), ``None`` without one."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        baseline = baseline_id(cur, scenario_id)
        cur.execute(
            _OWN_GATES_QUERY,
            {"scenario": scenario_id, "baseline": baseline, "moved_m": GATE_MOVED_M},
        )
        return cur.fetchall()


def read_walls(
    scenario_id: str,
) -> tuple[list[str], list[tuple[float, float]]]:
    """The scenario's fraccionamientos' outlines (GeoJSON) and accesses
    ``(lon, lat)``."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        baseline = baseline_id(cur, scenario_id)
        cur.execute(_WALLS_QUERY, {"scenario": scenario_id, "baseline": baseline})
        rows = cur.fetchall()
    return (
        [outline for kind, outline, _, _ in rows if kind == "neighborhood"],
        [(lon, lat) for kind, _, lon, lat in rows if kind == "gate"],
    )


def read_geometry(
    scenario_id: str, kinds: tuple[str, ...] = ("lot", "block")
) -> dict[str, gpd.GeoDataFrame]:
    """Present elements of ``kinds`` (``lot``, ``block``): id, parent_id,
    source_record_ref and geometry, one table per kind."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        params = {
            "scenario": scenario_id,
            "baseline": baseline_id(cur, scenario_id),
            "types": list(kinds),
        }
        cur.execute(_ELEMENTS_QUERY, params)
        rows = cur.fetchall()
    elements = pd.DataFrame(
        rows, columns=["id", "parent_id", "source_record_ref", "type", "geometry"]
    )
    result = {}
    for kind in kinds:
        frame = elements[elements["type"] == kind].reset_index(drop=True)
        result[kind] = gpd.GeoDataFrame(
            frame[["id", "parent_id", "source_record_ref"]],
            geometry=_geometry(frame["geometry"]),
            crs=CRS,
        )
    return result


def read_lot_values(scenario_id: str, keys: list[str]) -> pd.DataFrame:
    """The effective values of lot attributes ``keys``: ``id`` and one column per
    key (object, missing when unset), one row per lot with any of them."""
    with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
        cur.execute(_LOT_ATTRIBUTES_QUERY, {"keys": keys})
        catalog = {id_: (key, value_type) for id_, key, value_type in cur.fetchall()}
        cur.execute(
            _ATTRIBUTES_QUERY,
            {
                "scenario": scenario_id,
                "baseline": baseline_id(cur, scenario_id),
                "attributes": list(catalog),
            },
        )
        rows = cur.fetchall()
    ids, values = [], []
    for element_id, attribute_ids, nums, texts, jsons in rows:
        decoded = {}
        for id_, num, text, js in zip(attribute_ids, nums, texts, jsons, strict=True):
            key, value_type = catalog[id_]
            decoded[key] = decode_value(value_type, num, text, js)
        ids.append(element_id)
        values.append(decoded)
    table = pd.DataFrame({"id": pd.Series(ids, dtype=object)})
    for key in keys:
        table[key] = pd.Series([value.get(key) for value in values], dtype=object)
    return table


def with_values(lots: gpd.GeoDataFrame, values: pd.DataFrame, keys: list[str]):
    """``lots`` with the columns ``keys`` of ``values`` (by id; missing when a lot
    has none)."""
    by_id = values.set_index("id").reindex(lots["id"].to_numpy())
    table = lots[["id", "parent_id", "source_record_ref"]].copy()
    for key in keys:
        table[key] = pd.Series(by_id[key].to_numpy(), dtype=object)
    return gpd.GeoDataFrame(table, geometry=lots.geometry.to_numpy(), crs=lots.crs)


def read_scenario(scenario_id: str, keys: list[str]) -> dict[str, gpd.GeoDataFrame]:
    """Return effective ``lot`` and ``block`` tables with attribute ``keys`` as
    columns: ``read_geometry`` and ``read_lot_values`` at the same time."""
    with ThreadPoolExecutor(2) as pool:
        geometry = pool.submit(read_geometry, scenario_id)
        values = pool.submit(read_lot_values, scenario_id, keys)
        tables = geometry.result()
        tables["lot"] = with_values(tables["lot"], values.result(), keys)
    return tables
