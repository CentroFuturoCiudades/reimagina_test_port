"""The catalog rows a baseline needs, added to Reimagina's database when missing.

``attribute_catalog`` gets every attribute the baseline writes, and
``indicator_catalog`` every indicator the scenario writer computes on lots and
blocks, and each composite of composite_config.yaml on its elements. The scenario
writer registers the rows of the keys it writes too (``register_indicators``,
``composites.catalog``), so an indicator added to the plugin does not wait for the
next baseline. A row already there keeps its type, unit and status (``ON CONFLICT
DO NOTHING``); only an active enum with ``enum_values`` gets the plugin's values it
lacks, appended (the API's migrations seeded ``lot.land_use`` without
``industrial``, and since its ``938e211`` the pipeline registers the attributes).
A value outside the plugin's list still fails the contract check. Types, units and names follow the
API's seed (alembic ``c8e1a4d92f37``) and ``urban_fabric.md``.

``element_type`` is the API's enum: a type the baseline writes and the enum lacks
fails, naming it, instead of being added here.
"""

import logging
from collections.abc import Iterable, Mapping

import psycopg
from psycopg import sql

from reimagina_test_port.common.rules import LAND_USES
from reimagina_test_port.common.schema import UNITS
from reimagina_test_port.indicators.accessibility.nodes import ACCESSIBILITY_KEYS
from reimagina_test_port.indicators.composites import catalog as composite_catalog
from reimagina_test_port.indicators.population_access.nodes import (
    ACCESS_KEYS,
    DISTANCE_KEYS,
    DIVERSITY_KEYS,
    REACHABLE_JOBS_KEY,
)
from reimagina_test_port.ingestion.crosswalk import (
    AMENITY_CATEGORIES,
    ESTABLISHMENT_CATEGORIES,
)
from reimagina_test_port.scenario.contract import ContractError, returned
from reimagina_test_port.scenario.source import SCHEMA

logger = logging.getLogger(__name__)

# (element_type, key) -> (value_type, enum_values, unit), where the plugin's kind
# ("number" or "text") is not enough.
ATTRIBUTES = {
    ("lot", "land_use"): ("enum", LAND_USES, None),
    ("lot", "num_levels"): ("integer", None, None),
    ("lot", "area"): ("number", None, "m2"),
    ("lot", "housing.unit_size_m2"): ("number", None, "m2"),
    ("lot", "housing.floor_share"): ("number", None, "%"),
    ("lot", "tree_coverage"): ("number", None, "%"),
    ("block", "lot.size_m2"): ("number", None, "m2"),
    ("block", "lot.frontage_m"): ("number", None, "m"),
    ("amenity", "category"): ("enum", AMENITY_CATEGORIES, None),
    ("amenity", "num_workers"): ("integer", None, None),
    ("amenity", "area_m2"): ("number", None, "m2"),
    ("amenity", "tree_coverage"): ("number", None, "%"),
    ("establishment", "category"): ("enum", ESTABLISHMENT_CATEGORIES, None),
    ("establishment", "num_workers"): ("integer", None, None),
    ("right_of_way", "bands.use"): ("json", None, None),
    ("right_of_way", "bands.share"): ("json", None, "%"),
    ("right_of_way", "bands.dir"): ("json", None, None),
    ("right_of_way", "sidewalks"): ("number", None, "%"),
    ("right_of_way", "streetlights"): ("number", None, "%"),
    ("right_of_way", "major_road"): ("number", None, None),
    ("right_of_way", "tree_coverage"): ("number", None, "%"),
    ("right_of_way", "axis"): ("json", None, None),
    ("right_of_way", "width_m"): ("number", None, "m"),
    ("right_of_way", "corridor"): ("json", None, None),
    ("right_of_way", "network"): ("json", None, None),
    ("junction", "arms"): ("json", None, None),
    # What osm2streets made of the junction: Intersection, Fork, Connection, Terminus, MapEdge.
    ("junction", "kind"): ("text", None, None),
    # Fraccionamientos: the source layer's FID, and the id of the gate's fraccionamiento.
    ("neighborhood", "source_fid"): ("integer", None, None),
    ("neighborhood", "wall_height_m"): ("number", None, "m"),
    ("gate", "source_id"): ("integer", None, None),
}

# key -> (name, unit, value_type, job_code), on lots and blocks.
INDICATORS = {
    "cos": ("COS (coeficiente de ocupacion del suelo)", None, "number", "indicators"),
    "num_levels": ("Numero de niveles", None, "number", "indicators"),
    "cus": ("CUS (coeficiente de utilizacion del suelo)", None, "number", "indicators"),
    "area": ("Area", "m2", "number", "indicators"),
    "unit_size_m2": ("Tamano promedio de unidad", "m2", "number", "indicators"),
    "num_housing_units": ("Unidades de vivienda", None, "number", "indicators"),
    "population": ("Poblacion", None, "number", "indicators"),
    "density": ("Densidad", "viv/ha", "number", "indicators"),
    "minutes": ("Minutos a la amenidad mas lejana", "min", "number", "accessibility"),
    "farthest_amenity": ("Amenidad mas lejana", None, "text", "accessibility"),
    **{
        key: (f"Tiempo de viaje a {key[12:]}", "min", "number", "accessibility")
        for key in ACCESSIBILITY_KEYS
        if key.startswith("distance_to_")
    },
    **{
        key: (f"Accesibilidad a {key[14:]}", "score", "number", "accessibility")
        for key in ACCESSIBILITY_KEYS
        if key.startswith("accessibility_")
    },
    **{
        key: (f"Distancia en metros a {key[11:]}", "m", "number", "population_access")
        for key in DISTANCE_KEYS
    },
    **{
        key: (f"Poblacion con acceso a {key[23:]}", None, "number", "population_access")
        for key in ACCESS_KEYS
    },
    **{
        key: (f"Diversidad de {key[10:]} a 500 m", None, "number", "diversity")
        for key in DIVERSITY_KEYS
    },
    "diversity_jobs": ("Diversidad de empleos", None, "number", "diversity"),
    REACHABLE_JOBS_KEY: ("Empleos alcanzables a 500 m", None, "number", "diversity"),
    "net_residential_density": (
        "Densidad residencial neta",
        "viv/ha",
        "number",
        "land_use",
    ),
    "commercial_land_share": (
        "Proporcion de suelo comercial",
        None,
        "number",
        "land_use",
    ),
    "land_use_mix": ("Mezcla de usos de suelo", None, "number", "land_use"),
    "intersection_density": (
        "Conectividad de calles (intersecciones por km2)",
        None,
        "number",
        "streets",
    ),
    "bike_lane_coverage": ("Cobertura de ciclovias", None, "number", "streets"),
    "protected_bike_lane_coverage": (
        "Cobertura de ciclovias protegidas",
        None,
        "number",
        "streets",
    ),
    "street_lighting_coverage": (
        "Cobertura de alumbrado publico",
        None,
        "number",
        "streets",
    ),
    "street_tree_coverage": (
        "Cobertura arborea de las calles",
        None,
        "number",
        "streets",
    ),
    "sidewalk_coverage": ("Cobertura de banquetas", None, "number", "streets"),
    "block_perimeter_m": ("Perimetro de la manzana", "m", "number", "streets"),
    "major_road_length_500m": (
        "Vialidades principales a 500 m",
        "m",
        "number",
        "streets",
    ),
    "daily_living_300m": (
        "Vida diaria a 300 m (de 3)",
        None,
        "number",
        "walkability",
    ),
    "nh_population_density": (
        "Densidad de poblacion del vecindario",
        "hab/km2",
        "number",
        "walkability",
    ),
    "nh_intersection_density": (
        "Densidad de intersecciones del vecindario",
        None,
        "number",
        "walkability",
    ),
    "walkability": ("Indice de caminabilidad (ULI)", None, "number", "walkability"),
    "land_share_near_lpugs": (
        "Superficie a 500 m de un gran espacio verde publico",
        None,
        "number",
        "public_space",
    ),
    "green_land_share": (
        "Superficie a 500 m en espacios publicos verdes",
        None,
        "number",
        "public_space",
    ),
    "lpugs_land_share": (
        "Superficie a 500 m en grandes espacios verdes publicos",
        None,
        "number",
        "public_space",
    ),
}
INDICATOR_ELEMENT_TYPES = ("lot", "block")
if missing := sorted(set(UNITS) - set(INDICATORS)):
    msg = f"Built-form keys without an indicator_catalog row: {missing}"
    raise RuntimeError(msg)

_ENUM_QUERY = sql.SQL("SELECT unnest(enum_range(NULL::{}))::text").format(
    sql.Identifier(SCHEMA, "element_type")
)
_INSERT_ATTRIBUTE = sql.SQL(
    """
    INSERT INTO {table} (element_type, key, value_type, enum_values, unit)
    VALUES (%s::{element_type}, %s, %s::{value_type}, %s, %s)
    ON CONFLICT (element_type, key) DO NOTHING
    RETURNING id
    """
).format(
    table=sql.Identifier(SCHEMA, "attribute_catalog"),
    element_type=sql.Identifier(SCHEMA, "element_type"),
    value_type=sql.Identifier(SCHEMA, "attribute_value_type"),
)
# An existing enum gets the plugin's values it lacks, appended in the plugin's
# order; none is removed. Without enum_values it restricts nothing (the contract),
# so it stays as it is, and so do deprecated rows and other value types.
_EXTEND_ENUM = sql.SQL(
    """
    UPDATE {table} SET
        enum_values = enum_values || ARRAY(
            SELECT v FROM unnest(%(values)s::text[]) WITH ORDINALITY AS t(v, i)
            WHERE v <> ALL(enum_values) ORDER BY i
        )
    WHERE element_type = %(element_type)s::{element_type} AND key = %(key)s
        AND value_type = 'enum' AND status = 'active'
        AND enum_values IS NOT NULL AND NOT %(values)s::text[] <@ enum_values
    RETURNING id
    """
).format(
    table=sql.Identifier(SCHEMA, "attribute_catalog"),
    element_type=sql.Identifier(SCHEMA, "element_type"),
)
_INSERT_INDICATOR = sql.SQL(
    """
    INSERT INTO {table} (element_type, key, name, unit, value_type, scope, job_code)
    VALUES (%s::{element_type}, %s, %s, %s, %s::{value_type}, 'scenario', %s)
    ON CONFLICT (element_type, key) DO NOTHING
    RETURNING id
    """
).format(
    table=sql.Identifier(SCHEMA, "indicator_catalog"),
    element_type=sql.Identifier(SCHEMA, "element_type"),
    value_type=sql.Identifier(SCHEMA, "attribute_value_type"),
)


def attribute_rows(
    attributes: Mapping[str, Mapping[str, str]],
) -> list[tuple[str, str, str, list[str] | None, str | None]]:
    """``attribute_catalog`` rows of ``{element_type: {key: kind}}``."""
    rows = []
    for element_type, columns in attributes.items():
        for key, kind in columns.items():
            value_type, enum_values, unit = ATTRIBUTES.get(
                (element_type, key), (kind, None, None)
            )
            enum = None if enum_values is None else list(enum_values)
            rows.append((element_type, key, value_type, enum, unit))
    return rows


def indicator_rows() -> list[tuple[str, str, str, str | None, str, str]]:
    """``indicator_catalog`` rows of every indicator, on lots and blocks, and of
    every composite (its index, 0-100) on the composites' elements."""
    return [
        (element_type, key, name, unit, value_type, job_code)
        for element_type in INDICATOR_ELEMENT_TYPES
        for key, (name, unit, value_type, job_code) in INDICATORS.items()
    ] + composite_catalog.catalog_rows()


def register_indicators(
    cur: psycopg.Cursor, keys: Iterable[str], element_types: Iterable[str]
) -> int:
    """Add the missing ``indicator_catalog`` rows of ``keys`` (those of
    ``INDICATORS``; composites register their own) on ``element_types``; returns
    how many were added."""
    rows = [
        (element_type, key, *INDICATORS[key])
        for element_type in element_types
        if element_type in INDICATOR_ELEMENT_TYPES
        for key in keys
        if key in INDICATORS
    ]
    return sum(row is not None for row in returned(cur, _INSERT_INDICATOR, rows))


def upsert(
    cur: psycopg.Cursor, attributes: Mapping[str, Mapping[str, str]]
) -> dict[str, int]:
    """Add the missing catalog rows; returns ``attributes_added``, ``indicators_added``.

    An existing enum also gets the plugin's values it lacks (an older catalog, as
    the API's migration of ``lot.land_use`` without ``industrial``); the other
    existing rows stay as they are.

    Raises:
        ContractError: when ``element_type`` lacks a type of ``attributes``.
    """
    cur.execute(_ENUM_QUERY)
    types = {row[0] for row in cur.fetchall()}
    needed = set(attributes) | set(INDICATOR_ELEMENT_TYPES)
    if missing := sorted(needed - types):
        msg = (
            f"{SCHEMA}.element_type lacks {missing}: add them in the API "
            "(alembic) before writing a baseline."
        )
        raise ContractError(msg)
    added = {"attributes_added": 0, "indicators_added": 0}
    for row in attribute_rows(attributes):
        cur.execute(_INSERT_ATTRIBUTE, row)
        added["attributes_added"] += cur.fetchone() is not None
        element_type, key, _, enum, _ = row
        if enum:
            cur.execute(
                _EXTEND_ENUM, {"element_type": element_type, "key": key, "values": enum}
            )
            if cur.fetchone() is not None:
                logger.info("attribute_catalog: %s.%s enum extended", element_type, key)
    for row in indicator_rows():
        cur.execute(_INSERT_INDICATOR, row)
        added["indicators_added"] += cur.fetchone() is not None
    return added
