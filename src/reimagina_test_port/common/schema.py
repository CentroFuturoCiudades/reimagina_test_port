"""Element schema shared by ingestion and indicators: identity columns, the lot
attributes indicators read, and the units of attributes and built-form keys."""

import pandera.pandas as pa

from reimagina_test_port.common.nodes import table_schema

IDENTITY = ["id", "parent_id", "source_record_ref"]
ATTRIBUTES = [
    "cos",
    "num_levels",
    "area",
    "land_use",
    "occupancy_rate",
    # urban_fabric.md's lot housing (A lot's homes).
    "housing.floor_share",
    "housing.unit_size_m2",
    "housing.people_per_household",
]
UNITS = {
    "cos": "dimensionless",
    "num_levels": "count",
    "cus": "dimensionless",
    "area": "m**2",
    "unit_size_m2": "m**2",
    "num_housing_units": "count",
    "population": "count",
    # viv/ha, as indicator_catalog; Lyra has no count/ha unit.
    "density": None,
}
NUMERIC_ATTRIBUTES = [key for key in ATTRIBUTES if key != "land_use"]


def identity_columns() -> list[pa.Column]:
    """``id`` (required), ``parent_id`` and ``source_record_ref``."""
    return [
        pa.Column(
            "str",
            name=k,
            nullable=k != "id",
            description=k.replace("_", " "),
            metadata={"unit": None},
        )
        for k in IDENTITY
    ]


def source_declaration(*, blocks: bool = False) -> pa.DataFrameSchema:
    """A scenario or snapshot's elements: identity, lot attributes and geometry."""
    columns = identity_columns()
    for key in [] if blocks else ATTRIBUTES:
        columns.append(
            pa.Column(
                "str" if key == "land_use" else "float64",
                name=key,
                nullable=True,
                description=key.replace("_", " "),
                metadata={
                    "unit": None
                    if key == "land_use"
                    else (
                        {
                            "housing.people_per_household": "count",
                            "occupancy_rate": "dimensionless",
                            "housing.floor_share": "percent",
                            "housing.unit_size_m2": "m**2",
                        }
                        | UNITS
                    )[key]
                },
            )
        )
    return table_schema(columns=columns, geometry="geometry")
