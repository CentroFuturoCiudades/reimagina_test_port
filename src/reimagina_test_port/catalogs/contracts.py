"""One contract per catalog (element type) of a load package.

A contract says which file holds the catalog, which columns it must have, how it
relates to its parent and what its geometry is. The attributes come from
``BASELINE_ATTRIBUTES`` (what ``write_baseline`` stores), so the package, the Lyra
provider of the catalog and the writer cannot drift apart.
"""

from dataclasses import dataclass, field

import pandera.pandas as pa
from pandera.engines.geopandas_engine import Geometry

from reimagina_test_port.ingestion import crosswalk
from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES

POLYGONS = frozenset({"Polygon", "MultiPolygon"})
POINTS = frozenset({"Point"})
LAND_USES = (
    "single_family",
    "multifamily",
    "mixed_use",
    "commerce",
    "office",
    "industrial",
    "amenity",
)
# Columns every catalog has besides its attributes (``id`` is Lyra's ``location_id``).
IDENTITY = ("id", "parent_id", "source_record_ref")


@dataclass(frozen=True)
class Catalog:
    element_type: str
    stem: str  # the file is ``<stem>.parquet``
    geometry_types: frozenset[str]
    parent_type: str | None = None
    # A parent the element may lack (a block outside every fraccionamiento). Deleting
    # the parent leaves the element without one instead of deleting it.
    parent_optional: bool = False
    # Attribute columns the file must have (the rest are optional: absent means null).
    required: tuple[str, ...] = ()
    optional_file: bool = False
    # Closed vocabularies: attribute -> allowed values.
    vocabularies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Inclusive bounds of numeric attributes.
    ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)

    @property
    def requires_parent(self) -> bool:
        return self.parent_type is not None and not self.parent_optional

    @property
    def filename(self) -> str:
        return f"{self.stem}.parquet"

    @property
    def attributes(self) -> dict[str, str]:
        """Attribute -> kind (``text``, ``number`` or ``json``), as the writer has it."""
        return BASELINE_ATTRIBUTES[self.element_type]

    def schema(self, crs: str = "EPSG:4326") -> pa.DataFrameSchema:
        """The Lyra provider schema of the catalog: ``location_id``, the identity
        columns, the attributes (JSON ones as serialized text: Lyra does not take
        list columns) and the geometry."""
        columns = {
            "location_id": pa.Column(
                str,
                unique=True,
                checks=pa.Check(lambda v: v.str.len().gt(0), name="nonempty"),
                description="Element ID.",
                metadata={"unit": None},
            ),
            "parent_id": pa.Column(
                str, nullable=True, description="Parent ID.", metadata={"unit": None}
            ),
            "source_record_ref": pa.Column(
                str,
                nullable=True,
                description="Source record.",
                metadata={"unit": None},
            ),
            "geometry": pa.Column(
                Geometry(crs=crs),
                checks=pa.Check(
                    lambda v: v.is_valid & ~v.is_empty, name="valid_geometry"
                ),
                description="Geometry.",
                metadata={"unit": None},
            ),
        }
        for key, kind in self.attributes.items():
            columns[key] = pa.Column(
                float if kind == "number" else str,
                nullable=True,
                description=key,
                metadata={"unit": None},
            )
        return pa.DataFrameSchema(columns, strict=True)


CATALOGS: dict[str, Catalog] = {
    catalog.element_type: catalog
    for catalog in (
        # Fraccionamientos: a neighborhood is a gated subdivision, a gate its access.
        Catalog("neighborhood", "neighborhoods", POLYGONS, optional_file=True),
        Catalog(
            "gate", "gates", POINTS, parent_type="neighborhood", optional_file=True
        ),
        Catalog(
            "block",
            "blocks",
            POLYGONS,
            parent_type="neighborhood",
            parent_optional=True,
        ),
        Catalog(
            "lot",
            "lots",
            POLYGONS,
            parent_type="block",
            required=("land_use", "area", "cos", "num_levels"),
            vocabularies={"land_use": LAND_USES},
            ranges={"cos": (0, 1), "num_levels": (0, None), "area": (0, None)},
        ),
        Catalog(
            "amenity",
            "amenities",
            POINTS,
            parent_type="lot",
            required=("category", "num_workers"),
            vocabularies={"category": crosswalk.AMENITY_CATEGORIES},
            ranges={"num_workers": (0, None)},
        ),
        Catalog(
            "establishment",
            "establishments",
            POINTS,
            parent_type="lot",
            required=("category", "scian_code", "num_workers"),
            vocabularies={"category": crosswalk.ESTABLISHMENT_CATEGORIES},
            ranges={"num_workers": (0, None)},
        ),
        Catalog("right_of_way", "right_of_way", POLYGONS, optional_file=True),
        Catalog("junction", "junctions", POLYGONS, optional_file=True),
        Catalog("bus_stop", "bus_stops", POINTS, optional_file=True),
        Catalog("station", "stations", POINTS, optional_file=True),
    )
}
# Parents before their children: the order to read, drop orphans and write.
ORDER = tuple(CATALOGS)
