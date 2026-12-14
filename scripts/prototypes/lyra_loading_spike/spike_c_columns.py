"""Spike C (task1.2, H0): columnas con punto en el nombre y atributos JSON en un provider.

``BASELINE_ATTRIBUTES`` tiene claves como ``housing.people_per_household`` (manzanas) y
``bands.use`` / ``arms`` (calles y cruces; JSON). ¿Las acepta el esquema de un
``LocationProvider`` y llegan a una métrica? Prueba tres formas del JSON:
texto (JSON serializado), lista de texto y lista de números.

Ejecutar:  uv run python scripts/prototypes/lyra_loading_spike/spike_c_columns.py
"""

import json
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
import shapely
from lyra.contracts.resources import IOConfig
from lyra.runtime.local import LocalRunner
from lyra.sdk import (
    LocationDependency,
    LocationProvider,
    MetricParameters,
    Origin,
    PluginDefinition,
    ResourceConfig,
    metric,
)
from pandera.engines.geopandas_engine import Geometry

CRS = "EPSG:32611"


class Config(IOConfig):
    path: str


def make(name: str, dtype, label: str):
    """Un provider con ``location_id``, ``geometry``, una columna con punto y una JSON."""
    schema = pa.DataFrameSchema(
        {
            "location_id": pa.Column(
                str,
                unique=True,
                checks=pa.Check(lambda v: v.str.len().gt(0), name="nonempty"),
                description="id",
                metadata={"unit": None},
            ),
            "geometry": pa.Column(
                Geometry(crs=CRS),
                checks=pa.Check(lambda v: v.is_valid, name="valid_geometry"),
                description="g",
                metadata={"unit": None},
            ),
            "housing.people_per_household": pa.Column(
                float, nullable=True, description="p", metadata={"unit": None}
            ),
            "bands.use": pa.Column(
                dtype, nullable=True, description=label, metadata={"unit": None}
            ),
        },
        strict=True,
    )

    class Provider(LocationProvider[Config]):
        config_model = Config
        id = f"spike_{name}"
        code_revision = "1"
        origins = (Origin(id="spike"),)

        def resolve(self, ids):
            frame = gpd.read_parquet(self.config.path)
            return frame[frame["location_id"].isin(ids)].reset_index(drop=True)

        def existing_ids(self, ids):
            frame = gpd.read_parquet(self.config.path)
            return set(frame["location_id"]) & set(ids)

    Provider.schema = schema
    Provider.__name__ = f"Provider_{name}"
    return Provider


class Parameters(MetricParameters):
    pass


def attempt(name: str, dtype, values) -> str:
    provider = make(name, dtype, name)
    frame = gpd.GeoDataFrame(
        {
            "location_id": ["a", "b"],
            "geometry": [shapely.Point(0, 0).buffer(1), shapely.Point(5, 5).buffer(1)],
            "housing.people_per_household": [3.5, None],
            "bands.use": values,
        },
        geometry="geometry",
        crs=CRS,
    )
    path = Path(tempfile.mkdtemp()) / "t.parquet"
    frame.to_parquet(path)

    seen: dict[str, object] = {}

    @metric(
        name=f"read_{name}",
        code_revision="1",
        description="Lee el provider y deja la tabla en ``seen``.",
        inputs={"x": LocationDependency(provider=provider.id)},
        outputs={
            f"out_{name}": __import__(
                "reimagina_test_port.common.nodes", fromlist=["TableOutput"]
            ).TableOutput(
                [
                    __import__(
                        "reimagina_test_port.common.nodes", fromlist=["column"]
                    ).column("n", "integer", None, "rows")
                ]
            )
        },
    )
    def read(parameters: Parameters, x: gpd.GeoDataFrame) -> pd.DataFrame:
        seen["frame"] = x
        return pd.DataFrame({"n": [len(x)]})

    try:
        runner = LocalRunner.from_definitions(
            {"s": PluginDefinition(metrics=[read], resources={"src": provider})},
            resource_config={"src": ResourceConfig(config={"path": str(path)})},
        )
        runner.run(
            targets={
                "t": {
                    "metric": f"read_{name}",
                    "inputs": {"x": {"provider": provider.id, "ids": ["a", "b"]}},
                    "parameters": {},
                }
            }
        )
    except Exception as exc:  # noqa: BLE001 - se informa el motivo
        cause = exc
        while cause.__cause__ is not None:
            cause = cause.__cause__
        return f"NO: {type(cause).__name__}: {str(cause)[:110]}"
    got = seen["frame"]
    first = got.sort_values("location_id")["bands.use"].iloc[0]
    return f"sí; llega como {type(first).__name__}: {first!r}"


def main() -> None:
    print("columna con punto + atributo JSON en un provider:")
    print(
        " texto (JSON serializado):",
        attempt("text", str, [json.dumps(["road", "bike"]), None]),
    )
    print(
        " lista de texto          :",
        attempt("list_str", object, [["road", "bike"], None]),
    )
    print(
        " lista de números        :",
        attempt("list_num", object, [[0.6, 0.4], None]),
    )


if __name__ == "__main__":
    main()
