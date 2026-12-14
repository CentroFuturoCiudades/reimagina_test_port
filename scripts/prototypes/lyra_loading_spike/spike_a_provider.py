"""Spike A (task1.2, H0): un LocationProvider propio, con el paquete en el id.

Pregunta: ¿Lyra aplica interventions sobre un provider que no es el de parquet
(``resolve(ids)`` y ``existing_ids(ids)``, sin consultas) igual que sobre
``ParquetLocationProvider``? Y: ¿sirve que el id lleve el hash del paquete
(``<hash>:<id del archivo>``) y que el provider lea de una caché ``<cache>/<hash>/``?

Usa los lotes de Condesa del PoC (15,007 base; el plan agrega 14,337 y quita 3,953).
Ejecutar:  uv run python scripts/prototypes/lyra_loading_spike/spike_a_provider.py
"""

import json
import shutil
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
from lyra.contracts.resources import IOConfig
from lyra.data.interventions import Intervention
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

from reimagina_test_port.common.nodes import TableOutput, column

POC = (
    Path(__file__).resolve().parents[3].parent
    / "reimagina_test_port-lyra-poc/scripts/prototypes/lyra_interventions/data"
)
CRS = "EPSG:32611"
BASE_HASH, CHILD_HASH = "base0001", "child002"

BASE = gpd.read_parquet(POC / "providers/lots.parquet")
COLUMNS = [c for c in BASE.columns if c not in ("location_id", "geometry")]
NUMERIC = [c for c in COLUMNS if str(BASE[c].dtype).startswith("float")]


def build_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "location_id": pa.Column(
                str,
                unique=True,
                checks=pa.Check(lambda v: v.str.len().gt(0), name="nonempty"),
                description="Element ID.",
                metadata={"unit": None},
            ),
            "geometry": pa.Column(
                Geometry(crs=CRS),
                checks=pa.Check(
                    lambda v: v.is_valid & ~v.is_empty, name="valid_geometry"
                ),
                description="Geometry.",
                metadata={"unit": None},
            ),
            **{
                c: pa.Column(
                    float if c in NUMERIC else str,
                    nullable=True,
                    description=c,
                    metadata={"unit": None},
                )
                for c in COLUMNS
            },
        },
        strict=True,
    )


SCHEMA = build_schema()

# Una métrica no puede devolver ``location_id`` (nombre reservado): el puente lo
# renombra a ``id``, como hacen ``poc_city`` y el escritor de la carga.
OUTPUT = TableOutput(
    [
        column("id", "string", None, "Element ID."),
        *[
            column(c, "number" if c in NUMERIC else "string", None, c)
            for c in COLUMNS
        ],
    ],
    geometry="geometry",
    crs=CRS,
)


class PackageConfig(IOConfig):
    cache_dir: str


class PackageLots(LocationProvider[PackageConfig]):
    """Los lotes de los paquetes en ``<cache_dir>/<hash>/lots.parquet``.

    El id que ve Lyra es ``<hash>:<id del archivo>``: el mismo id siempre tiene el
    mismo contenido, porque el hash es del contenido del paquete.
    """

    config_model = PackageConfig
    id = "spike_lots"
    code_revision = "1"
    origins = (Origin(id="spike_packages"),)
    schema = SCHEMA
    reads = 0  # cuántas veces se leyó un parquet (para ver la reutilización)

    def _frame(self, package: str) -> gpd.GeoDataFrame:
        type(self).reads += 1
        path = Path(self.config.cache_dir) / package / "lots.parquet"
        return gpd.read_parquet(path).set_index("location_id", drop=False)

    @staticmethod
    def _split(ids: list[str]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for value in ids:
            package, _, file_id = value.partition(":")
            grouped.setdefault(package, []).append(file_id)
        return grouped

    def resolve(self, ids: list[str]) -> gpd.GeoDataFrame:
        parts = []
        for package, file_ids in self._split(ids).items():
            frame = self._frame(package).loc[file_ids].copy()
            frame["location_id"] = package + ":" + frame["location_id"]
            parts.append(frame.reset_index(drop=True))
        out = pd.concat(parts, ignore_index=True)
        # Lyra pide un registro por id pedido, en cualquier orden.
        return gpd.GeoDataFrame(out, geometry="geometry", crs=CRS)

    def existing_ids(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for package, file_ids in self._split(ids).items():
            # Lyra manda aquí también los ids agregados (de otro paquete): lo que
            # el provider no tiene simplemente no existe en la base.
            if not (Path(self.config.cache_dir) / package / "lots.parquet").exists():
                continue
            present = set(self._frame(package).index)
            found |= {f"{package}:{i}" for i in file_ids if i in present}
        return found


class Parameters(MetricParameters):
    pass


@metric(
    name="spike_effective_lots",
    code_revision="1",
    description="Devuelve los lotes efectivos que el provider y las interventions dan.",
    inputs={"lots": LocationDependency(provider=PackageLots.id)},
    outputs={"spike_lots_out": OUTPUT},
)
def effective_lots(parameters: Parameters, lots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return lots.rename(columns={"location_id": "id"})[
        ["id", *COLUMNS, "geometry"]
    ]


def main() -> gpd.GeoDataFrame:
    cache = Path(tempfile.mkdtemp(prefix="spike_cache_"))
    (cache / BASE_HASH).mkdir()
    BASE.to_parquet(cache / BASE_HASH / "lots.parquet")
    base_ids = BASE["location_id"].tolist()

    added = gpd.read_parquet(POC / "interventions/lots_add.parquet")
    removed = json.loads((POC / "interventions/lots_remove.json").read_text())
    # En el PoC los ids agregados ya son únicos; aquí llevan el prefijo del hijo.
    added = added.assign(location_id=CHILD_HASH + ":" + added["location_id"].astype(str))
    # Lo que quita el hijo son ids de la base (prefijo de la base). Los ids ``<id>:pm``
    # del PoC (editados) no existen en la base: solo los de la base se quitan.
    removed_ids = [f"{BASE_HASH}:{i}" for i in removed if i in set(base_ids)]
    for missing in set(COLUMNS) - set(added.columns):  # lo que hacía ``conform``
        added[missing] = None
    added = gpd.GeoDataFrame(
        added[["location_id", "geometry", *COLUMNS]].astype(
            {c: "float64" for c in NUMERIC} | {c: "str" for c in COLUMNS if c not in NUMERIC}
        ),
        geometry="geometry",
        crs=CRS,
    )

    definition = PluginDefinition(
        metrics=[effective_lots], resources={"lots_source": PackageLots}
    )
    runner = LocalRunner.from_definitions(
        {"spike": definition},
        resource_config={
            "lots_source": ResourceConfig(config={"cache_dir": str(cache)})
        },
    )

    def run(ids: list[str], interventions):
        started = time.perf_counter()
        result = runner.run(
            targets={
                "t": {
                    "metric": "spike_effective_lots",
                    "inputs": {"lots": {"provider": PackageLots.id, "ids": ids}},
                    "parameters": {},
                }
            },
            interventions=interventions,
        )
        return result.targets["t"].tables["spike_lots_out"], time.perf_counter() - started

    # 1. Sin interventions: la base completa por el provider propio.
    ids = [f"{BASE_HASH}:{i}" for i in base_ids]
    table, seconds = run(ids, [])
    assert len(table) == len(base_ids), (len(table), len(base_ids))
    print(f"1. base sin cambios: {len(table)} lotes en {seconds:.1f} s")

    # 2. Con la intervention del hijo: quitar ids de la base y agregar los del hijo.
    child = Intervention(
        catalog=PackageLots.id,
        id="spike-child",
        revision="1",
        add=added,
        remove=removed_ids,
    )
    effective = sorted(
        (set(ids) - set(removed_ids)) | set(added["location_id"])
    )
    table, seconds = run(effective, [child])
    expected = len(base_ids) - len(removed_ids) + len(added)
    assert len(table) == expected, (len(table), expected)
    got = set(table["id"])
    assert got == set(effective)
    print(
        f"2. hijo: {len(table)} lotes efectivos (base {len(base_ids)} - "
        f"{len(removed_ids)} quitados + {len(added)} agregados) en {seconds:.1f} s"
    )

    # 3. El contenido: los atributos y la geometría de lo que Lyra devuelve contra su
    #    fuente. La geometría se compara de forma topológica (``equals``) y exacta
    #    (mismo anillo, mismo primer vértice): Lyra puede reescribir el anillo.
    by_id = table.set_index("id")

    def compare(name: str, source: gpd.GeoDataFrame, ids: list[str]) -> None:
        source = source.set_index("location_id")
        file_ids = [i.split(":", 1)[1] if i.startswith(BASE_HASH) else i for i in ids]
        mine = source.loc[file_ids]
        theirs = by_id.loc[ids]
        topological = sum(
            a.equals(b) for a, b in zip(mine["geometry"], theirs["geometry"])
        )
        exact = sum(
            a.equals_exact(b, 1e-6) for a, b in zip(mine["geometry"], theirs["geometry"])
        )
        columns_equal = {
            c: bool(
                (
                    mine[c].astype(str).fillna("nan").to_numpy()
                    == theirs[c].astype(str).fillna("nan").to_numpy()
                ).all()
            )
            for c in COLUMNS
        }
        print(
            f"3. {name}: {len(ids)} lotes; geometría igual (topológica) {topological}, "
            f"idéntica {exact}; atributos iguales: "
            f"{sum(columns_equal.values())}/{len(columns_equal)}"
        )
        bad = [c for c, ok in columns_equal.items() if not ok]
        if bad:
            print("   atributos distintos:", bad)
        assert topological == len(ids)

    base_effective = [i for i in effective if i.startswith(BASE_HASH)]
    compare("base (del provider)", BASE, base_effective)
    compare("agregados (de la intervention)", added, added["location_id"].tolist())

    print(f"   lecturas de parquet del provider: {PackageLots.reads}")
    shutil.rmtree(cache)
    return table


if __name__ == "__main__":
    main()
