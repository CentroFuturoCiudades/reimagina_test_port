"""Spike B (task1.2, H0): ¿acepta ``write_baseline`` lo que sale de un provider?

Toma los lotes efectivos del spike A (base + intervention, con el paquete en el id y en
EPSG:32611), los lleva a la forma que ``write_baseline`` espera y corre sus dos
funciones de copia (``_copy_elements`` y ``_copy_attributes``, las únicas que leen las
tablas) con un cursor que registra lo que mandaría a Postgres. No hay base de datos:
lo que NO prueba está en la última sección del resumen.

Ejecutar:  uv run python scripts/prototypes/lyra_loading_spike/spike_b_writer.py
"""

import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import spike_a_provider as spike_a  # noqa: E402

from reimagina_test_port.ingestion import baseline_writer  # noqa: E402
from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES  # noqa: E402


class RecordingCursor:
    """Lo mínimo de ``psycopg.Cursor`` que usan las funciones de copia."""

    def __init__(self) -> None:
        self.rows: dict[str, list[tuple]] = {}
        self.statements: list[str] = []
        self._current = ""

    def execute(self, query, *args) -> None:
        text = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self.statements.append(text)

    @contextmanager
    def copy(self, query):
        self._current = "attributes" if "element_id" in str(query) else "elements"
        self.rows[self._current] = []
        yield self

    def write_row(self, row: tuple) -> None:
        self.rows[self._current].append(row)


def to_writer_table(effective: gpd.GeoDataFrame, element_type: str) -> gpd.GeoDataFrame:
    """Lo que haría ``reimagina_baseline_load``: sin el paquete en el id, en 4326 y con
    todas las columnas de atributos del escritor."""
    table = effective.copy()
    # El id de Lyra es ``<hash>:<id>`` (spike A); Postgres solo ve el del archivo.
    table["id"] = table["id"].str.split(":", n=1).str[-1]
    # Mientras Lyra no edite (S2), un elemento editado entra como ``<id>:pm``: el
    # escritor de hijos devuelve el id original (la base ya lo quitó del conjunto).
    provisional = table["id"].str.endswith(":pm")
    print(f"   ids provisionales (editados) traducidos: {int(provisional.sum())}")
    table["id"] = table["id"].str.removesuffix(":pm")
    assert not table["id"].duplicated().any(), "el id original sigue en la base"
    table["parent_id"] = None  # el spike A no devuelve parent_id; no es lo que se prueba
    table["source_record_ref"] = "spike:" + table["id"]
    for key in BASELINE_ATTRIBUTES[element_type]:
        if key not in table:
            table[key] = None
    return table.to_crs(4326)


def main() -> None:
    effective = spike_a.main()
    print()
    lots = to_writer_table(effective, "lot")
    attributes = {"lot": BASELINE_ATTRIBUTES["lot"]}
    tables = {"lot": lots}

    # 1. Los ids deben ser uuid (la tabla temporal los declara ``uuid``).
    for value in lots["id"]:
        uuid.UUID(value)
    print(f"1. {len(lots)} ids, todos uuid válidos")

    # 2. Atributos de texto y números como los lee ``_encode``.
    cur = RecordingCursor()
    baseline_writer._copy_elements(cur, "baseline_elements", tables)
    elements = cur.rows["elements"]
    assert len(elements) == len(lots)
    wkb_ok = all(isinstance(row[4], bytes) and len(row[4]) > 0 for row in elements)
    print(f"2. _copy_elements: {len(elements)} filas, geometría en WKB: {wkb_ok}")

    # 3. La escritura guarda el WKB tal cual como 4326 (``ST_SetSRID(..., 4326)``): hay
    #    que entregar lon/lat. Se comprueba contra el rango de Mexicali.
    bounds = lots.total_bounds
    in_range = -118 < bounds[0] < -113 and 31 < bounds[1] < 33.5
    print(f"3. extensión de la tabla: {np.round(bounds, 3).tolist()} (lon/lat de Mexicali: {in_range})")
    assert in_range
    utm = effective.total_bounds
    print(f"   (sin to_crs(4326) serían {np.round(utm, 0).tolist()}: fuera de rango)")

    # 4. Valores de atributos: se arman con los ids del catálogo que da la base.
    ids = {
        ("lot", key): (index, kind)
        for index, (key, kind) in enumerate(BASELINE_ATTRIBUTES["lot"].items(), 1)
    }
    cur = RecordingCursor()
    values = baseline_writer._copy_attributes(
        cur, "baseline_attributes", tables, {"lot": list(attributes["lot"])}, ids
    )
    present = [k for k in attributes["lot"] if lots[k].notna().any()]
    missing = [k for k in attributes["lot"] if k not in present]
    print(f"4. _copy_attributes: {values} valores; atributos con datos: {len(present)}, sin datos: {missing}")

    # 5. Qué le falta al provider del PoC para cubrir al escritor.
    provider_columns = set(spike_a.COLUMNS)
    gap = sorted(set(BASELINE_ATTRIBUTES["lot"]) - provider_columns)
    print(f"5. atributos del escritor que el provider del PoC no declaraba: {gap}")


if __name__ == "__main__":
    main()
