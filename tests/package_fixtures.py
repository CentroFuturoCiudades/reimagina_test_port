"""Test-only helpers to write load packages: a full package's manifest and a changes
package made from two whole cities. The loader never converts packages; these only
build the inputs the tests feed it."""

import json
from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import pandas as pd

from reimagina_test_port.catalogs.changes import diff
from reimagina_test_port.catalogs.contracts import CATALOGS, ORDER
from reimagina_test_port.catalogs.ids import element_uuid
from reimagina_test_port.catalogs.package import CHANGES, FORMAT, MANIFEST


def write_manifest(folder: Path, name: str) -> Path:
    """A full package's manifest for the catalog files in ``folder`` (default names)."""
    catalogs = {
        element_type: catalog.filename
        for element_type, catalog in CATALOGS.items()
        if (folder / catalog.filename).exists()
    }
    path = folder / MANIFEST
    manifest = {"format": FORMAT, "name": name, "catalogs": catalogs}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def write_changes(
    tables: Mapping[str, gpd.GeoDataFrame], folder: Path, name: str
) -> Path:
    """A changes package in ``folder``: one GeoParquet per catalog with rows."""
    folder.mkdir(parents=True, exist_ok=True)
    catalogs = {}
    for element_type in ORDER:
        table = tables.get(element_type)
        if table is None or not len(table):
            continue
        filename = CATALOGS[element_type].filename
        table.to_parquet(folder / filename)
        catalogs[element_type] = filename
    manifest = {"format": FORMAT, "kind": CHANGES, "name": name, "catalogs": catalogs}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def added_uuid(project_id: str, element_type: str, location_id: str) -> str:
    """The database id ``changes_between`` gives an element the child adds."""
    return element_uuid(project_id, element_type, "+" + location_id)


def changes_between(
    base: Mapping[str, gpd.GeoDataFrame],
    target: Mapping[str, gpd.GeoDataFrame],
    project_id: str,
) -> dict[str, gpd.GeoDataFrame]:
    """The changes package's tables that turn the full package ``base`` into the whole
    city ``target`` (same package ids), by ``project_id``'s database ids. An edit
    carries only what changed; the targets here never empty a value."""
    changes = diff(base, target)
    changes.raise_for_problems()
    new_ids = {
        t: {i: added_uuid(project_id, t, i) for i in c.add["id"]}
        for t, c in changes.catalogs.items()
    }

    def parent_uuid(element_type: str, value):
        parent_type = CATALOGS[element_type].parent_type
        if parent_type is None or value is None or pd.isna(value):
            return None
        if value in new_ids.get(parent_type, {}):
            return new_ids[parent_type][value]
        return element_uuid(project_id, parent_type, value)

    out = {}
    for element_type, catalog in changes.catalogs.items():
        attributes = list(CATALOGS[element_type].attributes)
        rows = [
            {
                **{k: record[k] for k in attributes},
                "element_id": new_ids[element_type][record["id"]],
                "op": "add",
                "parent_element_id": parent_uuid(element_type, record["parent_id"]),
                "source_record_ref": record["source_record_ref"],
                "geometry": record["geometry"],
            }
            for record in catalog.add.to_dict("records")
        ]
        for record in catalog.update.to_dict("records"):
            columns = catalog.changed[record["id"]]
            rows.append(
                {
                    **{k: record[k] if k in columns else None for k in attributes},
                    "element_id": element_uuid(project_id, element_type, record["id"]),
                    "op": "edit",
                    "parent_element_id": parent_uuid(element_type, record["parent_id"])
                    if "parent_id" in columns
                    else None,
                    "source_record_ref": None,
                    "geometry": record["geometry"] if "geometry" in columns else None,
                }
            )
        rows += [
            {
                **dict.fromkeys(attributes),
                "element_id": element_uuid(project_id, element_type, identifier),
                "op": "delete",
                "parent_element_id": None,
                "source_record_ref": None,
                "geometry": None,
            }
            for identifier in catalog.remove
        ]
        columns = [
            "element_id",
            "element_type",
            "op",
            "parent_element_id",
            "source_record_ref",
            *attributes,
            "geometry",
        ]
        frame = pd.DataFrame(rows).reindex(columns=columns)
        frame["element_type"] = element_type
        out[element_type] = gpd.GeoDataFrame(frame, geometry="geometry", crs=4326)
    return out
