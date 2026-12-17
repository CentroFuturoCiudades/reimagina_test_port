"""Read and validate a load package: a folder (or a zip of it) with one parquet per
catalog and a ``manifest.json``.

    {"format": 1, "name": "Mexicali actualizado",
     "catalogs": {"block": "blocks.parquet", "lot": "lots.parquet", ...}}

A baseline's package is ``"kind": "full"`` (the default): the whole city. A child's
is ``"kind": "changes"``: one row per element it adds, edits or deletes (``op``),
named by its database id (``element_id``, ``parent_element_id``, UUIDs); a catalog it
lacks is its base's. ``catalogs.apply`` applies it to the base's package.

A folder without a manifest (the ones made before it existed) is read by the
catalogs' default file names, with a warning. The result is the validated tables, a
structured report (errors stop a load; warnings do not) and the package's content
hash, which names it in Lyra and in the blob storage.

What Lyra's schemas do not check is checked here: ids across catalogs, parents,
vocabularies and ranges.
"""

import hashlib
import json
import tempfile
import uuid
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from reimagina_test_port.catalogs.contracts import CATALOGS, ORDER, Catalog
from reimagina_test_port.catalogs.ids import DATABASE_ID, element_uuid
from reimagina_test_port.ingestion import crosswalk

MANIFEST = "manifest.json"
FORMAT = 1
FULL = "full"
CHANGES = "changes"
KINDS = (FULL, CHANGES)
OPERATIONS = ("add", "edit", "delete")
CRS = "EPSG:4326"
EXAMPLES = 5
# Limits when a zip is extracted.
MAX_ZIP_FILES = 64
MAX_ZIP_BYTES = 4 * 1024**3


@dataclass(frozen=True)
class Issue:
    severity: Literal["error", "warning"]
    code: str
    catalog: str | None
    count: int
    message: str
    examples: tuple[str, ...] = ()


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def add(
        self,
        severity: Literal["error", "warning"],
        code: str,
        catalog: str | None,
        message: str,
        examples: Any = (),
        count: int | None = None,
    ) -> None:
        shown = tuple(str(e) for e in list(examples)[:EXAMPLES])
        self.issues.append(
            Issue(
                severity,
                code,
                catalog,
                len(list(examples)) if count is None else count,
                message,
                shown,
            )
        )

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self, severity: str = "error") -> set[str]:
        return {i.code for i in self.issues if i.severity == severity}

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "counts": self.counts,
            "issues": [
                issue.__dict__ | {"examples": list(issue.examples)}
                for issue in self.issues
            ],
        }

    def raise_for_errors(self) -> None:
        if self.errors:
            raise PackageError(self)


class PackageError(ValueError):
    """The package has errors; ``report`` lists them."""

    def __init__(self, report: Report) -> None:
        self.report = report
        lines = [
            f"{i.code}"
            + (f" [{i.catalog}]" if i.catalog else "")
            + f": {i.message} ({i.count})"
            for i in report.errors
        ]
        super().__init__("Invalid package: " + "; ".join(lines))


@dataclass
class Package:
    name: str
    content_hash: str
    tables: dict[str, gpd.GeoDataFrame]  # element_type -> table, in EPSG:4326
    report: Report
    files: dict[str, str] = field(default_factory=dict)  # file name -> sha256
    kind: str = FULL  # FULL: the whole city; CHANGES: what a child changes

    def to_writer_tables(self, project_id: str) -> dict[str, gpd.GeoDataFrame]:
        """The tables as ``write_baseline`` takes them: ids and parents are the
        database's (``uuid5(project, type, id)``) and the package's id stays in
        ``source_record_ref``."""
        if self.kind != FULL:
            msg = "A changes package is written through its base (catalogs.apply)."
            raise ValueError(msg)
        out = {}
        for element_type, table in self.tables.items():
            catalog = CATALOGS[element_type]
            frame = table.copy()
            original = frame["id"]
            frame["id"] = [element_uuid(project_id, element_type, i) for i in original]
            if catalog.parent_type is not None:
                frame["parent_id"] = [
                    element_uuid(project_id, catalog.parent_type, p)
                    for p in frame["parent_id"]
                ]
            else:
                frame["parent_id"] = None
            frame["parent_id"] = frame["parent_id"].astype(object)
            ref = frame["source_record_ref"]
            frame["source_record_ref"] = ref.where(
                ref.notna(), self.name + ":" + original
            )
            out[element_type] = frame
        return out


# ------------------------------------------------------------------- manifest


def build_manifest(folder: Path, name: str) -> dict[str, Any]:
    """A manifest for a folder with the default file names; ``write_manifest`` saves it."""
    return {
        "format": FORMAT,
        "name": name,
        "catalogs": {
            element_type: catalog.filename
            for element_type, catalog in CATALOGS.items()
            if (folder / catalog.filename).exists()
        },
    }


def write_manifest(folder: Path, name: str) -> Path:
    path = folder / MANIFEST
    path.write_text(json.dumps(build_manifest(folder, name), indent=2) + "\n")
    return path


def write_changes(
    tables: Mapping[str, gpd.GeoDataFrame], folder: Path, name: str
) -> Path:
    """A changes package in ``folder``: one GeoParquet per catalog with rows and a
    manifest of kind ``changes``. Returns the folder."""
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


def _manifest(folder: Path, report: Report) -> dict[str, Any] | None:
    path = folder / MANIFEST
    if not path.exists():
        report.add(
            "warning",
            "no_manifest",
            None,
            "no manifest.json: the catalogs' default file names are used",
            count=1,
        )
        return build_manifest(folder, folder.name)
    try:
        manifest = json.loads(path.read_text())
    except ValueError as exc:
        report.add(
            "error", "bad_manifest", None, f"manifest.json is not JSON: {exc}", count=1
        )
        return None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        report.add(
            "error",
            "bad_manifest",
            None,
            f"manifest format must be {FORMAT}, found {manifest.get('format') if isinstance(manifest, dict) else manifest!r}",
            count=1,
        )
        return None
    catalogs = manifest.get("catalogs")
    if not isinstance(catalogs, dict) or not isinstance(manifest.get("name"), str):
        report.add(
            "error",
            "bad_manifest",
            None,
            "manifest needs a name and a catalogs object",
            count=1,
        )
        return None
    if manifest.get("kind", FULL) not in KINDS:
        report.add(
            "error",
            "bad_manifest",
            None,
            f"manifest kind must be one of {list(KINDS)}, found {manifest['kind']!r}",
            count=1,
        )
        return None
    unknown = sorted(set(catalogs) - set(CATALOGS))
    if unknown:
        report.add(
            "error",
            "unknown_catalog",
            None,
            "catalogs the contracts do not have",
            unknown,
        )
        return None
    unsafe = [
        f
        for f in catalogs.values()
        if PurePosixPath(str(f)).name != f or f.startswith(".")
    ]
    if unsafe:
        report.add(
            "error", "bad_manifest", None, "catalog files must be plain names", unsafe
        )
        return None
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract(archive: Path, destination: Path) -> Path:
    """Unzip into ``destination`` with limits: no paths outside it, few files, bounded size."""
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if (
            len(members) > MAX_ZIP_FILES
            or sum(m.file_size for m in members) > MAX_ZIP_BYTES
        ):
            msg = "the zip has too many files or is too large"
            raise ValueError(msg)
        root = destination.resolve()
        for member in members:
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                msg = f"the zip has a path outside the package: {member.filename}"
                raise ValueError(msg)
        zf.extractall(destination)
    # A zip of a folder has the files one level down.
    entries = [
        p for p in destination.iterdir() if not p.name.startswith(("__MACOSX", "."))
    ]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return destination


# ------------------------------------------------------------------- reading


def read_package(
    source: str | Path,
    *,
    vocabularies: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
    on_orphans: Literal["error", "drop"] = "error",
    clear_unknown_values: bool = False,
    upgrade_legacy: bool = False,
    repair_geometries: bool = False,
) -> Package:
    """Read, normalize and validate the package at ``source`` (folder or zip).

    ``vocabularies`` replaces a catalog's closed vocabularies, as ``{(element_type,
    attribute): values}`` (the database's ``attribute_catalog``). With ``on_orphans="drop"``
    elements whose parent is absent are dropped (children too) and reported as a
    warning; with ``clear_unknown_values`` a value outside its vocabulary is emptied
    and reported as a warning. ``upgrade_legacy`` fixes what folders made before the
    current vocabularies hold (``manufacturing`` split by SCIAN sector), as a warning.
    A geometry that is not valid (self-intersections: Lyra refuses it) is an error;
    with ``repair_geometries`` it is made valid (keeping the polygonal parts) and
    reported as a warning.
    Errors are in ``package.report``; call ``report.raise_for_errors()`` to stop on
    them.
    """
    path = Path(source)
    if path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="package_") as tmp:
            return _read_folder(
                _extract(path, Path(tmp)),
                vocabularies,
                on_orphans,
                clear_unknown_values,
                upgrade_legacy,
                repair_geometries,
            )
    return _read_folder(
        path,
        vocabularies,
        on_orphans,
        clear_unknown_values,
        upgrade_legacy,
        repair_geometries,
    )


def _read_folder(
    folder: Path,
    vocabularies: Mapping[tuple[str, str], tuple[str, ...]] | None,
    on_orphans: str,
    clear_unknown: bool,
    upgrade_legacy: bool,
    repair_geometries: bool = False,
) -> Package:
    report = Report()
    tables: dict[str, gpd.GeoDataFrame] = {}
    manifest = _manifest(folder, report) if folder.is_dir() else None
    if not folder.is_dir():
        report.add("error", "not_a_folder", None, f"{folder} is not a folder", count=1)
    if manifest is None:
        return Package(folder.name, "", tables, report)
    kind = manifest.get("kind", FULL)

    files: dict[str, str] = {}
    for element_type in ORDER:
        catalog = CATALOGS[element_type]
        filename = manifest["catalogs"].get(element_type)
        if filename is None:
            if kind == FULL and not catalog.optional_file:
                report.add(
                    "error",
                    "missing_file",
                    element_type,
                    f"{catalog.filename} is required",
                    count=1,
                )
            continue
        path = folder / filename
        if not path.exists():
            report.add(
                "error",
                "missing_file",
                element_type,
                f"{filename} does not exist",
                count=1,
            )
            continue
        files[filename] = _sha256(path)
        try:
            frame = gpd.read_parquet(path) if kind == FULL else _read_changes(path)
        except (OSError, ValueError) as exc:
            report.add(
                "error", "unreadable_file", element_type, f"{filename}: {exc}", count=1
            )
            continue
        if kind == CHANGES:
            table = _normalize_changes(catalog, frame, report)
            if table is not None:
                _check_changes(
                    catalog,
                    table,
                    vocabularies,
                    clear_unknown,
                    report,
                    repair_geometries,
                )
                tables[element_type] = table
            continue
        table = _normalize(catalog, frame, report, upgrade_legacy)
        if table is not None:
            tables[element_type] = table

    if kind == CHANGES:
        report.counts = {t: len(table) for t, table in tables.items()}
        return Package(
            manifest["name"], _content_hash(files), tables, report, files, CHANGES
        )
    for element_type, table in list(tables.items()):
        _check_table(
            CATALOGS[element_type],
            table,
            vocabularies,
            clear_unknown,
            report,
            repair_geometries,
        )
    _check_relations(tables, on_orphans, report)
    report.counts = {t: len(table) for t, table in tables.items()}
    return Package(manifest["name"], _content_hash(files), tables, report, files)


def _content_hash(files: Mapping[str, str]) -> str:
    digest = hashlib.sha256()
    for filename in sorted(files):
        digest.update(f"{filename}:{files[filename]}\n".encode())
    return digest.hexdigest()


# ------------------------------------------------------------------- normalizing


def _json_text(value: Any) -> Any:
    """A JSON attribute as the text the writer stores (``None`` stays ``None``)."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, float) and np.isnan(value):
        return None
    return json.dumps(value)


# Folders made before manufacturing was split by SCIAN sector (31, 32, 33).
MANUFACTURING = dict(zip(("31", "32", "33"), crosswalk.MANUFACTURING_CATEGORIES))


def _normalize(
    catalog: Catalog, frame: gpd.GeoDataFrame, report: Report, upgrade_legacy: bool
) -> gpd.GeoDataFrame | None:
    """The table in EPSG:4326 with the identity and attribute columns, nulls for the
    optional ones the file lacks. Structural problems are reported and the table
    skipped."""
    element_type = catalog.element_type
    missing = [
        c
        for c in (
            "id",
            "geometry",
            *(["parent_id"] if catalog.parent_type else []),
            *catalog.required,
        )
        if c not in frame
    ]
    if missing:
        report.add(
            "error",
            "missing_column",
            element_type,
            f"{catalog.filename} lacks columns",
            missing,
        )
        return None
    if frame.crs is None:
        report.add(
            "error",
            "no_crs",
            element_type,
            f"{catalog.filename} declares no CRS",
            count=1,
        )
        return None
    table = frame.to_crs(CRS).copy()
    table["id"] = table["id"].astype(object).where(table["id"].notna(), None)
    table["id"] = table["id"].map(lambda v: None if v is None else str(v))
    if "parent_id" not in table:
        table["parent_id"] = None
    table["parent_id"] = (
        table["parent_id"].astype(object).where(table["parent_id"].notna(), None)
    )
    table["parent_id"] = table["parent_id"].map(lambda v: None if v is None else str(v))
    if "source_record_ref" not in table:
        table["source_record_ref"] = None
    table["source_record_ref"] = (
        table["source_record_ref"]
        .astype(object)
        .where(table["source_record_ref"].notna(), None)
    )
    _coerce_attributes(catalog, table)
    if element_type == "establishment":
        # Older folders have no sector: it is the SCIAN code's first two digits.
        derived = table["scian_code"].astype("string").str[:2]
        table["scian_sector"] = table["scian_sector"].where(
            table["scian_sector"].notna(), derived.astype(object)
        )
    if upgrade_legacy and element_type == "establishment":
        old = table["category"] == "manufacturing"
        if old.any():
            table.loc[old, "category"] = table.loc[old, "scian_sector"].map(
                MANUFACTURING
            )
            report.add(
                "warning",
                "legacy_upgraded",
                element_type,
                "category 'manufacturing' split by SCIAN sector",
                table["id"][old],
            )
    keep = ["id", "parent_id", "source_record_ref", *catalog.attributes, "geometry"]
    return gpd.GeoDataFrame(table[keep], geometry="geometry", crs=CRS)


def _coerce_attributes(catalog: Catalog, table: pd.DataFrame) -> None:
    """Each attribute column as the writer stores it; absent ones are null."""
    for key, kind in catalog.attributes.items():
        if key not in table:
            table[key] = None
        if kind == "json":
            text = table[key].map(_json_text).astype(object)
            table[key] = text.where(text.notna(), None)
        elif kind == "number":
            table[key] = pd.to_numeric(table[key], errors="coerce").astype("float64")
        else:
            table[key] = table[key].astype(object).where(table[key].notna(), None)


def _text(values: pd.Series, *, lower: bool = False) -> pd.Series:
    """Text values (a UUID object as its text), nulls as None."""
    out = [
        None
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))
        else (str(v).lower() if lower else str(v))
        for v in values
    ]
    return pd.Series(out, index=values.index, dtype=object)


# ------------------------------------------------------------- changes package


def _read_changes(path: Path) -> gpd.GeoDataFrame:
    """A changes file: GeoParquet, or a plain parquet whose ``geometry`` is WKB (no
    CRS: the reader takes EPSG:4326). A file of deletions may have no geometry."""
    try:
        return gpd.read_parquet(path)
    except ValueError:
        frame = pd.read_parquet(path)
    geometry = (
        shapely.from_wkb(frame["geometry"].to_numpy())
        if "geometry" in frame
        else [None] * len(frame)
    )
    return gpd.GeoDataFrame(
        frame.drop(columns="geometry", errors="ignore"),
        geometry=gpd.GeoSeries(geometry, index=frame.index),
        crs=None,
    )


def _is_uuid(value: str | None) -> bool:
    try:
        return value is not None and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _normalize_changes(
    catalog: Catalog, frame: gpd.GeoDataFrame, report: Report
) -> gpd.GeoDataFrame | None:
    """A changes file as ``id`` (the element's database id), ``op``, ``parent_id``,
    ``source_record_ref``, the attributes and the geometry, in EPSG:4326."""
    element_type = catalog.element_type
    missing = [c for c in ("element_id", "op") if c not in frame]
    adds = frame["op"].astype(str).str.lower().eq("add") if "op" in frame else None
    if adds is not None and adds.any():
        missing += [
            c
            for c in (
                "geometry",
                *(["parent_element_id"] if catalog.parent_type else []),
                *catalog.required,
            )
            if c not in frame
        ]
    if missing:
        report.add(
            "error",
            "missing_column",
            element_type,
            f"{catalog.filename} lacks columns",
            missing,
        )
        return None
    if "element_type" in frame:
        other = frame["element_type"].notna() & frame["element_type"].ne(element_type)
        if other.any():
            report.add(
                "error",
                "wrong_element_type",
                element_type,
                f"rows of another element_type in {catalog.filename}",
                _text(frame["element_id"])[other],
            )
    if frame.crs is None:
        frame = frame.set_crs(CRS)
        if frame.geometry.notna().any():
            report.add(
                "warning",
                "crs_assumed",
                element_type,
                f"{catalog.filename} declares no CRS: read as {CRS}",
                count=1,
            )
    table = frame.to_crs(CRS).copy()
    table["id"] = _text(table["element_id"], lower=True)
    table["op"] = _text(table["op"], lower=True)
    table["parent_id"] = (
        _text(table["parent_element_id"], lower=True)
        if "parent_element_id" in table
        else None
    )
    table["parent_id"] = table["parent_id"].astype(object)
    if "source_record_ref" not in table:
        table["source_record_ref"] = None
    table["source_record_ref"] = _text(table["source_record_ref"])
    _coerce_attributes(catalog, table)
    keep = ["id", "op", "parent_id", "source_record_ref", *catalog.attributes]
    return gpd.GeoDataFrame(
        table[keep], geometry=table.geometry.rename("geometry"), crs=CRS
    )


def _check_changes(
    catalog: Catalog,
    table: gpd.GeoDataFrame,
    vocabularies: Mapping[tuple[str, str], tuple[str, ...]] | None,
    clear_unknown: bool,
    report: Report,
    repair_geometries: bool,
) -> None:
    """What a changes file must meet by itself; what depends on the base is checked
    when it is applied (``catalogs.apply``)."""
    element_type = catalog.element_type
    ids = table["id"]
    bad = ~ids.map(_is_uuid)
    if bad.any():
        report.add(
            "error",
            "bad_id",
            element_type,
            "element_id missing or not a UUID",
            [i if i else f"row {n}" for n, i in ids[bad].items()],
        )
    bad_op = ~table["op"].isin(OPERATIONS)
    if bad_op.any():
        report.add(
            "error",
            "bad_op",
            element_type,
            f"op must be one of {list(OPERATIONS)}",
            ids[bad_op],
        )
    duplicated = ids[ids.notna() & ids.duplicated(keep=False)]
    if len(duplicated):
        report.add(
            "error",
            "repeated_id",
            element_type,
            "an element_id appears more than once",
            sorted(set(duplicated)),
            count=int(duplicated.nunique()),
        )
    parents = table["parent_id"]
    bad_parent = parents.notna() & ~parents.map(_is_uuid)
    if bad_parent.any():
        report.add(
            "error",
            "bad_parent_id",
            element_type,
            "parent_element_id is not a UUID",
            ids[bad_parent],
        )
    adds = table["op"].eq("add")
    geometry = table.geometry
    no_geometry = adds & (geometry.isna() | geometry.is_empty)
    if no_geometry.any():
        report.add(
            "error",
            "empty_geometry",
            element_type,
            "added elements without geometry",
            ids[no_geometry],
        )
    if catalog.parent_type:
        orphan = adds & parents.isna()
        if orphan.any():
            report.add(
                "error",
                "missing_parent_id",
                element_type,
                "added elements without parent_element_id",
                ids[orphan],
            )
    # Geometries and values that come (an edit's empty ones change nothing).
    shaped = table.index[
        table["op"].isin(("add", "edit")).to_numpy()
        & geometry.notna().to_numpy()
        & ~geometry.is_empty.to_numpy()
    ]
    _check_validity(catalog, table, shaped, repair_geometries, report)
    wrong = shaped[~geometry.loc[shaped].geom_type.isin(catalog.geometry_types)]
    if len(wrong):
        report.add(
            "error",
            "geometry_type",
            element_type,
            f"geometries other than {sorted(catalog.geometry_types)}",
            ids[wrong],
        )
    _check_values(catalog, table, vocabularies, clear_unknown, report)


# ------------------------------------------------------------------- checking


def _polygonal(geometry):
    """``make_valid`` can return a collection: keep what is a polygon."""
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    parts = [
        part
        for part in getattr(geometry, "geoms", [])
        if part.geom_type in ("Polygon", "MultiPolygon")
    ]
    return shapely.union_all(parts) if parts else geometry


def _check_validity(
    catalog: Catalog,
    table: gpd.GeoDataFrame,
    present: pd.Index,
    repair: bool,
    report: Report,
) -> None:
    """Lyra refuses invalid geometries (``valid_geometry``): report them here, with
    ids, instead of failing later in the worker."""
    invalid = present[~table.geometry.loc[present].is_valid.to_numpy()]
    if not len(invalid):
        return
    ids = table["id"]
    if not repair:
        report.add(
            "error",
            "invalid_geometry",
            catalog.element_type,
            "invalid geometries (self-intersections); repair them or read the "
            "package with repair_geometries",
            ids[invalid],
        )
        return
    fixed = table.geometry.loc[invalid].make_valid().map(_polygonal)
    table.loc[invalid, table.geometry.name] = fixed
    report.add(
        "warning",
        "repaired_geometry",
        catalog.element_type,
        "invalid geometries made valid",
        ids[invalid],
    )


def _check_table(
    catalog: Catalog,
    table: gpd.GeoDataFrame,
    vocabularies: Mapping[tuple[str, str], tuple[str, ...]] | None,
    clear_unknown: bool,
    report: Report,
    repair_geometries: bool = False,
) -> None:
    element_type = catalog.element_type
    ids = table["id"]
    bad = table.index[ids.isna() | (ids.fillna("").str.len() == 0)]
    if len(bad):
        report.add(
            "error",
            "bad_id",
            element_type,
            "ids missing or empty",
            [f"row {i}" for i in bad],
        )
    marked = ids.notna() & ids.fillna("").str.startswith(DATABASE_ID)
    if marked.any():
        report.add(
            "error",
            "bad_id",
            element_type,
            f"ids starting with {DATABASE_ID!r} (reserved for database ids)",
            ids[marked],
        )
    duplicated = ids[ids.notna() & ids.duplicated(keep=False)]
    if len(duplicated):
        report.add(
            "error",
            "repeated_id",
            element_type,
            "ids repeated within the catalog",
            sorted(set(duplicated)),
            count=int(duplicated.nunique()),
        )
    geometry = table.geometry
    empty = table.index[geometry.isna() | geometry.is_empty]
    if len(empty):
        report.add(
            "error",
            "empty_geometry",
            element_type,
            "missing or empty geometries",
            ids[empty],
        )
    present = table.index.difference(empty)
    _check_validity(catalog, table, present, repair_geometries, report)
    wrong = present[
        ~geometry.loc[present].geom_type.isin(catalog.geometry_types).to_numpy()
    ]
    if len(wrong):
        report.add(
            "error",
            "geometry_type",
            element_type,
            f"geometries other than {sorted(catalog.geometry_types)}",
            ids[wrong],
        )
    _check_values(catalog, table, vocabularies, clear_unknown, report)


def _check_values(
    catalog: Catalog,
    table: gpd.GeoDataFrame,
    vocabularies: Mapping[tuple[str, str], tuple[str, ...]] | None,
    clear_unknown: bool,
    report: Report,
) -> None:
    """Ranges and closed vocabularies of the values present (nulls pass)."""
    element_type = catalog.element_type
    ids = table["id"]
    for key, (low, high) in catalog.ranges.items():
        values = table[key]
        out = values.index[
            ((values < low) if low is not None else False)
            | ((values > high) if high is not None else False)
        ]
        if len(out):
            report.add(
                "error",
                "out_of_range",
                element_type,
                f"{key} outside [{low}, {high}]",
                ids[out],
            )
    for key in catalog.vocabularies:
        allowed = set(
            (vocabularies or {}).get((element_type, key), catalog.vocabularies[key])
        )
        values = table[key]
        unknown = values.index[values.notna() & ~values.isin(allowed)]
        if not len(unknown):
            continue
        shown = sorted({str(v) for v in values.loc[unknown]})
        if clear_unknown:
            table[key] = values.where(~values.index.isin(unknown), None)
            report.add(
                "warning",
                "value_cleared",
                element_type,
                f"{key} outside its catalog, written empty: {shown[:EXAMPLES]}",
                ids[unknown],
            )
        else:
            report.add(
                "error",
                "value_not_in_catalog",
                element_type,
                f"{key} outside its catalog: {shown[:EXAMPLES]}",
                ids[unknown],
            )


def _check_relations(
    tables: dict[str, gpd.GeoDataFrame], on_orphans: str, report: Report
) -> None:
    seen: dict[str, str] = {}
    shared: list[str] = []
    for element_type in ORDER:
        if element_type not in tables:
            continue
        for value in tables[element_type]["id"].dropna().unique():
            if value in seen and seen[value] != element_type:
                shared.append(value)
            seen.setdefault(value, element_type)
    if shared:
        report.add(
            "error", "repeated_id_across", None, "ids used by two catalogs", shared
        )

    for element_type in ORDER:
        catalog = CATALOGS[element_type]
        if catalog.parent_type is None or element_type not in tables:
            continue
        table = tables[element_type]
        no_parent = table.index[table["parent_id"].isna()]
        if len(no_parent):
            report.add(
                "error",
                "missing_parent_id",
                element_type,
                "elements without parent_id",
                table["id"][no_parent],
            )
        parents = tables.get(catalog.parent_type)
        if parents is None:
            continue  # its file is missing or unreadable: already reported
        known = set(parents["id"].dropna())
        orphan = table.index[
            table["parent_id"].notna() & ~table["parent_id"].isin(known)
        ]
        if not len(orphan):
            continue
        if on_orphans == "drop":
            report.add(
                "warning",
                "orphan_dropped",
                element_type,
                f"dropped: their {catalog.parent_type} is not in the package",
                table["id"][orphan],
            )
            tables[element_type] = table.drop(index=orphan)
        else:
            report.add(
                "error",
                "orphan",
                element_type,
                f"{catalog.parent_type} not in the package",
                table["id"][orphan],
            )
