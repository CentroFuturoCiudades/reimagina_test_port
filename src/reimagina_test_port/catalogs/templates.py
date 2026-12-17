"""Project templates: load packages published once in Azure, from which projects
are made without uploading anything again.

    az://projects/EXE/templates/<template>/<version>/
        template.json
        <package key>/   manifest.json + one parquet per catalog

``template.json`` names its packages (folder, kind and content hash) and the
projects made from them, each with its scenarios in order, base first::

    {"format": 1, "name": "Condesa", "version": "2026-12-17b",
     "packages": {"base": {"path": "base", "kind": "full", "content_hash": "..."},
                  "plan_maestro_cambios": {"path": "plan_maestro_cambios",
                                           "kind": "changes", "content_hash": "...",
                                           "project_id": "610d2960-..."}},
     "projects": [{"key": "condesa_actualizado", "name": "Condesa Actualizado",
                   "id": "610d2960-...",
                   "scenarios": [{"key": "base", "name": "Base", "package": "base"},
                                 {"key": "plan_maestro", "name": "Plan maestro",
                                  "parent": "base",
                                  "package": "plan_maestro_cambios"}]}]}

A scenario's ``scenario_file`` points straight at its package's folder: nothing is
copied. Packages are taken as they are: a changes package names the base's
elements by their database ids, so it only applies to the project it was made for
(its ``project_id``) and a project that uses one must have that ``id``.

A published version is never changed: a fix is a new version (``publish`` refuses
a folder that has files).
"""

import hashlib
import json
import logging
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from reimagina_test_port.catalogs import package_upload
from reimagina_test_port.catalogs.package import CHANGES, FULL

logger = logging.getLogger(__name__)

TEMPLATE_FILE = "template.json"
FORMAT = 1


class TemplateError(ValueError):
    """The template is not well formed, or cannot be published there."""


@dataclass(frozen=True)
class TemplatePackage:
    key: str
    path: str  # folder under the template's
    kind: str  # FULL or CHANGES
    content_hash: str | None  # None in a spec not yet published
    project_id: str | None = None  # a changes package's project


@dataclass(frozen=True)
class TemplateArea:
    """An area of interest: a polygon file (any format GDAL reads)."""

    key: str
    path: str  # file under the template's folder
    name: str  # as the web lists it
    type: str  # area_type: analysis, colonia or neighborhood
    sha256: str | None


@dataclass(frozen=True)
class TemplateNetwork:
    """A street network as reimagina_street_network reads it (``network_uri``): a
    GeoParquet of street lines with ``from``, ``to``, ``highway``, ``name``,
    ``lanes`` and ``oneway``. Loading it writes its H5 to the lake and points the
    project there. ``road_network_uri`` is where that H5 went on the machine that
    published it: its name hashes projected coordinates, so another machine (the
    worker's) may name it differently, and the projects are compared with what
    their own machine computes (``network_h5_uri``)."""

    key: str
    path: str
    city: str  # the city preset whose CRS and output_prefix it takes
    sha256: str | None
    road_network_uri: str | None


@dataclass(frozen=True)
class TemplateScenario:
    key: str
    name: str
    package: str  # key of the template's package
    parent: str | None = None  # key of the parent scenario; None: the baseline


@dataclass(frozen=True)
class TemplateProject:
    key: str
    name: str
    scenarios: tuple[TemplateScenario, ...]
    id: str | None = None  # fixed id; None: looked up by name in the organization
    description: str | None = None
    areas: tuple[str, ...] = ()  # keys of the template's areas, in the web's order
    network: str | None = None  # key of the template's network


@dataclass(frozen=True)
class Template:
    uri: str  # az://... folder of the version, without a trailing slash
    name: str
    version: str
    packages: dict[str, TemplatePackage]
    projects: tuple[TemplateProject, ...]
    areas: dict[str, TemplateArea] = field(default_factory=dict)
    networks: dict[str, TemplateNetwork] = field(default_factory=dict)

    def package_uri(self, key: str) -> str:
        return f"{self.uri}/{self.packages[key].path}"

    def file_uri(self, path: str) -> str:
        return f"{self.uri}/{path}"

    def as_json(self) -> dict[str, Any]:
        packages = {}
        for key, p in self.packages.items():
            entry = {"path": p.path, "kind": p.kind, "content_hash": p.content_hash}
            if p.project_id:
                entry["project_id"] = p.project_id
            packages[key] = entry
        projects = []
        for project in self.projects:
            entry = {"key": project.key, "name": project.name}
            if project.id:
                entry["id"] = project.id
            if project.description:
                entry["description"] = project.description
            if project.areas:
                entry["areas"] = list(project.areas)
            if project.network:
                entry["network"] = project.network
            entry["scenarios"] = [
                {
                    "key": s.key,
                    "name": s.name,
                    "package": s.package,
                    **({"parent": s.parent} if s.parent else {}),
                }
                for s in project.scenarios
            ]
            projects.append(entry)
        out = {
            "format": FORMAT,
            "name": self.name,
            "version": self.version,
            "packages": packages,
        }
        if self.areas:
            out["areas"] = {
                k: {"path": a.path, "name": a.name, "type": a.type, "sha256": a.sha256}
                for k, a in self.areas.items()
            }
        if self.networks:
            out["networks"] = {
                k: {
                    "path": n.path,
                    "city": n.city,
                    "sha256": n.sha256,
                    "road_network_uri": n.road_network_uri,
                }
                for k, n in self.networks.items()
            }
        out["projects"] = projects
        return out


def _uuid(value: Any, what: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except ValueError:
        msg = f"{what} must be a UUID, not {value!r}."
        raise TemplateError(msg) from None


def parse(data: Mapping[str, Any], uri: str, *, published: bool = True) -> Template:
    """The template in ``data`` (``template.json``), checked: packages and parents
    exist, a baseline takes a full package and a child a changes one, and a project
    with a changes package has that package's ``project_id`` as its ``id``.

    With ``published`` every package must have its ``content_hash``.

    Raises:
        TemplateError: it does not.
    """
    if data.get("format") != FORMAT:
        msg = f"A template's format must be {FORMAT}, not {data.get('format')!r}."
        raise TemplateError(msg)
    for required in ("name", "version", "packages", "projects"):
        if not data.get(required):
            msg = f"The template has no {required!r}."
            raise TemplateError(msg)
    packages = {}
    for key, entry in data["packages"].items():
        kind = entry.get("kind", FULL)
        if kind not in (FULL, CHANGES):
            msg = f"Package {key!r}: kind must be {FULL!r} or {CHANGES!r}."
            raise TemplateError(msg)
        if published and not entry.get("content_hash"):
            msg = f"Package {key!r} has no content_hash."
            raise TemplateError(msg)
        project_id = entry.get("project_id")
        if kind == CHANGES:
            if not project_id:
                msg = (
                    f"Package {key!r} is a changes package: it needs the project_id "
                    "it was made for."
                )
                raise TemplateError(msg)
            project_id = _uuid(project_id, f"Package {key!r}'s project_id")
        packages[key] = TemplatePackage(
            key=key,
            path=str(entry.get("path", key)).strip("/"),
            kind=kind,
            content_hash=entry.get("content_hash"),
            project_id=project_id,
        )
    area_types = ("analysis", "colonia", "neighborhood")
    areas = {}
    for key, entry in (data.get("areas") or {}).items():
        if not entry.get("path") or not entry.get("name"):
            msg = f"Area {key!r} needs a path and a name."
            raise TemplateError(msg)
        if entry.get("type", "analysis") not in area_types:
            msg = f"Area {key!r}: type must be one of {area_types}."
            raise TemplateError(msg)
        if published and not entry.get("sha256"):
            msg = f"Area {key!r} has no sha256."
            raise TemplateError(msg)
        areas[key] = TemplateArea(
            key,
            str(entry["path"]).strip("/"),
            entry["name"],
            entry.get("type", "analysis"),
            entry.get("sha256"),
        )
    networks = {}
    for key, entry in (data.get("networks") or {}).items():
        if not entry.get("path") or not entry.get("city"):
            msg = f"Network {key!r} needs a path and a city."
            raise TemplateError(msg)
        if published and not (entry.get("sha256") and entry.get("road_network_uri")):
            msg = f"Network {key!r} has no sha256 or road_network_uri."
            raise TemplateError(msg)
        networks[key] = TemplateNetwork(
            key,
            str(entry["path"]).strip("/"),
            entry["city"],
            entry.get("sha256"),
            entry.get("road_network_uri"),
        )
    projects = []
    keys: set[str] = set()
    for entry in data["projects"]:
        key = entry.get("key") or entry.get("name")
        if not key or not entry.get("name"):
            msg = "Every project needs a name."
            raise TemplateError(msg)
        if key in keys:
            msg = f"Project {key!r} is repeated."
            raise TemplateError(msg)
        keys.add(key)
        project_id = (
            _uuid(entry["id"], f"Project {key!r}'s id") if entry.get("id") else None
        )
        scenarios: list[TemplateScenario] = []
        for s in entry.get("scenarios", []):
            where = f"Project {key!r}, scenario {s.get('key')!r}"
            if not s.get("key") or not s.get("name"):
                msg = f"{where}: a scenario needs a key and a name."
                raise TemplateError(msg)
            package = packages.get(s.get("package"))
            if package is None:
                msg = f"{where}: no package {s.get('package')!r} in the template."
                raise TemplateError(msg)
            parent = s.get("parent")
            if parent is None:
                if scenarios:
                    msg = f"{where}: only the first scenario is the baseline."
                    raise TemplateError(msg)
                if package.kind != FULL:
                    msg = f"{where}: a baseline takes a full package."
                    raise TemplateError(msg)
            else:
                if parent not in {x.key for x in scenarios}:
                    msg = f"{where}: its parent {parent!r} must come before it."
                    raise TemplateError(msg)
                if package.kind != CHANGES:
                    msg = f"{where}: a child takes a changes package."
                    raise TemplateError(msg)
                if package.project_id != project_id:
                    msg = (
                        f"{where}: package {package.key!r} was made for project "
                        f"{package.project_id}, so the project's id must be that one "
                        f"(it is {project_id})."
                    )
                    raise TemplateError(msg)
            scenarios.append(TemplateScenario(s["key"], s["name"], package.key, parent))
        if not scenarios:
            msg = f"Project {key!r} has no scenarios."
            raise TemplateError(msg)
        for area in entry.get("areas", []):
            if area not in areas:
                msg = f"Project {key!r}: no area {area!r} in the template."
                raise TemplateError(msg)
        if entry.get("network") and entry["network"] not in networks:
            msg = f"Project {key!r}: no network {entry['network']!r} in the template."
            raise TemplateError(msg)
        projects.append(
            TemplateProject(
                key=key,
                name=entry["name"],
                scenarios=tuple(scenarios),
                id=project_id,
                description=entry.get("description"),
                areas=tuple(entry.get("areas", [])),
                network=entry.get("network"),
            )
        )
    return Template(
        uri=uri.rstrip("/"),
        name=data["name"],
        version=str(data["version"]),
        packages=packages,
        projects=tuple(projects),
        areas=areas,
        networks=networks,
    )


def read_template(uri: str, options: Mapping[str, Any] | None = None) -> Template:
    """The published template at ``uri`` (the version's folder)."""
    import fsspec

    from reimagina_test_port.catalogs import package_cache

    uri = uri.rstrip("/")
    fs = fsspec.filesystem("az", **(options or package_cache.storage_options()))
    remote = f"{uri.removeprefix('az://')}/{TEMPLATE_FILE}"
    if not fs.exists(remote):
        msg = f"No {TEMPLATE_FILE} at {uri}."
        raise TemplateError(msg)
    return parse(json.loads(fs.cat_file(remote)), uri)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(
    template: Template,
    path: str,
    expected_sha256: str | None,
    destination: Path,
    options: Mapping[str, Any] | None = None,
) -> Path:
    """Download one of the template's files (an area, a network) to
    ``destination`` (a folder); its sha256 must be the template's.

    Raises:
        TemplateError: the file is not the one published.
    """
    import fsspec

    from reimagina_test_port.catalogs import package_cache

    fs = fsspec.filesystem("az", **(options or package_cache.storage_options()))
    destination.mkdir(parents=True, exist_ok=True)
    local = destination / PurePosixPath(path).name
    fs.get_file(template.file_uri(path).removeprefix("az://"), str(local))
    if expected_sha256 and sha256(local) != expected_sha256:
        msg = f"{template.file_uri(path)} is not the file the template published."
        raise TemplateError(msg)
    return local


def network_h5_uri(city: str, path: Path) -> str:
    """Where loading the network file at ``path`` puts its H5: what
    reimagina_street_network_write would upload, computed without writing."""
    from lyra.runtime.local import LocalRunner

    from reimagina_test_port.ingestion.nodes import h5_tables, h5_uri
    from reimagina_test_port.plugin import create_plugin

    with tempfile.TemporaryDirectory() as tmp:
        runner = LocalRunner.from_definitions(
            {"reimagina-test-port": create_plugin()},
            result_store_path=Path(tmp) / "results.sqlite3",
        )
        tables = runner.run(
            "reimagina_street_network_tables",
            parameters={"city": city, "network_uri": str(path)},
        ).tables
    nodes, edges = h5_tables(
        tables["reimagina_street_network_tables_nodes"],
        tables["reimagina_street_network_tables_edges"],
    )
    return h5_uri(city, nodes, edges)


# ------------------------------------------------------------------- publishing


@dataclass(frozen=True)
class Publication:
    template: Template
    uploads: dict[str, package_upload.Upload]  # package key -> validated upload
    folders: dict[str, Path]  # package key -> local folder
    files: dict[str, Path] = field(default_factory=dict)  # path -> local file


def prepare(spec_path: Path, uri: str) -> Publication:
    """Validate a local spec for ``uri``: a ``template.json`` whose packages name
    their local ``folder``, and whose areas and networks their local ``file``
    (relative to the spec), instead of a hash. Every package is read and validated
    (a changes package must be ``changes`` in its manifest too), every area read,
    and every network built to know its H5's ``road_network_uri``.

    Raises:
        TemplateError, PackageError: the spec or a package is not valid.
    """
    import geopandas as gpd

    data = json.loads(spec_path.read_text())
    data.setdefault("format", FORMAT)
    for section, folder in (("areas", "areas"), ("networks", "networks")):
        for key, entry in (data.get(section) or {}).items():
            if not entry.get("file"):
                msg = f"{section[:-1].capitalize()} {key!r} has no local 'file'."
                raise TemplateError(msg)
            entry.setdefault("path", f"{folder}/{Path(entry['file']).name}")
    spec = parse(data, uri, published=False)
    uploads, folders = {}, {}
    for key, entry in data["packages"].items():
        if not entry.get("folder"):
            msg = f"Package {key!r} has no local 'folder' in the spec."
            raise TemplateError(msg)
        folder = (spec_path.parent / entry["folder"]).resolve()
        upload = package_upload.prepare(folder, spec.package_uri(key))
        if upload.package.kind != spec.packages[key].kind:
            msg = (
                f"Package {key!r}: the spec says {spec.packages[key].kind!r}, its "
                f"manifest {upload.package.kind!r}."
            )
            raise TemplateError(msg)
        uploads[key], folders[key] = upload, folder
    packages = {
        key: replace(p, content_hash=uploads[key].package.content_hash)
        for key, p in spec.packages.items()
    }
    files: dict[str, Path] = {}
    areas = {}
    for key, area in spec.areas.items():
        local = (spec_path.parent / data["areas"][key]["file"]).resolve()
        polygons = gpd.read_file(local)
        if polygons.crs is None or polygons.empty:
            msg = f"Area {key!r}: {local.name} is empty or has no CRS."
            raise TemplateError(msg)
        if not polygons.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            msg = f"Area {key!r}: {local.name} must have only polygons."
            raise TemplateError(msg)
        files[area.path] = local
        areas[key] = replace(area, sha256=sha256(local))
    networks = {}
    for key, network in spec.networks.items():
        local = (spec_path.parent / data["networks"][key]["file"]).resolve()
        files[network.path] = local
        networks[key] = replace(
            network,
            sha256=sha256(local),
            road_network_uri=network_h5_uri(network.city, local),
        )
    template = replace(spec, packages=packages, areas=areas, networks=networks)
    return Publication(template, uploads, folders, files)


def publish(publication: Publication, options: Mapping[str, Any]) -> None:
    """Upload the packages, areas and networks, and then ``template.json``; the
    version's folder must not exist yet."""
    import fsspec

    fs = fsspec.filesystem("az", **options)
    remote = publication.template.uri.removeprefix("az://")
    if fs.exists(remote) and fs.ls(remote, detail=False):
        msg = f"{publication.template.uri} already has files: publish a new version."
        raise TemplateError(msg)
    for key, upload in publication.uploads.items():
        package_upload.upload(upload, publication.folders[key], options)
        logger.info("uploaded package %s", key)
    for path, local in publication.files.items():
        fs.put_file(str(local), f"{remote}/{path}")
        logger.info("uploaded %s", path)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / TEMPLATE_FILE
        local.write_text(json.dumps(publication.template.as_json(), indent=2))
        fs.put_file(str(local), f"{remote}/{TEMPLATE_FILE}")
    logger.info("uploaded %s", TEMPLATE_FILE)
