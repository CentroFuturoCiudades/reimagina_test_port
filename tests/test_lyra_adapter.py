"""The package cache and the Lyra adapter, without a database."""

import shutil
import threading
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pandera.pandas as pa
import pytest
from lyra.runtime.local import LocalRunner
from lyra.sdk import LocationDependency, MetricParameters, PluginDefinition, metric
from shapely.geometry import box
from test_catalogs import build, changes_folder

from reimagina_test_port.catalogs import lyra_adapter, package_cache
from reimagina_test_port.catalogs.apply import added_uuid
from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.catalogs.package import PackageError, read_package
from reimagina_test_port.common.nodes import table_schema


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setenv(package_cache.CACHE_ENV_VAR, str(path))
    return path


PROJECT = "10000000-0000-0000-0000-000000000000"


def make(tmp_path: Path, name: str, **changes) -> Path:
    return build(tmp_path / name, **changes)


def child_of(tmp_path: Path, base: Path, name: str = "child", **changes):
    """The cached changes package of a child whose whole city is the base's
    package with ``changes`` (as ``build``)."""
    target = make(tmp_path, name, **changes)
    folder = changes_folder(base, target, tmp_path / f"{name}_changes", PROJECT)
    return package_cache.materialize(folder)


# ------------------------------------------------------------------- the cache


def test_materialize_keeps_the_validated_package_by_hash(tmp_path, cache):
    folder = make(tmp_path, "p")
    package = package_cache.materialize(folder)
    assert package.content_hash == read_package(folder).content_hash
    assert (cache / package.content_hash / "meta.json").exists()
    assert set(package.catalogs) == {"block", "lot", "amenity", "establishment"}
    lots = package_cache.read_catalog(package, "lot")
    assert lots["location_id"].tolist() == ["l1", "l2", "l3"]
    assert lots.crs.to_epsg() == 4326
    assert package_cache.read_catalog(package, "junction") is None
    assert package_cache.cached(package.content_hash).name == package.name


def test_the_cache_is_not_read_again_for_a_known_hash(tmp_path, cache):
    folder = make(tmp_path, "p")
    package = package_cache.materialize(folder)
    shutil.rmtree(folder)  # the source is gone: the cached copy is enough
    again = package_cache.materialize(folder, package.content_hash)
    assert again.path == package.path


def test_a_package_with_another_hash_is_refused_and_not_kept(tmp_path, cache):
    folder = make(tmp_path, "p")
    with pytest.raises(package_cache.PackageHashError):
        package_cache.materialize(folder, "0" * 64)
    assert not any(p.is_dir() for p in cache.iterdir()) if cache.exists() else True


def test_an_invalid_package_is_refused(tmp_path, cache):
    broken = make(tmp_path, "p", lots=None)
    with pytest.raises(PackageError):
        package_cache.materialize(broken)


def test_a_remote_package_is_fetched_once(tmp_path, cache):
    source = make(tmp_path, "remote")
    fetched = []

    def fetch(uri: str, directory: Path) -> Path:
        fetched.append(uri)
        shutil.copytree(source, directory, dirs_exist_ok=True)
        return directory

    uri = "az://uploads/scenario/pkg1"
    expected = read_package(source).content_hash
    first = package_cache.materialize(uri, expected, fetch=fetch)
    second = package_cache.materialize(uri, expected, fetch=fetch)
    assert first.path == second.path and fetched == [uri]
    # A remote folder that is not what was registered is refused.
    with pytest.raises(package_cache.PackageHashError):
        package_cache.materialize(uri, "f" * 64, fetch=fetch, cache_dir=cache / "other")


def test_two_jobs_materializing_the_same_package_leave_one_copy(tmp_path, cache):
    folder = make(tmp_path, "p")
    results, errors = [], []

    def job() -> None:
        try:
            results.append(package_cache.materialize(folder))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=job) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len({r.path for r in results}) == 1
    assert [p.name for p in cache.iterdir() if p.is_dir()] == [results[0].content_hash]


def test_prune_removes_the_least_recently_used(tmp_path, cache):
    old = package_cache.materialize(make(tmp_path, "a"))
    other = make(
        tmp_path, "b", lots=child_lots(tmp_path), amenities=child_amenities(tmp_path)
    )
    new = package_cache.materialize(other)
    package_cache.cached(new.content_hash)  # used last
    removed = package_cache.prune(max_bytes=1, keep=new.content_hash)
    assert removed == [old.content_hash] and package_cache.cached(new.content_hash)


# ----------------------------------------------------------------- the providers


class Parameters(MetricParameters):
    pass


@metric(
    name="test_effective_lots",
    code_revision="1",
    description="The lots the provider and the interventions give.",
    inputs={"lots": LocationDependency(provider=lyra_adapter.provider_id("lot"))},
    outputs={
        "test_effective_lots": table_schema(
            [
                pa.Column(
                    "str",
                    name="id",
                    nullable=True,
                    description="Id.",
                    metadata={"unit": None},
                ),
                pa.Column(
                    "str",
                    name="land_use",
                    nullable=True,
                    description="Land use.",
                    metadata={"unit": None},
                ),
                pa.Column(
                    "float64",
                    name="cos",
                    nullable=True,
                    description="COS.",
                    metadata={"unit": None},
                ),
            ],
            geometry="geometry",
            crs="EPSG:4326",
        )
    },
)
def effective_lots(parameters: Parameters, lots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return lots.rename(columns={"location_id": "id"})[
        ["id", "land_use", "cos", "geometry"]
    ]


def run_lots(ids: list[str], interventions=()) -> gpd.GeoDataFrame:
    runner = LocalRunner.from_definitions(
        {
            "t": PluginDefinition(
                metrics=[effective_lots], resources=lyra_adapter.resources()
            )
        }
    )
    result = runner.run(
        targets={
            "t": {
                "metric": "test_effective_lots",
                "inputs": {
                    "lots": {"provider": lyra_adapter.provider_id("lot"), "ids": ids}
                },
                "parameters": {},
            }
        },
        interventions=list(interventions),
    )
    return result.targets["t"].tables["test_effective_lots"]


def child_amenities(tmp_path) -> gpd.GeoDataFrame:
    """No amenities: the only one was on the lot the child removes."""
    return read_package(make(tmp_path, "src2")).tables["amenity"].iloc[0:0]


def child_lots(tmp_path) -> gpd.GeoDataFrame:
    """l1 edited (use and geometry), l2 removed, l4 added."""
    lots = read_package(make(tmp_path, "src")).tables["lot"].copy()
    lots.loc[lots["id"] == "l1", ["land_use", "cos"]] = ["office", 0.9]
    lots.loc[lots["id"] == "l1", "geometry"] = box(0, 0, 0.4, 0.4)
    lots = lots[lots["id"] != "l2"]
    new = lots.iloc[[0]].copy()
    new[["id", "parent_id", "land_use", "cos"]] = ["l4", "b2", "commerce", 0.3]
    new["geometry"] = [box(2.6, 0, 2.9, 0.4)]
    return gpd.GeoDataFrame(pd.concat([lots, new], ignore_index=True), crs=4326)


def test_a_provider_serves_its_package_by_prefixed_id(tmp_path, cache):
    package = package_cache.materialize(make(tmp_path, "p"))
    ids = lyra_adapter.prefixed(package.content_hash, ["l1", "l3"])
    table = run_lots(ids)
    assert sorted(table["id"]) == sorted(ids)
    assert table.set_index("id").loc[ids[0], "land_use"] == "single_family"


def test_a_provider_finds_an_uncached_package_through_scenario_file(
    tmp_path, cache, monkeypatch
):
    folder = make(tmp_path, "p")
    content_hash = read_package(folder).content_hash
    monkeypatch.setattr(
        package_cache,
        "registered_uri",
        lambda h: str(folder) if h == content_hash else None,
    )
    table = run_lots(lyra_adapter.prefixed(content_hash, ["l2"]))
    assert table["id"].tolist() == [f"{content_hash}:l2"]
    with pytest.raises(Exception) as failure:
        run_lots(lyra_adapter.prefixed("a" * 64, ["l2"]))
    causes = []
    error = failure.value
    while error is not None:
        causes.append(type(error))
        error = error.__cause__
    assert package_cache.PackageNotFoundError in causes


def test_a_child_is_its_base_plus_interventions(tmp_path, cache):
    base_folder = make(tmp_path, "base")
    base = package_cache.materialize(base_folder)
    child = child_of(
        tmp_path,
        base_folder,
        lots=child_lots(tmp_path),
        amenities=child_amenities(tmp_path),
    )
    assert child.kind == "changes"
    plan = lyra_adapter.child_plan(base, child, PROJECT)
    l4 = "@" + added_uuid(PROJECT, "lot", "l4")
    assert plan.changes.summary()["lot"] == {"add": 1, "update": 1, "remove": 1}
    # Unchanged lots are asked from the base, edited and new ones are marked as added.
    assert set(plan.ids["lot"]) == {
        f"{base.content_hash}:l3",
        f"+{child.content_hash}:l1",
        f"+{child.content_hash}:{l4}",
    }
    assert {i.catalog for i in plan.interventions} == {
        "reimagina_package_lot",
        "reimagina_package_amenity",  # the removed lot's amenity
    }
    table = run_lots(plan.ids["lot"], plan.interventions).set_index("id")
    # Ids come from the base or are marked as added by the child (never the child's
    # own package as provider: the elements come from the intervention).
    assert all(
        i.startswith((base.content_hash + ":", "+" + child.content_hash + ":"))
        for i in table.index
    )
    # What Lyra gives is the child's city, whichever package each lot came from.
    by_file = table.rename(index=lambda value: value.split(":", 1)[1])
    wanted = child_lots(tmp_path).replace({"id": {"l4": l4}}).set_index("id")
    assert set(by_file.index) == set(wanted.index)
    assert by_file["land_use"].to_dict() == wanted["land_use"].to_dict()
    for identifier in wanted.index:
        assert by_file.geometry[identifier].equals(wanted.geometry[identifier])
    # The edited lot keeps no trace of the base's row.
    assert f"{base.content_hash}:l1" not in table.index


def test_a_child_without_changes_has_no_interventions(tmp_path, cache):
    base_folder = make(tmp_path, "base")
    base = package_cache.materialize(base_folder)
    plan = lyra_adapter.child_plan(base, child_of(tmp_path, base_folder), PROJECT)
    assert plan.changes.is_empty and plan.interventions == []
    assert plan.ids == {}


def test_a_child_takes_a_changes_package_and_a_baseline_a_full_one(tmp_path, cache):
    base_folder = make(tmp_path, "base")
    base = package_cache.materialize(base_folder)
    child = child_of(
        tmp_path,
        base_folder,
        lots=child_lots(tmp_path),
        amenities=child_amenities(tmp_path),
    )
    with pytest.raises(ValueError, match="changes package"):
        lyra_adapter.child_plan(base, base, PROJECT)
    with pytest.raises(ValueError, match="not full"):
        lyra_adapter.child_plan(child, child, PROJECT)
    with pytest.raises(ValueError, match="full package"):
        lyra_adapter.baseline_plan(child)


def test_writer_tables_give_the_databases_ids_without_the_prefix(tmp_path, cache):
    package = package_cache.materialize(make(tmp_path, "p"))
    ids = lyra_adapter.prefixed(package.content_hash, ["l1", "l2", "l3"])
    project = "10000000-0000-0000-0000-000000000000"
    frame = package_cache.read_catalog(package, "lot")
    frame["location_id"] = ids
    frames = {"lot": frame, "junction": None}
    tables = lyra_adapter.writer_tables(frames, project, cache_dir=cache)
    assert set(tables) == {"lot"}
    lot = tables["lot"].set_index("source_record_ref")
    assert ":" not in "".join(tables["lot"]["id"].str.replace("-", ""))
    assert tables["lot"]["id"].tolist() == [
        lyra_adapter.element_uuid(project, "lot", i) for i in ("l1", "l2", "l3")
    ]
    assert tables["lot"]["parent_id"].tolist() == [
        lyra_adapter.element_uuid(project, "block", p) for p in ("b1", "b1", "b2")
    ]
    assert f"{package.name}:l1" in lot.index
    assert "land_use" in tables["lot"]


def test_every_catalog_has_a_provider():
    assert set(lyra_adapter.PROVIDERS) == set(CATALOGS)
    assert set(lyra_adapter.INPUT_NAMES) == set(CATALOGS)
