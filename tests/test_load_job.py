"""The load contract without a database: the plan job's tables, the load request built
from them (as an API would send it to Lyra) and its interventions decoded back."""

import json
from pathlib import Path

import pytest
from test_lyra_adapter import cache, child_amenities, child_lots, make, run_lots

from reimagina_test_port.catalogs import lyra_adapter, package_cache
from reimagina_test_port.ingestion import load_job
from reimagina_test_port.ingestion.load_nodes import plan_tables

__all__ = ["cache"]  # the fixture, imported for the tests below

P = "10000000-0000-0000-0000-000000000000"
S = "20000000-0000-0000-0000-000000000000"


def as_http(tables) -> dict[str, list[dict]]:
    """The plan's tables as Lyra's HTTP result gives them: JSON records."""
    return {
        name: json.loads(frame.to_json(orient="records"))
        for name, frame in tables.items()
    }


def child_packages(tmp_path):
    base = package_cache.materialize(make(tmp_path, "base"))
    child = package_cache.materialize(
        make(
            tmp_path,
            "child",
            lots=child_lots(tmp_path),
            amenities=child_amenities(tmp_path),
        )
    )
    return base, child


def test_a_baseline_request_asks_for_its_whole_package(tmp_path, cache):
    package = package_cache.materialize(make(tmp_path, "base"))
    plan = lyra_adapter.baseline_plan(package)
    request = load_job.load_request(
        plan_tables(plan), project_id=P, scenario_id=S, child=False
    )
    assert request["metric"] == load_job.BASELINE_LOAD_METRIC
    assert request["parameters"] == {
        "project_id": P,
        "scenario_id": S,
        "catalogs": plan.catalogs,
    }
    assert request["inputs"] == plan.targets_inputs()
    assert request["interventions"] == []


def test_a_child_request_gives_the_same_city_as_its_plan(tmp_path, cache):
    base, child = child_packages(tmp_path)
    plan = lyra_adapter.child_plan(base, child)
    request = load_job.load_request(
        plan_tables(plan), project_id=P, scenario_id=S, child=True, dry_run=True
    )
    assert request["metric"] == load_job.CHILD_LOAD_METRIC
    assert request["parameters"]["dry_run"] is True
    assert request["parameters"]["catalogs"] == plan.catalogs
    assert request["inputs"] == plan.targets_inputs()
    assert {i["catalog"] for i in request["interventions"]} == {
        i.catalog for i in plan.interventions
    }
    # The request is plain JSON, and its interventions give Lyra the same lots.
    sent = json.loads(json.dumps(request))
    decoded = load_job.native_interventions(sent["interventions"])
    ids = sent["inputs"][lyra_adapter.INPUT_NAMES["lot"]]["ids"]
    from_request = run_lots(ids, decoded).set_index("id").sort_index()
    from_plan = run_lots(plan.ids["lot"], plan.interventions).set_index("id")
    from_plan = from_plan.sort_index()
    assert from_request["land_use"].to_dict() == from_plan["land_use"].to_dict()
    assert from_request.geometry.geom_equals(from_plan.geometry).all()


def test_the_http_result_gives_the_same_request(tmp_path, cache):
    base, child = child_packages(tmp_path)
    tables = plan_tables(lyra_adapter.child_plan(base, child))
    options = {"project_id": P, "scenario_id": S, "child": True}
    assert load_job.load_request(as_http(tables), **options) == load_job.load_request(
        tables, **options
    )


def test_a_plan_without_a_table_is_refused():
    with pytest.raises(load_job.LoadJobError, match=load_job.IDS):
        load_job.load_request(
            {load_job.SUMMARY: [], load_job.INTERVENTIONS: []},
            project_id=P,
            scenario_id=S,
            child=False,
        )


def test_an_intervention_on_an_unknown_catalog_is_refused():
    with pytest.raises(load_job.LoadJobError, match="Unknown"):
        load_job.native_interventions(
            [
                {
                    "id": "x",
                    "catalog": "other",
                    "revision": "r",
                    "add": [],
                    "remove": ["a"],
                }
            ]
        )


def test_the_plan_request():
    assert load_job.plan_request(S) == {
        "metric": "reimagina_load_plan",
        "parameters": {"scenario_id": S},
    }


# ------------------------------------------------- the example for the API

CONTRACT = json.loads(
    (Path(__file__).parent / "contracts" / "load_request.json").read_text()
)


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda c: c["name"])
def test_the_contract_example_builds_its_load_request(case):
    """tests/contracts/load_request.json is the fixture an API checks its own
    request builder against: the same plan result must give the same request."""
    scenario_id = case["options"]["scenario_id"]
    assert load_job.plan_request(scenario_id) == case["plan_request"]
    assert (
        load_job.load_request(case["plan_result"], **case["options"])
        == (case["load_request"])
    )
    load_job.native_interventions(case["load_request"]["interventions"])


def test_the_contract_example_has_the_plan_tables_columns(tmp_path, cache):
    """The example stays in step with the plan job: same tables, same columns."""
    base, child = child_packages(tmp_path)
    tables = as_http(plan_tables(lyra_adapter.child_plan(base, child)))
    example = next(c for c in CONTRACT["cases"] if c["name"] == "child")
    assert set(example["plan_result"]) == set(tables)
    for name, records in tables.items():
        assert set(example["plan_result"][name][0]) == set(records[0]), name
