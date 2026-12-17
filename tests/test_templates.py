import copy

import pytest

from reimagina_test_port.catalogs.templates import TemplateError, parse

PROJECT = "610d2960-0faf-4dfe-8be5-1b37abbffc9b"
URI = "az://projects/EXE/templates/condesa/v1/"
TEMPLATE = {
    "format": 1,
    "name": "Condesa",
    "version": "v1",
    "packages": {
        "base": {"path": "base", "kind": "full", "content_hash": "a"},
        "plan": {"path": "plan", "kind": "full", "content_hash": "b"},
        "changes": {
            "path": "changes",
            "kind": "changes",
            "content_hash": "c",
            "project_id": PROJECT,
        },
    },
    "projects": [
        {
            "key": "actualizado",
            "name": "Condesa Actualizado",
            "id": PROJECT,
            "scenarios": [
                {"key": "base", "name": "Base", "package": "base"},
                {
                    "key": "plan",
                    "name": "Plan maestro",
                    "parent": "base",
                    "package": "changes",
                },
            ],
        },
        {
            "key": "plan_maestro",
            "name": "Condesa Plan Maestro",
            "scenarios": [{"key": "base", "name": "Base", "package": "plan"}],
        },
    ],
}


def test_a_template_round_trips():
    template = parse(TEMPLATE, URI)
    assert template.uri == URI.rstrip("/")
    assert template.package_uri("changes") == URI + "changes"
    assert [p.name for p in template.projects] == [
        "Condesa Actualizado",
        "Condesa Plan Maestro",
    ]
    assert template.projects[1].id is None
    assert parse(template.as_json(), URI) == template


def broken(change) -> dict:
    data = copy.deepcopy(TEMPLATE)
    change(data)
    return data


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["projects"][0].pop("id"), "must be that one"),
        (
            lambda d: d["projects"][0].update(
                id="00000000-0000-0000-0000-000000000001"
            ),
            "must be that one",
        ),
        (lambda d: d["packages"]["changes"].pop("project_id"), "needs the project_id"),
        (lambda d: d["packages"]["base"].pop("content_hash"), "no content_hash"),
        (
            lambda d: d["projects"][0]["scenarios"][0].update(package="changes"),
            "baseline takes a full",
        ),
        (
            lambda d: d["projects"][0]["scenarios"][1].update(package="plan"),
            "child takes a changes",
        ),
        (
            lambda d: d["projects"][0]["scenarios"][1].update(parent="nope"),
            "must come before",
        ),
        (
            lambda d: d["projects"][0]["scenarios"][1].pop("parent"),
            "only the first",
        ),
        (lambda d: d["projects"][1]["scenarios"][0].update(package="x"), "no package"),
        (lambda d: d.update(format=2), "format"),
    ],
)
def test_a_bad_template_is_refused(change, message):
    with pytest.raises(TemplateError, match=message):
        parse(broken(change), URI)


def test_a_spec_needs_no_hash():
    data = broken(lambda d: [p.pop("content_hash") for p in d["packages"].values()])
    assert parse(data, URI, published=False).packages["base"].content_hash is None
