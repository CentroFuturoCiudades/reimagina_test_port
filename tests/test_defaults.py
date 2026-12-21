import pytest

from reimagina_test_port import defaults
from reimagina_test_port.catalogs import templates


@pytest.fixture
def no_ensure(monkeypatch):
    """Fail if anything is read or written."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("nothing should run")

    monkeypatch.setattr(templates, "read_template", refuse)


def test_outside_a_known_deployment_it_does_nothing(monkeypatch, no_ensure):
    monkeypatch.delenv(defaults.OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(defaults.APP_ENV_VAR, raising=False)
    assert defaults.main() == 0
    monkeypatch.setenv(defaults.APP_ENV_VAR, "ca-lyra-prod")
    assert defaults.main() == 0


def test_a_failure_never_stops_the_worker(monkeypatch, caplog):
    monkeypatch.setenv(defaults.APP_ENV_VAR, "ca-lyra-dev")

    def broken(*_args, **_kwargs):
        raise RuntimeError("no storage")

    monkeypatch.setattr(templates, "read_template", broken)
    assert defaults.main() == 0
    assert "not brought up to date" in caplog.text


def test_dev_has_its_defaults():
    dev = defaults.DEFAULTS["ca-lyra-dev"]
    assert dev.template.startswith("az://projects/EXE/templates/")
    assert dev.users == {"ana@example.com": "admin"}
