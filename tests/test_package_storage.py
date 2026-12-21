"""Reading load packages from Azure: the storage options and, with Azurite, the real
``az://`` path (``REIMAGINA_TEST_AZURITE`` = a connection string)."""

import os
from pathlib import Path

import pytest
from test_catalogs import build

from reimagina_test_port.catalogs import package_cache
from reimagina_test_port.catalogs.package import read_package

AZURITE = os.environ.get("REIMAGINA_TEST_AZURITE")
needs_azurite = pytest.mark.skipif(
    not AZURITE, reason="needs Azurite (REIMAGINA_TEST_AZURITE, docs/verification.md)"
)
azurite_marker = pytest.mark.azurite


def test_a_connection_string_wins():
    env = {
        package_cache.CONNECTION_STRING_ENV_VAR: "UseDevelopmentStorage=true",
        package_cache.ACCOUNT_ENV_VAR: "account",
        package_cache.SAS_ENV_VAR: "sv=1",
    }
    assert package_cache.storage_options(env) == {
        "connection_string": "UseDevelopmentStorage=true"
    }


def test_a_sas_token_for_the_package_account():
    env = {
        package_cache.ACCOUNT_ENV_VAR: "acct",
        package_cache.SAS_ENV_VAR: "?sv=1&sig=x",
    }
    assert package_cache.storage_options(env) == {
        "account_name": "acct",
        "sas_token": "sv=1&sig=x",
    }


def test_the_package_account_uses_the_default_credential():
    options = package_cache.storage_options({package_cache.ACCOUNT_ENV_VAR: "acct"})
    assert options["account_name"] == "acct"
    assert "credential" in options


def test_without_settings_the_lake_account_is_used():
    from reimagina_test_port.common import lake

    assert package_cache.storage_options({})["account_name"] == lake.ACCOUNT_NAME


@pytest.fixture
def azurite(monkeypatch):
    from azure.storage.blob import BlobServiceClient

    monkeypatch.setenv(package_cache.CONNECTION_STRING_ENV_VAR, AZURITE)
    service = BlobServiceClient.from_connection_string(AZURITE)
    name = "test-packages"
    if not service.get_container_client(name).exists():
        service.create_container(name)
    return service.get_container_client(name)


def upload(container, folder: Path, prefix: str) -> None:
    for file in folder.iterdir():
        container.upload_blob(
            f"{prefix}/{file.name}", file.read_bytes(), overwrite=True
        )


@needs_azurite
@azurite_marker
def test_a_package_is_read_from_azure(azurite, tmp_path):
    folder = build(tmp_path / "pkg")
    expected = read_package(folder)
    prefix = "projects/p1/scenarios/s1/uploads/pk1"
    upload(azurite, folder, prefix)
    uri = f"az://{azurite.container_name}/{prefix}"

    cache = tmp_path / "cache"
    found = package_cache.materialize(uri, expected.content_hash, cache_dir=cache)
    assert found.content_hash == expected.content_hash
    assert set(found.catalogs) == set(expected.tables)
    # The second time it is the cached copy: the storage is not read.
    azurite.delete_blobs(*[b.name for b in azurite.list_blobs(name_starts_with=prefix)])
    assert package_cache.materialize(uri, expected.content_hash, cache_dir=cache)


@needs_azurite
@azurite_marker
def test_azure_contents_with_another_hash_are_refused(azurite, tmp_path):
    folder = build(tmp_path / "pkg")
    prefix = "projects/p1/scenarios/s1/uploads/pk2"
    upload(azurite, folder, prefix)
    with pytest.raises(package_cache.PackageHashError):
        package_cache.materialize(
            f"az://{azurite.container_name}/{prefix}",
            "0" * 64,
            cache_dir=tmp_path / "cache",
        )
    assert not (tmp_path / "cache").exists() or not any(
        p for p in (tmp_path / "cache").iterdir() if not p.name.startswith(".")
    )
