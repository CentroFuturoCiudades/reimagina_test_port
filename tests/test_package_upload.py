"""Uploading a load package by hand (``scripts/upload_package.py``): where it goes,
which account, and, with Azurite (``REIMAGINA_TEST_AZURITE``), that the worker reads
back the same package."""

import json
import uuid

import pytest
from test_catalogs import build
from test_package_storage import AZURITE, azurite, azurite_marker, needs_azurite

from reimagina_test_port.catalogs import package_cache, package_upload
from reimagina_test_port.catalogs.package import MANIFEST, PackageError, read_package

P = "11111111-1111-1111-1111-111111111111"
S = "22222222-2222-2222-2222-222222222222"
K = "33333333-3333-3333-3333-333333333333"

__all__ = ["azurite"]  # the fixture, imported for the tests below


def test_the_upload_uri():
    assert package_upload.upload_uri(P, S, K) == (
        f"az://projects/load-packages/{P}/scenarios/{S}/uploads/{K}"
    )
    assert package_upload.upload_uri(P, S, K, "other").startswith("az://other/")


@pytest.mark.parametrize("bad", [("p1", S, K), (P, "../x", K), (P, S, "pkg/..")])
def test_the_ids_must_be_uuids(bad):
    with pytest.raises(package_upload.UploadError, match="must be a UUID"):
        package_upload.upload_uri(*bad)


def test_an_upload_never_falls_back_to_the_lake():
    with pytest.raises(package_upload.UploadError, match="never go to the data lake"):
        package_upload.storage_options({})
    options = package_upload.storage_options(
        {package_cache.ACCOUNT_ENV_VAR: "acct", package_cache.SAS_ENV_VAR: "sv=1"}
    )
    assert options == {"account_name": "acct", "sas_token": "sv=1"}


def test_an_invalid_package_is_refused_before_uploading(tmp_path):
    folder = build(tmp_path / "pkg", blocks=None)  # lots without their blocks
    with pytest.raises(PackageError):
        package_upload.prepare(folder, package_upload.upload_uri(P, S, K))


def test_the_files_are_the_manifest_and_the_catalogs(tmp_path):
    folder = build(tmp_path / "pkg")
    (folder / "notes.txt").write_text("not part of the package")
    prepared = package_upload.prepare(folder, package_upload.upload_uri(P, S, K))
    assert prepared.files[0] == MANIFEST
    assert set(prepared.files[1:]) == set(read_package(folder).files)
    assert "notes.txt" not in prepared.files


def test_the_sql_is_the_apis_upsert():
    text = package_upload.register_sql(S, "az://projects/x'y")
    assert f"VALUES ('{S}', 'load_package', 'az://projects/x''y', NULL)" in text
    assert "content_hash = NULL" in text


@needs_azurite
@azurite_marker
def test_an_uploaded_package_is_read_back_the_same(azurite, tmp_path, monkeypatch):
    folder = build(tmp_path / "pkg")
    expected = read_package(folder)
    # A new package id each run: Azurite keeps the blobs of earlier runs.
    uri = package_upload.upload_uri(P, S, str(uuid.uuid4()), azurite.container_name)
    prepared = package_upload.prepare(folder, uri)
    package_upload.upload(prepared, folder, package_upload.storage_options())

    found = package_cache.materialize(uri, cache_dir=tmp_path / "cache")
    assert (found.content_hash, found.name) == (expected.content_hash, "demo")
    # A second upload to the same place is refused: a package id is used once.
    with pytest.raises(package_upload.UploadError, match="already has files"):
        package_upload.upload(prepared, folder, package_upload.storage_options())


@needs_azurite
@azurite_marker
def test_a_folder_without_manifest_keeps_its_name(azurite, tmp_path):
    folder = build(tmp_path / "condesa")
    (folder / MANIFEST).unlink()
    local = read_package(folder)
    uri = package_upload.upload_uri(P, S, str(uuid.uuid4()), azurite.container_name)
    prepared = package_upload.prepare(folder, uri)
    package_upload.upload(prepared, folder, package_upload.storage_options())

    remote = uri.removeprefix(f"az://{azurite.container_name}/")
    manifest = json.loads(azurite.download_blob(f"{remote}/{MANIFEST}").readall())
    assert manifest["name"] == "condesa"
    found = package_cache.materialize(uri, cache_dir=tmp_path / "cache")
    # Not the remote folder's name (the package id): the ids' source refs match.
    assert (found.name, found.content_hash) == ("condesa", local.content_hash)
    assert AZURITE
