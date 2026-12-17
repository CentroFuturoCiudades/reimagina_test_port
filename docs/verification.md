# Offline verification

Run from the port repository:

```sh
uv run python scripts/build_manifest.py
uv run lyra-plugin describe
uv run ruff format
uv run ruff check
uv run ty check
uv run coverage run --source=reimagina_test_port -m pytest
uv run coverage report -m
uv run coverage xml
```

Tests forbid socket connections and DNS resolution, including localhost, except
those marked `postgis` (below).
Inputs are local GeoParquet files; the public SDK `LocalRunner` and serialization
execute in process. The acquisition test reuses one runner across calls and
checks that each call reads fresh data while sharing acquisition within its graph. Python client submission, polling, result decoding, descriptors, and
downloads use fake HTTP responses. No database, Redis, cloud, or Lyra instance is
used. The test guard must remain enabled. No distribution smoke checks are needed.

`tests/expected_accessibility.json` freezes the synthetic accessibility results,
which were checked equal (max abs diff 4e-12) to reimagina-lyra's
`compute_accessibility_by_element` on the same inputs.

`tests/test_ingestion.py` is reimagina-lyra's test suite for the copied
`prep`, `footprints` and `elements`. `tests/test_baseline.py` checks the
cadastral key rules and builds a tiny city from local copies of the lake
sources, including a height tile.

## PostGIS tests

`tests/test_scenario_db.py` runs the scenario, POI and road network datasets and
the full graph (built-form, accessibility and the writer: catalog filter, fork
overrides, clearing, idempotence, dry run, job_run, the catalog contract, the
baseline writer and the one-off fork migration) against PostGIS with a minimal copy
of the API's EAV schema. It is skipped unless
`REIMAGINA_TEST_DSN` is set; each test creates and drops its own database.

```sh
docker run -d --name reimagina-test-postgis -e POSTGRES_PASSWORD=postgres \
  -p 54329:5432 postgis/postgis:16-3.4
REIMAGINA_TEST_DSN=postgresql://postgres:postgres@localhost:54329/postgres \
  uv run pytest tests/test_scenario_db.py
docker rm -f reimagina-test-postgis
```

## Azure packages (Azurite)

`tests/test_package_storage.py` reads load packages from `az://` against Azurite, the
Azure Storage emulator. Those tests are skipped unless `REIMAGINA_TEST_AZURITE` is a
connection string:

```sh
docker run -d --name reimagina-test-azurite -p 10000:10000 \
  mcr.microsoft.com/azure-storage/azurite azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck
REIMAGINA_TEST_AZURITE='DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;' \
  uv run pytest tests/test_package_storage.py
docker rm -f reimagina-test-azurite
```

(The key is Azurite's published development key.) Real Azure access (the managed
identity's role, a SAS) is not covered.

`tests/expected.json` freezes independently generated original calculation results
for every lot and block, with density in viv/ha. Regenerate the
synthetic GeoParquet and reference values only when deliberately updating fixtures:

```sh
uv run python scripts/generate_fixture.py /path/to/reimagina_pipelines_lab
```

The generator reads the pinned commit from local Git objects, extracts the original
pure functions and literal constants, and loads them in a temporary module. It
neither imports the port calculation nor imports the Reimagina runtime. Tests use
only the committed fixtures and do not require that checkout.

Coverage includes calculation parity, boundary and null cases, orphan lots, empty
blocks and tables, malformed snapshots, one acquisition per graph invocation,
input immutability, standalone lot execution, manifest freshness, and client
round-tripping. Real-data and live-server validation have not been performed.
