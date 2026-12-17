# Deployment

The deployable image is Lyra (API and workers) with this plugin installed, built
from this repository's `Dockerfile`. API and workers run from the same image.

## Lyra version

Lyra's `main`, commit `b150cd6` (9 Dec 2026; no release after v0.27.0). `[tool.uv.sources]` in
`pyproject.toml` pins `lyra` to it; the plugin needs `lyra[sdk]`, the tests
`lyra[client,runtime]` (dev group) and the image `lyra[server]` (the `server`
extra). Lyra publishes images only for releases, so the image is not built on
top of one: it installs Lyra from that commit.

When bumping Lyra, change the `rev` (to the release tag once there is one),
run `uv lock`, rebuild the manifest (`uv run python scripts/build_manifest.py`)
and check that `deploy/lyra.toml` still validates (Lyra rejects unknown keys and
other `schema_version`s).

## Build

```sh
docker build -t reimagina-lyra:$(uv version --short) .
```

The Dockerfile:

- starts from `python:3.11-slim` and installs, with `uv sync --locked --no-dev
  --extra server`, exactly the versions in `uv.lock` (Lyra included) into
  `/app/.venv`; dependencies first, so the layer is reused when only the code
  changes;
- imports the plugin, checks that Lyra finds it through its `lyra.plugins`
  entry point, imports the accessibility and baseline modules (pandana,
  rasterio) and Lyra's API and worker;
- installs `libexpat1`, which rasterio's wheel needs.

uv and the source tree are mounted only during the build. For Azure, build for
`linux/amd64` and push to the registry:

```sh
docker build --platform linux/amd64 -t <ACR>.azurecr.io/reimagina-lyra:<version> .
docker push <ACR>.azurecr.io/reimagina-lyra:<version>
```

## Run locally

`deploy/` contains a Compose stack (API, worker, Valkey) and the Lyra config.
The config has no `[resources]` section: the
plugin reads Reimagina's database through its own `REIMAGINA_POSTGRES_DSN`
secret, which only the worker receives. `reimagina_scenario_write` writes
through it, so that role needs `INSERT`, `UPDATE` and `DELETE` on
`reimagina_urbano.element_state_indicator_value` and `CREATE TEMP` on the
database; `reimagina_baseline_write` also writes `elements`, `element_state` and
`element_state_attribute_value`. The other metrics only read. TLS is required unless the DSN sets
`sslmode`. Jobs go to the `interactive` queue (`[jobs] queue`); `[worker]
concurrency` is how many jobs run at once. API and workers share the
`/lyra_data` volume: Lyra keeps job history and results in
`/lyra_data/results.sqlite3` (`result_store_path`).

Accessibility and the baseline read the CFC data lake (the road network; the
cadastre, census, blocks, normativa, POIs and height tiles)
(`az://`, account `cfcetlsadls`) with `DefaultAzureCredential`: give the
worker a managed identity with read access, or set `AZURE_CLIENT_ID`,
`AZURE_TENANT_ID` and `AZURE_CLIENT_SECRET`. Optional: `ACCESS_CRS` forces the
network's CRS; `ACCESSIBILITY_FASTPATH=0` uses the original, slower model code.

`reimagina_street_network` and the nodes built on it (`reimagina_street_network_write`,
`reimagina_baseline_write`) also write: the OSM download and the network's H5 go
under the city's `sources.streets.output_prefix`, so that identity needs write
access there. The first run, or one with `refresh_osm`, fetches OpenStreetMap from
the Overpass API (`overpass-api.de`), so the worker needs outbound internet then;
later runs read the lake's copy.

```sh
cd deploy
cp .env.example .env   # set both API keys and REIMAGINA_POSTGRES_DSN
docker compose up -d --wait
```

Submit a job and poll it:

```sh
curl -X POST localhost:5219/jobs \
  -H "Authorization: Bearer $LYRA_AGENT_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"metric":"reimagina_built_form","parameters":{"scenario_id":"<uuid>"}}'
curl localhost:5219/jobs/<job_id> -H "Authorization: Bearer $LYRA_AGENT_API_KEY"
```

`/jobs/<job_id>/result` returns `reimagina_built_form_lots` and
`reimagina_built_form_blocks` for the scenario's effective lots and blocks.

`REIMAGINA_LYRA_IMAGE` selects the image (local tag or registry). The
deployed plugin has no snapshot dataset; snapshots run offline only (see
[usage](usage.md)).

## CI/CD (dev)

`.github/workflows/deploy-dev.yml`:

- On pull requests to `dev`: ruff, `lyra-plugin describe` and the whole
  test suite, with PostGIS as a service (`REIMAGINA_TEST_DSN`).
- On push to `dev` (and manually): the same checks, then builds the image for
  `linux/amd64`, pushes `reimagina-lyra:<sha>` and `reimagina-lyra:dev` to the
  ACR and, when `LYRA_APP_NAME` is set, updates the app's `worker` and then
  its `api` container.

Azure access is OIDC through the GitHub Environment `dev`: secrets
`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`; variables
`RESOURCE_GROUP`, `ACR_NAME`, `LYRA_APP_NAME`.

## CI/CD (staging and prod)

Each environment has its own Lyra app, whose worker writes to that environment's
database: `ca-lyra-dev`, `ca-lyra-stg` and `ca-lyra-prod`, all the same size.
Releases go `dev` → `staging` → `master`, as in reimagina_urbano_api:

- `.github/workflows/deploy-staging.yml`, on push to `staging` (and manually):
  builds the image, pushes `reimagina-lyra:<sha>` and `reimagina-lyra:stg` and
  updates `LYRA_APP_NAME`'s `worker` and then its `api`. No checks: what reaches
  `staging` passed dev's.
- `.github/workflows/deploy-prod.yml`, on a `v*.*.*` tag on `master`: deploys the
  image running in `STG_LYRA_APP_NAME` (its `worker`), without rebuilding, once
  the code that goes into the image (`src`, `data`, `docker`, `Dockerfile`,
  `pyproject.toml`, `uv.lock`, `lyra.plugin.json`) is the same as the tag's.
  Manual approval: required reviewers on the GitHub Environment `production`.

GitHub Environments `staging` and `production`: the same secrets as `dev`
(`AZURE_CLIENT_ID` is each environment's `lyra_gha_client_id` Terraform output)
and variables `RESOURCE_GROUP` and `LYRA_APP_NAME`; `staging` also `ACR_NAME`,
`production` also `STG_LYRA_APP_NAME=ca-lyra-stg`.

Lyra runs as one Container App with three containers on `localhost`: `api`
(internal ingress), `worker` (`python -m lyra.server.worker_launcher`, queue
`interactive`) and the queue (Redis or Valkey; Lyra speaks the same protocol to
both), as in `deploy/compose.yml`. `api` and `worker` must mount the same
volume at `/lyra_data` for `results.sqlite3`; with one replica an `EmptyDir`
volume is enough, and like the queue it does not survive a restart. The app, its Managed Identity on the data lake and the
deploy identities are Terraform in reimagina_urbano_api (`infra/modules/lyra`,
`infra/envs/dev`, `infra/envs/stg`, `infra/envs/prod`). There `lyra.toml` arrives as the `LYRA_TOML` secret, which
the image's entrypoint (`docker/entrypoint.sh`) writes to
`/lyra_data/config/lyra.toml`; Compose mounts the file instead.

## Load packages

The load metrics (in `create_plugin`) read each scenario's package from the
folder registered in `scenario_file` (`kind = load_package`), a local path or an
`az://<container>/<path>` URI, and keep a validated copy in a local cache by content
hash. The worker needs:

| Variable | Meaning |
|---|---|
| `REIMAGINA_PACKAGE_CACHE` | Cache directory (ephemeral disk; least recently used packages are pruned) |
| `REIMAGINA_PACKAGE_ACCOUNT` | Storage account of the uploads. Not set: the data lake's account (`cfcetlsadls`) |
| `REIMAGINA_PACKAGE_SAS_TOKEN` | Optional SAS token for that account (read and list). Not set: the managed identity (`DefaultAzureCredential`), which needs *Storage Blob Data Reader* on the container |
| `REIMAGINA_PACKAGE_CONNECTION_STRING` | Local runs only (Azurite or a key); wins over the others |

### Full and changes packages

A **baseline** loads a full package: the whole city, one parquet per catalog with
the package's own ids. A **child** loads a **changes package**: only what it adds,
edits or deletes against its base. Its `manifest.json` says so:

```json
{"format": 1, "kind": "changes", "name": "plan maestro",
 "catalogs": {"lot": "lots.parquet", "amenity": "amenities.parquet"}}
```

A catalog it does not list is the base's. Each file has one row per element:

| Column | `add` | `edit` | `delete` |
|---|---|---|---|
| `element_id` (UUID) | new; not in the base | in the base | in the base |
| `op` | `add` | `edit` | `delete` |
| `parent_element_id` (UUID) | required when the catalog has a parent: an element of the base or one the package adds | optional: moves the element | ignored |
| attributes | what it has; the catalog's required columns must exist | only what changes | ignored |
| `geometry` | required | optional: replaces it | ignored |
| `source_record_ref`, `element_type` | optional | optional | ignored |

- The ids are the **database's** (`element_id`, `parent_element_id`, as the API
  names them): the base's elements are `uuid5(project, type, id)` of its package's
  ids, so a changes package only applies to the project it was made for. What it adds
  keeps its `element_id`.
- An `edit` changes only the values that come, as the API's `attribute_delta`: an
  empty value, geometry or parent leaves the base's, so it cannot empty an attribute.
- A `delete` removes what hangs from the element too (a block's lots, a lot's
  amenities and establishments), as the API deletes in a fork.
- The geometry may be GeoParquet or WKB in a plain parquet (read as EPSG:4326).

The plan job applies it to the base's package (`catalogs/apply.py`) and refuses an
id the base lacks or already has, a parent that does not exist, or an element added
or moved under one it deletes.

Packages are taken as they come: nothing is converted or repaired on load. A
package without `manifest.json`, a value outside its vocabulary, an element whose
parent is not there or an invalid geometry is an error in the package's report.
The only value filled in is an establishment's `scian_sector`, from its
`scian_code`, when the file has none.

### Uploading a package by hand

Until the API uploads to Azure itself, `scripts/upload_package.py` does what its
upload and confirmation do: it validates the folder (which must have its
`manifest.json`), copies the package (the manifest and its catalog files) to
`az://projects/load-packages/<project>/scenarios/<scenario>/uploads/<package>/` and
points the scenario's `scenario_file` row at it, with no hash (the load job records
it). Then load the scenario (next section).

```sh
# dry run: validation, destination and the SQL
uv run python scripts/upload_package.py PKG --project P --scenario S
# upload (az login with Storage Blob Data Contributor), then run the printed SQL
REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
  uv run python scripts/upload_package.py PKG --project P --scenario S --apply
# or upload and register in REIMAGINA_POSTGRES_DSN's database
  ... --apply --register
```

The scenario must exist first (a child, once its base is loaded). The script needs
`REIMAGINA_PACKAGE_ACCOUNT` or `REIMAGINA_PACKAGE_CONNECTION_STRING`: unlike the
worker, it never falls back to the data lake. Each upload goes to a new package id;
uploading to one that has files is refused.

### Loading a scenario

`scripts/load_scenario.py` loads a scenario from its registered package with Lyra's
local runner, on this machine: the plan job (`reimagina_load_plan`), then the load
job it describes (`reimagina_baseline_load` for a baseline, `reimagina_child_load`
for a child). A baseline loads its whole package; a child loads its changes package
over its base's, so load the base first and create the child after.

```sh
# dry run: the plan (added, edited and removed per catalog) and the counts
uv run python scripts/load_scenario.py SCENARIO
# write it
REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
  uv run python scripts/load_scenario.py SCENARIO --apply
```

It prints the database it uses (host, port and name) first. It needs
`REIMAGINA_POSTGRES_DSN` (read from `deploy/.env` when not set) and reads
`az://` packages as the worker does (`REIMAGINA_PACKAGE_ACCOUNT`, then
`REIMAGINA_PACKAGE_SAS_TOKEN` or `az login`).

### The load contract (for an API)

An API that launches loads on a Lyra server runs the same two jobs
(`ingestion/load_job.py`):

1. `POST /jobs` with `{"metric": "reimagina_load_plan", "parameters":
   {"scenario_id": S}}`. Its result has three tables:
   - `reimagina_load_plan_summary`: one row per catalog (`input`, `provider`,
     `element_type`, `present`, `elements`, `added`, `updated`, `removed`);
   - `reimagina_load_plan_ids`: `input`, `provider`, `record_id`;
   - `reimagina_load_plan_interventions`: `catalog`, `intervention_id`, `revision`,
     `action` (`add` or `remove`), `record_id`, `row` (the added record as JSON).
2. `POST /jobs` with what `load_job.load_request` builds from those tables:
   `metric` (`reimagina_child_load` when the scenario has a parent, else
   `reimagina_baseline_load`), `parameters` (`project_id`, `scenario_id`, `catalogs`:
   the summary's `present` element types, and optionally `dry_run`), `inputs` (one
   per summary row: `{"provider", "ids"}` with its `record_id`s) and `interventions`
   (one per `catalog`, `intervention_id` and `revision`: `{"id", "catalog",
   "revision", "add": [rows], "remove": [record_ids]}`).
3. When the load job succeeds, record it: a `job_run` row (`status` `succeeded`)
   and the scenario's `scenario_file.job_run_id` pointing to it
   (`load_job.mark_loaded`). The plan job records the package's hash even when
   nothing is written, so the hash alone does not say the scenario is loaded; a
   scenario is loaded with the package whose hash its `scenario_file` has when that
   row points to a succeeded `job_run` (`load_job.loaded_package`). Starting a load
   and registering another package clear `job_run_id`.

`tests/contracts/load_request.json` is the example to test an API against: for a
baseline and a child, the plan job's request, its result tables as JSON records (as
Lyra's HTTP result gives them) and the load request built from them. The same
`plan_result` must give the same `load_request`; `tests/test_load_job.py` checks it
here and that the example has the plan job's tables and columns.
`scripts/load_scenario.py --request-out request.json` writes the second request for
a real scenario. Until Lyra can select a whole
catalog or read interventions by reference, the ids and the added records travel in
the request, so this only suits small cities.

### Project templates

A template is a set of load packages, areas of interest and street networks
published once in Azure, from which projects are made without uploading anything
again (`catalogs/templates.py`):

```
az://projects/EXE/templates/<template>/<version>/
    template.json      packages (folder, kind, hash), areas, networks and projects
    <package>/         manifest.json + one parquet per catalog
    areas/             one polygon file per area of interest
    networks/          street lines (network_uri's format: from, to, highway, ...)
```

Each scenario's `scenario_file` points straight at its package's folder. Packages
are taken as they are: a changes package names its base's elements by their
database ids, so the project that uses it has the fixed `id` it was made for
(`template.json` says so, and `parse` refuses a mismatch). A network is the
project's (the API keeps one `road_network_uri` per project, so a child uses its
base's); `template.json` records the H5 it gave when publishing. The H5's name
hashes projected coordinates, so on another machine (the worker's) the same file
can give another name: a project's network is compared with the H5 its own
machine computes, not with the template's. A
published version is never changed: a fix is a new version, and packages whose
contents did not change are not loaded again.

```sh
# publish: SPEC is a local template.json whose packages name their local folder,
# and its areas and networks their local file
REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
  uv run python scripts/publish_template.py SPEC az://projects/EXE/templates/NAME/VERSION --apply
# make sure its projects are up to date (dry run without --apply)
REIMAGINA_POSTGRES_DSN=... REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
  uv run python scripts/ensure_default_projects.py --organization ORG \
  --user ana@example.com=admin --apply
```

`ensure_default_projects.py` (`ingestion/default_projects.py`) creates what is
missing (project, roles, areas of interest, scenarios, `scenario_file`), sets the
project's network when it is not the H5 the template's file gives on this machine
(`reimagina_street_network_write`, which uploads the H5 only when the lake lacks it), loads the scenarios whose last
succeeded load is not of their package, computes indicators
(`reimagina_scenario_write`) where they are older than the load, were made by other
indicator code or the network changed, and ANALYZEs the element and indicator
tables when it wrote anything. A child is created once its base is loaded, and its
`fork_status` follows its load (`generating`, then `ready` or `failed`). A baseline
that needs loading but has forks is reported as `blocked`: it never deletes forks.
Indicator runs are `job_run` rows (`job_name` `reimagina_scenario_write`,
`execution_name` `test_port:<code hash>`). A database lock keeps two runs from
overlapping: the second waits for the first (up to 15 minutes; a deploy starts
two revisions in a row, and the first one's run dies with it). It does not read `deploy/.env` (`REIMAGINA_POSTGRES_DSN` must be set).

### Default projects in dev

The worker brings its deployment's default projects up to date when it starts:
`docker/entrypoint.sh` runs `python -m reimagina_test_port.defaults` in the
background before the worker. It acts only where `CONTAINER_APP_NAME` (set by
Container Apps) is in `defaults.DEFAULTS`: today `ca-lyra-dev`, with Condesa's
template, Mexicali Org and `ana@example.com` as admin. Each merge to `dev` deploys
a new revision, so the worker restarts and only what is missing or out of date is
done. It never stops the worker: its log lines start with `defaults`, and problems
(a `blocked` or `failed` step, no access to the template) are warnings. It needs
the worker's database DSN, read access to the template's account
(`REIMAGINA_PACKAGE_ACCOUNT` and its SAS or role) and write access to the lake
(only for a network whose H5 is not there yet).
