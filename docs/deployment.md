# Deployment

The deployable image is Lyra's published image with this plugin installed on
top. API and workers run from the same image.

## Base image

`ghcr.io/rodolfofigueroa/lyra:0.25.0` (Python 3.11, Lyra commit
`2399c8e`, tag `lyra-v0.25.0`). The plugin now depends on `lyra[sdk]` from
Lyra's `main` (`[tool.uv.sources]` in `pyproject.toml`, commit `16ed7c6`), which
that image does not have: the image must move to the next Lyra release before
it can be built again. The dependency floors (pandas 3.0.5, numpy 2.4.6,
geopandas 1.1.4) match the versions in that image. `lyra[client,runtime]` is a
dev dependency only; the image does not include it.

When bumping Lyra, change `LYRA_IMAGE`, the source `rev`s and, if needed, the
floors together, then run `uv lock`.

## Build

```sh
docker build -t reimagina-lyra:$(uv version --short) .
```

The Dockerfile:

- writes a constraint file with every distribution already in the base image
  and installs the plugin with `uv pip install --no-sources --constraint`, so
  no base package is upgraded or replaced (only new ones, such as `pyarrow`,
  are added);
- runs `uv pip check`;
- imports the plugin, loads its installed manifest and imports the
  accessibility and baseline modules (pandana, rasterio).

It also installs `libexpat1`, which rasterio's wheel needs and the base image
lacks.

uv and the source tree are mounted only during the build. Override the base
with `--build-arg LYRA_IMAGE=...`. For Azure, build for `linux/amd64` and push
to the registry:

```sh
docker build --platform linux/amd64 -t <ACR>.azurecr.io/reimagina-lyra:<version> .
docker push <ACR>.azurecr.io/reimagina-lyra:<version>
```

## Run locally

`deploy/` contains a Compose stack (API, `interactive` worker, Redis) and the
Lyra config. The config has no `[database]` or `[earth_engine]` section: the
plugin reads Reimagina's database through its own `REIMAGINA_POSTGRES_DSN`
secret, which only the worker receives. `reimagina_scenario_write` writes
through it, so that role needs `INSERT`, `UPDATE` and `DELETE` on
`reimagina_urbano.element_state_indicator_value` and `CREATE TEMP` on the
database; `reimagina_baseline_write` also writes `elements`, `element_state` and
`element_state_attribute_value`. The other metrics only read. TLS is required unless the DSN sets
`sslmode`. All metrics route to the `interactive` queue.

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
  -d '{"metric":"reimagina_built_form","input":{"parameters":{"scenario_id":"<uuid>"}}}'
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
(internal ingress), `worker` (queue `interactive`) and `redis`, as in
`deploy/compose.yml`. The app, its Managed Identity on the data lake and the
deploy identities are Terraform in reimagina_urbano_api (`infra/modules/lyra`,
`infra/envs/dev`, `infra/envs/stg`, `infra/envs/prod`). There `lyra.toml` arrives as the `LYRA_TOML` secret, which
the image's entrypoint (`docker/entrypoint.sh`) writes to
`/lyra_data/config/lyra.toml`; Compose mounts the file instead.
