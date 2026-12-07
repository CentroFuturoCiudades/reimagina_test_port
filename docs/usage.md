# Usage and snapshots

## Offline calculation

From the project directory:

```sh
uv sync
uv run python examples/local_snapshot.py
```

Or construct the SDK runner directly in Python:

```python
from lyra.runtime.local import LocalRunner
from reimagina_test_port.plugin import create_snapshot_plugin

runner = LocalRunner.from_definitions({"reimagina-test-port": create_snapshot_plugin()})
tables = runner.run("reimagina_built_form", parameters={"snapshot": "synthetic"}).tables
lots = tables["reimagina_built_form_lots"]
blocks = tables["reimagina_built_form_blocks"]
```

To calculate only lots, use `"reimagina_lot_built_form"` as the first argument to
`runner.run()`; its output is `reimagina_lot_indicators`. Reuse a runner across
calls to reuse its graph; each call acquires fresh snapshot data.

For a single call, `reimagina_test_port.local.run_snapshot("synthetic")` creates a
runner and delegates to the same public interface. Its optional `metric` argument
selects the public metric. Both approaches execute locally without database
clients or a Lyra server. `from_definitions()` works directly with this checkout
and does not require an installed shared-data manifest.

## Prepared input contract

`REIMAGINA_SNAPSHOT_ROOT` overrides the bundled data root. Each snapshot is a
subdirectory containing `lot.parquet` and `block.parquet`, matching Reimagina's
prepared element exports. Accessibility also reads `poi.parquet` (`id`,
`poi_type`, `capacity`, geometry; one row per destination type) and `network_nodes.parquet` /
`network_edges.parquet` (`id, x, y` and `from, to, distance, two_way`, in the
blocks' UTM zone). The snapshot parameter is required, and accepts letters,
digits, hyphens, and underscores (starting with a letter or digit). Missing files
fail explicitly; there is no fallback to synthetic data.

Both files require unique, nonempty string `id` values, a nullable `parent_id`
column, and a GeoParquet `geometry` column with a declared CRS. An optional
`source_record_ref` column is carried through, with null substituted when absent.
The lot table consumes `cos`, `num_levels`, `area`, `land_use`,
`housing.unit_size_m2`, `housing.people_per_household`, `housing.floor_share` and
`occupancy_rate`. Missing attributes are treated as
null. Extra input columns are not propagated. Areas are supplied square metres;
the plugin does not infer area from geometry or repair geometries.

The bundled `synthetic` snapshot contains invented geometries in EPSG:32611 and
14 calculation cases with three blocks, plus a 50 m grid network and five POIs
(one of an unknown type), from `scripts/generate_accessibility_fixture.py`. It is not real city data; polygon sizes
are illustrative and do not define the supplied areas. Custom snapshots can use
any declared CRS. Native graph outputs retain it; SDK public serialization
converts geometry to EPSG:4326.

## Public interfaces

The plugin exposes `reimagina_lot_built_form`, `reimagina_built_form`,
`reimagina_accessibility`, `reimagina_baseline_elements` (`{"city": "mexicali"}`:
a city's baseline lots and blocks from the data lake, not written),
`reimagina_baseline_write` (`city`, `project_id`, `scenario_id`, `dry_run`:
writes them into a baseline scenario; see [design](design.md#baseline-writer)),
`reimagina_baseline_append` (adds missing elements and given attributes to a
baseline, forks or not) and, deployed only, `reimagina_scenario_indicators` (built-form),
`reimagina_scenario_accessibility` and `reimagina_scenario_write` (both, each
in its own transaction), which write to Reimagina's database (`dry_run`,
`job_run_id` and `full` are optional; see [design](design.md#writer)).
Deployed, they read a Reimagina scenario (a fork falls back to its baseline; see
[design](design.md#scenario-source)). The combined metric's submission body is:

```json
{
  "metric": "reimagina_built_form",
  "input": {"parameters": {"scenario_id": "<scenario uuid>"}}
}
```

Offline, `create_snapshot_plugin()` takes `{"snapshot": "synthetic"}` instead.

Both combined outputs contain `id`, `parent_id`, `source_record_ref`, geometry,
and the following nullable numerical columns:

| Columns | Units |
| --- | --- |
| `cos`, `cus` | ratio |
| `num_levels` | count (floors; block values are averages) |
| `num_housing_units`, `population` | count (homes and residents respectively) |
| `area`, `unit_size_m2` | m2 |
| `density` | viv/ha (homes per hectare; declared without a Lyra unit) |

`reimagina_accessibility` returns `reimagina_accessibility_lots` and
`reimagina_accessibility_blocks` with `id`, `parent_id`, `source_record_ref`,
geometry, `minutes` (min), `farthest_amenity`, and `accessibility_<type>`
(score 0-1) and `distance_to_<type>` (min) for the 12 destination types
(`common/vocabulary.py`, the active `poi_catalog` types); lots
repeat their block's values. `reimagina_scenario_accessibility` writes only the
blocks. See [design](design.md#accessibility).

The Python client's submission, polling, table decoding, descriptor, and download
interfaces are demonstrated in `tests/test_client.py` with fully mocked HTTP
responses. No live submission or server validation is part of this pilot.
