# Design and provenance

## Package layout

One package holds both the baseline data and the indicators, so an indicator that
needs new baseline data changes both in the same repository.

```
src/reimagina_test_port/
├── plugin.py      create_plugin / create_snapshot_plugin: assembles the nodes
├── scenario/      a Reimagina scenario in Postgres: source.py (read), writer.py,
│                  contract.py, nodes.py (reimagina_scenario*, road network, POIs)
├── snapshot.py    prepared GeoParquet snapshots, the offline sources
├── ingestion/     a city's baseline from the data lake (data, not indicators):
│                  cities/*.yaml, prep, footprints, cadastral, elements,
│                  crosswalk (+ crosswalk.csv), raw_amenities, points,
│                  baseline, catalogs,
│                  baseline_writer, nodes.py (reimagina_baseline*)
├── indicators/    one subpackage per indicator type, each with its nodes.py
│   ├── built_form/      calculation.py
│   ├── accessibility/   model.py, metrics.py, fastpath.py, network.py
│   ├── population_access/ calculation.py (GHSCI walks from lot entries)
│   ├── land_use/        calculation.py (density, commercial share, land use mix)
│   ├── streets/         calculation.py (bike lanes, lighting, connectivity)
│   └── composites/      composite.py (the math), composite_config.yaml (the tree),
│                        composite_metric.py (its nodes)
└── common/        shared: lake, vocabulary, schema (element identity,
                   attributes, units), rules (MIN_BUILT_M2), nodes (timed, column)
```

A new indicator type is a new `indicators/<type>/` with its `nodes.py`, added to
`create_plugin()`; data it needs in the baseline goes into `ingestion/`.

## Graph

`reimagina_scenario` produces a Reimagina scenario's effective lots, joining
two readers of Postgres: their geometry and their attributes;
`reimagina_scenario_blocks` reads its blocks. `reimagina_lot_built_form` depends on
the lots and computes all lot indicators. `reimagina_built_form` depends on
that metric's result and on the blocks, aggregates lots by parent
ID, and returns both tables. `reimagina_accessibility` depends on both
built-form tables and on two more datasets: `reimagina_scenario_pois` (present
amenities and establishments, one row per `poi_catalog` type whose rule they meet) and `reimagina_road_network` (the project's road
network as node and edge tables). `reimagina_scenario_indicators` writes the
built-form tables and `reimagina_scenario_accessibility` the accessibility
tables to Reimagina's database; `reimagina_scenario_write` is the final node and
runs both. `reimagina_baseline_elements` returns a city's baseline
lots and blocks built from the data lake by the `reimagina_baseline` dataset;
nothing is written. `reimagina_baseline_write` writes them into a baseline
scenario. `create_plugin()` registers this graph.

`reimagina_land_use` and `reimagina_streets` (below) are
written by `reimagina_scenario_land_use` and
`reimagina_scenario_streets`, which `reimagina_scenario_write` also runs.

`create_snapshot_plugin()` registers the same metrics over
`reimagina_prepared_snapshot` and `reimagina_prepared_accessibility` instead,
which read prepared GeoParquet files, except land use and streets: they
are plain `@metric` functions over the scenario's datasets, so they run over
scenarios only (their tests call the functions directly). It is for offline tests and examples; it is
not in the manifest or the image.

### Declarations and the result cache

Nodes declare their outputs as strict Pandera schemas (`common.nodes.table_schema`
adds the geometry column) with each column's unit as a Pint expression in
`metadata`, and take their inputs as Lyra `Dependency` objects: each graph names
its source tables once (`scenario.nodes.LOTS`, `snapshot.LOTS`...) and passes
them to the indicator factories. Every node declares a `code_revision`.

Lyra saves each node's validated result and reuses it in a later run when nothing
it declares has changed: name, `code_revision`, parameters, inputs and origins.
It computes that key before reading any data, so a scenario's data reaches it
through parameters (`scenario.revisions`):

- The scenario is read in groups, each by its own node: lot geometry
  (`reimagina_scenario_lot_geometry`), lot attributes
  (`reimagina_scenario_lot_attributes`), blocks, POIs (with `poi_catalog`),
  rights of way and the road network. `reimagina_scenario` joins the first two.
- Each group has a revision, a parameter `<group>_revision`: a hash of the count
  and last `updated_at` of its rows in the scenario and its baseline
  (`element_state`, `element_state_attribute_value`, `poi_catalog`; the network's
  is its `road_network_uri`, already content-addressed).
- Each node takes the revisions of the groups it depends on
  (`revisions.NODE_GROUPS`; composites, those of their inputs), and Lyra forwards
  them by name to its inputs. `tests/test_revisions.py` checks them against the
  graph. Editing a lot's attributes changes `lot_attributes_revision` only: the
  built form and what depends on it run again; the lot entries, the distances to
  POIs and the streets indicators are reused.
- Whoever starts a run reads the revisions first
  (`revisions.revision_parameters`, or the `reimagina_scenario_revisions` node)
  and passes them with `scenario_id`. A revision left out takes a value of that
  run alone, so what depends on it is computed again: a caller that passes only
  `scenario_id` gets a full, up to date run. `reuse=False` computes everything
  again.
- The writers (`reimagina_scenario_*` that write, and `reimagina_scenario_write`)
  declare the unversioned origin `common.nodes.DATABASE`: what they write depends
  on what Reimagina already stores, which no revision follows, so they run every
  time over reused results and write only the differences.
- Ingestion and the composites' boundary still declare unversioned origins
  (`DATABASE`, `LAKE`, `SNAPSHOTS`: `revision` None) and are never reused.

Independent nodes run at the same time: `max_parallel_metrics` in
`deploy/lyra.toml` (`[worker]`) and in the scripts' runners. Bump a node's
`code_revision` when its logic changes, or Lyra reuses results computed by the
old code.

## Scenario source

Ported from reimagina-lyra `store.py`, following the API's effective-state rules.
A fork stores only what differs from its baseline (`scenarios.parent_scenario_id`).
An element is present when the scenario has a live `element_state` row, or has
no row and the baseline has a live one; a scenario row with `deleted_at` hides it.
Geometry and `parent_element_id` come from that state row, falling back to
`elements.parent_element_id`. Elements with `elements.deleted_at` are excluded.
Each attribute comes from the scenario's row when it exists, even if all-NULL
(which hides the baseline value), else from the baseline's. Values are decoded by
`attribute_catalog.value_type` as exe_reimagina's `eav` module does. Geometry is
EPSG:4326.

The worker connects with `REIMAGINA_POSTGRES_DSN`, not Lyra's `[database]`.
TLS is required unless the DSN sets `sslmode`. An unknown scenario or one
without blocks fails as an input error on `parameters.scenario_id`.

All nodes share the source's explicit parameter (`scenario_id` or `snapshot`),
and over a scenario the revisions above. Lyra memoizes each reader within one
invocation, so the branches share one acquisition. Imports and the factory perform no acquisition. Snapshot files
should remain unchanged throughout an invocation; this pilot does not provide
atomic multi-file ingestion, persistent caching, or content-addressed provenance.

IDs and source references are columns, independent of pandas indices. Original
row order and geometries are retained. Lots whose parents are absent still receive
lot results, but are not aggregated into any supplied block. Empty blocks receive
null aggregates. Each snapshot is fully recomputed; incremental change processing
and raw-source ingestion are outside this port.

Local execution uses `lyra.sdk.LocalRunner.from_definitions()` with the plugin's
factory definition. The SDK owns graph construction, argument preparation, and
execution. The `run_snapshot()` convenience helper creates a runner per call;
the example constructs one explicitly so callers can reuse it. This plugin needs
no custom context factory.

## Accessibility

Ported from reimagina-lyra `accessibility.py` (exe_reimagina's model job), in
`indicators/accessibility/`. The CFC model (`metrics.py`, its vectorized `fastpath.py`)
are copied unchanged and excluded from ruff so they stay diffable; `model.py` adapts the orchestration to
tables.

Blocks are the origins, weighted by this run's built-form `population` (blocks
without demand are weight 0, not excluded). Destinations are the present amenity
and establishment elements, at their point. Their types are the active types of
the API's `poi_catalog` (`public_space`, `health`, `primary_education`...): each
element counts once for every type whose `rule_criteria` it meets, evaluated with
a copy of the API's conditions evaluator (`common/conditions.py`) over its
effective values; rules that read `parent.<key>` see those keys as missing. The
model's outputs are declared before the database is read, so the types and their
radii also live in `common/vocabulary.py` (`DESTINATION_TYPES`); an active type
missing there is ignored with a warning, and one without destinations is null.
The radii are provisional, from the old equivalent types (`park` 670 m for
`public_space`, `clinic` 2 km for `health`...). The model routes up to five nearest destinations per type
within 10 km at 4.8 km/h, with radii capped at 10 km and the POI-to-network snap
distance included. The metric CRS is `ACCESS_CRS`, else the blocks' UTM zone;
it fails if fewer than half the blocks fall within the network's extent.

Per block: `minutes` / `farthest_amenity` (slowest reachable type),
`accessibility_<type>` (gravity score as a 0-1 percentile rank among the
run's blocks, so relative to the run) and `distance_to_<type>` (walking
minutes to the nearest). Each lot inherits its block's values. Null means
unreachable within 10 km, never 0. Keys match `indicator_catalog`; the catalog
uses minutes ("min"), which Lyra cannot declare, so those columns have no unit.

`reimagina_road_network` reads `projects.road_network_uri` (an `az://` URI in
the CFC lake, or a local path), downloads it into the job's scratch folder with
`DefaultAzureCredential`, and returns the pandana H5's nodes and edges (its first
impedance as `distance`). A project without the URI fails as an input error.

## ULI block indicators

Ported from uli_mexicali_calculations_notebooks
(`inidcadores_finales_export.ipynb`) and the GHSCI outputs it sits beside, per
block, from the scenario's elements instead of the notebook's polygons, so a
scenario that changes its lots changes them. Each group is a metric with one
block output and its own write; a block without the inputs a value needs is null,
never 0.

- `reimagina_land_use` (walkability index): `net_residential_density`, homes per
  hectare of the lots that hold homes (the notebook's *Habitacional*), a lot's
  homes being built form's `num_housing_units`: one for a single-family house, its
  built space over `housing.unit_size_m2` for multifamily and mixed use. They are
  the same homes as `density` and `population`; a lot without them is left out.
  `commercial_land_share`, the share of the block's lot area in `commerce` or
  `office` (*Comercio y servicios*); `land_use_mix`, the entropy of the lots'
  land uses by area over the log of the number of uses present, as the notebook
  (one use is 0). Inputs: the source lots and built form's lots.
- `reimagina_streets`: what the streets within 500 m of the block are like, as
  shares (0-1) of their length. Streets are `right_of_way` elements (polygons;
  an older baseline's, lines) with their make-up as attributes (urban_fabric.md).
  A polygon's length within 500 m is `street_fit.strip_length` of its part there
  (see *Rights of way*), a line's its length. `bike_lane_coverage` and
  `protected_bike_lane_coverage`: streets whose bands (`bands.use`) have a
  `shared_lanes` or `protected_bike_lane`, or only a protected one; a lane is part
  of its street, so the notebook's 100 m tolerance between lanes and centrelines
  is not needed. `street_lighting_coverage` (ULI "Presence of street lighting"):
  each street's `streetlights` (share of its length lit, 0-100, from INEGI's
  block faces) weighted by its length, over the streets that have the value.
  `street_tree_coverage` and `sidewalk_coverage`: the same over each street's
  `tree_coverage` (share of its area under canopy, 0-100, from Meta's canopy
  height) and `sidewalks` (share of its block faces with one, 0-100, from the same
  INEGI file). Not from the `sidewalk` bands: a default profile gives every street
  its own, so they would be 1 everywhere.
  The notebook measures streets inside its polygons; a block has none inside.
  Lengths are counted in pieces of at most 25 m, cut once per street: a piece
  counts in full for each block within 500 m of its midpoint. Only the pieces
  across the 500 m edge are off, and the share moves by more than 0.02 only where
  the block has a few hundred metres of street with a value around it (Mexicali:
  5 of 16,342 blocks). Clipping each street to each block took about 70 s for
  Mexicali; the pieces take about 9 s.
  `reimagina_scenario_rights_of_way` returns each street's two lane flags (Lyra
  has no list column), `streetlights`, `tree_coverage` and `sidewalks`. Until a
  baseline has `right_of_way` streets (`reimagina_baseline_streets`), the coverages
  are null.
  `intersection_density` (ULI "Street connectivity") comes from the road network
  instead (pandana, from the node nearest the block's representative point):
  nodes joining three or more streets within 1 km, per km² of a 1 km circle
  (GHSCI divides by the buffered network and consolidates intersections within
  12 m).
  `block_perimeter_m` (ULI "Block size", `sp_ext_block_perimeter_m`): the
  length of the block's geometry in metres, holes' outlines included
  (`geometry.length`, as Juan's `average_block_size.ipynb`); a block in parts adds
  them up.
  `major_road_length_500m` (ULI "Proximity to major roads", Carl's
  `ext_major_road_length_300m` over 500 m): metres of street with `major_road` 1
  within 500 m of the block (the streets' length clipped to the neighbourhood, as
  the coverages); null where no street around has the attribute (a baseline from
  before it). Lower is better; the index's `major_roads` leaf reads it (0 - 8 km: Carl's 0 - 4 km is the 95th percentile at 300 m, about 8 km at 500 m).
- `reimagina_public_space`: the large public green space (LPUGS) land-area
  shares, the ULI sheet's sub-variables the ULI does not compute
  (`subvariables_20261208.xlsx`, rows 19, 21 and 22). `land_share_near_lpugs`:
  of the block's lot area, the share in lots within 500 m of an LPUGS, by
  population access's `distance_m_lpugs` (the walk row 20,
  `share_with_access_lpugs`, counts by residents). `green_land_share` and
  `lpugs_land_share`: of the lot area within 500 m over the road network of the
  block, the share in public spaces with at least 15% canopy (`tree_coverage`,
  canopy standing in for NDVI ≥ 0.2) and in LPUGS (`poi_catalog` `lpugs`). As
  `intersection_density`, they add up areas at road network nodes with pandana:
  each lot's area and each public space's `area_m2` at the node nearest its
  representative point, summed over the nodes within 500 m of the block's
  (capped at 1). `read_pois` returns a POI's `area_m2` and `tree_coverage` for
  them. Not composite leaves: the ULI does not weigh them.
- `reimagina_walkability` (ULI "Walkability index"), in the absolute form Carl
  Higgs proposes (`uli_0_100_scale_and_weights_en.md`): `walkability`, the mean
  of three components each capped at 1. `daily_living_300m`: how many of a fresh
  food store, a convenience store and a public transport stop are within 300 m
  (population access's distances; a block averages its lots by population),
  over 3. `nh_population_density` and `nh_intersection_density`: GHSCI's
  neighbourhood densities, the mean density of the 100 m cells holding a road
  network node within 1 km of the block's (pandana: each node carries its
  cell's density and 1 over its cell's node count; the block divides the sums),
  over 5,700 persons and 100 intersections per km² (the Lancet Global Health
  2022 thresholds the note cites). A cell's population is that of the lots
  whose representative point it holds; intersections are not consolidated within
  12 m. The ULI's published walkability is the percentile rank within the city,
  attenuated by daytime UTCI; the scenarios have no UTCI, so there is no
  attenuation.
- `diversity_jobs` (ULI "Job diversity", the notebook's
  `add_economic_sector_diversity`), in `reimagina_poi_diversity` with the other
  diversities and on their establishments and categories, but as the notebook:
  the entropy of the categories of the establishments of the block's lots over
  the log of the categories present (one or none is 0), not within 500 m. The
  notebook counts the DENUE records inside the block's polygon by SCIAN sector,
  and loses about half of them (Mexicali): the DENUE places them on the block's
  front, outside it. Here each place counts in its lot (its `parent_id`, from
  `read_pois`), where ingestion placed it. A lot scores its own places; a block
  without lots is null.

Streets are read as POIs are: from their attribute values (`bands.use`,
`streetlights`, `tree_coverage` or `sidewalks`), so a street without any is not read. The keys are in
`indicator_catalog` (job codes `land_use`, `streets`, `public_space`,
`walkability`) and are composite sources (`lpugs_land` and `walkability_uli`
for the last two).

## Composites

A composite indicator combines other indicators into one score per block (or
lot). `composite_config.yaml` lists `trees`, each a top-level index: each node
with `children` is a composite, every other node an indicator, which names its
`source` (`accessibility`, `built_form`, ...), its column, and how it is
scored: an optional transform (`soft_threshold` or `steps`, distance to a 0-1
score), its polarity and its fixed goalposts. Every score is on the ULI's 0-100
scale (Carl Higgs' `uli_0_100_scale_and_weights_en.md`, the manual's recipe
R15): a leaf is held within its goalposts and scored 0 at the worse and 100 at
the better (the AMPI with fixed goalposts). A composite combines its children
with the weighted Mazziotta-Pareto index: their mean M less an imbalance penalty
0.6 × SD² / (70 + 0.6 × M), which is SD² / mean on the AMPI's 70-130 scale
relabelled to 0-100 (added for a negative phenomenon), null unless `min_valid`
children have a value. `tests/test_uli_100.py` checks this against the ULI's
eight test vectors. A child `{ref: <composite>, weight: w}`
reuses a composite defined elsewhere, in the same tree or another, so the
composites form a DAG: each is computed once and read by every parent.

`composite_metric.composite_metrics` makes each composite its own metric,
`reimagina_composite_<name>`, whose inputs are its children: the indicator
outputs its leaves read (`reimagina_accessibility_blocks`, ...) and the outputs
of the composites it reads (`reimagina_composite_<child>_blocks`). Lyra runs the
DAG from those dependencies. Each output has the identity, each child's score (a
leaf normalised, a composite's index), `index`, `mean`, `penalty`, `n` and
geometry. The config is checked when the plugin loads: an unknown source or
column, a missing normalisation value, a repeated or reserved name, an unknown
key, a ref to no composite or a cycle fails, naming the node by its path.

The config's optional `boundary` is the URL of a GeoParquet (`az://` or a path)
with the area to read the composites over, such as a city without its rural
localities. With it, `reimagina_composite_boundary` reads it once a run (its
polygons merged, its CRS from the file) and every composite depends on it,
keeping only the elements whose representative point lies inside, before
normalising, so the others are in no output and no statistic. Without it, every
element gets composites.

An access leaf (`source: access_scores`) is scored as recipe R15 asks, "from
the averages of its indicators *as scored*": `reimagina_access_scores`
(`composites/access_scores.py`) applies the leaf's soft threshold or step to
each lot's `distance_m_<type>` (a lot without one is beyond every threshold)
and averages the scores to the block by population; the composite then scores
that average against the goalposts, without transforming again. The transform
is not linear, so this differs from transforming the block's average distance:
lots at 100 m and 900 m of a clinic average an access of about 0.5, while
their average distance, 500 m, scores 0.03. A block without residents has no
access score.

Every composite requires all its children (`min_valid` all, the default), as
the ULI's composite does (recipe R12: an element is scored only where all of a
domain's indicators and all domains have a value). A block missing any
indicator, such as one without residents, has no index.

The goalposts are the YAML's for every scenario and project: no score depends
on another element, on the scenario's other blocks or on its baseline, so a fork
is scored on the same scale as its baseline and a change in one block moves no
other. There is no calibration step.

A tree's root (the index) takes the user's domain weights, the parameter
`domain_weights`: one per child (domain), 0 to 3, 1 when not given; 0 leaves a
domain out, and only the ratios matter. They multiply the children's YAML
weights in the mean and in the penalty. Indicator weights are fixed (the YAML's,
the ULI's shares). The write below stores the published index, every domain 1.

`reimagina_scenario_composites` writes each composite's `index` as
`composite_<name>` on the config's elements, through the writer below, and
`reimagina_scenario_write` runs it with the other two writes. Elements outside
the boundary get none, and a value they had is cleared. A baseline write adds
those keys to `indicator_catalog` (`catalogs`, job code `composites`, unit
`score`); a composite added to the config gets its key the same way.

### Indicators in the index and outside it

The index scores the ULI's indicators only (`MX_Mexicali_2025_ULI.yml`,
`composite_indices > uli`; goalposts from `uli_100_goalposts_proposed.csv`),
one leaf each, with its share of each domain as the ULI's (recipe R12):

| Leaf | Key | ULI indicator | Domains (share) |
|---|---|---|---|
| `fresh_food` | `distance_m_fresh_food` (soft 300 m) | fresh_food | social, mobility, economic (⅓) |
| `convenience` | `distance_m_convenience_store` (soft 300 m) | convenience | social, mobility, economic (⅓) |
| `petrol_250m` | `distance_m_petrol_station` (≥ 250 m) | petrol_250m | social, mobility, economic (⅓) |
| `fresh_food_diversity` | `diversity_fresh_food` | div_fresh_food_500m | social, mobility, economic (⅓) |
| `education` | `distance_m_primary_education` (soft 300 m) | primary_school | social (1) |
| `primary_healthcare` | `distance_m_health` (soft 300 m) | primary_healthcare | social (1) |
| `care_support` | `distance_m_care` (soft 300 m) | care_support | social (1) |
| `education_diversity`, `health_diversity`, `care_diversity` | `diversity_<set>` | div_<set>_500m | social (1) |
| `ccr_any` | `distance_m_community_culture_recreation` (soft 300 m) | ccr_any | social (1) |
| `ccr_diversity` | `diversity_community_culture_recreation` | div_ccr_500m | social (1) |
| `walkability_300m` | `walkability` (absolute form) | walkability | social, mobility, built (⅓) |
| `pt_any_300m` | `distance_m_transit_stop` (soft 300 m) | public_transport | mobility (1) |
| `block_size` | `block_perimeter_m` (400 m - 2 km, lower is better) | block_size | mobility, built, safety (⅓) |
| `police_2km` | `distance_m_police_station` (soft 2 km) | police_2km | safety, mobility, built (⅓) |
| `fire_3km` | `distance_m_fire_station` (soft 3 km) | fire_3km | safety, mobility, built (⅓) |
| `manufacturing_1000m` | `distance_m_manufacturing` (≤ 1 km) | manufacturing_1000m | economic (1) |
| `job_diversity` | `diversity_jobs` | job_diversity | economic (1) |
| `public_open_space` | `distance_m_public_space` (soft 300 m) | parks | ambient, built (½) |
| `lpugs_500m` | `distance_m_lpugs` (≤ 500 m) | lpugs | ambient, built (½) |
| `major_roads` | `major_road_length_500m` (0 - 8 km, lower is better) | major_roads | ambient, safety (½) |

The ULI's other indicators are not in the index yet: heat exposure, heat
sensitivity and adaptive capability (GUHVI) and blue space (no data in the
scenarios); vegetation (tree canopy instead of NDVI, goalposts to decide);
low-stress cycling to fresh food.

These keys are computed and written, so the web shows them, but **do not count
in the index**:

| Key | Pipeline (job code) | What it is | Why it is not scored |
|---|---|---|---|
| `population_with_access_<type>` (and `share_with_access_<type>`, read, not written) | population access | The sheet's «% of population with access to X within Y m» | The ULI scores each access indicator once; the share is the same access counted by residents |
| `net_residential_density`, `commercial_land_share`, `land_use_mix` | `land_use` | The sheet's walkability components | The ULI leaves them out: walkability already measures density |
| `intersection_density` | `streets` | Street connectivity within 1 km, per km² of a 1 km circle | Walkability's own intersection density (`nh_intersection_density`) is scored inside `walkability` |
| `daily_living_300m`, `nh_population_density`, `nh_intersection_density` | `walkability` | Walkability's three components | Scored through `walkability`, not on their own |
| `reachable_jobs` | `diversity` | Workers of the establishments within 500 m | Not a ULI indicator |
| `bike_lane_coverage`, `protected_bike_lane_coverage` | `streets` | Share of street length within 500 m with a bike lane, any or protected | The ULI scores low-stress cycling to fresh food instead |
| `street_lighting_coverage` | `streets` | Share of street length within 500 m that is lit | Not a ULI indicator (its personal and road safety is police and fire) |
| `street_tree_coverage` | `streets` | Share of the streets within 500 m under tree canopy | The ULI scores vegetation, still pending; this is the streets' canopy alone |
| `sidewalk_coverage` | `streets` | Share of street length within 500 m with a sidewalk | Not in the ULI (OpenStreetMap's sidewalks are too sparse in Mexicali) |
| `land_share_near_lpugs`, `green_land_share`, `lpugs_land_share` | `public_space` | The sheet's LPUGS land-area shares | The ULI does not compute them |
| `diversity_<set>` within 500 m of sets other than those above, `distance_m_<type>` of other `poi_catalog` types | diversity, population access | Other destinations | Not ULI indicators |
| Built form (`cos`, `cus`, `density`, `population`...) and accessibility (`accessibility_<type>`, `distance_to_<type>`) | `indicators`, `accessibility` | The model's own indicators | Not ULI indicators |

## Writer

Ported from reimagina-lyra `store.write_indicators`. Values go to
`element_state_indicator_value` in two transactions, as reimagina-lyra's model
job does: `reimagina_scenario_indicators` writes the built-form keys and
`reimagina_scenario_accessibility` the accessibility keys, on blocks only (a
lot's accessibility is its block's; readers take it from the lot's
`parent_id`), and `reimagina_scenario_composites` the composites (see
Composites); each leaves the others' keys untouched, and
`reimagina_scenario_write` runs all three. Every key
must be active in `indicator_catalog` (see the catalog contract). Floats are
rounded to 4 decimals, so a fork compares exactly against its baseline.

A fork stores only values that differ from its baseline (same tolerance as the
API). Owned keys without a value are sent as NULL, so a fork can hide a
baseline value and a baseline drops stale ones. Scenario rows that match the
baseline again, or belong to an element no longer present, are removed. Rows
whose stored value is unchanged are not rewritten and keep their `job_run_id`
and `computed_at`, so writing the same scenario again changes nothing.

The comparison reads the baseline's values of the group's keys once (a
`MATERIALIZED` CTE) and joins them by hash. Joined directly, PostgreSQL may look
each value up by `element_id` instead: on dev, 13 s against 0.5 s for population
access or accessibility (about 300,000 values), and 53 s in a fork's job.

`accessibility_<type>` is a percentile rank among all blocks, so a change
anywhere moves every block it passes in the ranking by about 1/blocks
(0.0001 after rounding). To keep a fork from storing those shifts for the whole
city, a fork keeps the baseline's `accessibility_<type>` where its own differs by
less than 0.001 (`ACCESSIBILITY_SCORE_TOLERANCE`); the value it shows is then off
by less than that. The comparison is always against the baseline, so the error
does not accumulate across writes. Other keys keep the exact comparison.

After a write that changed rows, the writer runs `ANALYZE` on
`element_state_indicator_value` (best effort, 5 s lock timeout; a failure only
logs a warning, since the values are already committed). The API reads a fork as
its own rows, else the baseline's (`NOT EXISTS`); while the table's statistics do
not know a new fork, the planner takes it for about one row and picks a nested
loop that compares every baseline row with every fork row. On dev the map of a
17k-row fork took 246 s that way and 0.6 s once analyzed. Autoanalyze would only
catch up after about 10% of the table changes.

For a fork, values that cannot have changed are not sent to the database at
all. A lot the fork did not edit (no `element_state` row) and that has no stored
fork value has its baseline value, which is what it computes. Blocks are always
sent. For one edited lot this
sends a few hundred thousand rows instead of ~14.6 million. `full` sends
everything, for when the baseline's stored values were computed another way;
tests check after each write that `full` would change nothing.

`job_run_id` is recorded only when that `job_run` exists. `dry_run` computes
and counts the changes, then rolls the transaction back. Each write returns one
row: `elements`, `values_written`, `values_cleared`, `dry_run`;
`reimagina_scenario_write` adds up both. Each node logs its duration and the
writer its stages (`select`, `copy`, `compare`, `delete`, `upsert`) through the
job's logger.

## Baseline from the data lake

Adapted from reimagina-lyra `ingestion/pipeline.build_elements`, with the same
sources (CFC lake, `DefaultAzureCredential`): INEGI 2024 urban blocks and the
2020 census, the IMIP cadastre, the zoning normativa, Open Buildings 2.5D
heights, IMIP's equipment layers and the INEGI DENUE. The code lives in
`ingestion/` (data only; indicators are computed elsewhere). `ingestion/prep.py`
and `footprints.py` are copied unchanged (excluded from ruff): blocks join census
by CVEGEO; lots get area, normativa (containing polygon, else nearest within 3 m)
and the block of their nearest representative point; heights give `cos`,
`num_levels` and built-up area. `elements.py` gives `commerce_type`, the
multifamily `housing.unit_size_m2` and `land_use`, classified from what each lot holds
(below). Blocks also declare `lot.size_m2` and `lot.frontage_m`, targets that stay
unset when the city is loaded (reimagina_urbano_api `urban_fabric.md`).

Ids use exe_reimagina's namespace. A block is `uuid5(NS, "block:<cvegeo>")`,
unchanged. A lot is `uuid5(NS, "<city>:lot:<key>")` (`city` is the preset key,
e.g. `mexicali`), where the key joins the city's cadastral `key_columns`
(Mexicali: `Numdel`, `Colonia`, `Manzana`, `Lote`, `Fraccion`), stripped, with
"-" and trailing dashes removed; empty is `sin_clave`. Exact copies (same key
and geometry) are dropped, and lots still sharing a key get `#2`, `#3`...
ordered by representative point (x, then y) in the city's metric CRS. The
cadastral row number is never used, so re-exporting the shapefile keeps the
ids. The key is the lot's `source_record_ref`.

This changes the ids of the Mexicali baseline already loaded, which used the
row number (`uuid5(NS, "lot:<row>")`): all 388,023 lot ids differ (16 exact
copies drop out, leaving 388,007), and lot rows of its forks would refer to
ids no longer in the baseline. The loaded baseline is not modified: the new one
is written to a new baseline scenario of the same project (below), so both can
be compared.

`num_levels` is an integer in `attribute_catalog`, so the baseline rounds the
raster's average floors to whole floors, as the API's integer decoding does.

What is kept in the job folder (`scripts/new_project.py`'s
`.cache/baseline/<city>`) and reused by the next rebuild there:

- `height_stats_<fingerprint>.parquet`, the raster's statistics per lot. The
  fingerprint covers the lots, the tiles' names, the parameters and the code of
  `footprints.py`, so a change to that file computes them again (~8 min for
  Mexicali). It did not cover the code until 2026-12-29: files from before 4d368f6
  (2026-12-07, how overlapping tiles are joined) were still reused. Rebuilding with
  them that day gave other heights to 21,416 of Mexicali's 388,007 lots and 5,617
  of Tlalpan's 84,176, and with them other land uses and population: 429 blocks of
  Mexicali lost their index, with no error. A baseline rebuilt after 2026-12-07 with
  an older folder should be rebuilt.
- The downloads, by file name: a file replaced in the lake under the same name is
  not downloaded again. Delete the local copy first.

Each city is a YAML in `ingestion/cities/` (`<city>.yaml`, the city key), laid
out as reimagina_pipelines_lab's `pipelines/ingestion/cities`: codes and CRS,
`sources` (`blocks`, `census`, `parcels`, `zoning`, `existing_land_use`,
`heights`, `amenities`, `denue`; a `uri` and its `params` each) and the builders' `params` (`lots`,
`amenities`, `points`). Values come from exe_reimagina's
`src/pipeline/cities/*.toml`. A missing or unknown key fails at import, and the
`city` parameter of the baseline nodes accepts every YAML in the folder. Only
Mexicali is configured: Tlalpan's normativa derives its maxima from levels and
open area, which `prep.prepare_normativa` does not do.

A zoning plan may cover only part of a city. `sources.existing_land_use`
(optional: a `uri`, its `column` and `max_distance_m`) is a city-wide land use
in the plan's vocabulary: every lot takes its zoning from it, as from the plan
(the polygon containing its representative point, else the nearest within
`max_distance_m`), and the plan's only where it has none
(`prep.assign_existing_land_use`). The plan still gives the limits (`max_cos`,
`max_cus`, `max_density`). The report's `zoning` counts the lots zoned by each
and those without. Mexicali's plan (*Normativa síntesis*) covers Condesa only,
65,884 of 388,007 lots within 3 m (exe_reimagina `doc/CITIES.md`: 17 %); its
existing land use is IMIP's 2024 (`cleaned/.../imip/uso_de_suelo/usos_de_suelo_finales.geojson`,
the raw `USOS_DE_SUELO_EXITS_24` with 17 gaps filled), with the same 12 values
(`USOSUELO24`), 387,352 lots. In Condesa both agree on 96 % of the lots; the
plan zones 54 the file does not. Being the existing use, it has values the plan
uses little ("Baldíos", "Agrícola", "Rústicos"...): no homes go there, and an
empty lot gets no `land_use`. Tlalpan would not need it: its normativa is the
cadastre with zoning per lot.

Amenities and establishments are elements of their own (`ingestion/points.py`),
placed as `urban_fabric.md` says. Every record of the raw INEGI DENUE CSV whose
`municipio` is the city's is an amenity or an establishment, never both, by the
SCIAN crosswalk (`ingestion/crosswalk.csv`: a prefix, an element type and a
category, the longest prefix winning; the rest of each SCIAN sector is an
establishment of that sector's category, and a code that is not SCIAN one of
category `other`). It is the team's DENUE crosswalk (`denue_crosswalk.xlsx`, November
2026): the codes of each group's *What does this include specifically?*
column, split into the platform's categories, the longest prefix winning.

A category is the finest kind of place the platform tells apart (a bakery, a
daycare, a library), and the only attribute that says what a place is: there is
no separate subcategory. `poi_catalog` rules and the diversity sets
(`population_access/nodes.py`) group categories, and a place counts in every
group that lists its category, and in every diversity subcategory that lists it:
a school of several levels counts as preschool, primary and secondary.
The diversity of health has two subcategories no `poi_catalog` type takes, `hospital`
and `specialist_clinic`: `read_pois` delivers them as a row without `poi_type`
(`vocabulary.DIVERSITY_ONLY_CATEGORIES`), which the models that read `poi_type`
leave out, so they count in the diversity and are not destinations of `health`.

Distances to the nearest POI (`distance_m_<type>`) are the walk over the road
network, except police and fire stations: the ULI measures them in a straight line
(`accessibility.euclidean`, whose thresholds the work package revised to 2 and
3 km), out to 45 km, from a point on the lot (`straight_distances`).

Each name comes from a source: the workbook's functional categories where one is
a single kind of place (`primary_education`, `secondary_education`,
`upper_secondary_education`, `tertiary_education`, `hospital`,
`basic_household_goods`, `financial`), else the kinds the indicators sheet lists («Subvariables»,
column H): `supermarket`, `grocery` (abarroterías), `butcher`, `poultry`,
`fishmonger`, `greengrocer` (fruterías and verdulerías, both 461130), `bakery`,
`tortilleria`, `convenience_store`, `petrol_station`, `preschool`, `health_center`,
`clinic`, `pharmacy`, `cultural_center`, `library`, `museum`, `religious`,
`sports`, `community_center`, `park`, `police_station`, `fire_station`; or the
kinds the workbook's descriptions name: `special_education`, `daycare`,
`community_food`, `residence` (its *Care/community support*), `grains_spices` and
`dairy` (46114, 46115, in its fresh food) and `cinema` (512130, in its cultural
facilities). `other_food` is the rest of its food retail (4611).

The categories follow the ULI's (`MX_Mexicali_2025_ULI.yml`, its DENUE
destinations), so both measure the same places. Media superior (61115–61116) is
`upper_secondary_education`; `tertiary_education` is higher technical schools and
universities (6112, 6113), commercial and secretarial schools (61141) and trades
schools (61151); schools of several levels (61117) are `multilevel_school`, which
counts in each level. Primary care is `health_center` (general consulting rooms,
621111/2) and `clinic` (their clinics, 621115/6); private specialist and dental
consulting rooms and private laboratories (621113, 62121, 621511, the ULI's
`denue_medical_clinic`) are `specialist_clinic`, and the rest of 62 (public
specialists, optometry, other outpatient centres) is `other_health`. Care is 623 and 624:
`residence`, `daycare`, `community_food`, `community_center` and, for the rest of
624 (6241), `social_assistance`. Petrol stations are 468411 and 468413.
Bakeries and tortillerias are 311812 (`bakery`) and 311813 and 311830
(`tortilleria`). Community, culture and recreation are the ULI's four groups:
community is `religious` (81321), `civic_association` (81323) and
`social_welfare` (93161); culture `cultural_center` (also the promoters of
cultural events with a venue, 71131), `museum`, `library` and `cinema`; sport
`sports` (also golf courses and bowling alleys, 713910 and 713950) and
`sports_school` (61162); recreation `recreation_venue` (amusement and water
parks, 71311, zoos and botanical gardens, 71213).
Only traditional bakeries (311812) are `bakery`; the industrial 311811 stays
`manufacturing_food_textile`. Public sports clubs and gyms, museums and libraries (51912,
51921, codes the workbook does not list; the API's rules already read them) are
amenities; private sports clubs and gyms, and cinemas, establishments.
`police_station` and `fire_station` have no source yet.

The rest of each SCIAN sector (two digits) is an establishment category of its
own, so no DENUE record loses its sector: `agriculture` (11), `mining` (21),
`utilities` (22), `construction` (23), `wholesale` (43), `other_retail` (46),
`transport` (48), `postal_storage` (49), `media` (51), `other_financial` (52),
`real_estate` (53), `professional_services` (54), `corporate` (55),
`business_support` (56), `other_education` (61), `other_health` (62),
`other_recreation` (71), `food_accommodation` (72), `other_services` (81) and
`government` (93). Manufacturing is split the same way:
`manufacturing_food_textile` (31), `manufacturing_materials` (32) and
`manufacturing_metal_machinery` (33); a lot mostly of them, by workers, is
industrial. `crosswalk.ECONOMIC_SECTORS` gives every category its sector (its two
digits), as the ULI's job diversity counts the DENUE
(`uli_mexicali_calculations_notebooks`, `add_economic_sector_diversity`, which
counts 31, 32 and 33, and 48 and 49, apart): a DENUE category the sector of its
codes, a city layer's where the DENUE would place it (a cultural centre 71, a
police station 93), a park and `other` none. The sector follows the category,
not the record's SCIAN code, so a place whose category a scenario changes
changes sector.

The other amenities come from each city's own layers, in two steps. The
`raw_amenities` step (`ingestion/raw_amenities.py`) reads the raw layers of
`sources.amenities` (a folder) with the normalizer the YAML names
(`params.normalizer`) and returns the **amenities file**: one point per amenity
with `source`, `source_id`, `category` (an amenity category), `name` and
`area_m2`. The `points` step then places it like the DENUE. A new city with
another source adds a normalizer to `raw_amenities.NORMALIZERS`.

Each amenity category comes from one source only, as exe_reimagina did, so no
amenity is loaded twice: the categories in `sources.amenities.params.categories`
come only from the amenities file, every other one only from the DENUE; the
report counts the rows each source left to the other (`file_skipped`,
`denue_skipped`). Mexicali takes `park`, `police_station` and `fire_station` from
IMIP and everything else from the DENUE, as the ULI's destinations do: schools
(with their SCIAN level and workers), and sports and culture too, although IMIP
has far more of them (366 sports and 339 culture places, against the DENUE's 18
and 47). Matched within 100 m, about 214 IMIP schools have no DENUE school of the
same level nearby.

Mexicali's normalizer, `imip`, reads IMIP's equipment layers
(`az://cleaned/por_estado/02_baja_california/002_mexicali/imip/equipamiento/`)
with exe_reimagina's `2_equip_for_exe.ipynb` rules: five of its 15 layers,
`edu_basica` split by `TIPO` (primary `primary_education`, preschool `preschool`,
general and technical secondary `secondary_education`; CENDI and telesecundaria
left out), `med_sup` `upper_secondary_education` (`edu_sup`, universities, is left out),
`deporte`
`sports`, `cult_rec` `cultural_center`, `esp_pub` filtered to its sports spaces
(`sports`; exe counted them as parks), and `esp_pub_parques` filtered to
`Giro == "PARQUE"` (`park`). That layer is Juan's `esp_pub_imip.geojson`
(uli_mexicali_calculations_notebooks, `data/parks_pugs`, the one his
`park_accessibility_v3` takes for the ULI's `avg_walk_dist_park_m`): 520 parks
against the 254 that `esp_pub`'s `TIPO` (gardens, neighbourhood and urban parks)
gave; its rows without id or geometry are left out of the geoparquet in the lake.
Names come from `NOM_ESC` or `NOMBRE` (parks have none); `area_m2`,
of parks only, from `esp_pub_parques`'s `Sup_M2`. It replaces the copy of that
notebook's output exe_reimagina read (`pois_accesibilidad/pois_02002`), which
also lost names and areas.

Tlalpan's, `sigcdmx`, reads three SIG CDMX layers
(`az://cleaned/por_estado/09_ciudad_de_mexico/012_tlalpan/sigcdmx/equipamiento/`:
the GeoJSONs of exe_reimagina's `0_2_sigcdmx_data_prep.ipynb` in UTF-8,
`areas_verdes` cut to Tlalpan) with that notebook's rules: `areas_verdes` by
`categoria` (parks, gardens and squares: `park`, with `superficie` as
`area_m2`), `servicios` by `TIPO` (parks, `sports`, `cultural_center`, `museum`,
health and upper secondary) and `escuelas` by `nivel` (`daycare`, `preschool`,
primary, secondary). A fourth layer, `denue_seguridad`, is not SIG CDMX's, which has
no police: the DENUE's 34 records of 931412 in Tlalpan as published, whose name
(`nom_estab`) gives the local police, headquarters and neighbourhood modules
(`police_station`), and the firefighters (`fire_station`), as IMIP's `admon_pub`;
the National Guard, prosecutors, prisons and offices are left out. The same
`Layer` and `Rule` serve both normalizers; a layer names the column its rules
match and its id column, and polygons become a point on them. Tlalpan takes `park`, `sports` and `cultural_center` from it, as
Mexicali from IMIP: 142 parks (22 of `servicios`' 76 lie inside an
`areas_verdes` one), 40 sports and 20 culture places; the DENUE has no parks. And
`police_station` (14) and `fire_station` (1) from `denue_seguridad`.

DENUE records are keyed `denue:<id>`, with `category`, `scian_code`
(`codigo_act`), `num_workers` (the `per_ocu` range's midpoint; the top range, its
floor; required, so an unknown range fails) and `name` (`nom_estab`);
establishments add `scian_sector` (the code's first two digits). Amenities-file
records are keyed `source:source_id` (Mexicali: `IMIP:<layer>:<OBJECTID>`), with
`category`, `name` and `area_m2`. Amenities also carry `capacity`
(`default_capacity`). `tree_coverage` of public spaces is not loaded: Meta's
canopy height is not a source yet. Each record goes to the
lot containing it, else the nearest lot within `lot_max_distance_m` (50 m), as a
point at that lot's representative point; farther ones are not loaded and are
counted in the report. Ids are `uuid5(NS, "<city>:amenity:<key>")` and
`uuid5(NS, "<city>:establishment:<key>")`, the lab's `element_id`.

`land_use` follows `ingestion_pipelines.md` (*Land use from contents*), with
homes estimated from the census until the space allocation exists: a built lot
(over 20 m²) zoned for housing holds homes when its block has any, its share of
the block's homes by built-up area. With homes and establishments a lot is
`mixed_use`; with homes only, `multifamily` from `mf_min_units` homes or one home
in a building of 600 m² and 2.5 floors, else `single_family`; with establishments
only, `industrial` if most workers are in manufacturing, else `commerce`
(`office`, "all offices", is not assigned: the design does not say which
establishments are offices); with amenities only,
`amenity`; with nothing, its zone's use. Amenities don't change the class of a lot
that also holds homes or establishments. Lots no longer carry `amenity_type`: an
amenity's category lives on the amenity element.

`housing.floor_share` (0-100) is the space allocation by lot type, a stand-in
for the per-lot space allocation of `ingestion_pipelines.md` until it is
computed: each city's YAML gives a share per land use
(`params.space_allocation.housing.floor_share`), and each lot takes its land
use's. A land use not listed, or a lot without land use, has no value. Mexicali:
`single_family` and `multifamily` 100, `mixed_use` 80 (80 housing, 20 other),
`commerce`, `office`, `industrial` and `amenity` 0.

## Street network

`ingestion/network.py` builds the H5 that `projects.road_network_uri` points at,
from exe_reimagina's `src/data_prep/osm_network.py` (OSM to pandana) and
`scripts/escenarios/condesa/build_network.py` (a redesign sewn into the city's
network). The city YAML's `sources.streets` (`uri: osm://overpass`) sets it up.

1. Always, from scratch: OpenStreetMap's ways over the convex hull of the city's
   blocks plus `margin_m` (so the roads between the city and its outlying
   localities are in, as in exe_reimagina's `roads.py`), within the municipality
   (`boundary_uri`: OSM joins Calexico's streets to Mexicali's at the border
   crossings, the ULI's issue #610), through Overpass (osmnx), of the city's
   `network_type` (`walk` by default) and its `custom_filter` when it has one, in
   the city's CRS (the blocks' UTM zone, which the indicators expect). The H5 is
   two-way whatever the type. Mexicali takes osmnx's `drive` network, as
   exe_reimagina's H5, without a filter of its own; it used the pedestrian
   network of `MX_Mexicali_2025_ULI.yml` (`network.pedestrian`) before. `retain_all`
   keeps pieces apart from the rest. The OSM copy is keyed by the type too, so
   changing it downloads again.
2. Optionally, `streets_uri`: a (Geo)Parquet or vector file of street lines that
   replaces the network inside its zone (`zone_uri`, or the lines' convex hull).
   Edges whose midpoint is in the zone go (an avenue that only grazes it stays);
   the lines are noded where they cross; an end within `snap_m` (15 m) of a
   network node is that node, a loose end within `split_max_m` (60 m) of an edge
   splits it where it meets it, and a piece still apart is bridged by its
   shortest gap up to `connector_max_m` (5 m). Pieces left apart are logged.

The OSM download is saved in the lake the first time, beside the H5s
(`output_prefix`), as `osm_<cve>_<hash>_nodes.parquet` and `_edges.parquet`
(EPSG:4326, each edge with its way's shape); the hash covers the study area, the
filter and `retain_all`. Later runs with the same three read those files instead
of asking Overpass (about 6 minutes for Mexicali, and refused when it is busy);
`refresh_osm` downloads again and replaces them. Another area or filter is another
file.

`reimagina_street_network(city, streets_uri?, zone_uri?, refresh_osm?)` returns
nodes and edges in `reimagina_road_network`'s tables, the edges with their shape
(`geometry`, in the city's CRS): OSM's way, a new street's line, or the straight
line between its nodes for an edge that step 2 splits or adds as a connector;
`reimagina_street_network_tables` shows them. The H5 keeps no shapes.
`reimagina_street_network_write(..., project_id, dry_run)` saves them as pandana's
H5 (`length` in metres, two-way), uploads it to `output_prefix` as
`vialidades_<cve>_<hash>.h5` (named by its contents; an existing file is never
overwritten) and sets the project's `road_network_uri`, returning the previous
one. A dry run builds the H5 without uploading it or changing the project. Then
`reimagina_scenario_write` recomputes accessibility over the new network.

### Rights of way

`reimagina_baseline_streets` (`ingestion/streets.py`) turns that network into the
baseline's `right_of_way` elements (urban_fabric.md, *Right of way*): one per
street, a pair of nodes whatever the direction of its edges, a polygon around
the edge's shape (the network's `geometry`; see *Polygons* below), keyed `<lower id>-<higher id>` (`source_record_ref`), id
`uuid5(NS, "<city>:right_of_way:<key>")`, no parent. The network is the ULI's
pedestrian one, so footways and paths are streets too. Three optional sources of
the city YAML fill its attributes; another city changes the files and columns:

- `sources.street_lighting`: block faces with a lighting answer (`column`), after
  `where` (a national file's municipality). `streetlights` (0-100) is the share of
  lit faces (`lit`) among the answered ones (`lit` or `unlit`) whose midpoint lies
  within `max_distance_m` (25) of the street; without one it has no value.
  Mexicali: INEGI's 2020 housing inventory (`ALUMPUB` 1 lit, 3 not, 7-9
  unanswered), national and one file per state.
- `sources.sidewalks`: the same for `sidewalks` (0-100), the share of the answered
  faces with a sidewalk (`present` or `absent`). Mexicali: the same file's
  `BANQUETA`. A baseline from before it needs its streets built again.
- `sources.bike_lanes`: the city's own lane lines, after `where` (Tlalpan's, from
  SEMOVI: `ESTADO` in operation). A street whose midpoint lies
  within `max_distance_m` (15) of one has a bike lane: a `protected_bike_lane`
  band when the lane's `type_column` is in `protected`, else its lanes are
  `shared_lanes`. Mexicali: IMIP's existing lanes (`TIPO`).
- `major_road` (1 or 0, right_of_way): one source alone decides. By default,
  OpenStreetMap's class: major if in `sources.streets.params.major_osm` (default and
  Mexicali's `motorway, trunk, primary, secondary, tertiary`, links included), as the
  ULI work sheet's "Proximity to major roads" (data source: OSM Road Network).
  `sources.road_hierarchy` (optional) makes the city's own hierarchy lines decide
  instead: a street whose midpoint lies within `max_distance_m` (20) of one takes the
  nearest line's `type_column` value and is major if it is in `major`; a street with
  no line near is not. Mexicali's would be IMIP's `evial_mxli.shp` (the lake's
  `raw/.../imip/`, the same layer as `data/evial/evial.geojson` of
  uli_mexicali_calculations_notebooks), not configured.
  Carl's values follow OpenStreetMap down to `tertiary` (r 0.82 over 600 blocks at
  300 m; IMIP's `EJE RADIAL` and `PRIMARIA` alone, 0.40): the list is a parameter
  to tune when validating. Rebuild the baselines to write the attribute.

The traffic lanes are one band, `lanes`: their total space, not lane by lane.
Only a protected bike lane takes a band of its own, next to the sidewalk.
`bands.use` and `bands.share` are a default profile until widths are loaded:
`sidewalk, lanes, sidewalk` (20/60/20), `sidewalk, shared_lanes, sidewalk`
(20/60/20) or `sidewalk, protected_bike_lane, lanes, sidewalk` (20/10/50/20),
written as JSON lists; the writer stores `json` attributes in `value_json`. A
relative `uri` is a file of the package (`src/reimagina_test_port/data/...`):
Mexicali's block faces are `data/inegi/02_Frentes_INV2020_shp.zip` and its bike
lanes `data/mexicali/ciclovia_exist.geojson`. `reimagina_baseline_write` writes
them with the rest; it needs `right_of_way` in the API's `element_type` enum.

**Fitting the streets (`sources.streets.params.refine`, off by default).** The
network's edges keep OSM's `highway`, `name` and `lanes`. With `refine: true`, the
vehicular streets (every class but `pedestrian`; an edge without `highway`, from
merged streets, is `residential`) go through `ingestion/street_fit.py`, which
measures each street against the cadastre's lots (`parcels`): one right of way per
stretch from intersection to intersection (a dual carriageway is one, keyed by its
lowest `<lo>-<hi>`), its axis centred between the lot fronts, and `bands.use` /
`bands.share` the measured width's (sidewalk, lanes, median, lanes, sidewalk; the
bike lane inserted on its side). Pedestrian streets are as above. Two matches
scale with the width: faces count within `max(max_distance_m, width / 2 +
front_tolerance_m)`, and a lane counts if `min_share` of the axis lies within
`max(max_distance_m, width / 2)` of it, on its side. `params.fit` overrides
`street_fit.DEFAULTS`. The attributes written are the same three; width, lanes and
name are used and not written. `refine` lives in `reimagina_baseline_streets`, so it
changes neither the network nor its H5. Turning it on changes the vehicular keys:
the writer replaces those elements. Where there are no lots, a side takes its
class's default width (`measured_sides < 2`).

**Polygons.** Every `right_of_way` is written as a polygon, lot front to lot front
(EPSG:4326), with the same three attributes; its width is its shape. A fitted
street's is its axis ± `width_m / 2` (`street_fit.footprints`; the axis is
already centred, and `width_m` may have been smoothed, so `width_left_m` /
`width_right_m` aren't used); any other street's (pedestrian, `refine: false`) a
strip of its class's default width (`2 × default_half_width_m`), cut where it
overlaps a fitted one. Junctions belong to no street: each end of an axis is
trimmed across it, as far along it as its strip overlaps the strips of the streets
at the node there (`street_fit.cut_junctions`), and the polygon is the strip of
the trimmed axis, one clean piece with flat ends (a dead end isn't trimmed; a
street going straight on is trimmed next to nothing). A street ending halfway along
a corridor stops at its edge, and the corridor goes on whole. One the trims leave
less than 1 m of axis
(wholly inside a junction) keeps its strip and overlaps the others; an axis that
crosses itself is simplified first (`table.attrs["footprints"]` counts both). The
axes and `width_m` stay in memory for the lighting and bike lane matches.

A strip's length `L` and width `W` follow from its area `A` and perimeter `P`
(`P ≈ 2L + 2W`, `A ≈ L·W`, curved too): `L = P/4 + √(P²/16 − A)`, `W = A / L`
(`street_fit.strip_length`, `strip_width`; a band's metres are `W × share / 100`).
The streets indicator weighs by `L`. On the Condesa `W` is within ±5 % of the
fitted `width_m` on 89 % of the streets (99 % of those longer than wide): the
formula gives a strip's longer side, so a stretch the trims leave shorter than
wide (about one in ten) swaps its length and width. A map drawn from the base
shows the junctions empty.

## Baseline writer

`reimagina_baseline_write(city, project_id, scenario_id)` fills an existing
baseline scenario (created in the API, without forks) in one transaction:
`elements` (new ids only; an existing element, such as a block shared with
another baseline, is reused unchanged), `element_state` and
`element_state_attribute_value`, for blocks, lots, amenities,
establishments and streets (`right_of_way`). The API's `element_type` enum must include `amenity` (it has
`establishment`); otherwise the write fails naming the missing types. Before
writing, `ingestion/catalogs.py` adds the `attribute_catalog` rows of
`BASELINE_ATTRIBUTES` and the `indicator_catalog` rows of every built-form and
accessibility indicator (lots and blocks) that are missing, with the API seed's
types, units and names and the categories as enum values (`ON CONFLICT DO
NOTHING`). Rows already there are left as they are, so an existing row that is
deprecated, of another type or whose enum lacks a value the baseline uses (for
example `lot.land_use` without `industrial`) still fails the contract check,
naming it. The write returns `attributes_added` and `indicators_added`; a dry run
rolls them back too. Running it again replaces the scenario's own
rows, removing elements no longer present and their indicator values. Then
`reimagina_scenario_write` computes the baseline's indicators, and after it
each fork's.

`reimagina_baseline_append(city, project_id, scenario_id, element_types,
categories, update_attributes, dry_run)` adds to an existing baseline instead,
forks or not, from the same build without the streets (no street fit). Of
`element_types` (`amenity`, `establishment`, `bus_stop`, `station`; amenities and
establishments of `categories`, if given) it inserts the elements the baseline
lacks, with their state and attributes; those it has (deleted or not) are
`already_present`, and those whose lot it lacks are left out as
`missing_parent` (another project may have other lots). `update_attributes`
(`<element_type>.<key>`, e.g. `amenity.tree_coverage`) are `added` or `updated`
on the elements it already has, never cleared. Nothing else changes: lots keep
their land use, forks keep their rows and see the new elements through the
baseline (`parent_deleted_in_fork` counts those on a lot some fork deleted). It
returns one row per element type, attribute and outcome, with up to five
`source_record_ref` as examples; then `reimagina_scenario_write`, the baseline
first and then each fork.

Moving the edits of the old baseline's forks is a one-off migration,
`scripts/migrate_fork_edits.py SOURCE_FORK TARGET_FORK [--apply]`: each edited
lot is matched to the new lot with the largest overlap (IoU >= 0.9); blocks and
fork-only elements keep their id. It rolls back unless `--apply`.

## Catalog contract

The API owns `attribute_catalog` and `indicator_catalog` (alembic). Before
writing, `contract.check` verifies that every key the plugin writes is active,
with a compatible value type (number/integer, text/enum) and, for enums with
`enum_values`, the values it writes. A mismatch fails the job naming what to add,
instead of skipping keys.

## Arithmetic

Source: Reimagina `dev` commit `cf17664d169116a2760741ea92737abf9b9ad212`,
`pipelines/indicators/built-form/src/built_form/__init__.py`.

The pure functions in `indicators/built_form/calculation.py` preserve the original threshold, land-use
branches, Python rounding, missing-data behavior, and aggregation. Local variable
bindings in aggregation permit static type narrowing without changing arithmetic.
The adapter normalizes pandas missing values to Python `None` before computation.

Single-family housing requires built area strictly greater than 20 m2. Block
counts and areas are summed; floors and dwelling sizes are averaged; COS, CUS,
and density are weighted by lot area. Block area is the sum of lot areas, not
block polygon area. Missing occupancy defaults to one; zero occupancy remains zero.

Density is published in homes per hectare (viv/ha), as the original calculation
returns it and as Reimagina's `indicator_catalog` defines it; there is no unit
conversion. Lyra's unit vocabulary has no count/ha, so the column declares no
unit and its description states viv/ha.

## Packaging and dependencies

The existing `uv_build` backend is retained. `scripts/build_manifest.py` invokes
the SDK generator and stages identical bytes under
`data/share/lyra/plugins/reimagina-test-port/lyra.plugin.json`. The root manifest
is generated, never edited manually. Regenerate it after declaration changes.

Lyra dependencies come from GitHub and their resolved revisions are in `uv.lock`.
The SDK must provide `LocalRunner`. `psycopg` matches the version in the Lyra
image. Accessibility adds `pandana`, `tables`, `networkx`, `adlfs` and
`azure-identity`, the baseline adds `rasterio` and the street network `osmnx` and
`scipy`; they are imported only when those nodes run. This project has no `lyra-app` dependency and does not import server
internals. Deployment is described in [deployment](deployment.md).
