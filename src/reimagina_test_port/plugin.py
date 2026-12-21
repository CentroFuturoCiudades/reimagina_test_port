"""The plugin's two graphs, assembled from the nodes of each part of the package.

- ``scenario``: read a Reimagina scenario from Postgres and write its indicators.
- ``snapshot``: prepared GeoParquet snapshots, the offline sources.
- ``ingestion``: build a city's baseline from the data lake (data, not indicators).
- ``indicators``: one subpackage per indicator type (``built_form``,
  ``accessibility``, ``population_access``, ``land_use``,
  ``streets``, ``public_space``, ``walkability``, ``composites``).
- ``common``: what ingestion and indicators share.

Production (``create_plugin``) runs over Reimagina scenarios; the snapshot graph
(``create_snapshot_plugin``) runs the same metrics offline.
"""

from lyra.sdk import PluginDefinition

from reimagina_test_port import snapshot
from reimagina_test_port.catalogs import lyra_adapter
from reimagina_test_port.common.nodes import geometry_crs
from reimagina_test_port.common.vocabulary import DESTINATION_COVERAGE_M
from reimagina_test_port.indicators.accessibility.nodes import accessibility_metric
from reimagina_test_port.indicators.built_form import nodes as built_form_nodes
from reimagina_test_port.indicators.composites.composite_metric import composite_metrics
from reimagina_test_port.indicators.land_use import nodes as land_use_nodes
from reimagina_test_port.indicators.population_access.nodes import (
    poi_diversity_metric,
    population_access_metrics,
)
from reimagina_test_port.indicators.public_space import nodes as public_space_nodes
from reimagina_test_port.indicators.streets import nodes as streets_nodes
from reimagina_test_port.indicators.walkability import nodes as walkability_nodes
from reimagina_test_port.ingestion import load_nodes
from reimagina_test_port.ingestion import nodes as ingestion_nodes
from reimagina_test_port.scenario import nodes as scenario_nodes
from reimagina_test_port.scenario import source as scenario_source


def create_plugin() -> PluginDefinition:
    """Production graph over Reimagina scenarios; registers without connecting.

    Includes the load metrics and their package providers (one resource per
    catalog): their only setting, the cache directory, is optional
    (``REIMAGINA_PACKAGE_CACHE``), so the deployment's ``lyra.toml`` needs no
    ``[resources]``."""
    return PluginDefinition(
        resources=lyra_adapter.resources(),
        metrics=[
            *scenario_nodes.GROUP_READERS,
            scenario_nodes.scenario_dataset,
            scenario_nodes.scenario_pois,
            scenario_nodes.road_network,
            scenario_nodes.scenario_rights_of_way,
            scenario_nodes.scenario_revisions,
            *built_form_nodes.built_form_metrics(
                scenario_nodes.node_parameters,
                scenario_nodes.LOTS,
                scenario_nodes.BLOCKS,
            ),
            accessibility_metric(
                scenario_nodes.node_parameters,
                scenario_nodes.POIS,
                scenario_nodes.NETWORK_NODES,
                scenario_nodes.NETWORK_EDGES,
            ),
            *population_access_metrics(
                scenario_nodes.node_parameters,
                scenario_nodes.LOTS,
                scenario_nodes.POIS,
                scenario_nodes.NETWORK_NODES,
                scenario_nodes.NETWORK_EDGES,
                scenario_source.read_coverage_m,
                lot_geometry=scenario_nodes.LOT_GEOMETRY,
            ),
            poi_diversity_metric(
                scenario_nodes.node_parameters,
                scenario_nodes.POIS,
                scenario_nodes.NETWORK_NODES,
                scenario_nodes.NETWORK_EDGES,
            ),
            land_use_nodes.land_use,
            streets_nodes.streets,
            public_space_nodes.public_space,
            walkability_nodes.walkability_metric,
            *composite_metrics(scenario_nodes.node_parameters),
            scenario_nodes.scenario_indicators,
            scenario_nodes.scenario_accessibility,
            scenario_nodes.scenario_population_access,
            scenario_nodes.scenario_poi_diversity,
            scenario_nodes.scenario_land_use,
            scenario_nodes.scenario_streets,
            scenario_nodes.scenario_public_space,
            scenario_nodes.scenario_walkability,
            scenario_nodes.composites_write(),
            scenario_nodes.scenario_write,
            ingestion_nodes.baseline_dataset,
            ingestion_nodes.baseline_streets,
            ingestion_nodes.baseline_transit_stops,
            ingestion_nodes.baseline_elements,
            ingestion_nodes.baseline_write,
            ingestion_nodes.baseline_append,
            ingestion_nodes.street_network,
            ingestion_nodes.street_network_tables,
            ingestion_nodes.street_network_write,
            *load_nodes.LOAD_METRICS,
        ],
    )


def create_snapshot_plugin() -> PluginDefinition:
    """The same metrics over bundled or prepared snapshots, for offline runs."""
    # Snapshot tables keep the snapshots' CRS.
    with geometry_crs(snapshot.CRS):
        metrics = [
            snapshot.prepared_snapshot,
            snapshot.prepared_accessibility,
            *built_form_nodes.built_form_metrics(
                snapshot.SnapshotParameters,
                snapshot.LOTS,
                snapshot.BLOCKS,
            ),
            accessibility_metric(
                snapshot.SnapshotParameters,
                snapshot.POIS,
                snapshot.NETWORK_NODES,
                snapshot.NETWORK_EDGES,
            ),
            *population_access_metrics(
                snapshot.SnapshotParameters,
                snapshot.LOTS,
                snapshot.POIS,
                snapshot.NETWORK_NODES,
                snapshot.NETWORK_EDGES,
                lambda: DESTINATION_COVERAGE_M,
            ),
            poi_diversity_metric(
                snapshot.SnapshotParameters,
                snapshot.POIS,
                snapshot.NETWORK_NODES,
                snapshot.NETWORK_EDGES,
            ),
            # Land use, streets and public space read the scenario from the database.
            *composite_metrics(
                snapshot.SnapshotParameters,
                missing=("land_use", "streets", "lpugs_land", "walkability_uli"),
            ),
        ]
    return PluginDefinition(metrics=metrics)
