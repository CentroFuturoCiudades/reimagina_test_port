"""The plugin's two graphs, assembled from the nodes of each part of the package.

- ``scenario``: read a Reimagina scenario from Postgres and write its indicators.
- ``snapshot``: prepared GeoParquet snapshots, the offline sources.
- ``ingestion``: build a city's baseline from the data lake (data, not indicators).
- ``indicators``: one subpackage per indicator type (``built_form``,
  ``accessibility``, ``population_access``, ``land_use``,
  ``streets``, ``composites``).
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
from reimagina_test_port.indicators.streets import nodes as streets_nodes
from reimagina_test_port.ingestion import load_nodes
from reimagina_test_port.ingestion import nodes as ingestion_nodes
from reimagina_test_port.scenario import nodes as scenario_nodes
from reimagina_test_port.scenario import source as scenario_source


def create_plugin() -> PluginDefinition:
    """Production graph over Reimagina scenarios; registers without connecting."""
    return PluginDefinition(
        metrics=[
            scenario_nodes.scenario_dataset,
            scenario_nodes.scenario_pois,
            scenario_nodes.road_network,
            scenario_nodes.scenario_rights_of_way,
            *built_form_nodes.built_form_metrics(
                scenario_nodes.ScenarioParameters,
                "reimagina_scenario_lots",
                "reimagina_scenario_blocks",
            ),
            accessibility_metric(
                scenario_nodes.ScenarioParameters,
                "reimagina_scenario_pois",
                "reimagina_road_network_nodes",
                "reimagina_road_network_edges",
            ),
            *population_access_metrics(
                scenario_nodes.ScenarioParameters,
                "reimagina_scenario_lots",
                "reimagina_scenario_pois",
                "reimagina_road_network_nodes",
                "reimagina_road_network_edges",
                scenario_source.read_coverage_m,
            ),
            poi_diversity_metric(
                scenario_nodes.ScenarioParameters,
                "reimagina_scenario_pois",
                "reimagina_road_network_nodes",
                "reimagina_road_network_edges",
            ),
            land_use_nodes.land_use,
            streets_nodes.streets,
            scenario_nodes.composite_calibration(),
            *composite_metrics(scenario_nodes.ScenarioParameters, calibration=True),
            scenario_nodes.scenario_indicators,
            scenario_nodes.scenario_accessibility,
            scenario_nodes.scenario_population_access,
            scenario_nodes.scenario_poi_diversity,
            scenario_nodes.scenario_land_use,
            scenario_nodes.scenario_streets,
            scenario_nodes.composite_calibration_write(),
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
        ]
    )


def create_loading_plugin() -> PluginDefinition:
    """Load a project from a package: the package providers and the load metrics.

    Apart from ``create_plugin`` while the providers' resources (the cache directory)
    are not configured in the deployment."""
    return PluginDefinition(
        metrics=load_nodes.LOAD_METRICS, resources=lyra_adapter.resources()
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
                "reimagina_prepared_lots",
                "reimagina_prepared_blocks",
            ),
            accessibility_metric(
                snapshot.SnapshotParameters,
                "reimagina_prepared_pois",
                "reimagina_prepared_network_nodes",
                "reimagina_prepared_network_edges",
            ),
            *population_access_metrics(
                snapshot.SnapshotParameters,
                "reimagina_prepared_lots",
                "reimagina_prepared_pois",
                "reimagina_prepared_network_nodes",
                "reimagina_prepared_network_edges",
                lambda: DESTINATION_COVERAGE_M,
            ),
            poi_diversity_metric(
                snapshot.SnapshotParameters,
                "reimagina_prepared_pois",
                "reimagina_prepared_network_nodes",
                "reimagina_prepared_network_edges",
            ),
            # Land use and streets read the scenario from the database.
            *composite_metrics(
                snapshot.SnapshotParameters,
                missing=("land_use", "streets"),
            ),
        ]
    return PluginDefinition(metrics=metrics)
