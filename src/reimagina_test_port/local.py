"""Run prepared snapshots through Lyra's public local executor."""

from pathlib import Path
from tempfile import TemporaryDirectory

from lyra.data.results import NativeOutputs
from lyra.runtime.local import LocalRunner

from reimagina_test_port.plugin import create_snapshot_plugin


def run_snapshot(snapshot: str, metric: str = "reimagina_built_form") -> NativeOutputs:
    """Calculate a snapshot locally using the SDK's default runtime."""
    # Lyra keeps results in a store (by default ./.lyra); this run's is temporary.
    with TemporaryDirectory() as folder:
        runner = LocalRunner.from_definitions(
            {"reimagina-test-port": create_snapshot_plugin()},
            result_store_path=Path(folder) / "results.sqlite3",
        )
        return runner.run(metric, parameters={"snapshot": snapshot}).tables
