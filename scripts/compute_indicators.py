"""Compute and write a scenario's indicators locally (reimagina_scenario_write).

    uv run python scripts/compute_indicators.py <scenario_id>

Runs the plugin's metric here, as the worker would. The scenario's project needs a
``road_network_uri`` (the H5 is downloaded from the lake: ``az login``). The
database is REIMAGINA_POSTGRES_DSN, else the local container.
"""

import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DSN = "postgresql://postgres:postgres@localhost:5432/geodb?sslmode=disable"
logger = logging.getLogger("compute_indicators")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    scenario_id = sys.argv[1]
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs", "rasterio", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.platform == "darwin":
        multiprocessing.set_start_method("fork", force=True)
        os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    os.environ.setdefault("REIMAGINA_POSTGRES_DSN", LOCAL_DSN)

    from lyra.sdk import LocalRunner
    from lyra.sdk.local import _LocalContext, _LocalDatasetContext

    from reimagina_test_port.plugin import create_plugin

    workdir = ROOT / ".cache/indicators" / scenario_id
    workdir.mkdir(parents=True, exist_ok=True)
    job = str(uuid4())

    def context(node: str, role: str):
        kind = _LocalDatasetContext if role == "dataset" else _LocalContext
        adapter = logging.LoggerAdapter(logging.getLogger(f"node.{node}"), {})
        return kind(job, node, adapter, workdir)

    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": create_plugin()}, context_factory=context
    )
    start = time.time()
    outputs = runner.run(
        "reimagina_scenario_write", {"parameters": {"scenario_id": scenario_id}}
    )
    for name, table in outputs.items():
        logger.info(
            "%s (%.0f s): %s",
            name,
            time.time() - start,
            table.drop(columns="geometry", errors="ignore").to_dict("records"),
        )


if __name__ == "__main__":
    main()
