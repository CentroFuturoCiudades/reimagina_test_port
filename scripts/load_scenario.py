"""Load a scenario from its registered load package, with Lyra, from this machine.

    # dry run: the plan (what would be added, edited and removed) and the counts
    uv run python scripts/load_scenario.py SCENARIO
    # write it
    uv run python scripts/load_scenario.py SCENARIO --apply
    # also print the load job's request (what an API would send to Lyra)
    uv run python scripts/load_scenario.py SCENARIO --request-out request.json

The scenario must exist and have its package registered (``upload_package.py
--register``). A baseline loads its whole package (a full one); a child (a scenario
with a parent) loads its changes package (what it adds, edits and deletes, by
database id) over its base's, so load the base first. Runs the same
two jobs as a Lyra worker (``reimagina_load_plan``, then ``reimagina_baseline_load``
or ``reimagina_child_load``) with Lyra's local runner.

Environment: ``REIMAGINA_POSTGRES_DSN`` (read from ``deploy/.env`` when not set),
``REIMAGINA_PACKAGE_ACCOUNT`` and either ``az login`` or
``REIMAGINA_PACKAGE_SAS_TOKEN`` for ``az://`` packages, and optionally
``REIMAGINA_PACKAGE_CACHE`` (default: a folder under the system's temporary folder).
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from psycopg import conninfo

from reimagina_test_port.ingestion import load_job

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> bool:
    """``REIMAGINA_POSTGRES_DSN`` from ``deploy/.env`` when it is not set; whether it
    came from there."""
    env = ROOT / "deploy" / ".env"
    if os.environ.get("REIMAGINA_POSTGRES_DSN") or not env.exists():
        return False
    for line in env.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "REIMAGINA_POSTGRES_DSN":
            os.environ["REIMAGINA_POSTGRES_DSN"] = value.strip().strip("'\"")
            return True
    return False


def target_database() -> str:
    """``host:port/dbname`` of ``REIMAGINA_POSTGRES_DSN``, without the password."""
    dsn = os.environ.get("REIMAGINA_POSTGRES_DSN")
    if not dsn:
        return "(REIMAGINA_POSTGRES_DSN not set)"
    info = conninfo.conninfo_to_dict(dsn)
    return f"{info.get('host')}:{info.get('port', 5432)}/{info.get('dbname')}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scenario", help="the scenario's UUID")
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    parser.add_argument(
        "--request-out",
        type=Path,
        help="write the load job's request (JSON) to this file",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from_env_file = load_env()
    print(
        f"database: {target_database()}"
        f"{' (from deploy/.env)' if from_env_file else ''}"
        f"{'' if args.apply else ' (dry run)'}"
    )

    result = load_job.load_scenario(args.scenario, dry_run=not args.apply)
    kind = "child" if result.child else "baseline"
    print(f"{kind} {result.scenario_id} of project {result.project_id}")
    columns = ["element_type", "present", "elements", "added", "updated", "removed"]
    print(result.plan_summary[columns].to_string(index=False))
    print(
        json.dumps(
            result.written.drop(columns="geometry", errors="ignore").to_dict("records"),
            indent=2,
            default=str,
        )
    )
    if args.request_out:
        args.request_out.write_text(json.dumps(result.request, indent=1))
        print(f"request: {args.request_out}")
    if not args.apply:
        print("dry run: nothing written (use --apply)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
