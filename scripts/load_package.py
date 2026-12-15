"""Load a package (a city's folder or zip) into a scenario, without Lyra.

    # a project's baseline
    uv run python scripts/load_package.py baseline PKG --project P --scenario S
    # a child of that baseline: only its differences are stored
    uv run python scripts/load_package.py child PKG --project P --scenario C --apply

Dry run unless ``--apply``. The scenario must exist (create it in the API first); the
database is ``REIMAGINA_POSTGRES_DSN``. The package's ids become the project's own
(``catalogs.ids``). Prints the package's report and what was (or would be) written.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from reimagina_test_port.catalogs.package import read_package
from reimagina_test_port.ingestion import baseline_writer, child_writer
from reimagina_test_port.ingestion.nodes import BASELINE_ATTRIBUTES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["baseline", "child"])
    parser.add_argument("package", type=Path)
    parser.add_argument("--project", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    parser.add_argument(
        "--upgrade-legacy",
        action="store_true",
        help="split the old 'manufacturing' category by SCIAN sector",
    )
    parser.add_argument("--drop-orphans", action="store_true")
    parser.add_argument(
        "--repair-geometries",
        action="store_true",
        help="make invalid geometries valid (otherwise they are an error)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    package = read_package(
        args.package,
        upgrade_legacy=args.upgrade_legacy,
        repair_geometries=args.repair_geometries,
        on_orphans="drop" if args.drop_orphans else "error",
    )
    print(json.dumps(package.report.as_dict(), indent=2, default=str))
    package.report.raise_for_errors()
    print(f"package {package.name!r} {package.content_hash[:12]}")
    tables = package.to_writer_tables(args.project)
    if args.mode == "baseline":
        result = baseline_writer.write_baseline(
            args.project,
            args.scenario,
            tables,
            BASELINE_ATTRIBUTES,
            dry_run=not args.apply,
            isolate_ids=True,
        )
    else:
        result = child_writer.write_child(
            args.project, args.scenario, tables, dry_run=not args.apply
        ).counts()
    print(json.dumps(result, indent=2, default=str))
    if not args.apply:
        print("dry run: nothing written (use --apply)")


if __name__ == "__main__":
    sys.exit(main())
