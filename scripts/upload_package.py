"""Upload a load package folder to Azure and register it for its scenario.

    # what would happen: validates the package, prints the destination and the SQL
    uv run python scripts/upload_package.py PKG --project P --scenario S
    # upload, then run the SQL by hand (or add --register)
    REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
        uv run python scripts/upload_package.py PKG --project P --scenario S --apply
    # upload and register in REIMAGINA_POSTGRES_DSN's database
    ... --apply --register

Then load it with ``scripts/load_scenario.py``. The scenario must exist (a child,
after its base is loaded). A baseline takes a full package and a child a changes
package (``"kind": "changes"``; ``scripts/changes_package.py`` makes one from a whole
city); ``--register`` checks it before uploading. Credentials: ``az login`` or the managed identity with Storage Blob Data
Contributor on the account, a SAS (REIMAGINA_PACKAGE_SAS_TOKEN) or, for Azurite,
REIMAGINA_PACKAGE_CONNECTION_STRING. The hash is left empty, as the API leaves it:
the load job records it.
"""

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

import psycopg

from reimagina_test_port.catalogs import package_upload
from reimagina_test_port.catalogs.package import CHANGES
from reimagina_test_port.scenario.source import resolve_dsn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("package", type=Path, help="the package's folder")
    parser.add_argument("--project", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--package-id", default=None, help="default: a new UUID")
    parser.add_argument("--container", default=package_upload.DEFAULT_CONTAINER)
    parser.add_argument(
        "--apply", action="store_true", help="upload (default: dry run)"
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="with --apply, write the scenario_file row (REIMAGINA_POSTGRES_DSN)",
    )
    parser.add_argument(
        "--upgrade-legacy",
        action="store_true",
        help="validate with the old 'manufacturing' category split (the worker does not)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.register and not args.apply:
        parser.error("--register needs --apply")

    uri = package_upload.upload_uri(
        args.project,
        args.scenario,
        args.package_id or str(uuid.uuid4()),
        args.container,
    )
    prepared = package_upload.prepare(
        args.package, uri, upgrade_legacy=args.upgrade_legacy
    )
    package = prepared.package
    print(json.dumps(package.report.as_dict(), indent=2, default=str))
    print(f"{package.kind} package {package.name!r} {package.content_hash[:12]}")
    if package.kind == CHANGES:
        for element_type, table in package.tables.items():
            print(f"  {element_type}: {table['op'].value_counts().to_dict()}")
    print(f"to {uri}")
    print("files " + ", ".join(prepared.files))
    if args.register:
        # Before uploading: the scenario must exist and take this kind of package.
        with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
            package_upload.check_scenario(
                cur, args.project, args.scenario, package.kind
            )
    if args.apply:
        package_upload.upload(prepared, args.package, package_upload.storage_options())
        print("uploaded")
    if args.register:
        with psycopg.connect(resolve_dsn()) as conn, conn.cursor() as cur:
            package_upload.register(cur, args.project, args.scenario, uri, package.kind)
        print(f"registered: uv run python scripts/load_scenario.py {args.scenario}")
    else:
        print("\n-- scenario_file row (run it, then scripts/load_scenario.py):")
        print(package_upload.register_sql(args.scenario, uri))
    if not args.apply:
        print("\ndry run: nothing uploaded (use --apply)")


if __name__ == "__main__":
    sys.exit(main())
