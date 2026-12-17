"""Make sure a template's projects exist and are loaded; load only what is missing.

    # what would be done (nothing is written)
    REIMAGINA_POSTGRES_DSN=... REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
        uv run python scripts/ensure_default_projects.py --organization ORG \
        --user ana@example.com=admin
    # do it
    ... --apply

By default the template is dev's (``defaults.DEFAULTS``): «Condesa Actualizado»
(base and its «Plan maestro» child, from a changes package made for its fixed
project id) and «Condesa Plan Maestro» (the master plan as its base), each with its
areas of interest, street network and indicators. Run it again at any time: only
what is missing or out of date is done. In dev the worker runs the same when it
starts (``reimagina_test_port.defaults``). See ``ingestion/default_projects.py``.

The database is ``REIMAGINA_POSTGRES_DSN``, which must be set: ``deploy/.env`` is
not read, so that a forgotten tunnel never receives the projects. Loads run here
with Lyra's local runner, as ``scripts/load_scenario.py``; so do the network and
the indicators.
"""

import argparse
import logging
import os
import sys

from psycopg import conninfo

from reimagina_test_port.catalogs import package_upload, templates
from reimagina_test_port.defaults import DEFAULTS
from reimagina_test_port.ingestion import default_projects
from reimagina_test_port.scenario.source import DSN_ENV_VAR

DEFAULT_TEMPLATE = DEFAULTS["ca-lyra-dev"].template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--template", default=DEFAULT_TEMPLATE)
    parser.add_argument(
        "--organization", required=True, help="organization id of new projects"
    )
    parser.add_argument(
        "--user",
        action="append",
        default=[],
        metavar="EMAIL=ROLE",
        help="a role on each project (admin, editor or viewer); repeatable",
    )
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("azure").setLevel(logging.WARNING)  # its HTTP logs

    dsn = os.environ.get(DSN_ENV_VAR)
    if not dsn:
        parser.error(f"set {DSN_ENV_VAR} (deploy/.env is not read)")
    info = conninfo.conninfo_to_dict(dsn)
    users = {}
    for entry in args.user:
        email, sep, role = entry.partition("=")
        if not sep or role not in ("admin", "editor", "viewer"):
            parser.error(f"--user {entry!r}: use EMAIL=admin|editor|viewer")
        users[email] = role
    print(
        f"database: {info.get('host')}:{info.get('port', 5432)}/{info.get('dbname')}"
        f"{'' if args.apply else ' (dry run)'}"
    )
    template = templates.read_template(args.template, package_upload.storage_options())
    print(f"template: {template.name} {template.version} ({template.uri})")

    steps = default_projects.ensure(
        template, organization_id=args.organization, users=users, apply=args.apply
    )
    print(default_projects.summary(steps))
    if not args.apply:
        print("\ndry run: nothing written (use --apply)")
    failed = [
        s
        for s in steps
        if s.status in (default_projects.FAILED, default_projects.BLOCKED)
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
