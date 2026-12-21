"""Publish a project template: its load packages and ``template.json``, in Azure.

    # validate the spec and its packages, print the template.json (dry run)
    uv run python scripts/publish_template.py SPEC az://projects/EXE/templates/condesa/2026-12-17b
    # upload
    REIMAGINA_PACKAGE_ACCOUNT=reimaginaurbanostorage \
        uv run python scripts/publish_template.py SPEC URI --apply

``SPEC`` is a local ``template.json`` whose packages name their ``folder`` (relative
to the spec) instead of a hash; see ``catalogs/templates.py``. Packages are
uploaded as they are: nothing is converted. A version that already has files is
refused: a fix is a new version. Then ``scripts/ensure_default_projects.py`` makes
its projects.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from reimagina_test_port.catalogs import package_upload, templates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spec", type=Path, help="the local template.json")
    parser.add_argument("uri", help="the version's folder, az://.../<name>/<version>")
    parser.add_argument(
        "--apply", action="store_true", help="upload (default: dry run)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    publication = templates.prepare(args.spec, args.uri)
    for key, upload in publication.uploads.items():
        package = upload.package
        print(f"{key}: {package.kind} {package.name!r} {package.content_hash[:12]}")
        for element_type, table in package.tables.items():
            counts = (
                table["op"].value_counts().to_dict() if "op" in table else len(table)
            )
            print(f"  {element_type}: {counts}")
    print(json.dumps(publication.template.as_json(), indent=2))
    if not args.apply:
        print("\ndry run: nothing uploaded (use --apply)")
        return 0
    templates.publish(publication, package_upload.storage_options())
    print(f"published {publication.template.uri}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
