"""Turn a child's full package (the whole city) into the changes package a child
loads: only what it adds, edits or deletes against its base, by database id.

    uv run python scripts/changes_package.py BASE CHILD --project P --out DIR

``BASE`` is the base's package (as loaded into project ``P``) and ``CHILD`` the
child's whole city with the same ids. The database ids are those of ``P``: the
result only applies to that project. An added element gets a new, stable id; an
edit that empties a value (an edit cannot) becomes a deletion plus an addition.
"""

import argparse
import sys
from pathlib import Path

from reimagina_test_port.catalogs.apply import changes_between
from reimagina_test_port.catalogs.package import read_package, write_changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", type=Path, help="the base's full package")
    parser.add_argument("child", type=Path, help="the child's full package")
    parser.add_argument("--project", required=True, help="the project's UUID")
    parser.add_argument("--out", type=Path, required=True, help="folder to write")
    parser.add_argument("--name", help="package name (default: the child's)")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        print(f"{args.out} is not empty", file=sys.stderr)
        return 1

    base, child = read_package(args.base), read_package(args.child)
    base.report.raise_for_errors()
    child.report.raise_for_errors()
    tables, replaced = changes_between(base.tables, child.tables, args.project)
    write_changes(tables, args.out, args.name or child.name)
    for element_type, table in tables.items():
        counts = table["op"].value_counts().to_dict()
        if counts:
            print(element_type, counts)
    if replaced:
        print(f"{replaced} edits that empty a value written as delete + add")
    print(f"changes package: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
