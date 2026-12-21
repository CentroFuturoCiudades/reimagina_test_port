"""Add a set of fraccionamientos to a full load package, as a new package folder.

    uv run python scripts/add_fraccionamientos.py PKG OUT \\
        --fraccionamientos fraccionamientos.geojson --accesos accesos.geojson --set condesa

``OUT`` is a copy of ``PKG`` with ``neighborhoods.parquet`` and ``gates.parquet``
and with the ``parent_id`` of each block that a fraccionamiento covers (see
``ingestion/fraccionamientos.py``). ``PKG`` is not touched and ``OUT`` must not
exist. The result is validated as a load would (``catalogs.package``) and the counts
are printed.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd

from reimagina_test_port.catalogs.contracts import CATALOGS
from reimagina_test_port.catalogs.package import CHANGES, MANIFEST, read_package
from reimagina_test_port.ingestion import fraccionamientos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("package", type=Path, help="a full package's folder")
    parser.add_argument("out", type=Path, help="the new package's folder")
    parser.add_argument("--fraccionamientos", type=Path, required=True)
    parser.add_argument("--accesos", type=Path, required=True)
    parser.add_argument("--set", dest="set_key", required=True)
    parser.add_argument(
        "--min-share",
        type=float,
        default=fraccionamientos.DEFAULT_MIN_SHARE,
        help="share of a block's area to hang it from a fraccionamiento",
    )
    parser.add_argument(
        "--wall-height", type=float, default=fraccionamientos.DEFAULT_WALL_HEIGHT_M
    )
    parser.add_argument("--name", help="the new package's name (default: PKG's)")
    args = parser.parse_args()

    manifest = json.loads((args.package / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("kind") == CHANGES:
        sys.exit("A changes package cannot take fraccionamientos: use a full one.")
    if args.out.exists():
        sys.exit(f"{args.out} already exists")

    tables = fraccionamientos.read(
        gpd.read_file(args.fraccionamientos),
        gpd.read_file(args.accesos),
        set_key=args.set_key,
        wall_height_m=args.wall_height,
    )
    blocks_file = manifest["catalogs"]["block"]
    blocks = gpd.read_parquet(args.package / blocks_file)
    if "parent_id" in blocks and blocks["parent_id"].notna().any():
        sys.exit(f"{blocks_file} already has parents: not overwriting them.")
    blocks["parent_id"] = fraccionamientos.block_parents(
        blocks, tables.neighborhoods, min_share=args.min_share
    ).astype(object)

    shutil.copytree(args.package, args.out)
    blocks.to_parquet(args.out / blocks_file)
    for element_type, table in (
        ("neighborhood", tables.neighborhoods),
        ("gate", tables.gates),
    ):
        filename = CATALOGS[element_type].filename
        table.to_parquet(args.out / filename)
        manifest["catalogs"][element_type] = filename
    if args.name:
        manifest["name"] = args.name
    (args.out / MANIFEST).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    package = read_package(args.out)
    for issue in package.report.issues:
        print(f"{issue.severity}: {issue.code} {issue.catalog}: {issue.message}")
    assigned = blocks["parent_id"].notna()
    print(
        f"{package.name}: {len(tables.neighborhoods)} neighborhoods, "
        f"{len(tables.gates)} gates, {int(assigned.sum())} of {len(blocks)} blocks "
        f"in {blocks.loc[assigned, 'parent_id'].nunique()} fraccionamientos; "
        f"hash {package.content_hash[:12]}"
    )
    return 1 if package.report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
