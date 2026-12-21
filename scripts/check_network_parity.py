"""Check that a scenario's road network built from its streets (``network`` of each
right_of_way, as ``reimagina_road_network`` builds it) is the road network H5 of its
project: the same edges, lengths and node coordinates, and the same shortest paths.

    REIMAGINA_POSTGRES_DSN=... uv run python scripts/check_network_parity.py \\
        SCENARIO_ID [--h5 PATH_OR_URI] [--crs EPSG:32611] [--routes 2000]

``--h5`` defaults to the project's ``road_network_uri``; ``--crs`` is the H5's CRS
(defaults to the one the built network uses). It reads only. It exits 1 if anything
differs and lists the H5's edges that no street stores. The H5's nodes without
edges are reported apart and do not count as a difference.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pyproj import Transformer

from reimagina_test_port.indicators.accessibility import model
from reimagina_test_port.indicators.accessibility.network import download, read_network
from reimagina_test_port.scenario import source, street_network

LENGTH_TOLERANCE_M = 0.01  # network_attribute rounds lengths to 1 cm
COORD_TOLERANCE_M = 0.05  # and coordinates to 1e-7 degrees
ROUTE_TOLERANCE_M = 0.5

_NODE_REFS = """
SELECT e.type::text, e.source_record_ref
FROM reimagina_urbano.elements e
JOIN reimagina_urbano.element_state es ON es.element_id = e.id
WHERE es.scenario_id = %(scenario)s::uuid AND e.deleted_at IS NULL
  AND e.source_record_ref ~ %(pattern)s
LIMIT 5
"""


def pairs(edges: pd.DataFrame) -> pd.Series:
    """The shortest length of each undirected edge, by ``(lo, hi)``."""
    a, b = edges["from"].astype("int64"), edges["to"].astype("int64")
    key = pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)])
    return (
        pd.Series(edges["distance"].to_numpy(), index=key).groupby(level=[0, 1]).min()
    )


def routes(h5: dict, db: dict, count: int, seed: int = 0) -> dict:
    common = np.intersect1d(h5["nodes"]["id"], db["nodes"]["id"])
    rng = np.random.default_rng(seed)
    origins, targets = rng.choice(common, count), rng.choice(common, count)
    lengths = {}
    for name, tables in (("h5", h5), ("db", db)):
        net = model.build_network(tables["nodes"], tables["edges"])
        lengths[name] = np.asarray(net.shortest_path_lengths(origins, targets))
    diff = np.abs(lengths["db"] - lengths["h5"])
    return {
        "routes": count,
        "max_diff_m": round(float(diff.max()), 3),
        "over_tolerance": int((diff > ROUTE_TOLERANCE_M).sum()),
    }


def explain(scenario: str, missing: pd.Series, limit: int = 20) -> list[dict]:
    """The H5's edges that no street stores, with the elements that name their nodes."""
    out = []
    with psycopg.connect(source.resolve_dsn()) as conn, conn.cursor() as cur:
        for (lo, hi), length in missing.head(limit).items():
            refs = {}
            for node in (lo, hi):
                cur.execute(
                    _NODE_REFS,
                    {"scenario": scenario, "pattern": rf"(^|[^0-9]){node}([^0-9]|$)"},
                )
                refs[int(node)] = cur.fetchall()
            out.append(
                {"edge": [int(lo), int(hi)], "length_m": round(length, 2)}
                | {"elements_naming_nodes": refs}
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenario")
    parser.add_argument("--h5")
    parser.add_argument("--crs", help="the H5's CRS; default: the built network's")
    parser.add_argument("--routes", type=int, default=2000)
    args = parser.parse_args()

    streets = source.read_street_network(args.scenario)
    nodes, edges, report = street_network.build(streets)
    uri = args.h5 or source.read_road_network_uri(args.scenario)
    if uri is None:
        print("No --h5 and the project has no road_network_uri.")
        return 1
    with tempfile.TemporaryDirectory() as temp:
        path = Path(uri) if Path(uri).exists() else download(uri, Path(temp))
        h5 = read_network(path)

    db_xy = nodes.set_index("id")[["x", "y"]]
    if args.crs:
        # Back to EPSG:4326 from the built network's CRS, then to the H5's.
        lon, lat = _built_lonlat(streets)
        built_crs = street_network.metric_crs(lon, lat)
        if built_crs != args.crs:
            to_h5 = Transformer.from_crs(built_crs, args.crs, always_xy=True)
            x, y = to_h5.transform(db_xy["x"].to_numpy(), db_xy["y"].to_numpy())
            db_xy = pd.DataFrame({"x": x, "y": y}, index=db_xy.index)

    h5_pairs, db_pairs = pairs(h5["edges"]), pairs(edges)
    only_h5 = h5_pairs[~h5_pairs.index.isin(db_pairs.index)].sort_values()
    only_db = db_pairs[~db_pairs.index.isin(h5_pairs.index)]
    common = h5_pairs.index.intersection(db_pairs.index)
    length_diff = (db_pairs.loc[common] - h5_pairs.loc[common]).abs()
    h5_xy = h5["nodes"].set_index("id")[["x", "y"]]
    shared = h5_xy.index.intersection(db_xy.index)
    shift = np.hypot(*(db_xy.loc[shared] - h5_xy.loc[shared]).to_numpy().T)
    # Nodes of the H5 without edges: no street stores them, and pandana anchors a block
    # to one only to leave it unreached.
    h5_used = pd.unique(h5["edges"][["from", "to"]].to_numpy().ravel())
    isolated = h5_xy.index.difference(pd.Index(h5_used))
    other_nodes = h5_xy.index.difference(db_xy.index).difference(isolated)
    db = {"nodes": nodes, "edges": edges}
    out = {
        "scenario": args.scenario,
        "h5": str(uri).rsplit("/", 1)[-1],
        "streets": report,
        "h5_nodes": len(h5_xy),
        "db_nodes": len(db_xy),
        "h5_nodes_without_edges": len(isolated),
        "only_h5_nodes_with_edges": len(other_nodes),
        "only_db_nodes": len(db_xy.index.difference(h5_xy.index)),
        "h5_edges": len(h5_pairs),
        "db_edges": len(db_pairs),
        "only_h5_edges": len(only_h5),
        "only_h5_km": round(float(only_h5.sum()) / 1000, 2),
        "only_db_edges": len(only_db),
        "length_max_diff_m": round(float(length_diff.max()), 4)
        if len(common)
        else None,
        "node_max_shift_m": round(float(shift.max()), 4) if len(shared) else None,
        "paths": routes(h5, db, args.routes) if args.routes else None,
        "only_h5": explain(args.scenario, only_h5),
    }
    print(json.dumps(out, indent=1, default=str))
    equal = (
        not len(only_db)
        and not len(only_h5)
        and not len(other_nodes)
        and not out["only_db_nodes"]
        and (out["length_max_diff_m"] or 0) <= LENGTH_TOLERANCE_M
        and (out["node_max_shift_m"] or 0) <= COORD_TOLERANCE_M
        and (out["paths"] is None or out["paths"]["over_tolerance"] == 0)
    )
    print("EQUAL" if equal else "DIFFERENT")
    return 0 if equal else 1


def _built_lonlat(streets: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """The stored nodes' coordinates, as ``street_network.build`` reads them."""
    points = {}
    for _, network, _, _ in streets:
        if network is not None:
            points.update(
                {i: (lon, lat) for i, lon, lat in json.loads(network)["nodes"]}
            )
    lonlat = np.array(list(points.values())).reshape(-1, 2)
    return lonlat[:, 0], lonlat[:, 1]


if __name__ == "__main__":
    sys.exit(main())
