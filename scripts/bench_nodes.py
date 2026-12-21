"""Time every node of a metric's job and what running independent nodes at once
would save.

    uv run python scripts/bench_nodes.py baseline=<scenario_id> fork=<scenario_id>
    uv run python scripts/bench_nodes.py --report .cache/bench/<file>.json

Each ``label=scenario_id`` runs ``--metric`` (``reimagina_scenario_write`` by
default) here, as the worker would: one node after another. Writes are a dry run
(computed, then rolled back) unless ``--write``. For every node it records its own
time (its dependencies' excluded), its stage logs (``timed``, ``write_indicators``)
and the process's peak memory, and saves them to ``.cache/bench/<label>-<time>.json``.

The report compares the sequential total with the longest chain of dependent nodes
(the least a job could take if independent nodes ran at the same time) and a
simulation with 2 and 3 nodes at once, and lists which nodes would overlap.

The database is REIMAGINA_POSTGRES_DSN, read from ``deploy/.env`` when it is not
set; the lake needs ``az login``.
"""

import argparse
import json
import logging
import os
import resource
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache/bench"

logger = logging.getLogger("bench_nodes")


def load_env() -> None:
    """REIMAGINA_POSTGRES_DSN from deploy/.env when it is not set."""
    if os.environ.get("REIMAGINA_POSTGRES_DSN"):
        return
    env = ROOT / "deploy/.env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "REIMAGINA_POSTGRES_DSN":
            os.environ["REIMAGINA_POSTGRES_DSN"] = value.strip().strip("'\"")


def peak_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes, Linux KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


class StageLog(logging.Handler):
    """Keeps every message of the nodes' loggers, by node."""

    def __init__(self) -> None:
        super().__init__()
        self.stages: dict[str, list[str]] = {}

    def emit(self, record: logging.LogRecord) -> None:
        node = record.name.removeprefix("node.")
        self.stages.setdefault(node, []).append(record.getMessage())


def run(metric: str, parameters: dict, workdir: Path) -> dict:
    """``metric`` run here, sequentially, with each node's own time."""
    from lyra.sdk import LocalRunner, PluginDefinition
    from lyra.sdk.local import _LocalContext, _LocalDatasetContext

    from reimagina_test_port.plugin import create_plugin

    job = str(uuid4())
    stage_log = StageLog()
    logging.getLogger("node").addHandler(stage_log)

    def context(node: str, role: str):
        kind = _LocalDatasetContext if role == "dataset" else _LocalContext
        adapter = logging.LoggerAdapter(logging.getLogger(f"node.{node}"), {})
        return kind(job, node, adapter, workdir)

    # The executor resolves a node's dependencies before invoking it, so the time
    # around invoke is the node's own.
    nodes: dict[str, dict] = {}
    invoke = PluginDefinition.invoke

    def timed_invoke(self, invocation, dependencies, context_factory):
        start = time.perf_counter()
        try:
            return invoke(self, invocation, dependencies, context_factory)
        finally:
            entry = nodes.setdefault(
                invocation.node, {"seconds": 0.0, "calls": 0, "order": len(nodes)}
            )
            entry["seconds"] += time.perf_counter() - start
            entry["calls"] += 1
            entry["peak_mb"] = round(peak_mb())
            logger.info("%s: %.1f s", invocation.node, entry["seconds"])

    runner = LocalRunner.from_definitions(
        {"reimagina-test-port": create_plugin()}, context_factory=context
    )
    graph = runner._graph
    PluginDefinition.invoke = timed_invoke
    start = time.perf_counter()
    try:
        outputs = runner.run(metric, {"parameters": parameters})
    finally:
        PluginDefinition.invoke = invoke
        logging.getLogger("node").removeHandler(stage_log)
    total = time.perf_counter() - start
    for node, entry in nodes.items():
        entry["seconds"] = round(entry["seconds"], 2)
        entry["deps"] = sorted(
            {
                edge.output.producer.node.name
                for edge in graph.dependencies[node].values()
            }
            & nodes.keys()
        )
        entry["stages"] = stage_log.stages.get(node, [])
    result = outputs[metric].drop(columns="geometry", errors="ignore")
    return {
        "metric": metric,
        "parameters": parameters,
        "total_seconds": round(total, 2),
        "peak_mb": round(peak_mb()),
        "result": result.to_dict("records"),
        "nodes": nodes,
    }


# ----------------------------------------------------------------------- report


def finish_times(nodes: dict) -> dict[str, float]:
    """Earliest finish of each node with every independent node at once."""
    finish: dict[str, float] = {}

    def of(node: str) -> float:
        if node not in finish:
            entry = nodes[node]
            ready = max((of(d) for d in entry["deps"]), default=0.0)
            finish[node] = ready + entry["seconds"]
        return finish[node]

    for node in nodes:
        of(node)
    return finish


def critical_path(nodes: dict, finish: dict[str, float]) -> list[str]:
    """The chain of dependent nodes that ends last."""
    node = max(finish, key=finish.get)
    path = [node]
    while nodes[node]["deps"]:
        node = max(nodes[node]["deps"], key=finish.get)
        path.append(node)
    return path[::-1]


def simulate(nodes: dict, workers: int) -> float:
    """Makespan with ``workers`` nodes at once, longest remaining chain first."""
    tail: dict[str, float] = {}
    children = {n: [m for m in nodes if n in nodes[m]["deps"]] for n in nodes}

    def rest(node: str) -> float:
        if node not in tail:
            after = max((rest(c) for c in children[node]), default=0.0)
            tail[node] = nodes[node]["seconds"] + after
        return tail[node]

    done: dict[str, float] = {}
    running: list[tuple[float, str]] = []
    now = 0.0
    while len(done) < len(nodes):
        started = {n for _, n in running}
        ready = sorted(
            (
                n
                for n in nodes
                if n not in done
                and n not in started
                and all(d in done for d in nodes[n]["deps"])
            ),
            key=rest,
            reverse=True,
        )
        for node in ready[: workers - len(running)]:
            running.append((now + nodes[node]["seconds"], node))
        running.sort()
        now, node = running.pop(0)
        done[node] = now
    return now


def report(run_: dict, label: str, min_seconds: float = 1.0) -> str:
    nodes = run_["nodes"]
    finish = finish_times(nodes)
    path = critical_path(nodes, finish)
    sequential = sum(e["seconds"] for e in nodes.values())
    lines = [
        f"## {label}: {run_['metric']} {run_['parameters']}",
        (
            f"Total {run_['total_seconds']:.0f} s (nodes {sequential:.0f} s), "
            f"peak {run_['peak_mb']} MB"
        ),
        "",
        f"{'node':48} {'own s':>8} {'start':>8} {'end':>8}  deps",
    ]
    for node, entry in sorted(nodes.items(), key=lambda kv: kv[1]["order"]):
        start = finish[node] - entry["seconds"]
        mark = "*" if node in path else " "
        lines.append(
            f"{mark}{node:47} {entry['seconds']:8.1f} {start:8.1f} "
            f"{finish[node]:8.1f}  {', '.join(entry['deps'])}"
        )
    longest = max(finish.values())
    lines += [
        "",
        "* = critical path: " + " -> ".join(path),
        f"Sequential {sequential:.0f} s | unlimited {longest:.0f} s "
        f"(-{1 - longest / sequential:.0%}) | "
        + " | ".join(f"{k} at once {simulate(nodes, k):.0f} s" for k in (2, 3)),
        "",
        "Off the critical path (could overlap with it):",
    ]
    for node, entry in sorted(nodes.items(), key=lambda kv: -kv[1]["seconds"]):
        if node in path or entry["seconds"] < min_seconds:
            continue
        start = finish[node] - entry["seconds"]
        overlaps = [
            p
            for p in path
            if finish[p] - nodes[p]["seconds"] < finish[node] and finish[p] > start
        ]
        lines.append(
            f"  {node} ({entry['seconds']:.1f} s) alongside {', '.join(overlaps)}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="label=scenario_id")
    parser.add_argument("--metric", default="reimagina_scenario_write")
    parser.add_argument(
        "--write", action="store_true", help="commit the writes (dry run otherwise)"
    )
    parser.add_argument(
        "--param", action="append", default=[], help="extra parameter key=value"
    )
    parser.add_argument("--report", nargs="*", default=[], help="saved JSON files")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs", "rasterio", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    reports = []
    for path in args.report:
        saved = json.loads(Path(path).read_text())
        reports.append(report(saved, Path(path).stem))
    if args.runs:
        load_env()
        OUT.mkdir(parents=True, exist_ok=True)
    if args.runs:
        from reimagina_test_port.plugin import create_plugin
        from reimagina_test_port.scenario.revisions import revision_parameters

        create_plugin()  # registers the composites' revision groups
    for spec in args.runs:
        label, _, scenario_id = spec.partition("=")
        parameters = revision_parameters(
            scenario_id,
            args.metric,
            dry_run=not args.write,
            **dict(p.split("=", 1) for p in args.param),
        )
        logger.info("%s: %s %s", label, args.metric, parameters)
        result = run(args.metric, parameters, ROOT / ".cache/bench/work" / label)
        path = OUT / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(result, indent=2, default=str))
        logger.info("Saved %s", path)
        reports.append(report(result, label))
    print("\n\n".join(reports))


if __name__ == "__main__":
    main()
