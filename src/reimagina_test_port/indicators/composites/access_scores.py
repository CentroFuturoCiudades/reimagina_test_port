"""Access indicators as scored, averaged to blocks (the ULI's recipe R15).

A leaf with ``source: access_scores`` names a population access distance
(``distance_m_<type>``) and the ULI's transform for it (a soft threshold or a
step). R15 scores a small area "from the averages of its indicators *as
scored*": the average soft-threshold access, not the access at the average
distance. The transform is not linear, so the two differ: a block with one lot
at 100 m and one at 900 m of a school averages an access of about 0.5, while its
average distance, 500 m, scores about 0.03.

``reimagina_access_scores`` therefore transforms each lot's distance and averages
the scores to its block weighted by population, as population access averages
distances. A lot with no distance (none within 10 km, or not measured) is beyond
every threshold: a soft threshold scores it 0, a step ``beyond``. A block
without residents is null, as its distance. Its columns are the leaves' names;
the composite scores them against their goalposts without transforming again.
"""

from __future__ import annotations

from collections.abc import Collection

import geopandas as gpd
import numpy as np
import pandas as pd
import pandera.pandas as pa
from lyra.sdk import Dependency, RunContext, metric

from reimagina_test_port.common.nodes import (
    Parameters,
    parameters_for,
    table_schema,
    timed,
)
from reimagina_test_port.common.schema import IDENTITY, identity_columns
from reimagina_test_port.indicators.composites.composite import transform_indicator
from reimagina_test_port.indicators.population_access.nodes import DISTANCE_OUTPUT

SOURCE = "access_scores"
PREFIX = "reimagina_access_scores"


def access_leaves(config: dict) -> list[dict]:
    """The leaves of ``config`` that read ``SOURCE``, each once, in tree order."""
    leaves: dict[str, dict] = {}

    def visit(node: dict) -> None:
        for child in node.get("children", []):
            if "children" in child:
                visit(child)
            elif child.get("source") == SOURCE:
                leaves.setdefault(child["name"], child)

    for tree in config["trees"]:
        visit(tree)
    return list(leaves.values())


def lot_score(distance: pd.Series, transform: dict) -> pd.Series:
    """``transform`` of each lot's distance; a missing one is beyond reach."""
    far = pd.to_numeric(distance, errors="coerce").astype("float64").fillna(np.inf)
    return transform_indicator(far, transform)


def access_scores(
    lots: pd.DataFrame,
    blocks: pd.DataFrame,
    distances: pd.DataFrame,
    leaves: list[dict],
) -> dict[str, pd.DataFrame]:
    """Each leaf's score by lot (its own) and by block (its lots' average weighted
    by population; null without residents). ``distances`` is population access's
    lot table, by ``id``."""
    aligned = distances.set_index("id").reindex(lots["id"].to_numpy())
    population = pd.to_numeric(lots["population"]).fillna(0.0).to_numpy("float64")
    by_lot = pd.DataFrame(
        {
            leaf["name"]: lot_score(
                aligned[leaf["variable"]].reset_index(drop=True), leaf["transform"]
            ).to_numpy()
            for leaf in leaves
        },
        index=range(len(lots)),
    )
    weighted = by_lot.mul(population, axis=0).assign(_population=population)
    sums = weighted.groupby(lots["parent_id"].to_numpy()).sum()
    sums = sums.reindex(blocks["id"].to_numpy())
    total = sums.pop("_population").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        by_block = sums.div(np.where(total > 0, total, np.nan), axis=0)
    return {"lots": by_lot, "blocks": by_block.reset_index(drop=True)}


def access_scores_metric(
    parameters_type: Parameters, config: dict, missing: Collection[str] = ()
):
    """The metric over ``config``'s ``access_scores`` leaves, or None without any
    (or when the graph lacks the source)."""
    leaves = access_leaves(config)
    if not leaves or SOURCE in missing:
        return None
    output = table_schema(
        columns=[
            *identity_columns(),
            *(
                pa.Column(
                    "float64",
                    name=leaf["name"],
                    nullable=True,
                    description=f"{leaf['variable']} transformed by {leaf['transform']} per "
                    "lot; for a block, its lots' average weighted by population "
                    "(null without residents).",
                    metadata={"unit": "dimensionless"},
                )
                for leaf in leaves
            ),
        ],
        geometry="geometry",
    )

    def handler(
        parameters,
        lots: gpd.GeoDataFrame,
        blocks: gpd.GeoDataFrame,
        distances: pd.DataFrame,
        context: RunContext,
    ) -> dict[str, gpd.GeoDataFrame]:
        lots = lots.reset_index(drop=True)
        blocks = blocks.reset_index(drop=True)
        with timed("access scores", context.logger):
            scores = access_scores(lots, blocks, distances, leaves)
        return {
            f"{PREFIX}_{name}": source[IDENTITY + ["geometry"]].assign(
                **{c: scores[name][c].to_numpy() for c in scores[name]}
            )
            for name, source in (("lots", lots), ("blocks", blocks))
        }

    inputs = {
        "lots": Dependency(
            "reimagina_built_form_lots", producer="reimagina_built_form"
        ),
        "blocks": Dependency(
            "reimagina_built_form_blocks", producer="reimagina_built_form"
        ),
        "distances": Dependency(
            DISTANCE_OUTPUT, producer="reimagina_nearest_poi_distance"
        ),
    }
    handler.__annotations__["parameters"] = parameters_for(
        parameters_type, PREFIX, inputs
    )
    return metric(
        private=True,
        code_revision="1",
        name=PREFIX,
        description=(
            "The ULI's access indicators as scored (recipe R15): each lot's "
            "distance to the nearest destination of a type transformed by the "
            "leaf's soft threshold or step, and each block's lots' average weighted "
            "by population."
        ),
        inputs=inputs,
        outputs={f"{PREFIX}_lots": output, f"{PREFIX}_blocks": output},
    )(handler)
