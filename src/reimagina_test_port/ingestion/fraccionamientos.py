"""Fraccionamientos (gated subdivisions) for a load package: ``neighborhood`` and
``gate`` tables, and the ``parent_id`` of the package's blocks.

The source is two layers: polygons with ``FID`` and ``ETP_SECC_A`` (the name, may be
null) and access points with ``id`` = the ``FID`` of their fraccionamiento (several
points with one id are several accesses). A block hangs from the fraccionamiento
that covers the largest share of its area, when that share is at least
``min_share``; the rest keep no parent. The frontend draws the wall from the
outline, ``wall_height_m`` and the gates, so nothing else is stored.

Package ids are ``fraccionamiento:<FID>`` and ``fraccionamiento:<FID>:acceso:<n>``,
so the same layer gives the same ids in every package (a base and its master plan).
"""

from dataclasses import dataclass

import geopandas as gpd
import pandas as pd
import shapely

CRS = "EPSG:4326"
DEFAULT_MIN_SHARE = 0.5
DEFAULT_WALL_HEIGHT_M = 2.5


@dataclass(frozen=True)
class Fraccionamientos:
    neighborhoods: gpd.GeoDataFrame
    gates: gpd.GeoDataFrame


def _name(raw: object, fid: int) -> str:
    """``SECCION ALMANSA`` → ``Sección Almansa``; no name → ``Fraccionamiento <FID>``."""
    if not isinstance(raw, str) or not raw.strip():
        return f"Fraccionamiento {fid}"
    name = " ".join(raw.split()).title()
    return name.replace("Seccion ", "Sección ")


def neighborhood_id(fid: int) -> str:
    return f"fraccionamiento:{fid}"


def read(
    polygons: gpd.GeoDataFrame,
    points: gpd.GeoDataFrame,
    *,
    set_key: str,
    wall_height_m: float = DEFAULT_WALL_HEIGHT_M,
) -> Fraccionamientos:
    """The package tables of one set of fraccionamientos (``set_key`` names it in
    ``source_record_ref``).

    Raises:
        ValueError: a repeated FID, or an access whose id is no FID.
    """
    polygons = polygons.to_crs(CRS)
    fid = polygons["FID"].astype(int)
    if fid.duplicated().any():
        msg = f"Repeated FID: {sorted(set(fid[fid.duplicated()]))}"
        raise ValueError(msg)
    neighborhoods = gpd.GeoDataFrame(
        {
            "id": fid.map(neighborhood_id),
            "parent_id": None,
            "source_record_ref": [f"fraccionamientos:{set_key}:{f}" for f in fid],
            "name": [
                _name(raw, f)
                for raw, f in zip(polygons["ETP_SECC_A"], fid, strict=True)
            ],
            "source_fid": fid.astype(float),
            "wall_height_m": float(wall_height_m),
        },
        geometry=shapely.make_valid(polygons.geometry.to_numpy()),
        crs=CRS,
    ).reset_index(drop=True)

    points = points.to_crs(CRS).explode(index_parts=False).reset_index(drop=True)
    source = points["id"].astype(int)
    orphans = sorted(set(source) - set(fid))
    if orphans:
        msg = f"Accesses with no fraccionamiento (id not a FID): {orphans}"
        raise ValueError(msg)
    n = source.groupby(source).cumcount()
    gates = gpd.GeoDataFrame(
        {
            "id": [
                f"{neighborhood_id(s)}:acceso:{k}"
                for s, k in zip(source, n, strict=True)
            ],
            "parent_id": source.map(neighborhood_id),
            "source_record_ref": [
                f"fraccionamientos:{set_key}:{s}:acceso:{k}"
                for s, k in zip(source, n, strict=True)
            ],
            "source_id": source.astype(float),
        },
        geometry=points.geometry.to_numpy(),
        crs=CRS,
    )
    return Fraccionamientos(neighborhoods, gates)


def block_parents(
    blocks: gpd.GeoDataFrame,
    neighborhoods: gpd.GeoDataFrame,
    *,
    min_share: float = DEFAULT_MIN_SHARE,
) -> pd.Series:
    """The neighborhood id of each block (index of ``blocks``), or None: the one that
    covers the largest share of the block's area, if it is at least ``min_share``."""
    out = pd.Series(None, index=blocks.index, dtype=object)
    if blocks.empty or neighborhoods.empty:
        return out
    metric = blocks.estimate_utm_crs()
    b = blocks[["geometry"]].to_crs(metric)
    b["block"] = b.index
    b["block_area"] = b.area
    nb = neighborhoods[["id", "geometry"]].to_crs(metric)
    pieces = gpd.overlay(b, nb, how="intersection", keep_geom_type=True)
    if pieces.empty:
        return out
    pieces["share"] = pieces.area / pieces["block_area"]
    share = pieces.groupby(["block", "id"], as_index=False)["share"].sum()
    best = share.sort_values("share", ascending=False).drop_duplicates("block")
    best = best[best["share"] >= min_share]
    out.loc[best["block"].to_numpy()] = best["id"].to_numpy()
    return out.where(out.notna(), None)
