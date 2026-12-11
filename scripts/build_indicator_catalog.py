"""Borrador del catálogo único de indicadores: docs/catalogo_indicadores.csv.

Una fila por indicador del índice de entornos vivibles (ULI 0-100) de Carl
(healthysustainablecities/condesa_mexicali_liveability) y una por cada indicador
de Reimagina que el índice no usa. Junta en un solo lugar:

- de Carl: etiquetas, dominios con su share, subdominios, enfoque, polaridad,
  transformación, metas (goalposts) con su base y justificación, rango observado,
  peso efectivo y fuentes (``MX_Mexicali_2025_ULI.yml``,
  ``uli_100_goalposts_proposed.csv`` y ``..._composite_uli_parameters.yml``);
- de Reimagina: la llave que lo calcula, su familia (job_code), si existe, en qué
  difiere, si es de recálculo o diagnóstico y qué intervenciones lo mueven
  (``ingestion/catalogs.py`` y ``poi_catalog`` de la API, a mano en ``REIMAGINA``).

Uso:
    uv run python scripts/build_indicator_catalog.py \\
        --carl ~/Documents/TEC/condesa_mexicali_liveability --ref origin/main
"""

import argparse
import ast
import csv
import subprocess
from pathlib import Path

import yaml

from reimagina_test_port.ingestion.catalogs import INDICATORS

CONFIG = "docs/manual/data/MX_Mexicali_2025_ULI.yml"
GOALPOSTS = "docs/manual/data/uli_100_goalposts_proposed.csv"
PARAMETERS = "docs/manual/data/MX_Mexicali_2025_ULI_composite_uli_parameters.yml"
OUT = Path(__file__).resolve().parents[1] / "docs" / "catalogo_indicadores.csv"

COLUMNS = [
    "indicador",
    "en_uli",
    "etiqueta_es",
    "etiqueta_en",
    "grupo_es",
    "dominios",
    "subdominios_es",
    "enfoque",
    "variable_carl",
    "polaridad",
    "transformacion",
    "meta_min",
    "meta_max",
    "base_meta",
    "justificacion_meta",
    "observado_min",
    "observado_max",
    "media_region",
    "peso",
    "peso_efectivo",
    "llave_reimagina",
    "familia_reimagina",
    "estado_reimagina",
    "diferencias",
    "tipo",
    "intervenciones",
    "insumos_reimagina",
    "fuente_carl",
    "notas",
]

# -- Qué mueve cada indicador al intervenir ----------------------------------------
POPULATION = "población de los lotes (uso de suelo, niveles, vivienda) que lo pondera"
NETWORK = "calles (agregar, editar o borrar tramos)"


def destinations(what: str) -> str:
    return f"agregar, editar o borrar {what}; {NETWORK}; {POPULATION}"


AMENITY = "amenidades"
ESTABLISHMENT = "establecimientos"

# Indicador de Carl -> lo que tiene Reimagina. estado: existe, existe con
# diferencias, sin datos (la llave existe pero no hay fuente), falta.
REIMAGINA = {
    "heat_exposure": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna (raster externo)",
        "notas": "Cargar el valor de GHSCI/Earth Engine como dato fijo de la base.",
    },
    "heat_sensitivity": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna (raster externo)",
        "notas": "Cargar el valor de GHSCI/Earth Engine como dato fijo de la base.",
    },
    "adaptive_capability": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna (raster externo)",
        "notas": "Cargar el valor de GHSCI/Earth Engine como dato fijo de la base.",
    },
    "thermal_comfort": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna (modelado SOLWEIG externo)",
        "notas": "Inactivo en el índice base; solo entra en la variante sin "
        "atenuación de la caminabilidad. En teoría lo movería tree_coverage.",
    },
    "blue_space": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna (cuerpos de agua de OSM)",
        "notas": "Distancia al cuerpo de agua más cercano; Reimagina no tiene "
        "elementos de agua.",
    },
    "vegetation": {
        "estado": "falta",
        "tipo": "diagnostico",
        "intervenciones": "ninguna hoy; candidato a recálculo con tree_coverage de "
        "lotes, amenidades y calles",
        "insumos": "tree_coverage (lote, amenidad, right_of_way) como posible proxy",
        "notas": "NDVI de los paquetes de trabajo. Meta 0-0.3 por juicio: confirmar.",
    },
    "parks": {
        "llave": "distance_m_public_space",
        "familia": "population_access",
        "estado": "existe con diferencias",
        "diferencias": "Carl mide al nodo más cercano de la red peatonal; Reimagina "
        "desde las entradas del lote. Parques = amenidad park (sin umbral de área).",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} de categoría park"),
        "insumos": "poi_catalog public_space: amenity park; cobertura 300 m",
    },
    "lpugs": {
        "llave": "share_with_access_lpugs",
        "familia": "population_access",
        "estado": "existe con diferencias",
        "diferencias": "Carl usa el puntaje de GHSCI (Earth Engine): espacio público "
        "abierto de 1 ha o más con NDVI medio anual >= 0.2. En Reimagina, cobertura "
        "arbórea del lote del parque >= 15% en lugar de NDVI.",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} park de 1 ha o más"),
        "insumos": "poi_catalog lpugs: park con area_m2 >= 10000 y "
        "tree_coverage >= 15; cobertura 500 m",
    },
    "major_roads": {
        "estado": "falta",
        "tipo": "recalculo",
        "intervenciones": f"{NETWORK}, según su clase vial",
        "insumos": "red vial (highway de OSM) a 300 m",
        "notas": "Se puede calcular de nuestra red. Meta 0-4 km por juicio: confirmar.",
    },
    "walkability": {
        "llave": "net_residential_density; commercial_land_share; land_use_mix; "
        "intersection_density",
        "familia": "land_use; streets",
        "estado": "existe con diferencias",
        "diferencias": "Tenemos los componentes, no el índice: Carl suma z-scores "
        "(relativo a la ciudad) y lo atenúa por confort térmico. Falta la "
        "redefinición absoluta que propone Carl.",
        "tipo": "recalculo",
        "intervenciones": "lotes (uso de suelo, niveles, vivienda); " + NETWORK,
        "insumos": "componentes en land_use y streets",
        "notas": "Pendiente: definición absoluta acordada con Carl.",
    },
    "block_size": {
        "estado": "falta",
        "tipo": "recalculo",
        "intervenciones": "agregar, editar o borrar manzanas (geometría)",
        "insumos": "geometría de la manzana",
        "notas": "Fácil de calcular del perímetro. Meta 400 m-2 km por juicio: "
        "confirmar.",
    },
    "police_2km": {
        "llave": "distance_m_police_station",
        "familia": "population_access",
        "estado": "sin datos",
        "diferencias": "Carl usa distancia en línea recta; Reimagina por la red. "
        "Faltan las estaciones (IMIP) en la base.",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} de categoría police_station"),
        "insumos": "poi_catalog police_station: amenity police_station; 2 km",
    },
    "fire_3km": {
        "llave": "distance_m_fire_station",
        "familia": "population_access",
        "estado": "sin datos",
        "diferencias": "Carl usa distancia en línea recta; Reimagina por la red. "
        "Faltan las estaciones (IMIP) en la base.",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} de categoría fire_station"),
        "insumos": "poi_catalog fire_station: amenity fire_station; 3 km",
    },
    "cycle_low_stress_food": {
        "estado": "falta",
        "tipo": "recalculo",
        "intervenciones": "carriles de bici (bandas de right_of_way); "
        + destinations(f"{ESTABLISHMENT} de alimentos"),
        "insumos": "clasificación de estrés vial (LTS) de la red; fresh_food y "
        "convenience_store",
        "notas": "Requiere clasificar la red por nivel de estrés para ciclistas.",
    },
    "public_transport": {
        "llave": "distance_m_transit_stop",
        "familia": "population_access",
        "estado": "sin datos",
        "diferencias": "El tipo transit_stop está inactivo en poi_catalog: faltan "
        "las paradas de IMIP/CFC.",
        "tipo": "recalculo",
        "intervenciones": destinations("paradas (bus_stop, station)"),
        "insumos": "poi_catalog transit_stop: bus_stop y station; 300 m",
    },
    "fresh_food": {
        "llave": "distance_m_fresh_food",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(
            f"{ESTABLISHMENT} supermarket, grocery, butcher, poultry, fishmonger, "
            "greengrocer, bakery, tortilleria"
        ),
        "insumos": "poi_catalog fresh_food; 300 m",
    },
    "div_fresh_food_500m": {
        "llave": "diversity_fresh_food",
        "familia": "diversity",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{ESTABLISHMENT} de alimentos"),
        "insumos": "DIVERSITY_SETS fresh_food: carne, verdura, granos, lácteos, "
        "súper, conveniencia, panadería/tortillería; 500 m",
    },
    "convenience": {
        "llave": "distance_m_convenience_store",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{ESTABLISHMENT} convenience_store"),
        "insumos": "poi_catalog convenience_store; 300 m",
    },
    "petrol_250m": {
        "llave": "distance_m_petrol_station",
        "familia": "population_access",
        "estado": "existe",
        "diferencias": "Carl lee la proporción a 250 m o más; Reimagina la obtiene "
        "de la distancia con steps [[250, 0]], beyond 1.",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{ESTABLISHMENT} petrol_station"),
        "insumos": "poi_catalog petrol_station; 250 m",
    },
    "primary_school": {
        "llave": "distance_m_primary_education",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} primary_education"),
        "insumos": "poi_catalog primary_education; 300 m",
    },
    "div_education_500m": {
        "llave": "diversity_education",
        "familia": "diversity",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} educativas"),
        "insumos": "DIVERSITY_SETS education: preescolar, primaria, secundaria, "
        "superior; 500 m",
    },
    "primary_healthcare": {
        "llave": "distance_m_health",
        "familia": "population_access",
        "estado": "existe con diferencias",
        "diferencias": "Reimagina cuenta también hospitales y farmacias; Carl solo "
        "atención primaria de DENUE.",
        "tipo": "recalculo",
        "intervenciones": destinations(
            f"{AMENITY} health_center, clinic, hospital o {ESTABLISHMENT} pharmacy"
        ),
        "insumos": "poi_catalog health; 300 m",
    },
    "div_health_500m": {
        "llave": "diversity_health",
        "familia": "diversity",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} de salud o farmacias"),
        "insumos": "DIVERSITY_SETS health; 500 m",
    },
    "care_support": {
        "llave": "distance_m_care",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(
            f"{AMENITY} preschool, special_education, daycare, community_food, "
            "residence"
        ),
        "insumos": "poi_catalog care; 300 m",
    },
    "div_care_500m": {
        "llave": "diversity_care",
        "familia": "diversity",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} de cuidados"),
        "insumos": "DIVERSITY_SETS care; 500 m",
    },
    "ccr_any": {
        "llave": "distance_m_community_culture_recreation",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(
            f"{AMENITY} cultural_center, library, museum, park, religious, sports, "
            f"community_center o {ESTABLISHMENT} sports"
        ),
        "insumos": "poi_catalog community_culture_recreation; 300 m",
    },
    "div_ccr_500m": {
        "llave": "diversity_community_culture_recreation",
        "familia": "diversity",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{AMENITY} comunitarias y culturales"),
        "insumos": "DIVERSITY_SETS community_culture_recreation; 500 m",
    },
    "manufacturing_1000m": {
        "llave": "population_with_access_manufacturing / population",
        "familia": "population_access",
        "estado": "existe",
        "tipo": "recalculo",
        "intervenciones": destinations(f"{ESTABLISHMENT} manufacturing"),
        "insumos": "poi_catalog manufacturing; 1000 m",
    },
    "job_diversity": {
        "llave": "diversity_jobs",
        "familia": "diversity",
        "estado": "existe con diferencias",
        "diferencias": "Carl usa la diversidad de sectores de la malla de 100 m "
        "(paquetes de trabajo); Reimagina la de establecimientos a 500 m.",
        "tipo": "recalculo",
        "intervenciones": destinations(ESTABLISHMENT),
        "insumos": "establecimientos por categoría a 500 m",
    },
}

# Indicadores de Reimagina fuera del índice: tipo e intervenciones por familia.
FAMILY = {
    "indicators": ("recalculo", "lotes (uso de suelo, niveles, vivienda, COS)"),
    "land_use": ("recalculo", "lotes (uso de suelo, niveles, vivienda)"),
    "streets": ("recalculo", "calles: bandas de right_of_way y alumbrado; " + NETWORK),
    "accessibility": ("recalculo", destinations("amenidades o establecimientos")),
    "population_access": ("recalculo", destinations("amenidades o establecimientos")),
    "diversity": ("recalculo", destinations("amenidades o establecimientos")),
}


def git_show(repo: Path, ref: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def es(value: object) -> str:
    return value.get("es", "") if isinstance(value, dict) else ""


def subdomains(entry: dict) -> str:
    sub = entry.get("subdomain")
    if not sub:
        return ""
    if "es" in sub:
        return "; ".join(f"{d}: {sub['es']}" for d in entry["domains"])
    return "; ".join(f"{d}: {es(v)}" for d, v in sub.items())


def number(value: object) -> str:
    if value in (None, ""):
        return ""
    return f"{float(value):.6g}"


def carl_rows(repo: Path, ref: str) -> list[dict]:
    config = yaml.safe_load(git_show(repo, ref, CONFIG))["composite_indices"]["uli"]
    parameters = yaml.safe_load(git_show(repo, ref, PARAMETERS))
    goalposts = {
        r["indicator"]: r
        for r in csv.DictReader(git_show(repo, ref, GOALPOSTS).splitlines())
    }
    effective = parameters["effective_weights"]
    by_variable = {r["variable"]: name for name, r in goalposts.items()}
    rows = []
    for entry in config["indicators"]:
        # blue_space no trae name en la configuración: sale de su variable.
        name = entry.get("name") or by_variable[entry["variable"]]
        goal = goalposts.get(name, {})
        params = parameters["indicators"].get(name, {})
        shares = (
            ast.literal_eval(goal["domains"])
            if goal.get("domains")
            else {d: 1 / len(entry["domains"]) for d in entry["domains"]}
        )
        ours = REIMAGINA.get(name, {})
        active = entry.get("active", True)
        rows.append(
            {
                "indicador": name,
                "en_uli": "si" if active else "inactivo",
                "etiqueta_es": es(entry.get("label")),
                "etiqueta_en": entry.get("label", {}).get("en", ""),
                "grupo_es": es(entry.get("group")),
                "dominios": "; ".join(f"{d}: {s:.3g}" for d, s in shares.items()),
                "subdominios_es": subdomains(entry),
                "enfoque": entry.get("lens", ""),
                "variable_carl": entry["variable"],
                "polaridad": entry.get("polarity", "positive"),
                "transformacion": (
                    yaml.safe_dump(entry["transform"], default_flow_style=True).strip()
                    if entry.get("transform")
                    else ""
                ),
                "meta_min": number(entry["goalposts"]["min"]),
                "meta_max": number(entry["goalposts"]["max"]),
                "base_meta": goal.get("basis", ""),
                "justificacion_meta": goal.get("rationale", ""),
                "observado_min": number(params.get("inf", goal.get("observed_inf"))),
                "observado_max": number(params.get("sup", goal.get("observed_sup"))),
                "media_region": number(goal.get("study_region_mean")),
                "peso": number(params.get("weight", 1.0 if active else None)),
                "peso_efectivo": number(effective.get(name)),
                "llave_reimagina": ours.get("llave", ""),
                "familia_reimagina": ours.get("familia", ""),
                "estado_reimagina": ours.get("estado", "falta"),
                "diferencias": ours.get("diferencias", ""),
                "tipo": ours.get("tipo", ""),
                "intervenciones": ours.get("intervenciones", ""),
                "insumos_reimagina": ours.get("insumos", ""),
                "fuente_carl": " | ".join(entry.get("sources", [])),
                "notas": ours.get("notas", ""),
            }
        )
    plain = config["variants"]["options"]["plain"]
    rows.append(
        {
            "indicador": "walkability_plain",
            "en_uli": "variante",
            "etiqueta_es": es(plain["label"]),
            "etiqueta_en": plain["label"]["en"],
            "variable_carl": plain["variable"],
            "polaridad": "positive",
            "meta_min": number(plain["goalposts"]["min"]),
            "meta_max": number(plain["goalposts"]["max"]),
            "base_meta": "relative in construction",
            "estado_reimagina": "existe con diferencias",
            "llave_reimagina": REIMAGINA["walkability"]["llave"],
            "familia_reimagina": REIMAGINA["walkability"]["familia"],
            "tipo": "recalculo",
            "intervenciones": REIMAGINA["walkability"]["intervenciones"],
            "notas": "Reemplaza a walkability y activa thermal_comfort.",
        }
    )
    return rows


def used_keys(rows: list[dict]) -> set[str]:
    keys = set()
    for row in rows:
        for part in row["llave_reimagina"].replace("/", ";").split(";"):
            keys.add(part.strip())
    return keys - {"population"}  # solo divide en manufacturing_1000m


def reimagina_rows(used: set[str]) -> list[dict]:
    rows = []
    for key, (name, unit, _value_type, job_code) in INDICATORS.items():
        if key in used:
            continue
        tipo, intervenciones = FAMILY[job_code]
        rows.append(
            {
                "indicador": key,
                "en_uli": "no",
                "etiqueta_es": name + (f" ({unit})" if unit else ""),
                "llave_reimagina": key,
                "familia_reimagina": job_code,
                "estado_reimagina": "existe",
                "tipo": tipo,
                "intervenciones": intervenciones,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--carl", type=Path, required=True, help="clon del repo")
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    uli = carl_rows(args.carl.expanduser(), args.ref)
    rows = uli + reimagina_rows(used_keys(uli))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: con BOM, para que Excel lea los acentos.
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({c: row.get(c, "") for c in COLUMNS} for row in rows)
    print(f"{len(uli)} del ULI y {len(rows) - len(uli)} de Reimagina -> {args.out}")


if __name__ == "__main__":
    main()
