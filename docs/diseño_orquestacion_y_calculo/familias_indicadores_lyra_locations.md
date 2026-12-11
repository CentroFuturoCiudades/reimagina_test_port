# Familias de indicadores y lo que requerirían en Lyra locations

Base: `origin/dev` (con Lyra, PR #71), familias registradas en `src/reimagina_test_port/plugin.py`.
Referencia del modelo de Lyra: artifact "Lyra Locations Explained"
(https://claude.ai/artifact/XzzKiVLm1zAA1fdsFx7Ecd).

## Familias actuales

| Familia | Qué calcula | Locations / providers que leería | Operation que necesita |
|---|---|---|---|
| **built_form** | COS, CUS, niveles, m² construidos, viviendas y población por lote y por manzana | **lots**, **blocks** | manzana → sus lotes (`parent_id`) |
| **land_use** | densidad residencial neta, proporción comercial, mezcla de usos (entropía) por manzana | **lots**, **blocks**, más la salida de built_form | manzana → sus lotes |
| **accessibility** | tiempo de viaje a los 5 destinos más cercanos por tipo, hasta 10 km por red | **lots**, **blocks**, **pois** (amenidades y establecimientos con su tipo de `poi_catalog`), **road_network** (nodos y aristas) | lote o manzana → POIs cercanos por tipo; usa la red completa (`granularity="full"`) |
| **population_access** | `distance_m_*`, `population_with_access_*`, `share_with_access_*` y la diversidad de POIs | **lots** (población y entradas), **blocks**, **pois**, **road_network**; además las distancias de cobertura de `poi_catalog` como parámetro | lote → POIs dentro de la cobertura de cada tipo; usa la red completa (`full`) |
| **streets** | cobertura de banquetas, alumbrado y ciclovías protegidas a 500 m; densidad de intersecciones en un círculo de 1 km | **streets** (right_of_way con sus bandas y `tree_coverage`), **road_network**, **blocks** | manzana → tramos de calle a 500 m; manzana → nodo de red más cercano |
| **composites** | índice por dominio y total | ninguno: lee las salidas de las otras familias | ninguna; queda como metric normal |

accessibility y population_access no dependen una de la otra: cada una arma su propio ruteo
sobre la misma red. population_access es una cadena de tres nodos (`reimagina_lot_entries` →
`reimagina_nearest_poi_distance` → `reimagina_population_access`) y toma la población de
built_form.

## Providers

En total serían 6 providers:

- `lots`
- `blocks`
- `pois`
- `road_network_nodes`
- `road_network_edges`
- `streets`

Los POIs salen de dos catálogos de Postgres, `amenity` y `establishment`, y su tipo depende de
las reglas de `poi_catalog`. Hay que decidir si el provider guarda el tipo ya resuelto o si se
resuelve en el selector.

## Lo que más pesa

- **Lotes y manzanas en interventions distintas.** Lyra no propaga cambios entre catálogos: si
  una intervención cambia un lote, la manzana no se entera sola. Hay que mandar las dos
  interventions o calcular la manzana desde sus lotes con la operation.
- **Accesibilidad y acceso de población no ahorran nada con el cache.** Usan la red completa, así
  que con cualquier cambio en POIs o calles se recalculan para todas las manzanas seleccionadas. El
  cache solo ahorra cuando una intervención no toca ni POIs ni red.
- **Calles tendría que separarse en dos.** Un provider para la geometría de calle (right_of_way) y
  otro para la red de ruteo, porque hoy los dos salen de `scenario_rights_of_way` y
  `road_network`.
