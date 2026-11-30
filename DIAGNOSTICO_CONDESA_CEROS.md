# Indicadores de diagnóstico en Condesa: ceros y manzanas sin empate

Fecha: 2026-11-25 · Proyecto: Mexicali actualizado (baseline) · Zona: AOI "Condesa" (1,043 ha)

En el mapa, una manzana se ve gris por una de dos razones:

- **Valor 0:** la manzana empató con una del gpkg `final_indicators` (capa `manzanas`) y esa manzana trae 0 en el
  indicador. Es un dato del gpkg, no un error de carga.
- **Sin empate:** ninguna manzana del gpkg cubre al menos el 50 % de la manzana de la plataforma, así que no tiene
  valor. Es la misma cantidad para todos los indicadores, porque el empate se hace una vez por manzana.

## Tabla

399 manzanas de la plataforma tocan la AOI de Condesa: 316 empataron y 83 no.

| Indicador | Key | Unidad | Con valor > 0 | Con valor 0 | Con valor < 0 | Sin empate | Grises (0 + sin empate) |
|---|---|---|---:|---:|---:|---:|---:|
| NDVI (vegetación) | `diag_ndvi` | — | 314 | 0 | 2 | 83 | 83 |
| Cobertura arbórea | `diag_tree_canopy_pct` | % | 75 | 241 | 0 | 83 | 324 |
| Distancia caminando a parque | `diag_avg_walk_dist_park_m` | m | 56 | 260 | 0 | 83 | 343 |
| Acceso a parque a 300 m | `diag_park_access_300m_pct` | % | 45 | 271 | 0 | 83 | 354 |
| Vialidades primarias a 300 m | `diag_major_road_length_300m` | m | 181 | 135 | 0 | 83 | 218 |
| Población en zona inundable | `diag_pop_affected_flood` | hab | 23 | 293 | 0 | 83 | 376 |
| Área inundable | `diag_flood_area_m2` | m² | 29 | 287 | 0 | 83 | 370 |
| Perímetro de manzana | `diag_block_perimeter_m` | m | 316 | 0 | 0 | 83 | 83 |
| Área residencial | `diag_residential_area_ha` | ha | 249 | 67 | 0 | 83 | 150 |
| Área comercial | `diag_commercial_area_ha` | ha | 27 | 289 | 0 | 83 | 372 |
| Mezcla de usos de suelo | `diag_land_use_entropy` | — | 80 | 236 | 0 | 83 | 319 |
| Diversidad de sectores económicos | `diag_economic_sector_diversity` | — | 8 | 308 | 0 | 83 | 391 |
| Calles con ciclovía protegida | `diag_protected_cycling_street_pct` | % | 0 | 316 | 0 | 83 | 399 |

La columna "Grises" supone la regla actual del mapa, que pinta en gris todo valor ≤ 0. Por eso las 2 manzanas con NDVI
negativo también se verían grises; la tabla no las suma.

## Las 83 manzanas sin empate

| Caso | Manzanas |
|---|---:|
| No tocan ninguna manzana del gpkg | 68 |
| Se traslapan, pero ninguna manzana del gpkg las cubre al 50 % | 15 |
| ↳ de ésas, varias manzanas del gpkg juntas sí pasan del 50 % | 8 |

Casi todas están en los fraccionamientos de Condesa: de las 83, 53 quedan cubiertas al menos en 50 % por la capa
`condesa_fraccionamientos` del mismo gpkg y 65 por `condesa_lotes`. La capa `manzanas` no las incluye.

## Para revisar con quien generó el gpkg

- **Distancia caminando a parque = 0 en 260 manzanas.** Una distancia de 0 m solo tiene sentido si la manzana es o
  contiene un parque. Conviene confirmar si 0 significa "sin parque alcanzable" o "no se calculó".
- **Calles con ciclovía protegida = 0 en las 316 manzanas empatadas.** Puede ser real en Condesa, pero vale confirmarlo.
- **Cobertura arbórea = 0 en 241 manzanas.** En toda la ciudad, 243 manzanas del gpkg tienen cobertura 0 con NDVI mayor
  a 0.15, lo que sugiere que en algunas el raster de copas no detectó árboles.

## Cómo se validó

- **Fuente:** valores leídos de la DB local de Reimagina (`element_state_indicator_value`, baseline de Mexicali
  actualizado). La carga en línea es la misma: mismas manzanas, 14,145 empatadas y 183,885 valores.
- **Comparación independiente:** contra el gpkg, calculando los traslapes directo de las geometrías, sin usar el código
  de empate.
  - Los 13 indicadores coinciden en las 14,145 manzanas con valor (0 diferencias).
  - Las 241 manzanas de Condesa con cobertura arbórea 0 tienen 0 en su manzana del gpkg.
  - Ninguna de ellas toca manzanas del gpkg que, promediadas por área, lleguen a 1 % de cobertura.
