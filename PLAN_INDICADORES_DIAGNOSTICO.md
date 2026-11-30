# Plan: indicadores de diagnóstico para Mexicali

Fecha: 2026-11-25 · Estado: script de carga listo (paso 1); API y frontend pendientes.

## Objetivo

Cargar los indicadores del gpkg `final_indicators` (capa `manzanas`) a la base de datos como
indicadores de **diagnóstico** de las manzanas de **Mexicali plan maestro** y **Mexicali
actualizado**, y mostrarlos en la
pestaña "diagnóstico" del panel de indicadores del frontend, que hoy solo muestra
"no hay indicadores".

## Resumen

- **No hacen falta endpoints nuevos ni cambios de esquema.** El modelo ya contempla los indicadores
  de diagnóstico: `indicator_catalog.scope` admite `diagnostic`, los valores van en
  `element_state_indicator_value` y la generación de escenarios hace *merge*, así que no los borra.
- **El gpkg no trae ninguna clave** (ni CVEGEO ni id), así que el empate con los bloques de la DB es
  por geometría. Probado en local: 14,083 de 14,252 manzanas (98.8 %) empatan con un bloque, la
  mayoría con IoU ≥ 0.9.
- **Lo que falta:** un script de carga (este repo), un ajuste chico en el backend (herencia
  manzana → lote) y la pestaña en el frontend.

## Insumo: `final_indicators.gpkg`

Capa `manzanas`: 14,252 polígonos en EPSG:6366 (Mexico ITRF2008 / UTM 11N), 17 columnas `Real` sin
nulos:

| Columna | Rango observado / nota |
|---|---|
| `ndvi` | −0.03 a 0.61 |
| `tree_canopy_pct` | 0 a 61 % |
| `avg_walk_dist_park_m` | m |
| `park_access_300m_pct` | 0 a 100 % |
| `major_road_length_300m` | m |
| `pop_affected_flood` | hab |
| `flood_area_m2` | m² |
| `block_perimeter_m` | m |
| `residential_area_ha` / `_m2` / `_km2` | la misma área en tres unidades |
| `commercial_area_ha` / `_m2` / `_km2` | la misma área en tres unidades |
| `land_use_entropy` | 0 a 1 |
| `economic_sector_diversity` | conteo / índice |
| `protected_cycling_street_pct` | 0 a 100 % |

El archivo también trae las capas `agebs` (436), `grid` (22,406), `condesa_lotes` (14,989) y
`condesa_fraccionamientos` (40), con las mismas columnas. Este plan usa solo `manzanas`.

## Prueba de empate (DB local)

Bloques del baseline comparados con las manzanas del gpkg (las dos capas en EPSG:6366), con el
dry-run de `scripts/load_diagnostic_indicators.py`:

| Proyecto (baseline) | Bloques DB | Bloques empatados (≥ 50 %) | IoU ≥ 0.9 | Manzanas gpkg usadas | Manzanas repartidas | Valores | Forks |
|---|---|---|---|---|---|---|---|
| **Mexicali plan maestro** (`b0c4b425-ffdf-483d-ae1c-a672e433190d`) | 19,590 | 14,170 (72 %) | 13,311 | 14,076 / 14,252 | 60 | 184,210 | PM Test |
| **Mexicali actualizado** (`281d2c4c-cbe7-4ff9-bd6b-93c3523f0ef6`) | 19,161 | 14,145 (74 %) | 13,317 | 14,068 / 14,252 | 42 | 183,885 | Plan maestro, Paradas Autob |
| Mexicali plan maestro v2 (`1f8905f9…`, ya cargado en local) | 19,547 | 14,178 (73 %) | 13,464 | 14,083 / 14,252 | 60 | 184,314 | — |

- Los bloques sin empate quedan casi todos fuera de la zona de las AGEB del gpkg (plan maestro y
  periferia): en v2, 5,315 de 5,341. Ahí el diagnóstico queda vacío, y es lo esperado.
- Las sumas de población y áreas conservan ~98 % del total del gpkg; lo que falta son las
  manzanas que no empatan.
- **Forks de Mexicali actualizado:** en "Plan maestro", 105 manzanas editadas del baseline heredan
  el diagnóstico del baseline (45 de ellas borradas en el fork) y 494 manzanas nuevas quedan sin
  diagnóstico, que es lo esperado. "Paradas Autob" no toca manzanas. No hay que escribir nada en
  los forks.
- En una prueba anterior, "Mexicali actualizado" parecía tener solo 3 bloques porque se contaron
  por `origin_scenario_id`; en `element_state` tiene 19,161.

## Decisiones pendientes

1. **Proyectos destino:** Mexicali plan maestro y Mexicali actualizado. Ya están cargados en la DB
   local (2026-11-25); la carga de prueba de v2 se borró (el catálogo se quedó). Falta cargarlos
   en línea.
2. **Columnas que entran:** propuesta: las 17 menos las duplicadas de área (quedarse con `_ha`),
   o sea 13 indicadores.
3. **Nombres y unidades en español** para el catálogo y las tarjetas (tabla abajo, a revisar).
4. **Estadística por indicador** en el panel: promedio simple por manzana, salvo los que deben
   sumarse (`pop_affected_flood`, `flood_area_m2`, áreas residencial y comercial).
5. **¿Se cargan también las AGEB** como elementos `ageb`? Fuera de alcance por ahora.

### Catálogo propuesto

Prefijo `diag_` para no chocar con keys existentes. El endpoint de agregados agrupa solo por key,
sin ver el tipo de elemento, y `ndvi` ya se usa como atributo en los criterios de POI.

| Key | Nombre | Unidad | Agregado | Mejor |
|---|---|---|---|---|
| `diag_ndvi` | NDVI (vegetación) | — | avg | más alto |
| `diag_tree_canopy_pct` | Cobertura arbórea | % | avg | más alto |
| `diag_avg_walk_dist_park_m` | Distancia caminando a parque | m | avg | más bajo |
| `diag_park_access_300m_pct` | Acceso a parque a 300 m | % | avg | más alto |
| `diag_major_road_length_300m` | Vialidades primarias a 300 m | m | avg | neutral |
| `diag_pop_affected_flood` | Población en zona inundable | hab | sum | más bajo |
| `diag_flood_area_m2` | Área inundable | m² | sum | más bajo |
| `diag_block_perimeter_m` | Perímetro de manzana | m | avg | neutral |
| `diag_residential_area_ha` | Área residencial | ha | sum | neutral |
| `diag_commercial_area_ha` | Área comercial | ha | sum | neutral |
| `diag_land_use_entropy` | Mezcla de usos de suelo | — | avg | más alto |
| `diag_economic_sector_diversity` | Diversidad de sectores económicos | — | avg | más alto |
| `diag_protected_cycling_street_pct` | Calles con ciclovía protegida | % | avg | más alto |

## Pasos

### 1. Script de carga (`reimagina_test_port`) — hecho, sin commit

Nuevo `scripts/load_diagnostic_indicators.py` (con la lógica en
`src/reimagina_test_port/ingestion/diagnostic.py` y pruebas en `tests/test_diagnostic.py`), con
el patrón de `load_transit_stops.py`. Se corre una vez por baseline:

```bash
uv run python scripts/load_diagnostic_indicators.py b0c4b425-ffdf-483d-ae1c-a672e433190d --gpkg final_indicators.gpkg --apply
uv run python scripts/load_diagnostic_indicators.py 281d2c4c-cbe7-4ff9-bd6b-93c3523f0ef6 --gpkg final_indicators.gpkg --apply
```

Pasos que sigue:

1. Leer la capa `manzanas` del gpkg y quedarse con las columnas elegidas.
2. Leer los bloques del baseline del proyecto (`element_state` del escenario raíz, `type = block`)
   y reproyectarlos a EPSG:6366.
3. Empatar por geometría: a cada bloque le toca la manzana que más se le traslapa; se acepta si
   cubre ≥ 50 % del área del bloque. Reportar los bloques sin empate y las manzanas usadas por
   más de un bloque.
4. Registrar en `indicator_catalog` las keys que falten (`element_type = block`,
   `scope = diagnostic`, `job_code = 'diagnostic'`), reutilizando el upsert de
   `ingestion/catalogs.py`.
5. Hacer upsert de los valores en `element_state_indicator_value` **solo en el escenario baseline**
   (`job_run_id = NULL`, `computed_at = now()`). Los forks los heredan porque `effective_values`
   busca en el baseline cuando el escenario no tiene el valor.
6. Opciones: `--project`, `--gpkg`, `--dry-run` (solo reporta el empate), `--min-coverage`.
   Debe poder correrse otra vez sin duplicar nada (upsert por PK).

Verificación: conteos por key, comparación de los min/max contra el gpkg, y unos cuantos bloques
revisados a mano en el mapa.

### 2. Backend (`reimagina_urbano_api`)

- **Pospuesto (2026-11-25): por ahora el diagnóstico no se pinta en modo lote.** Los valores viven
  solo en manzanas; en modo lote el mapa no colorea nada con una métrica `diag_*`. Si después se
  quiere, el cambio es que `INHERITED_JOB_CODE = "accessibility"` en
  `src/modules/element_state_indicator_value/repository.py` pase a ser un conjunto
  `{"accessibility", "diagnostic"}`, ajustando `_is_inherited` y `get_effective_maps`.
- Opcional: una migración de Alembic que siembre los renglones del catálogo, si se prefiere que
  el catálogo viva en el API y no solo en el script.
- Sin endpoints nuevos: `/indicators/aggregate` y `/elements/indicator` ya trabajan con cualquier
  key.

### 3. Frontend (`reimagina_urbano_web`) — hecho, sin commit

Implementado así (2026-11-25):

- `src/lib/cardMetrics.ts`: `DIAGNOSTIC_METRICS` (key + estadística) y `buildDiagnostics`, que
  omite los nulos para que un proyecto sin diagnóstico muestre el estado vacío y no tarjetas en 0.
- `useScenarioAggregate.ts`: las keys `diag_*` van en la misma petición a `/aggregate` (+~0.3 s).
- `ConnectedIndicatorsPanel.tsx`: `DIAGNOSTIC_DEFS` (títulos, fuente, unidades) con ids
  `diagnostico-<key>`; el clic pinta el mapa. En modo lote se muestra el aviso "el diagnóstico es
  por manzana: cambia a manzanas para verlo en el mapa".
- `IndicatorsPanel.tsx`: props `diagnostics` y `diagnosticsNote`; la pestaña lista las tarjetas,
  entra en el buscador, y seleccionar una tarjeta mantiene la pestaña abierta.
- `MetricCard.tsx`: prop `compareRow={false}` para no reservar la fila "comparado" en el
  diagnóstico, que nunca se compara.

- Capas por indicador (`DIAGNOSTIC_LAYERS` en `src/lib/indicatorPlaceCategories.ts`): al
  seleccionar un indicador de diagnóstico el mapa muestra solo los puntos que lo explican.
  Vegetación y parques → árboles + parques (amenidad `park` e íconos `public_space`); área
  comercial y diversidad económica → establecimientos; mezcla de usos → amenidades y
  establecimientos; inundación, área residencial, vialidades, ciclovías y perímetro → sin puntos
  (quedan calles, paradas y la coropleta). Lo leen `placeCategoriesForMetrics`,
  `showTreesForMetrics` y `autoPoiTypes`. Pendiente de probar en el navegador.

Probado en el navegador: Mexicali actualizado (tarjetas, mapa por manzana, aviso en modo lote,
búsqueda) y v2 (estado vacío).

Plan original:

1. `src/lib/cardMetrics.ts`: agregar las keys `diag_*` a lo que se pide a `/aggregate`, con su
   estadística (sum/avg). Mejor como una lista aparte, `DIAGNOSTIC_METRICS`.
2. `src/components/Indicators/ConnectedIndicatorsPanel.tsx`: definiciones `DIAGNOSTIC_DEFS`
   (mismo formato que `METRIC_DEFS`, con ids `diagnostico-<key>`), `parseSelection` y
   `onSelectMetric` para que el clic pinte la capa.
3. `src/ui/organisms/IndicatorsPanel/IndicatorsPanel.tsx`: un prop `diagnostics`; en la pestaña
   `diagnostico`, mostrar los mismos renglones que "otros indicadores" y dejar el `EmptyState`
   solo cuando no haya valores. Al seleccionar uno, que se abra la pestaña "diagnóstico", y que
   el buscador también busque ahí.
4. En modo comparación, el diagnóstico es igual en todos los escenarios, así que se pueden ocultar
   los deltas en esa pestaña.
5. Modo lote: como el diagnóstico solo existe por manzana, al seleccionar una métrica `diag_*`
   con `selectableType = 'lot'` el mapa queda sin color. Por decidir: mostrar un aviso
   ("disponible solo por manzana") o cambiar a modo manzana al seleccionarla
   (`viewMode.selectableType`, ver `src/components/Layers/Layers.tsx`). Las tarjetas del panel
   no se ven afectadas: `/aggregate` no depende del modo.

### 4. Documentación

- `reimagina_urbano_api/docs/subsystems/domain/indicators.md`: listar los indicadores de
  diagnóstico de Mexicali y su origen (gpkg `final_indicators`).
- Este repo: anotar en `docs/usage.md` cómo correr el script.

## Esfuerzo estimado

| Parte | Estimado |
|---|---|
| Script de carga con dry-run y verificación | ~1 día |
| Herencia manzana → lote en el backend | < 1 hora (+ prueba) |
| Pestaña de diagnóstico en el frontend | 0.5–1 día |
| Documentación | < 1 hora |

## Riesgos y notas

- **Cobertura parcial:** los bloques fuera del área del gpkg (plan maestro y periferia) quedan sin
  diagnóstico. En el panel, el promedio solo cuenta las manzanas que tienen valor.
- **Promedios no ponderados:** los porcentajes se promedian por manzana, no por área ni por
  población. Si se quiere ponderar, hace falta otra estadística en `/aggregate`.
- **Bloques nuevos en forks:** los que se crean en un escenario no tienen diagnóstico. Es lo
  esperado, porque el diagnóstico describe el territorio actual.
- **Forks existentes:** este plan no reemplaza el baseline, solo le agrega valores, así que no
  choca con la restricción de no poder reemplazar la base mientras haya forks.
- **Producción:** correr primero en local, revisar, y luego contra la base en línea con
  `--dry-run` antes de escribir.
