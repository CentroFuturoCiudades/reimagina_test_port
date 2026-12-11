# Plan: recálculo selectivo y paralelo de indicadores

27 nov 2026 · Liz · actualizado 4 dic 2026

Al guardar un escenario, la API recalcula solo los grupos de indicadores afectados y los lanza en Lyra como jobs separados, en paralelo cuando no dependen entre sí. Las distancias por red se reusan cuando su geometría, red y POIs no cambiaron. Se mantiene lo del plan del 10 de noviembre: sin perder guardados y sin que un resultado viejo pise uno nuevo. Ahora también importa el tiempo de cálculo. No requiere cambios en el web.

Reescribe "Plan: recálculo selectivo de indicadores" (10 nov) e incorpora las ideas de la propuesta r-evo de Rossano Schifanella que encajan con Lyra.

## Decisiones

| Tema | Decisión | Origen |
| --- | --- | --- |
| Objetivo | Recalcular solo lo afectado, correr en paralelo lo independiente, no perder guardados, no pisar resultados | Plan 10 nov + velocidad |
| Unidad de ejecución | Un job de Lyra por grupo, usando las métricas `reimagina_scenario_<grupo>` que ya existen. Deja de usarse un solo `reimagina_scenario_write` por escenario | Rossano (unidad por indicador), adaptado a grupos |
| Insumos entre grupos | Cada grupo lee de la base los valores ya guardados de los grupos de los que depende, en vez de recalcularlos dentro de su grafo | Rossano: un prerequisito fuera del plan cuenta como ya calculado |
| Despacho | Un grupo se lanza en cuanto terminan sus prerequisitos, sin esperar a que termine todo un nivel | Rossano: despacho por dependencias listas |
| Distancias por red | Las búsquedas sobre la red (lote → destino más cercano y manzana → sus 5 destinos más cercanos de accesibilidad) se guardan con una huella de sus entradas: red, geometría y POIs. Si la huella no cambió, se reusan; un fork reusa las del baseline | Rossano: materialización con versión de entradas |
| Cambios que no son intervenciones | Cada run guarda una huella de las entradas globales (catálogos, `poi_catalog`, calibración, red, baseline, plugin). Si cambia, el escenario queda pendiente | Rossano: frescura por versiones |
| Dónde se declaran las dependencias | `indicator_input` e `indicator_catalog.job_code` (grupo que produce cada llave). Los escribe el plugin con upsert, no una migración de la API | Rossano: la spec vive junto al cálculo |
| Pendientes | Columna `intervention.job_run_id`: vacía = pendiente | Plan 10 nov |
| Runs por escenario | Uno a la vez, garantizado por un índice único. Lo que llega mientras corre lo toma el siguiente | Plan 10 nov |
| Protección de escritura | El writer verifica que su run siga siendo el vigente del escenario antes de escribir | Plan 10 nov |
| Web | Sin cambios obligatorios: sigue leyendo `scenarios.job_status`. Se quita el 409 | Restricción |
| Acotar por elemento | Posible para accesibilidad con cambios en el modelo (paso 3.6), pero de **baja prioridad**: se hace solo si la fase 0 muestra que reduce al menos 50 % el tiempo del grupo | Revisión 4 dic |
| Red por escenario | **Dentro de alcance:** las calles se van a poder editar. Si cambia la geometría o la conectividad de una calle, se construye la red del fork a partir de la del proyecto (paso 3.5). Si solo cambian atributos de banda o alumbrado, la red no se toca | Equipo, 4 dic |
| No se adopta de Rossano | DBOS, worker propio, dedupe por identidad del run y progreso por SSE. Lyra no tiene cancelación remota, así que tampoco se implementa cancelación | — |

## Cómo corre hoy un job

Hoy cada guardado recalcula todo el escenario en un solo job, en serie. Ahí están los dos límites a quitar: no hay selección y no hay paralelismo.

- **Disparo:** la API manda `reimagina_scenario_write` (`src/modules/jobs/service.py`), que depende de los siete grupos: built-form (`reimagina_scenario_indicators`), `land_use`, `streets`, `poi_diversity`, `population_access`, `accessibility` y `composites`.
- **Lyra en serie:** ejecuta todo el grafo de un job **en serie, en un solo worker**. Reusa tablas solo dentro de ese job: dos jobs no comparten nada, y uno nuevo vuelve a leer la red y a recalcular sus insumos. Un fallo detiene el job completo. No hay cancelación remota.
- **Workers:** una réplica de worker con la cola `interactive`; los jobs simultáneos los limita `interactive_concurrency` (`infra/modules/lyra`).
- **Grupos ya separados:** cada grupo ya existe como métrica propia que calcula y escribe (`reimagina_scenario_<grupo>`). Pero cada una recalcula toda su cadena dentro del grafo: lanzar solo `composites` recalcula casi todo lo demás.
- **Red sin caché:** hay dos búsquedas sobre la red que dependen solo de la geometría, la red y los POIs, y se recalculan en cada job: las distancias por lote (`reimagina_lot_entries`, `reimagina_nearest_poi_distance`) y los 5 destinos más cercanos por manzana dentro de `reimagina_accessibility`. Una edición de atributos (niveles, uso de suelo, COS) no cambia ninguna de las dos.
- **Red por proyecto:** `reimagina_road_network` lee el H5 de `projects.road_network_uri`, el mismo para todos los escenarios. Hoy, editar una calle (`right_of_way`) solo afecta al grupo `streets`, no a la red con la que se miden distancias.
- **Accesibilidad global:** `accessibility_<tipo>` es un puntaje de gravedad con competencia por destino (la capacidad del destino se reparte entre la población que lo alcanza), normalizado con min–max y luego percentil entre todas las manzanas. Cualquier cambio mueve el valor final de todas las manzanas.
- **Sin tiempos medidos:** no hay medición de cuánto tarda cada nodo, pero `common/nodes.py: timed` ya lo escribe en el log del job. La fase 0 lo mide.

### Qué cambió en los repos al 4 de diciembre

El plan sigue aplicando: `interventions/` y `jobs/` de la API no cambiaron desde el 21 de noviembre, y el plugin no tiene aún `indicators`, la protección de escritura ni dependencias declaradas. Lo que sí cambió ajusta los puntos de esta tabla.

| Cambio | Dónde | Efecto en el plan |
| --- | --- | --- |
| Caché en memoria del baseline (`src/shared/base_cache.py`, #125). Su versión es `scenarios.job_run_id` + `job_status` + `updated_at`, y no cachea mientras `job_status = running` | API, `origin/main` | El run debe dejar `scenarios.job_status = running` hasta que termine el último unit. Si cambiara por unit, el caché guardaría valores a medio escribir (paso 4.5) |
| Las cargas de baseline hechas fuera de la API no cambian esa versión; un TTL de 6 h la acota | API | La huella del baseline no puede ser solo su último run: las escrituras de baseline del plugin deben tocar `scenarios.updated_at` (paso 1.2). Eso arregla también el caché |
| Hilos dentro de los nodos: cobertura de calles, lectura del escenario y entradas de lotes (#70). El worker tiene 3 vCPU y Lyra corre un nodo a la vez | Plugin, `dev` | Ya usa los 3 vCPU en esos nodos. Correr grupos en paralelo solo rinde con más CPU o más réplicas de worker (paso 3.4) |
| `scripts/bench_nodes.py`: tiempo propio de cada nodo, memoria pico, ruta crítica y simulación con 2 y 3 nodos a la vez | Plugin, `dev` | La fase 0 ya tiene herramienta; falta correrla sobre un baseline y un fork y guardar el reporte |
| Lyra en staging y prod (#123, plugin #67): API, worker y Redis en una sola app con 1 réplica | API, `infra/` | El límite de paralelismo es el mismo en los tres ambientes |
| Categorías y reglas ULI en `poi_catalog`, `lpugs` con 15 % de copa, pesos ULI en `composite_config.yaml` | API y plugin | Ninguno dejó escenarios pendientes: es justo el caso que cubre la huella (paso 1.2) |
| Sin fusionar: calibración MPI (`feat/composites-mpi`) e indicadores de diagnóstico cargados desde un gpkg (`master-plan-seeding`) | Plugin, ramas | MPI sigue calculándose una vez en el baseline: no cambia nada. Los de diagnóstico no los calcula ningún grupo: sin `job_code`, el plan nunca los incluye |

## Paso 1. Registrar qué cambió

Un escenario queda pendiente por dos vías: una intervención sin run o un cambio en sus entradas globales. Hoy solo existe la primera, y ni siquiera registra borrados ni cambios de geometría.

### 1.1 Intervenciones completas (A2)

| Operación | Qué queda hoy en `intervention` | Qué falta |
| --- | --- | --- |
| add | Una fila con `operation` y los atributos en `attribute_delta` | Nada |
| edit | Una fila con `attribute_delta`; la geometría y el padre no se registran | Marcar el cambio de geometría o de padre, por ejemplo con la llave `geometry` en `attribute_delta` |
| delete | Nada: se borra el historial del elemento | Registrar el borrado en el padre que sobrevive (manzana o lote), con el tipo y los atributos del elemento borrado |

Cada intervención nace con `job_run_id` vacío, que la marca como pendiente.

### 1.2 Huella de entradas globales (A6)

Hay cambios que no pasan por `intervention`, y hoy nada los recalcula. Por ejemplo, activar `transit_stop` y `lpugs` en `poi_catalog` esta semana no dejó pendiente ningún escenario. Cada run guarda en `job_run.inputs` la versión de cada entrada global. Un barrido compara esa versión con la actual y deja pendiente lo que cambió.

| Entrada | Versión | Qué queda pendiente si cambia |
| --- | --- | --- |
| `poi_catalog` | Hash de cada tipo (`rule_criteria`, `params`, `status`) | Los tipos cambiados, en todos los escenarios del proyecto |
| `indicator_catalog` + `indicator_input` | Hash por llave | Los grupos de las llaves cambiadas |
| `composite_config.yaml` (árbol, pesos, transformaciones) | Hash del archivo, publicado por el plugin | `composites` |
| Calibración de compuestos | `content_hash` de su `scenario_file` | `composites` en los forks |
| Red del proyecto | Hash de `road_network_uri` y su archivo | Todo, en los escenarios sin red propia; los que tienen red propia la reconstruyen (paso 3.5) |
| Baseline | `scenarios.updated_at` del baseline. Toda escritura del baseline lo toca, incluidas las cargas del plugin (`baseline_write`, `baseline_append`) | Todo, en sus forks |
| Plugin | Versión del plugin que reporta Lyra | Todo (o nada, si se decide recalcular a mano) |

La red de un fork no necesita huella propia: cambia solo por sus intervenciones de calles, que ya quedan registradas.

Un cambio de baseline puede dejar pendientes muchos forks a la vez. El barrido los lanza respetando el límite de concurrencia (paso 4).

## Paso 2. El plan: qué grupos recalcular

Con todo lo pendiente, la API arma el plan: los grupos a lanzar, sus llaves y los tipos de destino. Si el plan queda vacío, no se lanza ningún job. El plan se arma desde los catálogos, así que agregar un indicador no requiere cambiar la API.

### 2.1 Qué es el plan

Ejemplo: alguien sube los niveles de un lote.

```json
{"groups": ["built_form", "land_use", "streets", "poi_diversity", "population_access", "accessibility", "composites"],
 "indicators": ["population", "num_housing_units", "population_with_access_food", "..."],
 "poi_types": []}
```

- `groups`: métricas de Lyra a lanzar. Se obtienen de las llaves mediante `indicator_catalog.job_code`.
- `indicators`: llaves que cambian. El writer escribe solo esas.
- `poi_types`: tipos de destino cuyas distancias por red hay que recalcular. `null` = todos; `[]` = ninguno, y entonces se reusan las guardadas.

En este ejemplo casi todos los grupos entran, porque la población alimenta a casi todo. La ganancia está en otra parte: las distancias no se recalculan (`poi_types: []`) y los grupos corren en paralelo. En el plan del 10 de noviembre, una edición de atributos daba `poi_types = null` porque las distancias no se guardaban.

### 2.2 Qué afecta cada cambio

| Cambio | Grupos | `poi_types` |
| --- | --- | --- |
| Un atributo que nada lee (p. ej. `commerce_type`) | Ninguno; no se lanza job | — |
| Un atributo de built-form (`num_levels`, `land_use`, `cos`) | built-form y lo que depende de la población, según `indicator_input` | `[]` |
| Crear, borrar o cambiar la categoría de un POI | `population_access`, `accessibility`, `poi_diversity` y `composites`, para los tipos que cumple o cumplía | Esos tipos |
| Crear, borrar o mover un lote | Todos | `null` |
| Un atributo de calle que no cambia el paso peatonal (bandas, ciclovía, alumbrado) | `streets` y `composites` | `[]` |
| Geometría o conectividad de una calle (crear, borrar, mover, cerrar al paso peatonal) | Red del escenario (paso 3.5) y después todos | `null` |
| Una regla de `poi_catalog` (huella) | Los mismos que un POI, en todo el proyecto | Los tipos cambiados |
| Baseline, red del proyecto o plugin (huella) | Todos | `null` |

### 2.3 Cómo se arma (A3)

Una función pura en la API, en un módulo nuevo y con tests:

1. **Entra:** las intervenciones pendientes, las diferencias de huella, `indicator_input`, `indicator_catalog` y `poi_catalog`.
2. **Insumos:** las llaves de `attribute_delta` son atributos de `attribute_catalog`. Crear, borrar o mover cuenta como `geometry` más todos los atributos del elemento.
3. **Tipos afectados:** los tipos cuya regla aplica al elemento y menciona una llave cambiada, o cuya regla cumple el elemento creado o borrado. Se pasa de más a propósito: recalcular de más no da resultados malos.
4. **Llaves:** consulta recursiva sobre `indicator_input` desde los insumos, siguiendo `input_indicator_id`. Las que dependen de `pois` entran si su `poi_type` está afectado.
5. **Grupos:** el `job_code` de cada llave, más los grupos que fallaron o se saltaron en el run anterior.
6. **`poi_types`:** si cambió la geometría de un lote o la red, `null`; si cambiaron POIs o reglas, sus tipos; si no, `[]`.

### 2.4 Dependencias completas y en un solo lugar (A1, P4)

El plan es tan bueno como `indicator_input`.

- **P4.** Test en el plugin: cambia cada atributo que leen los grupos y falla si `indicator_input` no declara la dependencia.
- **P5.** El plugin declara `indicator_input` y `indicator_catalog.job_code` de todas sus llaves y los escribe con upsert, marcando `deprecated` lo que ya no produce. Ya lo hace para los compuestos (`indicators/composites/catalog.py`).
- **A1.** Migración de la API, una sola vez: agrega `geometry` al enum `indicator_input_source`. Las dependencias dejan de ir en migraciones.
- **Huecos conocidos que P5 debe cubrir:** `lot.unit_size_m2` no declara `cos`, `num_levels` ni `area`, y `lot.num_housing_units` no declara `land_use`.

## Paso 3. Ejecutar en Lyra solo lo afectado y en paralelo

Cada grupo corre como un job independiente gracias a tres cambios en el plugin: lee sus insumos de la base, reusa las distancias por red y acepta el plan como parámetros. Así, built-form y las distancias corren a la vez, después cinco grupos en paralelo y al final los compuestos.

```mermaid
flowchart TD
  red["Red del escenario<br/><small>solo si se editaron calles</small>"]:::opt
  bf["Built-form<br/><small>atributos de lotes y manzanas</small>"]
  dist["Distancias por red<br/><small>se reusan si su huella no cambió</small>"]:::acc
  red -.-> dist
  bf --> lu[Uso de suelo] & st[Calles] & div[Diversidad] & pa[Población con acceso] & acc[Accesibilidad]
  dist --> div & pa
  lu & st & div & pa --> comp["Compuestos<br/><small>leen los grupos guardados en la base</small>"]
  classDef opt stroke-dasharray: 5 4
  classDef acc stroke-width:2px
```

Cada caja es un job de Lyra; un grupo se lanza en cuanto terminan los que apuntan a él. La caja punteada solo corre si cambió la geometría o la conectividad de calles.

Accesibilidad no alimenta a los compuestos; los otros cuatro grupos de la segunda etapa sí.

### 3.1 Leer insumos de la base (P6)

- Cada métrica `reimagina_scenario_<grupo>` deja de depender en el grafo de los grupos anteriores. Lee sus valores efectivos de `element_state_indicator_value`: la fila del fork si la tiene y, si no, la del baseline, como ya hace `scenario/source.py` con los atributos.
- Lo que un grupo lee ya lo escribió un unit anterior del mismo run, o es de un run anterior si ese grupo no estaba en el plan.
- Los valores internos que no se guardan, como `population_with_access` por lote, siguen calculándose dentro de su grupo.
- `reimagina_scenario_write` se conserva para corridas manuales y completas.

### 3.2 Distancias con huella (P7)

- Se guardan las dos búsquedas sobre la red que no dependen de la población: las distancias por lote (`reimagina_lot_entries`, `reimagina_nearest_poi_distance`) y, dentro de `reimagina_accessibility`, los 5 destinos más cercanos de cada manzana por tipo (sus distancias y su punto de red). Para esto último hay que separar en el nodo la búsqueda del cálculo del puntaje.
- Se guardan en el data lake, uno por tipo de destino, registrados en `scenario_file` (`kind = lot_distances`, `block_proximities`).
- `content_hash` = hash de la red del escenario, las geometrías y entradas de los lotes o manzanas y los POIs de ese tipo.
- Si ya existe un archivo con la misma huella, propio o del baseline, se lee en lugar de calcular. Solo se recalculan los tipos con huella nueva.
- Esto cubre la edición más común: cambiar atributos de lotes no toca la red, así que las búsquedas del baseline se reusan y lo que queda es aritmética sobre tablas.
- `poi_diversity` también busca sobre la red con las entradas de los lotes. Si la fase 0 muestra que pesa, se separa igual.

### 3.3 Parámetros y escritura (P1, P3)

- **P1:** cada métrica de grupo acepta `indicators` (escribe solo esas llaves; sin ellas, todas) y `poi_types` (`[]` = no calcular distancias nuevas). Si no queda ninguna llave por escribir, no abre transacción.
- **P3:** dentro de la transacción de escritura, el writer lee `scenarios.job_run_id` con `FOR SHARE`. Si no coincide con su run, aborta sin escribir. Sin `job_run_id` (corridas manuales), no revisa.

### 3.4 Límite del paralelismo

El worker de Lyra tiene 3 vCPU, y desde el PR #70 los nodos más pesados ya reparten su trabajo en 3 hilos. Correr varios grupos a la vez en ese mismo worker los haría competir por los mismos 3 vCPU. Por eso el paralelismo entre grupos solo rinde si crece la capacidad:

- **Worker más grande:** más vCPU y memoria en la app de Lyra, con `interactive_concurrency` igual al número de grupos simultáneos.
- **Worker aparte con réplicas:** separar el worker de la app de Lyra (hoy API, worker y Redis viven juntos con `min_replicas = max_replicas = 1`) y escalarlo por longitud de la cola.

Cada job lee la red por su cuenta, así que la memoria crece con los jobs simultáneos. La fase 0 (`bench_nodes.py`) dice cuánto ahorraría correr 2 o 3 nodos a la vez y con eso se elige. Aun sin más capacidad, saltarse grupos y reusar búsquedas de red ya reduce el tiempo.

### 3.5 Red por escenario (P8)

Las calles se van a poder editar, así que un fork puede tener una red peatonal distinta a la del proyecto.

- **Cuándo se construye:** solo si el plan trae un cambio de geometría o conectividad de calles (paso 2.2). Es un unit previo a todos los demás del run. Los cambios de bandas, ciclovía o alumbrado no tocan la red.
- **Cómo:** parte del H5 del proyecto y reemplaza las calles editadas dentro de su zona, cosiéndolas al resto. `reimagina_street_network` ya hace esto con `streets_uri`, así que se reusa esa lógica en lugar de reconstruir la red desde OpenStreetMap.
- **Dónde queda:** en el lake, registrada en `scenario_file` (`kind = road_network`) con su `content_hash`. `reimagina_road_network` lee primero la del escenario y, si no hay, la del proyecto.
- **Efecto en la huella:** la red del escenario cambia la huella de las búsquedas de red (3.2), así que se recalculan todos los tipos.
- **Antes de construirla:** definir qué atributos de `right_of_way` cambian el paso peatonal (pregunta abierta).

### 3.6 Acotar accesibilidad por elemento (baja prioridad)

Es posible, con cambios en el modelo, pero conviene solo si reduce al menos 50 % el tiempo del grupo, y es poco probable una vez que las búsquedas de red se reusan (3.2).

- **Por qué se puede:** el puntaje de una manzana suma, sobre sus 5 destinos más cercanos por tipo, la capacidad de cada destino repartida entre la población que lo alcanza. Si cambia la población de una manzana o un POI, solo cambia el reparto de los destinos que esa manzana o ese POI tocan. El puntaje crudo solo se mueve en las manzanas que comparten alguno de esos destinos.
- **Qué habría que cambiar:** guardar por destino la población que lo alcanza y por manzana su puntaje crudo. Con eso se recalculan solo los destinos tocados y las manzanas que los usan.
- **Qué no se puede acotar:** el min–max y el percentil son entre todas las manzanas, así que el valor final se rehace para todas. Es aritmética barata, y el writer ya guarda solo diferencias de 0.001 o más.
- **Cuándo retomarlo:** si, con las búsquedas en caché, la fase 0 muestra que el puntaje sigue siendo la mitad o más del tiempo de `accessibility`.

## Paso 4. Orquestación: un run por escenario, un job por grupo

Un **run** (`job_run`) es el recálculo de un escenario. Un **unit** (`job_unit`, tabla nueva) es un job de Lyra para un grupo. La API despacha los units según dependencias; el web sigue viendo solo el estado del run en `scenarios.job_status`.

### 4.1 El ciclo

1. **Guardado:** la intervención queda con `job_run_id` vacío.
2. **¿Hay run corriendo en el escenario?** Sí: no se hace nada más y se responde con ese run; el cambio espera. Se quita el 409 actual.
3. **No hay run:** se arma el plan (paso 2). Si está vacío, termina ahí.
4. **Una transacción:** se crea el `job_run` con plan y huella, un `job_unit` por grupo con sus dependencias (`depends_on`), se marcan las intervenciones con su `job_run_id` y `scenarios.job_run_id` apunta al run.
5. **Despacho:** el poller lanza a Lyra cada unit cuyos prerequisitos dentro del run ya terminaron bien. Un prerequisito fuera del plan cuenta como ya calculado: el grupo lee de la base su valor guardado.
6. **Escritura:** cada unit, antes de escribir, verifica que `scenarios.job_run_id` siga apuntando a su run (P3). Si no, no escribe.
7. **Cierre de unit:** el poller cierra cada unit con `UPDATE … WHERE status = 'running'`, para que solo un proceso lo cierre y despache a los siguientes. Si un unit falla, sus dependientes quedan `skipped`; las ramas independientes siguen.
8. **Cierre de run:** `succeeded` si todo salió bien; `partial` o `failed` si no. En esos casos, los grupos fallidos y saltados entran al siguiente plan (paso 2.3).
9. **¿Quedó algo pendiente?** Se vuelve al paso 3 con todo lo que se juntó mientras corría el run.

### 4.2 Ejemplo con tres guardados

```text
t1 Guardado A → sin run → Run 1 con A: built-form y distancias → 5 grupos en paralelo → compuestos
t2 Guardado B → Run 1 corriendo → B pendiente
t3 Guardado C → Run 1 corriendo → C pendiente
t4 Run 1 termina → hay pendientes → Run 2 con B y C
t5 Run 2 termina → nada pendiente
```

### 4.3 Qué se le manda a Lyra por unit

```json
{"metric": "reimagina_scenario_population_access",
 "input": {"parameters": {"scenario_id": "…", "job_run_id": "…",
   "poi_types": [], "indicators": ["population_with_access_food", "…"]}}}
```

### 4.4 Qué pasa si algo sale mal

| Situación | Qué pasa |
| --- | --- |
| Un unit falla | Se guarda el error de Lyra. Se reintenta con espera creciente hasta N veces (`job_unit.attempts`); después, sus dependientes quedan `skipped` |
| Se reinicia la API con un run en curso | El poller retoma: cierra los units terminados y despacha los listos. Al arrancar y en cada vuelta, busca escenarios con pendientes y sin run |
| Un unit se creó pero nunca llegó a Lyra | Si lleva minutos en curso sin `execution_name`, se marca fallido y se reintenta |
| Lyra ya no conoce el job (retención de 24 h) | El unit queda `unknown` y se trata como fallido |
| Dos copias de la API despachan a la vez | El índice único permite un solo run activo por escenario, y el cierre condicional permite que solo uno despache |
| Un run viejo termina después de uno nuevo | El writer ve que ya no es el vigente y descarta su escritura |
| Muchos escenarios pendientes a la vez (p. ej. cambió el baseline) | El poller respeta un límite global de units en curso, igual o menor que `interactive_concurrency` de Lyra |

### 4.5 Lo que ve el web

- `scenarios.job_status` sigue reflejando el run: `running` mientras haya units en curso, y después el estado final del run.
- No cambia entre units: el caché del baseline de la API no guarda nada mientras es `running`, y un estado por unit le dejaría guardar valores a medio escribir.
- Opcional, más adelante (A5): un endpoint con el estado por grupo o por indicador (actualizando, falló, vigente). El web no lo necesita para esta fase.

## Piezas y orden de trabajo

Cada fase termina en algo que se puede probar y ya mejora lo anterior. Las fases 1 y 2 siguen usando un solo job; el paralelismo llega en la 3.

| Pieza | Dónde | Qué | Fase |
| --- | --- | --- | --- |
| A1. Migración | API, Alembic | `intervention.job_run_id`; `job_run.plan`, `job_run.inputs` (huella), `job_run.error`, estado `partial`; tabla `job_unit` (run, grupo, estado, `execution_name`, `depends_on`, `attempts`, `error`); índice único parcial de un run activo por escenario; `geometry` en `indicator_input_source` | 1 y 3 |
| A2. Registrar cambios | API, `interventions/service.py` | Geometría, padre y borrados (paso 1.1) | 1 |
| A3. Plan | API, módulo nuevo | Función pura del paso 2.3, con tests | 2 |
| A4. Disparo y poller | API, `jobs/service.py` | Quitar el 409; un run por escenario que agrupa lo pendiente; cierre condicional; reintentos; `scenarios.job_status` en `running` hasta el último unit. En la fase 3, despacho de units por dependencias y límite global | 1 y 3 |
| A5. Estado por grupo | API, endpoint nuevo | Opcional: actualizando, falló o vigente, por grupo o indicador | 4 |
| A6. Huella y barrido | API, poller | Calcular `job_run.inputs`, compararlo con el actual y dejar pendiente lo que cambió (paso 1.2), incluido `scenarios.updated_at` del baseline | 2 |
| P1. Parámetros | Plugin, `scenario/nodes.py` | `indicators` y `poi_types` en las métricas de escritura | 1 |
| P2. Baseline marca cambio | Plugin, writers del baseline | Subir `scenarios.updated_at` del baseline al escribir, para que cambie la huella de sus forks y se invalide el caché de la API | 2 |
| P3. Run vigente | Plugin, `scenario/writer.py` | Revisar `scenarios.job_run_id` con `FOR SHARE` antes de escribir | 1 |
| P4. Test de dependencias | Plugin, `tests/` | Falla si un atributo leído no está en `indicator_input` | 2 |
| P5. Catálogo desde el plugin | Plugin, `ingestion/catalogs.py` | Upsert de `indicator_input` y `job_code` de todas las llaves; `deprecated` lo retirado | 2 |
| P6. Insumos desde la base | Plugin, métricas de grupo | Leer valores efectivos de los grupos anteriores en vez de recalcularlos | 3 |
| P7. Búsquedas de red con huella | Plugin, `lot_entries`, `nearest_poi_distance` y proximidades de `accessibility` | Guardar y reusar por tipo de destino con `content_hash` (incluye `block_proximities`) | 3 |
| P8. Red por escenario | Plugin, `reimagina_street_network` y `reimagina_road_network` | Construir la red del fork cuando cambian geometría o conectividad de calles (3.5) | 3 |
| P9. Acotar accesibilidad | Plugin, `indicators/accessibility` | Recalcular solo destinos tocados y manzanas que los usan (3.6). Baja prioridad: solo si ahorra 50 % o más | 4 |
| I1. Capacidad del worker | Infra de Lyra | Más vCPU para el worker o un worker aparte con réplicas, según la fase 0 (3.4) | 3 |

1. **Fase 0: medir.** Correr `scripts/bench_nodes.py` (ya existe en el plugin) sobre un fork de Mexicali: tiempo propio por nodo, pico de memoria, ruta crítica y simulación de 2 o 3 nodos a la vez. Listo cuando hay una tabla de tiempos por nodo. Con ella se fijan `interactive_concurrency`, la memoria y la capacidad del worker (I1); se decide si basta con P7 o también hay que separar la red de `accessibility` y `poi_diversity`, y si P9 llega al 50 %.
2. **Fase 1: registrar y proteger.** A1 (columnas de run e intervención), A2, A4 con un solo job, P1 y P3. Listo cuando se registran borrados y geometría, tres guardados dan dos runs y un run reemplazado no escribe.
3. **Fase 2: el plan.** P5, P4, P2, A3 y A6. El run manda `indicators` y `poi_types` al job único. Listo cuando pasa P4 y la función del plan da lo esperado en cada caso de verificación.
4. **Fase 3: grupos en paralelo.** P6, P7, P8, I1, `job_unit` y el despacho de A4. Listo cuando pasan todos los casos en dev y un run selectivo da los mismos valores que uno completo.
5. **Fase 4, opcional:** A5, P9 si la fase 0 lo justifica, y separar la parte de red de `accessibility` y `poi_diversity`.

## Cómo verificar

En dev, sobre un fork del baseline de Mexicali. La prueba de fondo es la última fila: un run selectivo debe dar exactamente lo mismo que uno completo.

| Cambio | Resultado esperado |
| --- | --- |
| `commerce_type` de un lote | No se lanza job |
| `num_levels` de un lote | Todos los grupos que dependen de la población, con `poi_types = []`; el log muestra las distancias leídas del archivo; los cinco grupos de la segunda etapa corren a la vez |
| Establecimiento nuevo con `category = fresh_food` | Solo `population_access`, `accessibility`, `poi_diversity` y `composites`, para `fresh_food` y los tipos cuya regla también cumple; built-form, uso de suelo y calles no se lanzan |
| Borrar ese establecimiento | Lo mismo, para los tipos que cumplía |
| Mover o borrar un lote | Todos los grupos, con `poi_types = null` |
| Ciclovía o alumbrado de una calle | Solo `streets` y `composites`; no se construye red |
| Mover o cerrar una calle | Se construye la red del fork (P8) y corren todos los grupos con `poi_types = null` |
| Activar un tipo en `poi_catalog` | Los escenarios del proyecto quedan pendientes para ese tipo |
| Volver a correr el baseline | Sube su `scenarios.updated_at`; sus forks quedan pendientes y el caché de la API se invalida |
| Tres guardados seguidos | Un run con el primero y, al terminar, otro con los dos restantes |
| Run con varios units | `scenarios.job_status` queda en `running` hasta que termina el último |
| Falla el unit de diversidad | Compuestos queda `skipped`, los demás grupos escriben y el run queda `partial`; el siguiente run incluye diversidad y compuestos |
| Reiniciar la API con un run en curso | Al volver, cierra lo terminado y despacha lo listo |
| Un run viejo termina después de uno nuevo | El writer descarta su escritura |
| Dos guardados al mismo tiempo | Un solo run activo; el otro cambio queda pendiente |
| Run selectivo contra run completo | Tras cada caso anterior, `reimagina_scenario_write` completo sobre el mismo escenario no cambia ningún valor |

## Preguntas abiertas

- **Tiempos y memoria por nodo (fase 0):** definen `interactive_concurrency`, la memoria del worker y si hace falta separar la red de `accessibility` y `poi_diversity`.
- **Frontend y el 409:** ¿depende hoy de él? Con A4 recibe el run en curso en vez del error.
- **Versión del plugin:** ¿qué dato de Lyra se usa en la huella, y un cambio de versión debe recalcular todo o nada?
- **Cambio de baseline:** ¿los forks se recalculan en seguida en el barrido o solo al abrirse?
- **Archivos de distancias:** ubicación en el lake, retención y limpieza de los que ya no apunta ningún `scenario_file`.
- **Registro de borrados (A2):** confirmar con el equipo que se registran en el padre que sobrevive.
- **Réplicas de la API:** con más de una, el índice único y el cierre condicional lo cubren, pero hay que probarlo.
- **Calles editables (P8):** ¿qué atributos de `right_of_way` cambian el paso peatonal y obligan a reconstruir la red?
- **Capacidad del worker (I1):** ¿un worker más grande o uno aparte con réplicas? Los 3 vCPU ya los usan los hilos dentro de los nodos.
- **Acotar accesibilidad (P9):** se retoma solo si la fase 0, con las búsquedas en caché, muestra que el puntaje es la mitad o más del tiempo de `accessibility`.
- **Responsables de P5, P6 y P7:** son los cambios más grandes en el plugin.
- **Pendientes del plan del 10 de noviembre**, si siguen abiertos: `minutes` y `farthest_amenity`, y la normalización de la diversidad.
