# Índice 0–100 por proyecto: diseño

Borrador, 4 de diciembre de 2026. Reemplaza `feat/composites-mpi` por el esquema de
Carl (AMPI con metas fijas, escala 0–100) y deja que cada proyecto tenga su propio
set de indicadores, metas y pesos.

## Qué resuelve

| Hoy | Con este diseño |
|---|---|
| Un solo árbol (`composite_config.yaml`) para todos los proyectos; cambiarlo pide deploy | Cada proyecto tiene su configuración en la base; el YAML queda como plantilla |
| La calibración de la base reemplaza referencias y metas por proyecto | Metas fijas por proyecto: referencia = punto medio, sin calibración |
| No queda registro de con qué metas se calculó un puntaje | Cada corrida guarda la versión de configuración que usó |

## Qué no cambia

- `indicator_catalog` se queda como está.
- Etiquetas, descripciones y colores de dominios e indicadores siguen en el front
  (`src/lib/indices.ts` e `indicatorCatalog.generated.ts`, generado del Excel). La
  base solo guarda lo que el cálculo necesita.

## Tablas

**`index_config`**: una versión de la configuración del índice de un proyecto.

```sql
CREATE TYPE reimagina_urbano.index_config_status AS ENUM ('draft', 'active', 'retired');

CREATE TABLE reimagina_urbano.index_config (
    id             uuid PRIMARY KEY DEFAULT uuid_generate_v4(),
    project_id     uuid NOT NULL REFERENCES reimagina_urbano.projects(id) ON DELETE CASCADE,
    version        int  NOT NULL,
    status         reimagina_urbano.index_config_status NOT NULL DEFAULT 'draft',
    domain_weights jsonb NOT NULL,          -- {ambient_environment: 1.0, ...}, 0 a 3
    notes          text,                    -- qué cambió respecto a la versión anterior
    created_at     timestamptz NOT NULL DEFAULT now(),
    activated_at   timestamptz,
    UNIQUE (project_id, version)
);
-- Una sola versión activa por proyecto.
CREATE UNIQUE INDEX uq_index_config_active ON reimagina_urbano.index_config (project_id)
    WHERE status = 'active';
```

**`index_config_indicator`**: un indicador dentro de una versión.

```sql
CREATE TABLE reimagina_urbano.index_config_indicator (
    config_id   uuid NOT NULL REFERENCES reimagina_urbano.index_config(id) ON DELETE CASCADE,
    name        text NOT NULL,           -- fresh_food, block_size (el nombre de Carl)
    variable    text NOT NULL,           -- llave que lee: distance_m_fresh_food,
                                         -- share_with_access_manufacturing (derivada)
    active      boolean NOT NULL DEFAULT true,
    domains     jsonb NOT NULL,          -- {safety: 0.3333, mobility_transport: 0.3333, ...}
    polarity    text NOT NULL CHECK (polarity IN ('positive', 'negative')),
    transform   jsonb,                   -- {soft_threshold: 300} | {steps: [...], beyond: 60}
    goal_min    double precision NOT NULL,
    goal_max    double precision NOT NULL,
    PRIMARY KEY (config_id, name),
    CHECK (goal_max > goal_min)
);
```

Decisiones:

- **`domains` como jsonb**: un indicador puede repartir su peso entre varios
  dominios (los shares de Carl). Siempre se lee completo; el import valida que los
  shares sumen 1.
- **`variable`**: algunas entradas leen una llave derivada que no se guarda
  (`share_with_access_<tipo>` = `population_with_access_<tipo>` / `population`),
  como ya hace `composites/catalog.py`.
- **Una versión no se edita una vez activa.** Cambiar una meta o un peso de dominio crea la
  versión siguiente en `draft`. Así un puntaje siempre apunta a las metas con que
  se calculó.
- **Base y justificación de cada meta** (acotada, criterio, relativa) se quedan en
  la plantilla YAML y en `docs/catalogo_indicadores.csv`, no en la base.

### Vínculo con los resultados

```sql
ALTER TABLE reimagina_urbano.job_run
    ADD COLUMN index_config_id uuid REFERENCES reimagina_urbano.index_config(id);
```

Los puntajes siguen en `element_state_indicator_value` con sus llaves
`composite_<dominio>` y `composite_index`; su `job_run_id` lleva a la versión.
Base y forks se califican con la versión activa del proyecto.

## Flujo

```
mexicali_uli.yml (plantilla, en el repo)
        │  scripts/index_config.py import --project … --template …
        ▼
index_config v1 (draft) ──revisión──► active
        │
        │  al correr un escenario
        ▼
reimagina_index (un nodo): lee la versión activa y calcula dominios e índice
        ▼
element_state_indicator_value (composite_*) + job_run.index_config_id
```

- **Proyecto nuevo:** se importa la plantilla y se ajusta. Un indicador sin datos
  en ese proyecto (policía en Tlalpan, digamos) se marca `active = false`.
- **Plantilla:** el formato de la sección `composite_indices` de Carl, para traer
  sus cambios sin traducir.

## Cambios en el plugin

- **Un nodo para el índice, en vez de uno por compuesto.** Hoy cada compuesto es
  un nodo de Lyra armado al importar `composite_config.yaml`, así que la forma del
  árbol es igual en todos los proyectos. Con un set por proyecto, un solo nodo
  `reimagina_index` calcula dominios e índice en una pasada (aritmética
  vectorizada sobre ~19 mil manzanas).
- **Sale la calibración** (`calibration.py`, `reimagina_composite_calibration` y su
  JSON): con metas fijas la referencia es el punto medio.
- **Indicadores diagnósticos** (GUHVI, NDVI, espacios azules): se cargan en la base
  y los forks los heredan.

## Cambios en la API

- Migración con las dos tablas y `job_run.index_config_id`.
- Sin endpoints nuevos por ahora: el import y la activación se hacen con el script.

## Orden sugerido

1. Migración; importar Mexicali v1 desde la plantilla de Carl.
2. Nodo `reimagina_index` leyendo la versión activa; quitar la calibración.
   Comparar con los puntajes de Carl en los indicadores que compartimos.
3. Cargar los diagnósticos y calcular los que faltan (tamaño de manzana,
   vialidades principales).

## Por decidir

- **Distancias de cobertura por proyecto.** Hoy son globales (`poi_catalog`:
  300 m, 2 km…) y puede que algún proyecto necesite otras. Propuesta: una columna
  `coverage_m jsonb` en `index_config` (`{police_station: 1500}`) que sobreescribe
  `poi_catalog` solo para los tipos que cambian. Va en la versión porque cambia
  los puntajes. Ojo: también cambia `population_with_access_*`, que el front
  muestra fuera del índice.
- **En qué unidad espacial se calcula el índice.** Carl calcula sobre una
  cuadrícula de 100 m × 100 m (`grid_100m`, ~22 mil celdas) y de ahí agrega a
  manzanas, AGEBs y región. Nosotros calculamos por manzana. Importa porque las
  manzanas cubren 75 % del área y 77 % de la población (en Condesa, 33 de 40
  fraccionamientos), y porque sus metas y rangos observados salen de valores por
  celda. Decisión: seguir por manzana y aceptar diferencias con Carl.

## Lo que fija la nota de Carl (`uli_0_100_scale_and_weights_en.md`)

- **Por manzana es su método para áreas chicas.** Su paso 4 califica cada manzana
  o lote desde el promedio de sus indicadores; Mexicali, Condesa o un AGEB son el
  promedio ponderado por población de los puntajes de sus manzanas, nunca el
  puntaje del promedio de la región (eso la infla 4.3 puntos en Mexicali). El
  promedio debe ser del indicador como se califica (acceso con umbral suave, no
  distancia). Frente a su versión publicada, la diferencia es de 0.4 puntos en la
  mediana por manzana.
- **El usuario solo ajusta pesos de dominio** (0 a 3, 1 por defecto; 0 quita el
  dominio). Los pesos de indicador quedan fijos en 1 con sus shares: por eso
  `index_config_indicator` no lleva `weight`.
- **Validación:** `uli_100_test_vectors.csv` trae 8 casos (2 regiones, 3 manzanas,
  3 lotes) con valores, puntaje por indicador, por dominio, índice y variantes con
  un dominio al doble o apagado. La implementación debe reproducirlos.
