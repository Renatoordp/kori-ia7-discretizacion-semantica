# Discretización semántica con IA — Proyecto KORI (IA7)

**Universidad del Azuay · Inteligencia Artificial · Ciclo agosto–diciembre 2026**
**Docente:** Marcos Orellana
**Grupo:** G<número> · **Integrantes:** Martina Macas, Martín Ordóñez, Samuel Villacís
**Video:** <enlace> · **Artículo:** `IA_IA7_G<número>.pdf`

KORI necesita convertir columnas numéricas (edad, ingresos, tiempo, precio) en grupos con significado para un usuario no técnico. Este proyecto compara cuatro métodos de discretización frente a rangos de referencia oficiales de Ecuador, usando datos de la **ENIGHUR 2024–2025 del INEC**.

| Método | Tipo |
|---|---|
| Cortes iguales | Línea base sin IA |
| Cuantiles | Línea base sin IA |
| k-means 1D | Machine Learning |
| LLM (Gemini) | IA generativa: propone cortes, etiquetas y justificación |

## Ejecución rápida (sin MySQL)

Requiere Python 3.12.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cd src
python experimento.py
python figuras.py
streamlit run app.py
```

- `experimento.py` calcula todos los métodos y guarda `resultados/resultados.csv` y las matrices de confusión.
- `figuras.py` genera las figuras del artículo en `figuras/`.
- `streamlit run app.py` abre la interfaz en http://localhost:8501.

Los datos ya procesados están en `datos/` y las respuestas del LLM en `resultados/llm_respuestas.json`, así que **no se necesita MySQL ni una API key** para reproducir los resultados.

## Resultados

F1 macro en el conjunto de prueba (partición 70/30 estratificada, semilla 42):

| Columna | Cortes iguales | Cuantiles | k-means | LLM |
|---|---|---|---|---|
| Edad | 0,256 | **0,840** | 0,670 | 0,769 |
| Ingreso | 0,174 | 0,225 | **0,727** | 0,259 |
| Horas | 0,263 | 0,606 | **0,751** | 0,690 |
| Precio | 0,093 | 0,593 | 0,112 | **0,663** |

Ningún método gana en todas las columnas. El LLM obtiene el mejor resultado en precio, el mayor ARI en edad, ingreso y precio, y fue el único que produjo etiquetas legibles con su justificación; sus tres corridas dieron los mismos cortes. El detalle (accuracy, kappa, ARI, grupos vacíos, tamaño del grupo mayor y cortes) está en `resultados/resultados.csv`.

## Datos y referencias

**Fuente:** ENIGHUR 2024–2025, INEC (https://www.ecuadorencifras.gob.ec), archivo `DATOS_ABIERTOS_ENIGHUR_v1.zip`:
- `Bases de trabajo_csv/ENIGHUR2025_PERSONAS_INGRESOS.csv`: edad, horas e ingresos.
- `Bases primarias_csv/ENIGHUR_F2_GDIARIOS_SECCION2.csv`: valor pagado por compra.

Ambas tablas se relacionan por `Identif_hog`.

| Variable | Rangos de referencia | Fuente |
|---|---|---|
| Edad (15+) | 15–24, 25–34, 35–44, 45–64, 65+ | INEC, Boletín Técnico ENEMDU III-2025, Tabla 1 |
| Ingreso asalariado | < 1, 1–2, 2–3, > 3 SBU (SBU = USD 470) | Ministerio del Trabajo, Acuerdo MDT-2024-300 |
| Horas semanales | < 30, 30–39, 40, 41–60, > 60 | Código del Trabajo, Art. 47 y 47.1 |
| Precio por compra | < USD 1, 1–5, 5–20, > 20 | Criterio de experto |

**Limpieza:** celdas vacías y el código `-1` ("no informa") pasan a `NULL`; no se eliminan registros. Cada variable usa solo sus filas con dato. En horas se excluyen 0 h y más de 112 h (53 casos). En precio se usa una muestra fija de 100 000 compras (`datos/v_precio_ref.csv`).

## Reconstruir los datos desde el INEC (opcional)

1. Descargar y descomprimir el ZIP de la ENIGHUR.
2. En MySQL Workbench: conexión con `OPT_LOCAL_INFILE=1` (Edit Connection → Advanced → Others) y *DBMS connection read timeout* = 600.
3. En `sql/kori_ia7.sql`, ajustar las dos rutas de `LOAD DATA` y ejecutar el script. Debe crear `hogares` (35 398), `personas` (117 758), `compras` (763 993) y las vistas `v_*_ref`.
4. Copiar `.env.ejemplo` como `.env` y completar los datos de MySQL.
5. Ejecutar `python exportar_vistas.py` para regenerar `datos/`.

Con `MYSQL_CLAVE` en `.env`, el código lee directamente de MySQL; sin ella, lee los CSV de `datos/`. Para consultar al LLM columnas nuevas (por ejemplo, un CSV subido en la interfaz) se necesita `GEMINI_API_KEY` en `.env`.

Las líneas base también se replicaron en RapidMiner (`rapidminer/`): Read Database → Set Role → Split Data (0.7/0.3, estratificado, semilla 42) → Discretize → Apply Model → Performance.

## Estructura

```
datos/        vistas de referencia exportadas (CSV)
sql/          carga, limpieza y vistas (MySQL)
rapidminer/   procesos de las líneas base
src/          código: métodos, LLM, evaluación, figuras e interfaz
resultados/   métricas, matrices y respuestas del LLM
figuras/      figuras del artículo (PNG, 300 dpi)
```

## Limitaciones

- Cada variable se evalúa contra una sola referencia; un LLM puede proponer cortes razonables pero distintos (por ejemplo, en ingreso: 300/470/800 frente a 470/940/1410).
- Las justificaciones del LLM pueden incluir afirmaciones que deben verificarse con fuentes oficiales.
- Los cuantiles no lograron todos los grupos en horas (empates en 40 h) ni en precio (empates en USD 1,00).

## Uso de IA

El proceso de uso de herramientas de IA (prompts, resultados y verificación) se declara en el anexo del artículo.