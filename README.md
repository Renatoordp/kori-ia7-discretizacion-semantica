# Discretización semántica con IA — Proyecto KORI (IA7)

**Universidad del Azuay · Inteligencia Artificial · Ciclo agosto–diciembre 2026**

**Docente:** Marcos Orellana

**Tema:** IA07 · **Grupo:** G07

| Integrante | Correo |
|---|---|
| Martina Macas | macas.martina@es.uazuay.edu.ec |
| Martín Ordóñez | martin.ordonez@es.uazuay.edu.ec |
| Samuel Villacís | samuel.villacis@es.uazuay.edu.ec |

**App en línea:** https://kori-ia7.streamlit.app/

**Video:** https://www.youtube.com/watch?v=VTjutPAhtp4

**Artículo:** se entrega por separado (formato Springer LNCS).

KORI necesita convertir columnas numéricas (edad, ingresos, tiempo, precio) en grupos con significado para un usuario no técnico. Este proyecto compara cuatro métodos de discretización frente a rangos de referencia, usando datos de la **ENIGHUR 2024–2025 del INEC**. Los rangos de edad, ingreso y horas provienen de fuentes oficiales de Ecuador; los de precio, de criterio experto.

| Método | Tipo |
|---|---|
| Cortes iguales | Línea base sin IA |
| Cuantiles | Línea base sin IA |
| k-means 1D | Machine Learning |
| LLM (Gemini) | IA generativa: propone cortes, etiquetas y justificación |

## Ejecución rápida (sin MySQL ni API key)

Requiere Python 3.12. Todos los comandos se ejecutan desde la raíz del repositorio.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/experimento.py
python src/figuras.py
streamlit run src/app.py
```

En Linux o macOS se activa el entorno con `source venv/bin/activate`.

Los datos ya procesados están en `datos/` y las respuestas del LLM en `resultados/llm_respuestas.json`, así que **no se necesita MySQL ni una API key** para reproducir los resultados. La interfaz publicada en Streamlit Community Cloud (https://kori-ia7.streamlit.app/) usa los mismos archivos.

### Qué genera cada script

| Script | Salidas |
|---|---|
| `src/experimento.py` | `resultados/resultados.csv` (métricas globales), `resultados/resultados_por_clase.csv` (precisión, recall, F1 y soporte por grupo), `resultados/validacion_kmeans.csv` (validación cruzada de k-means), `resultados/kmeans_seleccion.json` (configuración elegida), `resultados/matriz_<columna>_<método>.csv` y `_pct.csv` (matrices absolutas y en % por grupo real) |
| `src/figuras.py` | `figuras/matriz_*.png`, `figuras/matriz_*_pct.png`, `figuras/cortes_<columna>.png`, `figuras/resumen_f1.png` (300 dpi) |
| `src/repeticiones.py` | `resultados/repeticiones.csv` y `repeticiones_resumen.csv`: las mismas métricas con 10 semillas de partición (media y desviación) |
| `src/cortes_fijos.py` | Análisis complementario del LLM: agrega a `repeticiones.csv` y `repeticiones_resumen.csv` las filas `llm_cortes_fijos` de horas y precio (cortes de la corrida 1 de Gemini, sin nuevas consultas, evaluados en las 10 particiones) |
| `src/intervalos.py` | `resultados/intervalos_bootstrap.csv`: intervalos de confianza al 95 % (1 000 remuestreos bootstrap del conjunto de prueba) |
| `src/figuras_articulo.py` | `figuras/articulo_f1_intervalos.png` y `figuras/articulo_matriz_precio_kmeans.png` (figuras 1 y 2 del artículo) |
| `src/exportar_vistas.py` | `datos/v_*_ref.csv` desde MySQL (solo para reconstruir los datos) |
| `src/app.py` | Interfaz Streamlit: un método, comparación de los cuatro y carga de CSV propio con detección de columnas (`src/lector_csv.py`) |
| `sql/kori_ia7.sql` | Tablas `hogares`, `personas`, `compras` y vistas `v_*_ref` en MySQL |

### Prueba con un CSV propio

En la interfaz, elegir **Subir CSV** y cargar `datos_prueba/ingreso_cuenta_propia.csv`. La app lee los encabezados y muestra dos desplegables:

- **Columna numérica:** columnas cuyos valores son números, también si están guardados como texto (`12,50`, `1.234,56`, `$ 40`). Se ocultan identificadores y columnas con 20 valores distintos o menos.
- **Columna de referencia:** columnas con entre 2 y 20 grupos; si existe `rango_ref`, viene preseleccionada.
- **Mostrar todas las columnas:** permite elegir manualmente una columna que la detección descartó.

Al elegir las columnas, la app limpia los datos (descarta celdas vacías, texto no numérico e infinitos) y calcula k con los grupos que quedan. Los grupos se renombran a `range1`, `range2`, … conservando su orden: por el número si ya se llaman `rangeN` (por ejemplo, `range1` y `range3` pasan a `range1` y `range2`) o por la mediana de la columna numérica si tienen otros nombres. Se avisa de cada cambio. No se ejecuta si hay menos de 2 grupos o algún grupo con menos de 10 casos, porque no alcanzarían para la partición 70/30 y la validación cruzada.

Acepta archivos separados por coma o por punto y coma. Para abrir los datos en Excel se incluyen `datos_prueba/ingreso_cuenta_propia.xlsx` y `ingreso_cuenta_propia_excel.csv` (punto y coma y coma decimal). Flujo: subir archivo → elegir `ingreso_cuenta_propia` → confirmar `rango_ref` → Ejecutar. Con k-means, los valores 100, 500, 1500 y 4000 caen en `range1`, `range2`, `range3` y `range4` (pestaña Probar valores). Cortes iguales, cuantiles y k-means funcionan sin clave; el LLM necesita `GEMINI_API_KEY` porque esos datos no están en la caché. Sin clave, «Comparar los 4 métodos» compara los otros tres y avisa que omitió el LLM.

### Prueba desde una copia limpia

```
git clone https://github.com/Renatoordp/kori-ia7-discretizacion-semantica.git
cd kori-ia7-discretizacion-semantica
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/experimento.py
python src/figuras.py
python src/repeticiones.py
python src/cortes_fijos.py
python src/intervalos.py
python src/figuras_articulo.py
streamlit run src/app.py
```

La prueba se completa cuando `experimento.py` actualiza los CSV de `resultados/`, `figuras.py` genera 37 imágenes en `figuras/` (39 con las dos de `figuras_articulo.py`) y la interfaz abre en http://localhost:8501. Los resultados deben coincidir con la sección Resultados; como referencia, el F1 macro de k-means para precio debe redondear a 0,742 y el accuracy del LLM en precio a 0,863. `repeticiones.py` toma las respuestas del LLM de `resultados/llm_respuestas.json`, así que no necesita API key; con `--sin-llm` omite el LLM y el resumen queda sin esa fila. `cortes_fijos.py` es un análisis complementario: toma los cortes que Gemini propuso con la partición de semilla 42 y los evalúa en las diez particiones de prueba, sin consultar de nuevo al LLM, para medir cuánto varían sus métricas en horas y precio. Se ejecuta después de `repeticiones.py` porque agrega sus filas (`llm_cortes_fijos`) a los mismos archivos.

## Diseño experimental

- **Partición:** 70 % entrenamiento y 30 % prueba, estratificada por el rango de referencia, semilla 42.

| Columna | Entrenamiento | Prueba | k |
|---|---|---|---|
| Edad | 61 558 | 26 383 | 5 |
| Ingreso | 21 812 | 9 349 | 4 |
| Horas | 36 866 | 15 801 | 5 |
| Precio | 70 000 | 30 000 | 4 |

- **Cortes iguales y cuantiles:** se calculan solo con el 70 %. Si varios cuantiles coinciden (empates), se eliminan los cortes repetidos y el método produce menos grupos que los pedidos.
- **k-means 1D:** los hiperparámetros se eligen con validación cruzada estratificada de 5 pliegues **dentro del 70 %**. Malla: transformación (`lineal`, `log` = log(1+x)) × `n_init` (1, 5, 10, 20). Criterio: mayor F1 macro medio; en empate, menor `n_init`. Con la configuración ganadora se reentrena con todo el 70 % y se evalúa una sola vez en el 30 %. Los cortes son los puntos medios entre centroides ordenados.

| Columna | Transformación | n_init |
|---|---|---|
| Edad | log | 1 |
| Ingreso | lineal | 1 |
| Horas | lineal | 5 |
| Precio | log | 20 |

- **LLM (Gemini, `gemini-3.8-flash`):** recibe el nombre de la columna, una descripción y un perfil estadístico del 70 % (sin las etiquetas de referencia) y devuelve cortes, etiquetas y justificación en JSON. Se ejecutan 3 corridas. Las respuestas se guardan en caché con una clave que incluye el modelo y una huella del prompt, de modo que un cambio de modelo o de prompt obliga a una consulta nueva.
- **Métricas (sobre el 30 %):** accuracy, precisión, recall y F1 macro, métricas por clase, kappa de Cohen, ARI, grupos ocupados y vacíos, y porcentaje del grupo mayor. Todas las matrices usan las mismas clases de referencia (`range1` … `rangek`). `k_solicitado` es el número de grupos pedido y `k_generado` el que el método produjo realmente.

## Resultados

Conjunto de prueba (30 %). Las tres corridas del LLM dieron los mismos cortes, por eso se muestra una.

| Columna | Método | Accuracy | Precisión macro | Recall macro | F1 macro | Kappa | ARI | Grupos generados |
|---|---|---|---|---|---|---|---|---|
| Edad | Cortes iguales | 0,311 | 0,364 | 0,291 | 0,256 | 0,128 | 0,555 | 5 |
| Edad | Cuantiles | **0,841** | **0,842** | **0,858** | **0,840** | **0,801** | 0,672 | 5 |
| Edad | k-means | 0,809 | 0,820 | 0,826 | 0,807 | 0,761 | 0,657 | 5 |
| Edad | LLM | 0,764 | 0,811 | 0,786 | 0,769 | 0,706 | **0,677** | 5 |
| Ingreso | Cortes iguales | 0,527 | 0,134 | 0,250 | 0,174 | 0,006 | 0,043 | 4 |
| Ingreso | Cuantiles | 0,282 | 0,289 | 0,365 | 0,225 | 0,046 | 0,419 | 4 |
| Ingreso | k-means | **0,781** | **0,815** | **0,749** | **0,722** | **0,646** | 0,458 | 4 |
| Ingreso | LLM | 0,290 | 0,310 | 0,369 | 0,259 | 0,039 | **0,595** | 4 |
| Horas | Cortes iguales | 0,303 | 0,443 | 0,359 | 0,263 | 0,140 | 0,479 | 5 |
| Horas | Cuantiles | 0,734 | 0,601 | 0,652 | 0,606 | 0,646 | 0,552 | 4 |
| Horas | k-means | **0,759** | **0,810** | 0,756 | **0,751** | **0,686** | **0,604** | 5 |
| Horas | LLM | 0,704 | 0,754 | **0,780** | 0,690 | 0,622 | 0,505 | 5 |
| Precio | Cortes iguales | 0,228 | 0,057 | 0,250 | 0,093 | 0,000 | 0,004 | 4 |
| Precio | Cuantiles | 0,835 | 0,583 | 0,693 | 0,593 | 0,711 | 0,619 | 3 |
| Precio | k-means | 0,620 | **0,758** | **0,856** | **0,742** | 0,421 | 0,182 | 4 |
| Precio | LLM | **0,863** | 0,629 | 0,838 | 0,663 | **0,747** | **0,756** | 4 |

El detalle por grupo está en `resultados/resultados_por_clase.csv`.

**Lectura:**
- Ningún método gana en todas las columnas ni en todas las métricas.
- Cortes iguales falla en variables asimétricas (ingreso y precio): casi todo cae en un solo grupo (98 % y 99,9 %).
- Los cuantiles funcionan muy bien en edad, pero en horas y precio los empates (40 h y USD 1,00) reducen los grupos y dejan una clase de referencia sin predicciones.
- k-means, con la transformación elegida por validación cruzada, logra el mejor F1 macro en ingreso, horas y precio. La transformación logarítmica es decisiva en precio (F1 macro en validación 0,733 frente a 0,113 sin ella).
- En precio, el LLM obtiene mejor accuracy, kappa y ARI que k-means: acierta mejor los grupos grandes, mientras que k-means acierta mejor los grupos pequeños (por eso gana en F1 macro).
- El LLM es el único método que entrega etiquetas legibles y una justificación de cada corte, sin ver las etiquetas de referencia.

**Advertencia sobre la comparación:** la validación cruzada de k-means usa las etiquetas de referencia del 70 % para elegir sus hiperparámetros (ajuste supervisado). El LLM y las líneas base no ven esas etiquetas. Por eso la ventaja de k-means en F1 macro es, en parte, una ventaja de información y no solo de método.

## Recomendación para KORI

1. **Si existe un rango oficial** (salario básico, tramos de edad del INEC, jornada legal), usarlo directamente: ningún método automático lo reemplaza.
2. **Si no existe, usar un enfoque híbrido:** el LLM propone cortes, nombres de grupo y justificación; un método estadístico (k-means con transformación logarítmica en variables asimétricas, o cuantiles en variables sin empates como la edad) sirve de control.
3. **Revisión automática antes de mostrar los grupos:** descartar propuestas con grupos vacíos o con un grupo que concentre más del 80 % de los datos, y pedir al usuario que confirme los nombres.
4. **No usar cortes iguales** en variables de dinero o precio.

## Datos y referencias

**Fuente:** ENIGHUR 2024–2025, INEC. Página oficial con los microdatos: https://www.ecuadorencifras.gob.ec/encuesta-nacional-de-ingresos-y-gastos-de-los-hogares-urbanos-y-rurales/ (sección de bases de datos), archivo `DATOS_ABIERTOS_ENIGHUR_v1.zip`:
- `Bases de trabajo_csv/ENIGHUR2025_PERSONAS_INGRESOS.csv`: edad, horas e ingresos.
- `Bases primarias_csv/ENIGHUR_F2_GDIARIOS_SECCION2.csv`: valor pagado por compra.

Ambas tablas se relacionan por `Identif_hog`.

| Variable | Rangos de referencia | Fuente |
|---|---|---|
| Edad (15+, años cumplidos) | 15–24, 25–34, 35–44, 45–64, 65 o más | INEC, Boletín Técnico ENEMDU III-2025, Tabla 1 |
| Ingreso asalariado (USD) | menos de 470; 470 a menos de 940; 940 a menos de 1 410; 1 410 o más (< 1, 1 a < 2, 2 a < 3, ≥ 3 SBU; SBU = USD 470) | Ministerio del Trabajo, Acuerdo MDT-2024-300 |
| Horas semanales | menos de 30; 30 a menos de 40; exactamente 40; más de 40 hasta 60; más de 60 | Código del Trabajo, Art. 47 y 47.1 |
| Precio por compra (USD) | menos de 1; 1 a menos de 5; 5 a menos de 20; 20 o más | Criterio de experto |

Los límites son los mismos de las vistas `v_*_ref` en `sql/kori_ia7.sql`: un valor igual a un límite pertenece al grupo superior.

**Limpieza:** celdas vacías y el código `-1` ("no informa") pasan a `NULL`; no se eliminan registros. Cada variable usa solo sus filas con dato. En horas se excluyen 0 h y más de 112 h (53 casos). En precio se usa una muestra fija de 100 000 compras (`datos/v_precio_ref.csv`).

## Reconstruir los datos desde el INEC (opcional)

1. Descargar y descomprimir el ZIP de la ENIGHUR.
2. En MySQL Workbench: conexión con `OPT_LOCAL_INFILE=1` (Edit Connection → Advanced → Others) y *DBMS connection read timeout* = 600.
3. En `sql/kori_ia7.sql`, ajustar las dos rutas de `LOAD DATA` y ejecutar el script. Debe crear `hogares` (35 398), `personas` (117 758), `compras` (763 993) y las vistas `v_*_ref`.
4. Copiar `.env.ejemplo` como `.env` y completar los datos de MySQL.
5. Ejecutar `python src/exportar_vistas.py` para regenerar `datos/`.

Con `MYSQL_CLAVE` en `.env`, el código lee directamente de MySQL; sin ella, lee los CSV de `datos/`. Para consultar al LLM columnas nuevas (por ejemplo, un CSV subido en la interfaz) se necesita `GEMINI_API_KEY` en `.env`.

Las líneas base también se replicaron en RapidMiner (`rapidminer/`): Read Database → Set Role → Split Data (0.7/0.3, estratificado, semilla 42) → Discretize → Apply Model → Performance.

## Estructura

```
datos/        vistas de referencia exportadas (CSV)
sql/          carga, limpieza y vistas (MySQL)
rapidminer/   procesos de las líneas base
src/          código: métodos, validación, LLM, evaluación, figuras e interfaz
datos_prueba/ CSV de ejemplo para probar la carga en la interfaz
resultados/   métricas, matrices y respuestas del LLM
figuras/      figuras del artículo (PNG, 300 dpi)
```

## Limitaciones

- Cada variable se evalúa contra una sola referencia; un LLM puede proponer cortes razonables pero distintos (por ejemplo, en ingreso: 300/470/800 frente a 470/940/1410).
- Las justificaciones del LLM pueden incluir afirmaciones que deben verificarse con fuentes oficiales.
- Los cuantiles no lograron todos los grupos en horas (empates en 40 h) ni en precio (empates en USD 1,00).
- k-means se ajusta con las etiquetas de referencia del entrenamiento; el LLM no. La comparación de F1 macro favorece a k-means.
- Los resultados del LLM dependen del modelo y del prompt; se conservan en `resultados/llm_respuestas.json` para que el experimento sea reproducible.

## Uso de IA

El proceso de uso de herramientas de IA (prompts, resultados y verificación) se declara en el anexo del artículo.