import streamlit as st
from servicio import NOMBRES_METODOS, cargar_columna_mysql, cargar_csv, ejecutar_discretizacion, tabla_grupos, clasificar_valores, comparar_metodos
from evaluacion import matriz_porcentaje
from experimento import COLUMNAS, CORTES_REFERENCIA
from graficos_interactivos import histograma, mapa_calor, barras_comparacion
from estilos import CSS, encabezado, tarjeta_llm
from lector_csv import leer_archivo, columnas_numericas, columnas_referencia, indice_referencia

st.set_page_config(page_title="KORI · IA7", layout="wide")

DESCRIPCION_METODOS = {
    "cortes_iguales": "Característica: el valor numérico de la columna. Línea base sin aprendizaje: divide el rango [mínimo, máximo] del 70 % de entrenamiento en k intervalos del mismo ancho.",
    "cuantiles": "Característica: el valor numérico de la columna. Línea base sin aprendizaje: corta en los cuantiles del 70 % de entrenamiento para que cada grupo tenga una proporción parecida de datos; si hay empates, se eliminan cortes repetidos.",
    "kmeans": "Característica: el valor numérico de la columna, en escala lineal o logarítmica log(1+x) según la validación cruzada. Aprendizaje no supervisado (clustering 1D): k-means agrupa los valores del 70 % de entrenamiento y los cortes son los puntos medios entre centroides ordenados. Las etiquetas de referencia solo se usan para elegir los hiperparámetros y para evaluar.",
    "llm": "Característica: un perfil estadístico del 70 % de entrenamiento (n, mínimo, máximo, media, percentiles 5, 25, 50, 75 y 95 y valores más frecuentes) junto con el nombre y la descripción de la columna. Gemini propone k − 1 cortes, una etiqueta por grupo y una justificación, sin ver las etiquetas de referencia.",
}
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(encabezado("Discretización semántica con IA", "Proyecto KORI · tema IA7 · Datos oficiales ENIGHUR 2024-2025 (INEC)", ["Cortes iguales", "Cuantiles", "k-means", "LLM (Gemini)"]), unsafe_allow_html=True)


def panel_datos():
    st.sidebar.markdown("### Datos")
    fuente = st.sidebar.radio("Fuente", ["Datos ENIGHUR (INEC)", "Subir CSV"], label_visibility="collapsed")
    if fuente == "Datos ENIGHUR (INEC)":
        columna = st.sidebar.selectbox("Columna", list(COLUMNAS.keys()), format_func=str.capitalize)
        return {"fuente": "mysql", "columna": columna}
    archivo = st.sidebar.file_uploader("Archivo CSV", type="csv")
    if archivo is None:
        return {"fuente": "csv", "datos": None}
    datos = leer_csv_subido(archivo.getvalue())
    todas = st.sidebar.checkbox("Mostrar todas las columnas", help="Úsalo si la columna que quieres no aparece en la lista detectada.")
    numericas = columnas_numericas(datos, todas)
    if not numericas:
        st.sidebar.error("No se detectaron columnas numéricas. Marca «Mostrar todas las columnas» para elegirla manualmente.")
        return {"fuente": "csv", "datos": None}
    columna_valor = st.sidebar.selectbox("Columna numérica", numericas)
    referencias = columnas_referencia(datos, columna_valor, todas)
    if not referencias:
        st.sidebar.error("No se detectó una columna con los grupos de referencia. Marca «Mostrar todas las columnas» para elegirla manualmente.")
        return {"fuente": "csv", "datos": None}
    columna_ref = st.sidebar.selectbox("Columna de referencia", referencias, index=indice_referencia(referencias))
    tabla, avisos, errores = cargar_csv(datos, columna_valor, columna_ref)
    for aviso in avisos:
        st.sidebar.warning(aviso)
    for error in errores:
        st.sidebar.error(error)
    if errores:
        return {"fuente": "csv", "datos": None}
    k = int(tabla["rango_ref"].nunique())
    st.sidebar.caption(f"Número de grupos (k): {k}, según la columna de referencia · {len(tabla):,} filas válidas")
    descripcion = st.sidebar.text_area("Descripción para el LLM", "")
    return {"fuente": "csv", "datos": tabla, "k": k, "descripcion": descripcion, "columna": columna_valor}


@st.cache_data
def leer_csv_subido(contenido):
    return leer_archivo(contenido)


def panel_metodo():
    st.sidebar.markdown("### Método")
    return st.sidebar.radio("Método", list(NOMBRES_METODOS.keys()), label_visibility="collapsed")


def obtener_datos(config):
    if config["fuente"] == "mysql":
        return cargar_columna_mysql(config["columna"])
    return config["datos"], config["k"], config["descripcion"]


def mostrar_metricas(resultado):
    m = resultado["metricas"]
    fila1 = st.columns(4)
    fila1[0].metric("Accuracy", f"{m['accuracy']:.1%}")
    fila1[1].metric("Precisión macro", f"{m['precision_macro']:.3f}")
    fila1[2].metric("Recall macro", f"{m['recall_macro']:.3f}")
    fila1[3].metric("F1 macro", f"{m['f1_macro']:.3f}")
    fila2 = st.columns(4)
    fila2[0].metric("Kappa", f"{m['kappa']:.3f}")
    fila2[1].metric("ARI", f"{m['ari']:.3f}")
    fila2[2].metric("Grupos vacíos", m["grupos_vacios"])
    fila2[3].metric("Grupo mayor", f"{m['grupo_mayor_pct']:.1%}")
    if resultado["hiperparametros"]:
        st.caption(f"Hiperparámetros: {resultado['hiperparametros']}")


def pestana_grupos(resultado, referencia):
    izquierda, derecha = st.columns([1, 1.6])
    with izquierda:
        st.markdown("#### Grupos propuestos")
        tabla = tabla_grupos(resultado["cortes"], resultado["etiquetas"])
        if not resultado["etiquetas"]:
            tabla = tabla.drop(columns="etiqueta")
        st.dataframe(tabla, hide_index=True, width="stretch")
        if resultado["justificacion"]:
            st.markdown(tarjeta_llm(resultado["justificacion"]), unsafe_allow_html=True)
    with derecha:
        st.markdown("#### Distribución y cortes")
        st.plotly_chart(histograma(resultado["x_train"].values, resultado["cortes"], referencia), width="stretch")
        leyenda = "Rojo: cortes del método · Verde punteado: rangos de referencia oficiales" if referencia else "Rojo: cortes del método"
        st.markdown(f'<p class="leyenda">{leyenda}</p>', unsafe_allow_html=True)


def pestana_matriz(resultado):
    vista = st.segmented_control("Ver", ["Absoluta", "Porcentaje por grupo real"], default="Absoluta")
    porcentaje = vista == "Porcentaje por grupo real"
    matriz = matriz_porcentaje(resultado["matriz"]) if porcentaje else resultado["matriz"]
    st.plotly_chart(mapa_calor(matriz, porcentaje), width="stretch")
    st.markdown('<p class="leyenda">Diagonal: aciertos · Fuera de la diagonal: confusiones entre grupos (evaluado en el 30 % de prueba)</p>', unsafe_allow_html=True)
    st.markdown("#### Métricas por clase")
    st.dataframe(resultado["por_clase"].style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}), hide_index=True, width="stretch")


def pestana_datos_modelo(resultado, metodo):
    particion = resultado["particion"]
    columnas = st.columns(3)
    columnas[0].metric("Entrenamiento (70 %)", f"{particion['entrenamiento'].sum():,}")
    columnas[1].metric("Prueba (30 %)", f"{particion['prueba'].sum():,}")
    columnas[2].metric("Semilla", "42")
    st.markdown("#### Partición estratificada y balance de clases")
    st.dataframe(particion, hide_index=True, width="stretch")
    st.markdown("#### Característica y entrenamiento")
    st.markdown(DESCRIPCION_METODOS[NOMBRES_METODOS[metodo]])
    if resultado["validacion"] is not None:
        st.markdown("#### Selección de hiperparámetros de k-means (validación cruzada de 5 pliegues dentro del 70 %)")
        st.dataframe(resultado["validacion"].style.format({"f1_macro_cv_media": "{:.3f}", "f1_macro_cv_desv": "{:.3f}"}), hide_index=True, width="stretch")
        st.markdown('<p class="leyenda">La primera fila es la configuración elegida (mayor F1 macro medio); con ella se reentrena con todo el 70 % y se evalúa una sola vez en el 30 %.</p>', unsafe_allow_html=True)


def pestana_prediccion(resultado):
    texto = st.text_input("Escribe valores separados por coma", placeholder="Ejemplo: 300, 470, 1000")
    if texto:
        valores = [float(v) for v in texto.split(",") if v.strip()]
        st.dataframe(clasificar_valores(valores, resultado["cortes"], resultado["etiquetas"]), hide_index=True, width="stretch")


def avisar_error_llm(error):
    st.error(f"No se pudo consultar al LLM ({error}). Para datos nuevos se necesita GEMINI_API_KEY en el archivo .env o en los Secrets de Streamlit.")


def pestana_comparacion(config):
    if st.button("Comparar los 4 métodos"):
        with st.spinner("Ejecutando los 4 métodos..."):
            datos, k, descripcion = obtener_datos(config)
            st.session_state["comparacion"] = comparar_metodos(datos, k, config["columna"], descripcion, config["fuente"] == "mysql")
    if "comparacion" in st.session_state:
        tabla, omitidos = st.session_state["comparacion"]
        for omitido in omitidos:
            st.warning(f"Se omitió {omitido}. Para datos nuevos el LLM necesita GEMINI_API_KEY en el archivo .env o en los Secrets de Streamlit; los demás métodos se compararon igual.")
        metrica = st.segmented_control("Métrica", ["F1 macro", "Precisión macro", "Recall macro", "Accuracy", "Kappa", "ARI"], default="F1 macro")
        st.plotly_chart(barras_comparacion(tabla, metrica), width="stretch")
        st.dataframe(tabla.style.format({"Accuracy": "{:.1%}", "Precisión macro": "{:.3f}", "Recall macro": "{:.3f}", "F1 macro": "{:.3f}", "Kappa": "{:.3f}", "ARI": "{:.3f}", "Grupo mayor": "{:.1%}"}), hide_index=True, width="stretch")


config = panel_datos()
metodo = panel_metodo()
st.sidebar.divider()
ejecutar = st.sidebar.button("Ejecutar", type="primary", width="stretch")

if ejecutar:
    if config["fuente"] == "csv" and config["datos"] is None:
        st.warning("Sube un archivo CSV para continuar.")
    else:
        with st.spinner("Calculando..."):
            datos, k, descripcion = obtener_datos(config)
            try:
                st.session_state["resultado"] = ejecutar_discretizacion(datos, k, metodo, config["columna"], descripcion, config["fuente"] == "mysql")
                st.session_state["titulo"] = (metodo, config["columna"], len(datos), CORTES_REFERENCIA.get(config["columna"]) if config["fuente"] == "mysql" else None)
                st.session_state.pop("comparacion", None)
            except Exception as error:
                if NOMBRES_METODOS[metodo] != "llm":
                    raise
                avisar_error_llm(error)

if "resultado" in st.session_state:
    metodo_usado, columna_usada, filas, referencia = st.session_state["titulo"]
    st.markdown(f"**{columna_usada.capitalize()}** · {metodo_usado} · {filas:,} registros")
    resultado = st.session_state["resultado"]
    mostrar_metricas(resultado)
    grupos, datos_modelo, matriz, prueba, comparacion = st.tabs(["Grupos", "Datos y modelo", "Matriz de confusión", "Probar valores", "Comparar métodos"])
    with grupos:
        pestana_grupos(resultado, referencia)
    with datos_modelo:
        pestana_datos_modelo(resultado, metodo_usado)
    with matriz:
        pestana_matriz(resultado)
    with prueba:
        pestana_prediccion(resultado)
    with comparacion:
        pestana_comparacion(config)
else:
    st.info("Elige una columna y un método en el panel izquierdo y presiona **Ejecutar**.")