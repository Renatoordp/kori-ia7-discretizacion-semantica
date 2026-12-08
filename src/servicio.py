import numpy as np
import pandas as pd
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS_BASE, SEMILLA, particionar
from metodos import cortes_kmeans, asignar_grupos
from evaluacion import metricas, metricas_por_clase, matriz_confusion
from validacion import seleccionar_kmeans, leer_seleccion
from llm import proponer_cortes
from lector_csv import preparar_datos, revisar, clases_renombradas

NOMBRES_METODOS = {
    "Cortes iguales": "cortes_iguales",
    "Cuantiles": "cuantiles",
    "k-means": "kmeans",
    "LLM (Gemini)": "llm",
}


def crear_conexion():
    return conectar_desde_entorno()


def cargar_columna_mysql(nombre_columna):
    vista, campo, k, limite, descripcion = COLUMNAS[nombre_columna]
    datos = leer_vista(crear_conexion(), vista, campo, limite)
    return datos.rename(columns={campo: "valor"}), k, descripcion


def cargar_csv(datos, columna_valor, columna_ref):
    tabla, nombres = preparar_datos(datos, columna_valor, columna_ref)
    avisos, errores = revisar(tabla, len(datos))
    renombradas = clases_renombradas(nombres)
    if renombradas:
        avisos.append("Grupos renombrados por orden: " + ", ".join(f"{original} → {nuevo}" for original, nuevo in renombradas.items()))
    return tabla, avisos, errores


def configuracion_kmeans(nombre_columna, x_train, y_train, k, usar_guardada):
    guardada = leer_seleccion().get(nombre_columna) if usar_guardada else None
    if guardada:
        return guardada
    mejor, _ = seleccionar_kmeans(x_train.values, y_train.values, k, SEMILLA)
    return mejor


def calcular_cortes(metodo, x_train, y_train, k, nombre_columna, descripcion, usar_guardada):
    clave = NOMBRES_METODOS[metodo]
    if clave == "llm":
        propuesta = proponer_cortes(x_train.values, k, nombre_columna, descripcion, 1)
        return propuesta["cortes"], propuesta.get("etiquetas"), propuesta.get("justificacion"), f"modelo={propuesta['modelo']}"
    if clave == "kmeans":
        configuracion = configuracion_kmeans(nombre_columna, x_train, y_train, k, usar_guardada)
        texto = f"transformación={configuracion['transformacion']}, n_init={configuracion['n_init']} (validación cruzada de 5 pliegues)"
        return list(cortes_kmeans(x_train.values, k, SEMILLA, **configuracion)), None, None, texto
    return list(METODOS_BASE[clave](x_train.values, k)), None, None, ""


def ejecutar_discretizacion(datos, k, metodo, nombre_columna, descripcion, usar_guardada=True):
    x_train, x_test, y_train, y_test = particionar(datos, "valor")
    cortes, etiquetas, justificacion, hiperparametros = calcular_cortes(metodo, x_train, y_train, k, nombre_columna, descripcion, usar_guardada)
    predichos = asignar_grupos(x_test.values, cortes)
    return {
        "cortes": [float(c) for c in cortes],
        "etiquetas": etiquetas,
        "justificacion": justificacion,
        "hiperparametros": hiperparametros,
        "metricas": metricas(y_test.values, predichos, k),
        "por_clase": metricas_por_clase(y_test.values, predichos, k),
        "matriz": matriz_confusion(y_test.values, predichos, k),
        "x_train": x_train,
    }


def formato_corte(corte):
    return f"{round(float(corte), 2):g}"


def tabla_grupos(cortes, etiquetas):
    limites = [-np.inf] + list(cortes) + [np.inf]
    filas = []
    for i in range(len(limites) - 1):
        desde = "" if np.isinf(limites[i]) else f"desde {formato_corte(limites[i])}"
        hasta = "" if np.isinf(limites[i + 1]) else f"menos de {formato_corte(limites[i + 1])}"
        filas.append({"grupo": f"range{i + 1}", "etiqueta": etiquetas[i] if etiquetas else "", "rango": " y ".join(t for t in (desde, hasta) if t)})
    return pd.DataFrame(filas)


def clasificar_valores(valores, cortes, etiquetas):
    grupos = asignar_grupos(valores, cortes)
    nombres = [etiquetas[int(g.replace("range", "")) - 1] if etiquetas else g for g in grupos]
    return pd.DataFrame({"valor": valores, "grupo": grupos, "etiqueta": nombres})


def ejecutar_si_es_posible(datos, k, metodo, nombre_columna, descripcion, usar_guardada):
    try:
        return ejecutar_discretizacion(datos, k, metodo, nombre_columna, descripcion, usar_guardada), None
    except Exception as error:
        if NOMBRES_METODOS[metodo] != "llm":
            raise
        motivo = "falta GEMINI_API_KEY" if isinstance(error, KeyError) else str(error)
        return None, f"{metodo} ({motivo})"


def comparar_metodos(datos, k, nombre_columna, descripcion, usar_guardada=True):
    filas, omitidos = [], []
    for metodo in NOMBRES_METODOS:
        resultado, error = ejecutar_si_es_posible(datos, k, metodo, nombre_columna, descripcion, usar_guardada)
        if error:
            omitidos.append(error)
            continue
        m = resultado["metricas"]
        filas.append({
            "Método": metodo,
            "Cortes": ", ".join(formato_corte(c) for c in resultado["cortes"]),
            "Accuracy": m["accuracy"],
            "Precisión macro": m["precision_macro"],
            "Recall macro": m["recall_macro"],
            "F1 macro": m["f1_macro"],
            "Kappa": m["kappa"],
            "ARI": m["ari"],
            "Grupos vacíos": m["grupos_vacios"],
            "Grupo mayor": m["grupo_mayor_pct"],
        })
    return pd.DataFrame(filas), omitidos
