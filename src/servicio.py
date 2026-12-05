import numpy as np
import pandas as pd
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS, particionar
from metodos import asignar_grupos
from evaluacion import metricas, matriz_confusion
from llm import proponer_cortes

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


def cargar_csv(archivo, columna_valor, columna_ref):
    datos = pd.read_csv(archivo)
    datos = datos[[columna_valor, columna_ref]].dropna()
    return datos.rename(columns={columna_valor: "valor", columna_ref: "rango_ref"})


def calcular_cortes(metodo, x_train, k, nombre_columna, descripcion):
    if NOMBRES_METODOS[metodo] == "llm":
        propuesta = proponer_cortes(x_train.values, k, nombre_columna, descripcion, 1)
        return propuesta["cortes"], propuesta.get("etiquetas"), propuesta.get("justificacion")
    cortes = METODOS[NOMBRES_METODOS[metodo]](x_train.values, k)
    return list(cortes), None, None


def ejecutar_discretizacion(datos, k, metodo, nombre_columna, descripcion, semilla=42):
    x_train, x_test, y_train, y_test = particionar(datos, "valor", semilla)
    cortes, etiquetas, justificacion = calcular_cortes(metodo, x_train, k, nombre_columna, descripcion)
    predichos = asignar_grupos(x_test.values, cortes)
    return {
        "cortes": [round(float(c), 2) for c in cortes],
        "etiquetas": etiquetas,
        "justificacion": justificacion,
        "metricas": metricas(y_test.values, predichos, k),
        "matriz": matriz_confusion(y_test.values, predichos, k),
        "x_train": x_train,
    }


def tabla_grupos(cortes, etiquetas):
    limites = [-np.inf] + list(cortes) + [np.inf]
    filas = []
    for i in range(len(limites) - 1):
        desde = "" if np.isinf(limites[i]) else f"desde {limites[i]:g}"
        hasta = "" if np.isinf(limites[i + 1]) else f"menos de {limites[i + 1]:g}"
        filas.append({"grupo": f"range{i + 1}", "etiqueta": etiquetas[i] if etiquetas else "", "rango": " y ".join(t for t in (desde, hasta) if t)})
    return pd.DataFrame(filas)


def clasificar_valores(valores, cortes, etiquetas):
    grupos = asignar_grupos(valores, cortes)
    nombres = [etiquetas[int(g.replace("range", "")) - 1] if etiquetas else g for g in grupos]
    return pd.DataFrame({"valor": valores, "grupo": grupos, "etiqueta": nombres})


def matriz_porcentaje(matriz):
    totales = matriz.sum(axis=1).replace(0, 1)
    return (matriz.div(totales, axis=0) * 100).round(1)

def comparar_metodos(datos, k, nombre_columna, descripcion, semilla=42):
    filas = []
    for metodo in NOMBRES_METODOS:
        resultado = ejecutar_discretizacion(datos, k, metodo, nombre_columna, descripcion, semilla)
        filas.append({"Método": metodo, "Cortes": ", ".join(f"{c:g}" for c in resultado["cortes"]), **{
            "Accuracy": resultado["metricas"]["accuracy"],
            "F1 macro": resultado["metricas"]["f1_macro"],
            "Kappa": resultado["metricas"]["kappa"],
            "ARI": resultado["metricas"]["ari"],
            "Grupos vacíos": resultado["metricas"]["grupos_vacios"],
            "Grupo mayor": resultado["metricas"]["grupo_mayor_pct"],
        }})
    return pd.DataFrame(filas)