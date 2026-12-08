import json
import os
from itertools import product
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from metodos import cortes_kmeans, asignar_grupos
from evaluacion import metricas
from rutas import CARPETA_RESULTADOS

MALLA_KMEANS = {"transformacion": ["lineal", "log"], "n_init": [1, 5, 10, 20]}
PLIEGUES = 5
ARCHIVO_SELECCION = os.path.join(CARPETA_RESULTADOS, "kmeans_seleccion.json")
ARCHIVO_VALIDACION = os.path.join(CARPETA_RESULTADOS, "validacion_kmeans.csv")


def configuraciones():
    return [dict(zip(MALLA_KMEANS, valores)) for valores in product(*MALLA_KMEANS.values())]


def evaluar_configuracion(x, y, k, configuracion, semilla):
    pliegues = StratifiedKFold(n_splits=PLIEGUES, shuffle=True, random_state=semilla)
    puntajes = []
    for indices_ajuste, indices_validacion in pliegues.split(x, y):
        cortes = cortes_kmeans(x[indices_ajuste], k, semilla, **configuracion)
        predichos = asignar_grupos(x[indices_validacion], cortes)
        puntajes.append(metricas(y[indices_validacion], predichos, k)["f1_macro"])
    return float(np.mean(puntajes)), float(np.std(puntajes))


def seleccionar_kmeans(x, y, k, semilla=42):
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    filas = []
    for configuracion in configuraciones():
        media, desviacion = evaluar_configuracion(x, y, k, configuracion, semilla)
        filas.append({**configuracion, "f1_macro_cv_media": media, "f1_macro_cv_desv": desviacion})
    tabla = pd.DataFrame(filas).sort_values(["f1_macro_cv_media", "n_init"], ascending=[False, True]).reset_index(drop=True)
    mejor = {"transformacion": tabla.loc[0, "transformacion"], "n_init": int(tabla.loc[0, "n_init"])}
    return mejor, tabla


def guardar_seleccion(seleccion):
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    with open(ARCHIVO_SELECCION, "w", encoding="utf-8") as archivo:
        json.dump(seleccion, archivo, ensure_ascii=False, indent=2)


def leer_seleccion():
    if os.path.exists(ARCHIVO_SELECCION):
        with open(ARCHIVO_SELECCION, encoding="utf-8") as archivo:
            return json.load(archivo)
    return {}


def leer_validacion(columna):
    if not os.path.exists(ARCHIVO_VALIDACION):
        return None
    tabla = pd.read_csv(ARCHIVO_VALIDACION)
    tabla = tabla[tabla["columna"] == columna].drop(columns="columna").reset_index(drop=True)
    return tabla if not tabla.empty else None
