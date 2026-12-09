import os
import numpy as np
import pandas as pd
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS_BASE, SEMILLA, particionar
from metodos import cortes_kmeans, asignar_grupos
from evaluacion import metricas, etiquetas_ordenadas
from validacion import leer_seleccion
from llm import proponer_cortes
from rutas import CARPETA_RESULTADOS

REMUESTREOS = 1000
NIVEL = 0.95
METRICAS = ["accuracy", "f1_macro"]


def cortes_por_metodo(columna, x_train, k, descripcion):
    cortes = {nombre: funcion(x_train.values, k) for nombre, funcion in METODOS_BASE.items()}
    cortes["kmeans"] = cortes_kmeans(x_train.values, k, SEMILLA, **leer_seleccion()[columna])
    cortes["llm"] = proponer_cortes(x_train.values, k, columna, descripcion, 1, solo_cache=True)["cortes"]
    return cortes


def metricas_desde_matriz(matriz):
    aciertos = np.diag(matriz).astype(float)
    reales = matriz.sum(axis=1)
    predichos = matriz.sum(axis=0)
    precision = np.divide(aciertos, predichos, out=np.zeros_like(aciertos), where=predichos > 0)
    recall = np.divide(aciertos, reales, out=np.zeros_like(aciertos), where=reales > 0)
    suma = precision + recall
    f1 = np.divide(2 * precision * recall, suma, out=np.zeros_like(aciertos), where=suma > 0)
    return {"accuracy": aciertos.sum() / matriz.sum(), "f1_macro": f1.mean()}


def intervalo(reales, predichos, k, generador):
    etiquetas = {e: i for i, e in enumerate(etiquetas_ordenadas(k))}
    codigo = np.array([etiquetas[r] for r in reales]) * k + np.array([etiquetas[p] for p in predichos])
    n = len(codigo)
    valores = {m: [] for m in METRICAS}
    for _ in range(REMUESTREOS):
        matriz = np.bincount(codigo[generador.integers(0, n, n)], minlength=k * k).reshape(k, k)
        resultado = metricas_desde_matriz(matriz)
        for m in METRICAS:
            valores[m].append(resultado[m])
    alfa = (1 - NIVEL) / 2
    return {f"{m}_{extremo}": float(np.quantile(valores[m], q)) for m in METRICAS for extremo, q in (("inf", alfa), ("sup", 1 - alfa))}


def ejecutar(engine, carpeta=CARPETA_RESULTADOS):
    filas = []
    for columna, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        x_train, x_test, y_train, y_test = particionar(datos, campo)
        for metodo, cortes in cortes_por_metodo(columna, x_train, k, descripcion).items():
            predichos = asignar_grupos(x_test.values, cortes)
            generador = np.random.default_rng(SEMILLA)
            puntual = metricas(y_test.values, predichos, k)
            filas.append({"columna": columna, "metodo": metodo, **{m: puntual[m] for m in METRICAS}, **intervalo(y_test.values, predichos, k, generador)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(carpeta, "intervalos_bootstrap.csv"), index=False)
    return tabla


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(ejecutar(conectar_desde_entorno()).round(3).to_string(index=False))
