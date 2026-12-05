import os
import pandas as pd
import matplotlib.pyplot as plt
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS, particionar
from llm import leer_cache
from graficos import mapa_matriz

CARPETA_RESULTADOS = "../resultados"
CARPETA_FIGURAS = "../figuras"
METODOS_FIGURA = ["cortes_iguales", "cuantiles", "kmeans", "llm1"]
REFERENCIAS = {"edad": [25, 35, 45, 65], "ingreso": [470, 940, 1410], "horas": [30, 40, 41, 61], "precio": [1, 5, 20]}
NOMBRES = {"cortes_iguales": "Cortes iguales", "cuantiles": "Cuantiles", "kmeans": "k-means", "llm1": "LLM"}


def guardar(figura, nombre):
    figura.savefig(os.path.join(CARPETA_FIGURAS, nombre), dpi=300, bbox_inches="tight")
    plt.close(figura)


def figuras_matrices():
    for columna in COLUMNAS:
        for metodo in METODOS_FIGURA:
            matriz = pd.read_csv(os.path.join(CARPETA_RESULTADOS, f"matriz_{columna}_{metodo}.csv"), index_col=0)
            guardar(mapa_matriz(matriz, f"{columna} · {NOMBRES[metodo]}"), f"matriz_{columna}_{metodo}.png")


def cortes_por_metodo(x_train, k, columna, cache):
    cortes = {NOMBRES[m]: list(METODOS[m](x_train.values, k)) for m in METODOS}
    cortes["LLM"] = cache[f"{columna}_corrida1"]["cortes"]
    return cortes


def figura_cortes(x_train, cortes, columna):
    figura, ejes = plt.subplots(len(cortes), 1, figsize=(8, 2.2 * len(cortes)), sharex=True)
    for eje, (nombre, valores_corte) in zip(ejes, cortes.items()):
        limite = x_train.quantile(0.995)
        eje.hist(x_train[x_train <= limite], bins=60, color="#4C78A8")
        for corte in REFERENCIAS[columna]:
            if corte <= limite:
                eje.axvline(corte, color="#54A24B", linestyle=":", linewidth=2)
        for corte in valores_corte:
            if corte <= limite:
                eje.axvline(corte, color="#E45756", linestyle="--", linewidth=1.5)
        eje.set_ylabel(nombre)
    ejes[0].set_title(f"Cortes propuestos (rojo) frente a la referencia (verde) · {columna}")
    ejes[-1].set_xlabel("Valor")
    figura.tight_layout()
    return figura


def figuras_histogramas(engine, semilla=42):
    cache = leer_cache()
    for columna, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        x_train, x_test, y_train, y_test = particionar(datos, campo, semilla)
        guardar(figura_cortes(x_train, cortes_por_metodo(x_train, k, columna, cache), columna), f"cortes_{columna}.png")


def figura_resumen():
    tabla = pd.read_csv(os.path.join(CARPETA_RESULTADOS, "resultados.csv"))
    tabla = tabla[tabla["metodo"].isin(["cortes_iguales", "cuantiles", "kmeans", "llm_1"])]
    pivote = tabla.pivot(index="columna", columns="metodo", values="f1_macro")[["cortes_iguales", "cuantiles", "kmeans", "llm_1"]]
    pivote.columns = ["Cortes iguales", "Cuantiles", "k-means", "LLM"]
    figura, eje = plt.subplots(figsize=(8, 4))
    pivote.plot.bar(ax=eje, rot=0)
    eje.set_ylabel("F1 macro")
    eje.set_xlabel("")
    eje.set_ylim(0, 1)
    eje.set_title("F1 macro por columna y método")
    figura.tight_layout()
    guardar(figura, "resumen_f1.png")


if __name__ == "__main__":
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    engine = conectar_desde_entorno()
    figuras_matrices()
    figuras_histogramas(engine)
    figura_resumen()
    print(f"Figuras guardadas en {os.path.abspath(CARPETA_FIGURAS)}")