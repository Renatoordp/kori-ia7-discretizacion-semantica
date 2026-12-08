import os
import pandas as pd
import matplotlib.pyplot as plt
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS_BASE, CORTES_REFERENCIA, SEMILLA, particionar
from metodos import cortes_kmeans
from validacion import leer_seleccion
from llm import proponer_cortes
from evaluacion import matriz_porcentaje
from graficos import mapa_matriz
from rutas import CARPETA_RESULTADOS, CARPETA_FIGURAS

METODOS_FIGURA = ["cortes_iguales", "cuantiles", "kmeans", "llm1"]
NOMBRES = {"cortes_iguales": "Cortes iguales", "cuantiles": "Cuantiles", "kmeans": "k-means", "llm1": "LLM"}


def guardar(figura, nombre):
    figura.savefig(os.path.join(CARPETA_FIGURAS, nombre), dpi=300, bbox_inches="tight")
    plt.close(figura)


def figuras_matrices():
    for columna in COLUMNAS:
        for metodo in METODOS_FIGURA:
            matriz = pd.read_csv(os.path.join(CARPETA_RESULTADOS, f"matriz_{columna}_{metodo}.csv"), index_col=0)
            guardar(mapa_matriz(matriz, f"{columna} · {NOMBRES[metodo]} (absoluta)"), f"matriz_{columna}_{metodo}.png")
            guardar(mapa_matriz(matriz_porcentaje(matriz), f"{columna} · {NOMBRES[metodo]} (% por grupo real)"), f"matriz_{columna}_{metodo}_pct.png")


def cortes_por_metodo(x_train, k, columna, descripcion):
    cortes = {NOMBRES[m]: list(funcion(x_train.values, k)) for m, funcion in METODOS_BASE.items()}
    cortes["k-means"] = list(cortes_kmeans(x_train.values, k, SEMILLA, **leer_seleccion()[columna]))
    cortes["LLM"] = proponer_cortes(x_train.values, k, columna, descripcion, 1)["cortes"]
    return cortes


def figura_cortes(x_train, cortes, columna):
    figura, ejes = plt.subplots(len(cortes), 1, figsize=(8, 2.2 * len(cortes)), sharex=True)
    limite = x_train.quantile(0.995)
    for eje, (nombre, valores_corte) in zip(ejes, cortes.items()):
        eje.hist(x_train[x_train <= limite], bins=60, color="#4C78A8")
        for corte in CORTES_REFERENCIA[columna]:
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


def figuras_histogramas(engine):
    for columna, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        x_train, x_test, y_train, y_test = particionar(datos, campo)
        guardar(figura_cortes(x_train, cortes_por_metodo(x_train, k, columna, descripcion), columna), f"cortes_{columna}.png")


def figura_resumen():
    tabla = pd.read_csv(os.path.join(CARPETA_RESULTADOS, "resultados.csv"))
    tabla = tabla[tabla["metodo"].isin(METODOS_FIGURA)]
    pivote = tabla.pivot(index="columna", columns="metodo", values="f1_macro")[METODOS_FIGURA].reindex(list(COLUMNAS))
    pivote.columns = [NOMBRES[m] for m in METODOS_FIGURA]
    figura, eje = plt.subplots(figsize=(8, 4))
    pivote.plot.bar(ax=eje, rot=0)
    eje.set_ylabel("F1 macro")
    eje.set_xlabel("")
    eje.set_ylim(0, 1)
    eje.set_title("F1 macro por columna y método (conjunto de prueba)")
    figura.tight_layout()
    guardar(figura, "resumen_f1.png")


if __name__ == "__main__":
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    engine = conectar_desde_entorno()
    figuras_matrices()
    figuras_histogramas(engine)
    figura_resumen()
    print(f"Figuras guardadas en {CARPETA_FIGURAS}")
