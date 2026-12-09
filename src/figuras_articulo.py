import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from experimento import COLUMNAS
from evaluacion import matriz_porcentaje
from rutas import CARPETA_RESULTADOS, CARPETA_FIGURAS

ANCHO_CM = 12.2
METODOS = ["cortes_iguales", "cuantiles", "kmeans", "llm"]
NOMBRES = {"cortes_iguales": "Cortes iguales", "cuantiles": "Cuantiles", "kmeans": "k-means", "llm": "LLM (Gemini)"}
COLORES = {"cortes_iguales": "#9E9E9E", "cuantiles": "#4C78A8", "kmeans": "#E45756", "llm": "#54A24B"}
VARIABLES = {"edad": "Edad", "ingreso": "Ingreso", "horas": "Horas", "precio": "Precio"}
RANGOS_PRECIO = ["< 1", "1 a < 5", "5 a < 20", "≥ 20"]
GRUPOS_KMEANS = ["< 1,39", "1,39 a\n< 3,82", "3,82 a\n< 16,51", "≥ 16,51"]


def configurar_fuente():
    disponibles = {f.name for f in font_manager.fontManager.ttflist}
    familia = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in disponibles), "serif")
    plt.rcParams.update({"font.family": familia, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def guardar(figura, nombre):
    figura.savefig(os.path.join(CARPETA_FIGURAS, nombre), dpi=300, bbox_inches="tight")
    plt.close(figura)


def figura_f1_intervalos():
    tabla = pd.read_csv(os.path.join(CARPETA_RESULTADOS, "intervalos_bootstrap.csv"))
    figura, eje = plt.subplots(figsize=(ANCHO_CM / 2.54, 2.0))
    posiciones = np.arange(len(VARIABLES))
    ancho = 0.2
    for i, metodo in enumerate(METODOS):
        filas = tabla[tabla["metodo"] == metodo].set_index("columna").loc[list(VARIABLES)]
        errores = [filas["f1_macro"] - filas["f1_macro_inf"], filas["f1_macro_sup"] - filas["f1_macro"]]
        eje.bar(posiciones + (i - 1.5) * ancho, filas["f1_macro"], ancho, yerr=errores, capsize=1.5, color=COLORES[metodo], label=NOMBRES[metodo], error_kw={"elinewidth": 0.6})
    eje.set_xticks(posiciones, list(VARIABLES.values()))
    eje.set_ylabel("F1 macro (prueba)")
    eje.set_ylim(0, 1)
    eje.yaxis.set_major_formatter(lambda valor, _: f"{valor:.1f}".replace(".", ","))
    eje.grid(axis="y", linewidth=0.3, alpha=0.6)
    eje.set_axisbelow(True)
    eje.spines[["top", "right"]].set_visible(False)
    eje.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    guardar(figura, "articulo_f1_intervalos.png")


def dibujar_matriz(eje, matriz, porcentaje, titulo):
    valores = matriz.values.astype(float)
    eje.imshow(valores, cmap="Blues", vmin=0, vmax=100 if porcentaje else valores.max())
    limite = (100 if porcentaje else valores.max()) * 0.55
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            texto = f"{valores[i, j]:.1f}".replace(".", ",") if porcentaje else f"{int(valores[i, j]):,}".replace(",", " ")
            eje.text(j, i, texto, ha="center", va="center", fontsize=6.5, color="white" if valores[i, j] > limite else "black")
    eje.set_xticks(range(4), GRUPOS_KMEANS)
    eje.set_yticks(range(4), RANGOS_PRECIO)
    eje.set_xlabel("Grupo predicho por k-means (USD)")
    eje.set_ylabel("Clase real (USD)")
    eje.set_title(titulo)


def figura_matriz_precio():
    matriz = pd.read_csv(os.path.join(CARPETA_RESULTADOS, "matriz_precio_kmeans.csv"), index_col=0)
    figura, ejes = plt.subplots(1, 2, figsize=(ANCHO_CM / 2.54, 2.8))
    dibujar_matriz(ejes[0], matriz, False, "(a) Valores absolutos")
    dibujar_matriz(ejes[1], matriz_porcentaje(matriz), True, "(b) % por clase real")
    figura.tight_layout(w_pad=1.5)
    guardar(figura, "articulo_matriz_precio_kmeans.png")


if __name__ == "__main__":
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    configurar_fuente()
    figura_f1_intervalos()
    figura_matriz_precio()
    print(f"Figuras del artículo guardadas en {CARPETA_FIGURAS}")
