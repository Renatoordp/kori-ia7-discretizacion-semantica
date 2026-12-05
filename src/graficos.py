import matplotlib.pyplot as plt
import numpy as np


def histograma_con_cortes(valores, cortes, titulo):
    figura, eje = plt.subplots(figsize=(8, 3.5))
    limite = np.percentile(valores, 99.5)
    eje.hist(valores[valores <= limite], bins=60, color="#4C78A8")
    for corte in cortes:
        if corte <= limite:
            eje.axvline(corte, color="#E45756", linestyle="--", linewidth=1.5)
    eje.set_title(titulo)
    eje.set_xlabel("Valor")
    eje.set_ylabel("Frecuencia")
    figura.tight_layout()
    return figura


def mapa_matriz(matriz, titulo):
    figura, eje = plt.subplots(figsize=(5, 4))
    imagen = eje.imshow(matriz.values, cmap="Blues")
    eje.set_xticks(range(matriz.shape[1]), [c.replace("pred ", "") for c in matriz.columns], rotation=45)
    eje.set_yticks(range(matriz.shape[0]), [i.replace("true ", "") for i in matriz.index])
    eje.set_xlabel("Grupo asignado por el método")
    eje.set_ylabel("Grupo de referencia")
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            eje.text(j, i, f"{matriz.values[i, j]:g}", ha="center", va="center", fontsize=8)
    figura.colorbar(imagen)
    eje.set_title(titulo)
    figura.tight_layout()
    return figura