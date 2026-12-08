import numpy as np
from sklearn.cluster import KMeans


def cortes_iguales(valores, k):
    return np.linspace(valores.min(), valores.max(), k + 1)[1:-1]


def cortes_cuantiles(valores, k):
    cortes = np.quantile(valores, np.linspace(0, 1, k + 1)[1:-1])
    return np.unique(cortes)


def transformar(valores, transformacion):
    valores = np.asarray(valores, dtype=float)
    return np.log1p(valores) if transformacion == "log" else valores


def invertir(valores, transformacion):
    valores = np.asarray(valores, dtype=float)
    return np.expm1(valores) if transformacion == "log" else valores


def cortes_kmeans(valores, k, semilla=42, n_init=10, transformacion="lineal"):
    modelo = KMeans(n_clusters=k, n_init=n_init, random_state=semilla)
    modelo.fit(transformar(valores, transformacion).reshape(-1, 1))
    centros = np.sort(modelo.cluster_centers_.ravel())
    return invertir((centros[:-1] + centros[1:]) / 2, transformacion)


def asignar_grupos(valores, cortes):
    indices = np.searchsorted(np.asarray(cortes, dtype=float), np.asarray(valores, dtype=float), side="right") + 1
    return np.array([f"range{i}" for i in indices])
