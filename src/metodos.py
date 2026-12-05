import numpy as np
from sklearn.cluster import KMeans


def cortes_iguales(valores, k):
    return np.linspace(valores.min(), valores.max(), k + 1)[1:-1]


def cortes_cuantiles(valores, k):
    cortes = np.quantile(valores, np.linspace(0, 1, k + 1)[1:-1])
    return np.unique(cortes)


def cortes_kmeans(valores, k, semilla=42):
    modelo = KMeans(n_clusters=k, n_init=10, random_state=semilla)
    modelo.fit(np.asarray(valores, dtype=float).reshape(-1, 1))
    centros = np.sort(modelo.cluster_centers_.ravel())
    return (centros[:-1] + centros[1:]) / 2


def asignar_grupos(valores, cortes):
    indices = np.searchsorted(np.asarray(cortes), np.asarray(valores, dtype=float), side="right") + 1
    return np.array([f"range{i}" for i in indices])