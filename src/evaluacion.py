import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, adjusted_rand_score, cohen_kappa_score


def etiquetas_ordenadas(k):
    return [f"range{i}" for i in range(1, k + 1)]


def matriz_confusion(reales, predichos, k):
    etiquetas = etiquetas_ordenadas(max(k, len(set(predichos))))
    matriz = confusion_matrix(reales, predichos, labels=etiquetas)
    return pd.DataFrame(matriz, index=[f"true {e}" for e in etiquetas], columns=[f"pred {e}" for e in etiquetas])


def metricas(reales, predichos, k):
    etiquetas = etiquetas_ordenadas(k)
    conteo = pd.Series(predichos).value_counts()
    return {
        "accuracy": accuracy_score(reales, predichos),
        "f1_macro": f1_score(reales, predichos, labels=etiquetas, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(reales, predichos),
        "ari": adjusted_rand_score(reales, predichos),
        "grupos_vacios": sum(1 for e in etiquetas if conteo.get(e, 0) == 0),
        "grupo_mayor_pct": conteo.max() / len(predichos),
    }