import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, adjusted_rand_score, cohen_kappa_score


def etiquetas_ordenadas(k):
    return [f"range{i}" for i in range(1, k + 1)]


def matriz_confusion(reales, predichos, k):
    etiquetas = etiquetas_ordenadas(k)
    matriz = confusion_matrix(reales, predichos, labels=etiquetas)
    return pd.DataFrame(matriz, index=[f"true {e}" for e in etiquetas], columns=[f"pred {e}" for e in etiquetas])


def matriz_porcentaje(matriz):
    totales = matriz.sum(axis=1).replace(0, 1)
    return (matriz.div(totales, axis=0) * 100).round(1)


def metricas_por_clase(reales, predichos, k):
    etiquetas = etiquetas_ordenadas(k)
    precision, recall, f1, soporte = precision_recall_fscore_support(reales, predichos, labels=etiquetas, zero_division=0)
    return pd.DataFrame({"clase": etiquetas, "precision": precision, "recall": recall, "f1": f1, "soporte": soporte})


def metricas(reales, predichos, k):
    etiquetas = etiquetas_ordenadas(k)
    precision, recall, f1, _ = precision_recall_fscore_support(reales, predichos, labels=etiquetas, average="macro", zero_division=0)
    conteo = pd.Series(predichos).value_counts()
    ocupados = sum(1 for e in etiquetas if conteo.get(e, 0) > 0)
    return {
        "accuracy": accuracy_score(reales, predichos),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "kappa": cohen_kappa_score(reales, predichos),
        "ari": adjusted_rand_score(reales, predichos),
        "grupos_ocupados_prueba": ocupados,
        "grupos_vacios": k - ocupados,
        "grupo_mayor_pct": conteo.max() / len(predichos),
    }
