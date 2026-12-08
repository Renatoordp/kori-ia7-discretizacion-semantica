import os
import sys
import pandas as pd
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, METODOS_BASE, particionar
from metodos import cortes_kmeans, asignar_grupos
from evaluacion import metricas
from validacion import seleccionar_kmeans
from llm import proponer_cortes
from rutas import CARPETA_RESULTADOS

SEMILLAS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
METRICAS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa", "ari"]
NOMBRES = {"cortes_iguales": "Cortes iguales", "cuantiles": "Cuantiles", "kmeans": "k-means", "llm": "LLM"}


def fila(columna, semilla, metodo, cortes, x_test, y_test, k, detalle=""):
    predichos = asignar_grupos(x_test.values, cortes)
    return {"columna": columna, "semilla": semilla, "metodo": metodo, "k_generado": len(cortes) + 1, "detalle": detalle, **{m: v for m, v in metricas(y_test.values, predichos, k).items() if m in METRICAS}}


def cortes_llm(x_train, k, columna, descripcion, usar_llm, solo_cache=False):
    if not usar_llm:
        return None, "sin consulta"
    try:
        return proponer_cortes(x_train.values, k, columna, descripcion, 1, solo_cache=solo_cache)["cortes"], ""
    except Exception as error:
        return None, f"error: {error}"


def evaluar_semilla(columna, datos, campo, k, descripcion, semilla, usar_llm, solo_cache):
    x_train, x_test, y_train, y_test = particionar(datos, campo, semilla)
    filas = [fila(columna, semilla, nombre, funcion(x_train.values, k), x_test, y_test, k) for nombre, funcion in METODOS_BASE.items()]
    mejor, _ = seleccionar_kmeans(x_train.values, y_train.values, k, semilla)
    detalle = f"transformacion={mejor['transformacion']}, n_init={mejor['n_init']}"
    filas.append(fila(columna, semilla, "kmeans", cortes_kmeans(x_train.values, k, semilla, **mejor), x_test, y_test, k, detalle))
    cortes, estado = cortes_llm(x_train, k, columna, descripcion, usar_llm, solo_cache)
    if cortes is not None:
        filas.append(fila(columna, semilla, "llm", cortes, x_test, y_test, k))
    elif usar_llm and not solo_cache:
        print(f"  LLM omitido en {columna}, semilla {semilla}: {estado}")
        print("  Gemini no está disponible: el resto de semillas usa solo las respuestas guardadas.")
    return filas, cortes is not None or solo_cache


def resumir(tabla):
    resumen = tabla.groupby(["columna", "metodo"])[METRICAS].agg(["mean", "std"])
    resumen.columns = [f"{metrica}_{estadistico.replace('mean', 'media').replace('std', 'desv')}" for metrica, estadistico in resumen.columns]
    resumen.insert(0, "ejecuciones", tabla.groupby(["columna", "metodo"]).size())
    orden_columnas = {c: i for i, c in enumerate(COLUMNAS)}
    orden_metodos = {m: i for i, m in enumerate(NOMBRES)}
    resumen = resumen.reset_index()
    return resumen.sort_values(by=["columna", "metodo"], key=lambda s: s.map(orden_columnas if s.name == "columna" else orden_metodos)).reset_index(drop=True)


def ejecutar(engine, usar_llm=True, carpeta=CARPETA_RESULTADOS):
    filas, solo_cache = [], False
    for columna, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        for semilla in SEMILLAS:
            print(f"{columna}: semilla {semilla}")
            nuevas, disponible = evaluar_semilla(columna, datos, campo, k, descripcion, semilla, usar_llm, solo_cache)
            filas.extend(nuevas)
            solo_cache = solo_cache or not disponible
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(carpeta, "repeticiones.csv"), index=False)
    resumen = resumir(tabla)
    resumen.to_csv(os.path.join(carpeta, "repeticiones_resumen.csv"), index=False)
    return resumen


if __name__ == "__main__":
    usar_llm = "--sin-llm" not in sys.argv
    resumen = ejecutar(conectar_desde_entorno(), usar_llm)
    pd.set_option("display.width", 250)
    columnas = ["columna", "metodo", "ejecuciones", "f1_macro_media", "f1_macro_desv", "accuracy_media", "accuracy_desv"]
    print(resumen[columnas].round(3).to_string(index=False))
    faltantes = resumen[(resumen["metodo"] == "llm") & (resumen["ejecuciones"] < len(SEMILLAS))]
    if usar_llm and (not faltantes.empty or "llm" not in set(resumen["metodo"])):
        print("Faltan ejecuciones del LLM; vuelve a ejecutar más tarde para completarlas.")
