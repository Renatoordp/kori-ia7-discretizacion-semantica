import os
import pandas as pd
from db import conectar_desde_entorno, leer_vista
from experimento import COLUMNAS, particionar
from llm import proponer_cortes
from repeticiones import SEMILLAS, fila, resumir
from rutas import CARPETA_RESULTADOS

SEMILLA_CORTES = 42
COLUMNAS_FIJAS = ["horas", "precio"]
METODO = "llm_cortes_fijos"
DETALLE = "Cortes Gemini corrida1 reutilizados; sin nueva consulta"


def cortes_guardados(datos, campo, k, columna, descripcion):
    x_train, _, _, _ = particionar(datos, campo, SEMILLA_CORTES)
    return proponer_cortes(x_train.values, k, columna, descripcion, 1, solo_cache=True)["cortes"]


def evaluar_columna(engine, columna):
    vista, campo, k, limite, descripcion = COLUMNAS[columna]
    datos = leer_vista(engine, vista, campo, limite)
    cortes = cortes_guardados(datos, campo, k, columna, descripcion)
    filas = []
    for semilla in SEMILLAS:
        _, x_test, _, y_test = particionar(datos, campo, semilla)
        filas.append(fila(columna, semilla, METODO, cortes, x_test, y_test, k, DETALLE))
    return filas


def ejecutar(engine, carpeta=CARPETA_RESULTADOS):
    ruta = os.path.join(carpeta, "repeticiones.csv")
    anterior = pd.read_csv(ruta)
    nuevas = [f for columna in COLUMNAS_FIJAS for f in evaluar_columna(engine, columna)]
    tabla = pd.concat([anterior[anterior["metodo"] != METODO], pd.DataFrame(nuevas)], ignore_index=True)
    tabla.to_csv(ruta, index=False)
    resumen = resumir(tabla)
    resumen.to_csv(os.path.join(carpeta, "repeticiones_resumen.csv"), index=False)
    return resumen[resumen["metodo"] == METODO]


if __name__ == "__main__":
    resumen = ejecutar(conectar_desde_entorno())
    print(resumen[["columna", "metodo", "ejecuciones", "f1_macro_media", "f1_macro_desv", "accuracy_media", "accuracy_desv"]].round(3).to_string(index=False))
