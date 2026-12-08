import os
import pandas as pd
from sklearn.model_selection import train_test_split
from db import conectar_desde_entorno, leer_vista
from metodos import cortes_iguales, cortes_cuantiles, cortes_kmeans, asignar_grupos
from evaluacion import metricas, metricas_por_clase, matriz_confusion, matriz_porcentaje
from validacion import seleccionar_kmeans, guardar_seleccion
from llm import proponer_cortes
from rutas import CARPETA_RESULTADOS

COLUMNAS = {
    "edad": ("v_edad_ref", "edad", 5, None, "Edad en años cumplidos de personas de 15 años o más, Ecuador, encuesta ENIGHUR 2024-2025."),
    "ingreso": ("v_ingreso_ref", "ingreso", 4, None, "Ingreso laboral neto mensual de personas asalariadas en dólares (USD), Ecuador, encuesta ENIGHUR 2024-2025."),
    "horas": ("v_horas_ref", "horas", 5, None, "Horas trabajadas habitualmente por semana en el trabajo principal, Ecuador, encuesta ENIGHUR 2024-2025."),
    "precio": ("v_precio_ref", "precio", 4, 100000, "Valor pagado en dólares (USD) por una compra diaria de alimentos o bebidas de un hogar, Ecuador, encuesta ENIGHUR 2024-2025."),
}

CORTES_REFERENCIA = {"edad": [25, 35, 45, 65], "ingreso": [470, 940, 1410], "horas": [30, 40, 41, 61], "precio": [1, 5, 20]}

METODOS_BASE = {
    "cortes_iguales": cortes_iguales,
    "cuantiles": cortes_cuantiles,
}

CORRIDAS_LLM = 3
SEMILLA = 42


def particionar(datos, campo, semilla=SEMILLA):
    return train_test_split(datos[campo].astype(float), datos["rango_ref"], test_size=0.3, stratify=datos["rango_ref"], random_state=semilla)


def evaluar(columna, metodo, cortes, x_test, y_test, k, carpeta, hiperparametros=""):
    predichos = asignar_grupos(x_test.values, cortes)
    matriz = matriz_confusion(y_test.values, predichos, k)
    matriz.to_csv(os.path.join(carpeta, f"matriz_{columna}_{metodo}.csv"))
    matriz_porcentaje(matriz).to_csv(os.path.join(carpeta, f"matriz_{columna}_{metodo}_pct.csv"))
    resumen = {
        "columna": columna,
        "metodo": metodo,
        "k_solicitado": k,
        "k_generado": len(cortes) + 1,
        "cortes": [round(float(c), 2) for c in cortes],
        "hiperparametros": hiperparametros,
        **metricas(y_test.values, predichos, k),
    }
    por_clase = metricas_por_clase(y_test.values, predichos, k)
    por_clase.insert(0, "metodo", metodo)
    por_clase.insert(0, "columna", columna)
    return resumen, por_clase


def ejecutar_base(columna, x_train, x_test, y_test, k, carpeta):
    return [evaluar(columna, nombre, funcion(x_train.values, k), x_test, y_test, k, carpeta) for nombre, funcion in METODOS_BASE.items()]


def ejecutar_kmeans(columna, x_train, y_train, x_test, y_test, k, carpeta):
    mejor, tabla_cv = seleccionar_kmeans(x_train.values, y_train.values, k, SEMILLA)
    tabla_cv.insert(0, "columna", columna)
    cortes = cortes_kmeans(x_train.values, k, SEMILLA, **mejor)
    texto = f"transformacion={mejor['transformacion']}, n_init={mejor['n_init']}"
    return evaluar(columna, "kmeans", cortes, x_test, y_test, k, carpeta, texto), mejor, tabla_cv


def ejecutar_llm(columna, descripcion, x_train, x_test, y_test, k, carpeta):
    resultados = []
    for corrida in range(1, CORRIDAS_LLM + 1):
        propuesta = proponer_cortes(x_train.values, k, columna, descripcion, corrida)
        resultados.append(evaluar(columna, f"llm{corrida}", propuesta["cortes"], x_test, y_test, k, carpeta, f"modelo={propuesta['modelo']}"))
    return resultados


def guardar_tablas(resumenes, por_clase, validaciones, carpeta):
    tabla = pd.DataFrame(resumenes)
    tabla.to_csv(os.path.join(carpeta, "resultados.csv"), index=False)
    pd.concat(por_clase).to_csv(os.path.join(carpeta, "resultados_por_clase.csv"), index=False)
    pd.concat(validaciones).to_csv(os.path.join(carpeta, "validacion_kmeans.csv"), index=False)
    return tabla


def ejecutar(engine, carpeta=CARPETA_RESULTADOS):
    os.makedirs(carpeta, exist_ok=True)
    resumenes, por_clase, validaciones, seleccion = [], [], [], {}
    for columna, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        x_train, x_test, y_train, y_test = particionar(datos, campo)
        resultado_kmeans, seleccion[columna], tabla_cv = ejecutar_kmeans(columna, x_train, y_train, x_test, y_test, k, carpeta)
        validaciones.append(tabla_cv)
        for resumen, clases in ejecutar_base(columna, x_train, x_test, y_test, k, carpeta) + [resultado_kmeans] + ejecutar_llm(columna, descripcion, x_train, x_test, y_test, k, carpeta):
            resumenes.append(resumen)
            por_clase.append(clases)
    guardar_seleccion(seleccion)
    return guardar_tablas(resumenes, por_clase, validaciones, carpeta)


if __name__ == "__main__":
    engine = conectar_desde_entorno()
    print("Fuente de datos:", "CSV (carpeta datos/)" if engine is None else "MySQL")
    pd.set_option("display.width", 250)
    columnas = ["columna", "metodo", "k_solicitado", "k_generado", "accuracy", "precision_macro", "recall_macro", "f1_macro", "grupos_vacios"]
    print(ejecutar(engine)[columnas].round(4).to_string(index=False))
