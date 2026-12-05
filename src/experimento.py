import os
import pandas as pd
from sklearn.model_selection import train_test_split
from db import conectar_desde_entorno, leer_vista
from metodos import cortes_iguales, cortes_cuantiles, cortes_kmeans, asignar_grupos
from evaluacion import metricas, matriz_confusion
from llm import proponer_cortes

COLUMNAS = {
    "edad": ("v_edad_ref", "edad", 5, None, "Edad en años cumplidos de personas de 15 años o más, Ecuador, encuesta ENIGHUR 2024-2025."),
    "ingreso": ("v_ingreso_ref", "ingreso", 4, None, "Ingreso laboral neto mensual de personas asalariadas en dólares (USD), Ecuador, encuesta ENIGHUR 2024-2025."),
    "horas": ("v_horas_ref", "horas", 5, None, "Horas trabajadas habitualmente por semana en el trabajo principal, Ecuador, encuesta ENIGHUR 2024-2025."),
    "precio": ("v_precio_ref", "precio", 4, 100000, "Valor pagado en dólares (USD) por una compra diaria de alimentos o bebidas de un hogar, Ecuador, encuesta ENIGHUR 2024-2025."),
}

METODOS = {
    "cortes_iguales": cortes_iguales,
    "cuantiles": cortes_cuantiles,
    "kmeans": cortes_kmeans,
}

CORRIDAS_LLM = 3


def particionar(datos, campo, semilla):
    return train_test_split(datos[campo].astype(float), datos["rango_ref"], test_size=0.3, stratify=datos["rango_ref"], random_state=semilla)


def evaluar_cortes(cortes, x_test, y_test, k):
    predichos = asignar_grupos(x_test.values, cortes)
    return predichos, metricas(y_test.values, predichos, k)


def guardar_matriz(y_test, predichos, k, nombre, carpeta):
    matriz = matriz_confusion(y_test.values, predichos, k)
    matriz.to_csv(os.path.join(carpeta, f"matriz_{nombre}.csv"))
    return matriz


def fila(columna, metodo, cortes, resultado):
    return {"columna": columna, "metodo": metodo, "k": len(cortes) + 1, "cortes": [round(float(c), 2) for c in cortes], **resultado}


def ejecutar_metodos(nombre_col, x_train, x_test, y_test, k, carpeta):
    filas = []
    for nombre_met, funcion in METODOS.items():
        cortes = funcion(x_train.values, k)
        predichos, resultado = evaluar_cortes(cortes, x_test, y_test, k)
        guardar_matriz(y_test, predichos, k, f"{nombre_col}_{nombre_met}", carpeta)
        filas.append(fila(nombre_col, nombre_met, cortes, resultado))
    return filas


def ejecutar_llm(nombre_col, descripcion, x_train, x_test, y_test, k, carpeta):
    filas = []
    for corrida in range(1, CORRIDAS_LLM + 1):
        propuesta = proponer_cortes(x_train.values, k, nombre_col, descripcion, corrida)
        predichos, resultado = evaluar_cortes(propuesta["cortes"], x_test, y_test, k)
        guardar_matriz(y_test, predichos, k, f"{nombre_col}_llm{corrida}", carpeta)
        filas.append(fila(nombre_col, f"llm_{corrida}", propuesta["cortes"], resultado))
    return filas


def ejecutar(engine, carpeta="../resultados", semilla=42):
    os.makedirs(carpeta, exist_ok=True)
    filas = []
    for nombre_col, (vista, campo, k, limite, descripcion) in COLUMNAS.items():
        datos = leer_vista(engine, vista, campo, limite)
        x_train, x_test, y_train, y_test = particionar(datos, campo, semilla)
        filas += ejecutar_metodos(nombre_col, x_train, x_test, y_test, k, carpeta)
        filas += ejecutar_llm(nombre_col, descripcion, x_train, x_test, y_test, k, carpeta)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(carpeta, "resultados.csv"), index=False)
    return tabla


if __name__ == "__main__":
    engine = conectar_desde_entorno()
    print("Fuente de datos:", "CSV (carpeta datos/)" if engine is None else "MySQL")
    pd.set_option("display.width", 200)
    print(ejecutar(engine).round(4).to_string(index=False))