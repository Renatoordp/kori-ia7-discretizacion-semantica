import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

CARPETA_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos")


def conectar(usuario, clave, host="localhost", puerto=3306, base="kori_ia7"):
    url = URL.create("mysql+pymysql", username=usuario, password=clave, host=host, port=puerto, database=base)
    return create_engine(url)


def conectar_desde_entorno():
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    if os.environ.get("FUENTE_DATOS", "mysql").lower() == "csv" or not os.environ.get("MYSQL_CLAVE"):
        return None
    return conectar(os.environ.get("MYSQL_USUARIO", "root"), os.environ["MYSQL_CLAVE"], puerto=int(os.environ.get("MYSQL_PUERTO", "3306")))


def ruta_csv(vista):
    return os.path.join(CARPETA_DATOS, f"{vista}.csv")


def leer_csv(vista, columna):
    return pd.read_csv(ruta_csv(vista))[[columna, "rango_ref"]]


def leer_mysql(engine, vista, columna, limite=None):
    consulta = f"SELECT {columna}, rango_ref FROM {vista}"
    if limite:
        consulta += f" ORDER BY RAND(42) LIMIT {limite}"
    return pd.read_sql(consulta, engine)


def leer_vista(engine, vista, columna, limite=None):
    if engine is None:
        return leer_csv(vista, columna)
    return leer_mysql(engine, vista, columna, limite)