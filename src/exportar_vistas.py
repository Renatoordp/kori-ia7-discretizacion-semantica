import os
from db import conectar_desde_entorno, leer_mysql, ruta_csv, CARPETA_DATOS
from experimento import COLUMNAS


def exportar(engine):
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    for vista, campo, k, limite, descripcion in COLUMNAS.values():
        datos = leer_mysql(engine, vista, campo, limite)
        datos.to_csv(ruta_csv(vista), index=False)
        print(f"{vista}: {len(datos):,} filas → {os.path.abspath(ruta_csv(vista))}")


if __name__ == "__main__":
    engine = conectar_desde_entorno()
    if engine is None:
        raise SystemExit("Se necesita la conexión a MySQL (MYSQL_CLAVE en .env) para exportar las vistas.")
    exportar(engine)