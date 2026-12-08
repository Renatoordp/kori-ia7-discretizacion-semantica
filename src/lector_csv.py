import io
import re
import numpy as np
import pandas as pd

PROPORCION_NUMERICA = 0.9
MAXIMO_CLASES = 20
COLUMNA_REFERENCIA = "rango_ref"
PATRON_RANGO = re.compile(r"^range(\d+)$")
MINIMO_POR_CLASE = 10


def leer_archivo(contenido):
    datos = pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    datos.columns = [str(c).strip() for c in datos.columns]
    return datos


def convertir_numero(serie):
    texto = serie.astype(str).str.strip().str.replace(r"[\s$]", "", regex=True)
    coma_decimal = texto.str.rfind(",") > texto.str.rfind(".")
    europeo = texto.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    americano = texto.str.replace(",", "", regex=False)
    return pd.to_numeric(europeo.where(coma_decimal, americano), errors="coerce")


def es_identificador(numeros):
    return numeros.is_unique and (numeros % 1 == 0).all()


def es_numerica(serie):
    presentes = serie.dropna()
    presentes = presentes[presentes.astype(str).str.strip() != ""]
    if presentes.empty:
        return False
    numeros = convertir_numero(presentes)
    return numeros.notna().mean() >= PROPORCION_NUMERICA and numeros.nunique() > MAXIMO_CLASES and not es_identificador(numeros.dropna())


def columnas_numericas(datos, todas=False):
    if todas:
        return list(datos.columns)
    return [c for c in datos.columns if es_numerica(datos[c])]


def columnas_referencia(datos, columna_valor, todas=False):
    if todas:
        return [c for c in datos.columns if c != columna_valor]
    return [c for c in datos.columns if c != columna_valor and 1 < datos[c].nunique() <= MAXIMO_CLASES]


def indice_referencia(candidatas):
    return candidatas.index(COLUMNA_REFERENCIA) if COLUMNA_REFERENCIA in candidatas else 0


def orden_clases(tabla):
    clases = tabla["rango_ref"].unique()
    numeros = [PATRON_RANGO.match(c) for c in clases]
    if all(numeros):
        return sorted(clases, key=lambda c: int(PATRON_RANGO.match(c).group(1)))
    return list(tabla.groupby("rango_ref")["valor"].median().sort_values().index)


def normalizar_referencia(tabla):
    orden = orden_clases(tabla)
    nombres = {clase: f"range{i}" for i, clase in enumerate(orden, start=1)}
    return tabla.assign(rango_ref=tabla["rango_ref"].map(nombres)), nombres


def limpiar(datos, columna_valor, columna_ref):
    valores = convertir_numero(datos[columna_valor])
    clases = datos[columna_ref].astype(str).str.strip().where(datos[columna_ref].notna())
    tabla = pd.DataFrame({"valor": valores, "rango_ref": clases}).replace([np.inf, -np.inf], np.nan).dropna()
    return tabla[tabla["rango_ref"] != ""]


def preparar_datos(datos, columna_valor, columna_ref):
    tabla = limpiar(datos, columna_valor, columna_ref)
    if tabla.empty:
        return tabla, {}
    return normalizar_referencia(tabla)


def clases_renombradas(nombres):
    return {original: nuevo for original, nuevo in nombres.items() if original != nuevo}


def revisar(tabla, total_filas):
    avisos, errores = [], []
    descartadas = total_filas - len(tabla)
    if descartadas:
        avisos.append(f"Se descartaron {descartadas:,} filas sin número válido o sin grupo de referencia.")
    if tabla.empty:
        return avisos, ["La columna elegida no tiene valores numéricos válidos."]
    k = tabla["rango_ref"].nunique()
    if k < 2:
        errores.append("La columna de referencia necesita al menos 2 grupos.")
    elif tabla["valor"].nunique() < k:
        errores.append(f"La columna numérica tiene menos valores distintos ({tabla['valor'].nunique()}) que grupos ({k}).")
    conteo = tabla["rango_ref"].value_counts().sort_index()
    pocos = conteo[conteo < MINIMO_POR_CLASE]
    if k >= 2 and not pocos.empty:
        errores.append(f"Cada grupo necesita al menos {MINIMO_POR_CLASE} casos para la partición y la validación cruzada. Con menos: " + ", ".join(f"{c} ({n})" for c, n in pocos.items()) + ".")
    return avisos, errores
