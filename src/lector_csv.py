import io
import re
import pandas as pd

PROPORCION_NUMERICA = 0.9
MAXIMO_CLASES = 20
COLUMNA_REFERENCIA = "rango_ref"
PATRON_RANGO = re.compile(r"^range\d+$")


def leer_archivo(contenido):
    return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", dtype=str, encoding_errors="replace")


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


def columnas_numericas(datos):
    return [c for c in datos.columns if es_numerica(datos[c])]


def columnas_referencia(datos, columna_valor):
    return [c for c in datos.columns if c != columna_valor and 1 < datos[c].nunique() <= MAXIMO_CLASES]


def indice_referencia(candidatas):
    return candidatas.index(COLUMNA_REFERENCIA) if COLUMNA_REFERENCIA in candidatas else 0


def normalizar_referencia(datos):
    clases = datos["rango_ref"].astype(str).str.strip()
    if clases.map(lambda c: bool(PATRON_RANGO.match(c))).all():
        return datos.assign(rango_ref=clases)
    orden = datos.assign(rango_ref=clases).groupby("rango_ref")["valor"].median().sort_values().index
    nombres = {clase: f"range{i}" for i, clase in enumerate(orden, start=1)}
    return datos.assign(rango_ref=clases.map(nombres))


def preparar_datos(datos, columna_valor, columna_ref):
    tabla = pd.DataFrame({"valor": convertir_numero(datos[columna_valor]), "rango_ref": datos[columna_ref]}).dropna()
    return normalizar_referencia(tabla)


def numero_clases(datos, columna_ref):
    return int(datos[columna_ref].dropna().nunique())
