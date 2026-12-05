import json
import os
import numpy as np
from google import genai
from google.genai import types

MODELO = "gemini-3.8-flash"
ARCHIVO_CACHE = "../resultados/llm_respuestas.json"


def perfil(valores):
    valores = np.asarray(valores, dtype=float)
    unicos, conteos = np.unique(valores, return_counts=True)
    orden = np.argsort(conteos)[::-1][:5]
    return {
        "n": int(len(valores)),
        "minimo": round(float(valores.min()), 2),
        "maximo": round(float(valores.max()), 2),
        "media": round(float(valores.mean()), 2),
        "percentiles": {str(p): round(float(np.percentile(valores, p)), 2) for p in (5, 25, 50, 75, 95)},
        "valores_mas_frecuentes": {str(round(float(unicos[i]), 2)): round(float(conteos[i] / len(valores)), 4) for i in orden},
    }


def construir_prompt(columna, descripcion, datos_perfil, k):
    return (
        "Eres un analista de datos experto en estadísticas oficiales de Ecuador.\n"
        f"Debes dividir la columna numérica '{columna}' en exactamente {k} grupos con significado para un usuario no técnico.\n"
        f"Descripción de la columna: {descripcion}\n"
        f"Perfil estadístico de los datos: {json.dumps(datos_perfil, ensure_ascii=False)}\n"
        f"Devuelve exactamente {k - 1} puntos de corte en orden ascendente, una etiqueta corta en español para cada uno de los {k} grupos "
        "y una justificación breve. Un valor igual a un corte pertenece al grupo superior.\n"
        'Responde solo con JSON con esta forma: {"cortes": [números], "etiquetas": [textos], "justificacion": "texto"}'
    )


def validar(respuesta, k):
    cortes = sorted(float(c) for c in respuesta["cortes"])
    if len(cortes) != k - 1 or len(set(cortes)) != len(cortes):
        raise ValueError(f"El LLM devolvió {len(cortes)} cortes y se esperaban {k - 1}")
    respuesta["cortes"] = cortes
    return respuesta


def consultar_gemini(prompt):
    cliente = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    configuracion = types.GenerateContentConfig(response_mime_type="application/json", temperature=1.0)
    respuesta = cliente.models.generate_content(model=MODELO, contents=prompt, config=configuracion)
    return json.loads(respuesta.text)


def leer_cache():
    if os.path.exists(ARCHIVO_CACHE):
        with open(ARCHIVO_CACHE, encoding="utf-8") as archivo:
            return json.load(archivo)
    return {}


def guardar_cache(cache):
    os.makedirs(os.path.dirname(ARCHIVO_CACHE), exist_ok=True)
    with open(ARCHIVO_CACHE, "w", encoding="utf-8") as archivo:
        json.dump(cache, archivo, ensure_ascii=False, indent=2)


def proponer_cortes(valores, k, columna, descripcion, corrida, intentos=3):
    cache = leer_cache()
    clave = f"{columna}_corrida{corrida}"
    if clave in cache:
        return cache[clave]
    prompt = construir_prompt(columna, descripcion, perfil(valores), k)
    for intento in range(intentos):
        try:
            respuesta = validar(consultar_gemini(prompt), k)
            break
        except (ValueError, KeyError, json.JSONDecodeError):
            if intento == intentos - 1:
                raise
    cache[clave] = {"modelo": MODELO, "prompt": prompt, **respuesta}
    guardar_cache(cache)
    return cache[clave]