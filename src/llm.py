import hashlib
import json
import os
import numpy as np
from google import genai
from google.genai import types
from rutas import CARPETA_RESULTADOS

MODELO = "gemini-3.8-flash"
ARCHIVO_CACHE = os.path.join(CARPETA_RESULTADOS, "llm_respuestas.json")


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


def huella(prompt):
    return hashlib.sha256(f"{MODELO}\n{prompt}".encode("utf-8")).hexdigest()[:12]


def clave_cache(columna, corrida, prompt):
    return f"{columna}_corrida{corrida}_{huella(prompt)}"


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


def buscar_en_cache(cache, columna, corrida, prompt):
    entrada = cache.get(clave_cache(columna, corrida, prompt))
    if entrada:
        return entrada
    anterior = cache.get(f"{columna}_corrida{corrida}")
    if anterior and anterior.get("prompt") == prompt and anterior.get("modelo") == MODELO:
        return anterior
    return None


def consultar_con_reintentos(prompt, k, intentos):
    for intento in range(intentos):
        try:
            return validar(consultar_gemini(prompt), k)
        except (ValueError, KeyError, json.JSONDecodeError):
            if intento == intentos - 1:
                raise


def proponer_cortes(valores, k, columna, descripcion, corrida, intentos=3):
    prompt = construir_prompt(columna, descripcion, perfil(valores), k)
    cache = leer_cache()
    entrada = buscar_en_cache(cache, columna, corrida, prompt)
    if entrada:
        return entrada
    respuesta = consultar_con_reintentos(prompt, k, intentos)
    cache[clave_cache(columna, corrida, prompt)] = {"modelo": MODELO, "corrida": corrida, "huella": huella(prompt), "prompt": prompt, **respuesta}
    guardar_cache(cache)
    return cache[clave_cache(columna, corrida, prompt)]
