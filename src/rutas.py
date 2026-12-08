import os

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARPETA_DATOS = os.path.join(RAIZ, "datos")
CARPETA_RESULTADOS = os.path.join(RAIZ, "resultados")
CARPETA_FIGURAS = os.path.join(RAIZ, "figuras")
ARCHIVO_ENV = os.path.join(RAIZ, ".env")
