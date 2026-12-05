CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.encabezado {background: linear-gradient(120deg, #1F6FEB 0%, #6E40C9 100%); color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;}
.encabezado h1 {color: white; margin: 0; font-size: 2rem;}
.encabezado p {color: #E6EDFF; margin: .4rem 0 0 0;}
.chip {display: inline-block; background: rgba(255,255,255,.18); padding: .2rem .7rem; border-radius: 999px; margin: .6rem .4rem 0 0; font-size: .85rem;}
div[data-testid="stMetric"] {background: white; border: 1px solid #E3E8F0; border-radius: 14px; padding: .9rem 1rem; box-shadow: 0 1px 3px rgba(16,24,40,.06);}
.tarjeta-llm {background: #F1F5FF; border-left: 5px solid #6E40C9; border-radius: 10px; padding: 1rem 1.2rem; margin: .8rem 0;}
.leyenda {font-size: .85rem; color: #5B6B7F;}
</style>
"""


def encabezado(titulo, subtitulo, chips):
    etiquetas = "".join(f'<span class="chip">{c}</span>' for c in chips)
    return f'<div class="encabezado"><h1>{titulo}</h1><p>{subtitulo}</p>{etiquetas}</div>'


def tarjeta_llm(texto):
    return f'<div class="tarjeta-llm"><b>Justificación del LLM</b><br>{texto}</div>'