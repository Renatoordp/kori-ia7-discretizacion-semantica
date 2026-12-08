import numpy as np
import plotly.express as px
import plotly.graph_objects as go

AZUL = "#1F6FEB"
ROJO = "#E5484D"
VERDE = "#30A46C"


def histograma(valores, cortes, referencia=None):
    limite = float(np.percentile(valores, 99.5))
    figura = go.Figure(go.Histogram(x=valores[valores <= limite], nbinsx=60, marker_color=AZUL, opacity=0.85, name="Datos"))
    for corte in referencia or []:
        if corte <= limite:
            figura.add_vline(x=corte, line=dict(color=VERDE, dash="dot", width=2), annotation_text=f"{round(float(corte), 2):g}", annotation_position="top", annotation=dict(yshift=-18, font=dict(color=VERDE)))
    for corte in cortes:
        if corte <= limite:
            figura.add_vline(x=corte, line=dict(color=ROJO, dash="dash", width=2), annotation_text=f"{round(float(corte), 2):g}", annotation_position="top")
    figura.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), showlegend=False, bargap=0.02, xaxis_title="Valor", yaxis_title="Frecuencia", plot_bgcolor="white")
    return figura


def mapa_calor(matriz, porcentaje):
    etiquetas_x = [c.replace("pred ", "") for c in matriz.columns]
    etiquetas_y = [i.replace("true ", "") for i in matriz.index]
    texto = matriz.map(lambda v: f"{v:.1f}%" if porcentaje else f"{int(v):,}").values
    figura = px.imshow(matriz.values, x=etiquetas_x, y=etiquetas_y, color_continuous_scale="Blues", aspect="auto")
    figura.update_traces(text=texto, texttemplate="%{text}", hovertemplate="Real: %{y}<br>Asignado: %{x}<br>Valor: %{z}<extra></extra>")
    figura.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Grupo asignado por el método", yaxis_title="Grupo de referencia", coloraxis_showscale=False)
    return figura


def barras_comparacion(tabla, metrica):
    orden = tabla.sort_values(metrica, ascending=False)
    colores = [VERDE if i == 0 else AZUL for i in range(len(orden))]
    figura = go.Figure(go.Bar(x=orden["Método"], y=orden[metrica], marker_color=colores, text=[f"{v:.3f}" for v in orden[metrica]], textposition="outside"))
    figura.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1.1], title=metrica), plot_bgcolor="white")
    return figura