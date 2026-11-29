"""Aplicación web (Streamlit): riesgo de incumplimiento de un cliente de tarjeta de crédito."""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent
sys.path.insert(0, str(CARPETA / 'src'))      # el modelo guardado usa el módulo features

st.set_page_config(page_title='Riesgo de incumplimiento', page_icon='💳')

PAY_COLS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
FEATURE_COLS = (['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE'] + PAY_COLS
                + [f'BILL_AMT{i}' for i in range(1, 7)] + [f'PAY_AMT{i}' for i in range(1, 7)])


@st.cache_resource      # el modelo se carga una sola vez, no en cada interacción
def cargar_modelo():
    modelo = joblib.load(CARPETA / 'models' / 'modelo_v1.joblib')
    with open(CARPETA / 'models' / 'modelo_v1_metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return modelo, meta


modelo, meta = cargar_modelo()

ESTADO_PAGO = {-2: 'sin consumo', -1: 'pagó el total', 0: 'crédito revolvente', 1: '1 mes de atraso',
               2: '2 meses de atraso', 3: '3 meses de atraso', 4: '4 meses de atraso',
               5: '5 meses de atraso', 6: '6 meses de atraso', 7: '7 meses de atraso', 8: '8 meses de atraso'}
SEXO = {1: 'Hombre', 2: 'Mujer'}
EDUCACION = {1: 'Posgrado', 2: 'Universidad', 3: 'Secundaria', 4: 'Otros'}
ESTADO_CIVIL = {1: 'Casado/a', 2: 'Soltero/a', 3: 'Otros'}
MESES = ['último mes', 'hace 2 meses', 'hace 3 meses', 'hace 4 meses', 'hace 5 meses', 'hace 6 meses']


def registrar(entrada, proba, decision, ms):
    """Agrega una fila a la bitácora con cada predicción."""
    ruta = CARPETA / 'logs' / 'bitacora.csv'
    ruta.parent.mkdir(exist_ok=True)
    es_nueva = not ruta.exists()
    resumen = {c: float(entrada[c].iloc[0]) for c in ['LIMIT_BAL', 'AGE', 'PAY_0', 'BILL_AMT1', 'PAY_AMT1']}
    with open(ruta, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if es_nueva:
            w.writerow(['fecha_hora', 'version_modelo', 'resumen_entrada', 'probabilidad', 'prediccion', 'tiempo_ms'])
        w.writerow([datetime.now().isoformat(timespec='seconds'), meta['version'], json.dumps(resumen),
                    round(proba, 6), decision, round(ms, 2)])


# ---------- Barra lateral: ficha del modelo ----------
with st.sidebar:
    st.header('Ficha del modelo')
    st.write(f"**Algoritmo:** {meta['modelo']}")
    st.write(f"**Versión:** {meta['version']}")
    st.write(f"**Entrenado el:** {meta['fecha_entrenamiento'][:10]}")
    st.write(f"**Umbral de contacto:** {meta['umbral']:.3f}")
    st.write(f"**Recall@20% esperado:** {meta['metricas_evaluacion']['Recall@20%']:.0%}")
    st.write(f"**Precisión@20% esperada:** {meta['metricas_evaluacion']['Precisión@20%']:.0%}")

st.title('💳 Riesgo de incumplimiento de tarjeta')
st.write('Estima la probabilidad de que un cliente **no pague el mes siguiente** y recomienda si Cobranzas '
         'debe contactarlo.')

# ---------- Formulario de un cliente ----------
caso = {}
st.subheader('Datos del cliente')
a, b = st.columns(2)
caso['LIMIT_BAL'] = a.number_input('Límite de crédito', 0, 2_000_000, 100_000, step=10_000)
caso['AGE'] = b.number_input('Edad', 18, 100, 35)
c, d = st.columns(2)
caso['SEX'] = c.selectbox('Sexo', list(SEXO), format_func=SEXO.get)
caso['EDUCATION'] = d.selectbox('Educación', list(EDUCACION), format_func=EDUCACION.get, index=1)
caso['MARRIAGE'] = st.selectbox('Estado civil', list(ESTADO_CIVIL), format_func=ESTADO_CIVIL.get)

st.subheader('Historial de los últimos 6 meses')
for i, (pay, mes) in enumerate(zip(PAY_COLS, MESES), start=1):
    st.markdown(f'**{mes.capitalize()}**')
    x, y, z = st.columns(3)
    caso[pay] = x.selectbox('Estado de pago', list(ESTADO_PAGO), format_func=ESTADO_PAGO.get,
                            index=2, key=pay)
    caso[f'BILL_AMT{i}'] = y.number_input('Monto facturado', -1_000_000, 2_000_000, 50_000,
                                          step=1_000, key=f'BILL_AMT{i}')
    caso[f'PAY_AMT{i}'] = z.number_input('Monto pagado', 0, 2_000_000, 2_000,
                                         step=500, key=f'PAY_AMT{i}')

if st.button('Calcular riesgo', type='primary'):
    entrada = pd.DataFrame([caso])[FEATURE_COLS]      # mismo orden de columnas que en el entrenamiento
    t0 = time.perf_counter()
    proba = float(modelo.predict_proba(entrada)[0, 1])
    ms = (time.perf_counter() - t0) * 1000
    decision = int(proba >= meta['umbral'])
    registrar(entrada, proba, decision, ms)
    st.metric('Probabilidad de incumplimiento', f'{proba:.1%}')
    if decision:
        st.error('**Contactar**: el cliente está dentro del 20% de mayor riesgo.')
    else:
        st.success('**No contactar**: riesgo por debajo del umbral.')
    st.caption(f'Calculado en {ms:.1f} ms. La consulta quedó registrada en la bitácora.')

with st.expander('Ver bitácora de consultas'):
    ruta = CARPETA / 'logs' / 'bitacora.csv'
    if ruta.exists():
        st.dataframe(pd.read_csv(ruta).tail(10))
    else:
        st.write('Todavía no hay consultas registradas.')
