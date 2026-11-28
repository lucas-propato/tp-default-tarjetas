"""Aplicación web (Streamlit) para consultar el riesgo de incumplimiento de un cliente de tarjeta de crédito."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from predict import cargar_modelo, predecir, leer_bitacora, FEATURE_COLS, PAY_COLS  # noqa: E402

st.set_page_config(page_title='Riesgo de incumplimiento', page_icon='💳', layout='wide')


@st.cache_resource
def get_modelo():
    return cargar_modelo('v1')


modelo, meta = get_modelo()

# ---------- Etiquetas y casos de ejemplo ----------
ESTADO_PAGO = {-2: '-2: sin consumo', -1: '-1: pagó el total', 0: '0: crédito revolvente',
               1: '1 mes de atraso', 2: '2 meses de atraso', 3: '3 meses de atraso',
               4: '4 meses de atraso', 5: '5 meses de atraso', 6: '6 meses de atraso',
               7: '7 meses de atraso', 8: '8 meses de atraso'}
SEXO = {1: 'Hombre', 2: 'Mujer'}
EDUCACION = {1: 'Posgrado', 2: 'Universidad', 3: 'Secundaria', 4: 'Otros'}
ESTADO_CIVIL = {1: 'Casado/a', 2: 'Soltero/a', 3: 'Otros'}
MESES = ['último mes', 'hace 2 meses', 'hace 3 meses', 'hace 4 meses', 'hace 5 meses', 'hace 6 meses']

CLIENTE_AL_DIA = dict(
    LIMIT_BAL=200000, SEX=2, EDUCATION=2, MARRIAGE=1, AGE=38,
    PAY_0=0, PAY_2=0, PAY_3=0, PAY_4=0, PAY_5=0, PAY_6=0,
    BILL_AMT1=45000, BILL_AMT2=42000, BILL_AMT3=40000, BILL_AMT4=38000, BILL_AMT5=36000, BILL_AMT6=35000,
    PAY_AMT1=3000, PAY_AMT2=3000, PAY_AMT3=2500, PAY_AMT4=2500, PAY_AMT5=2000, PAY_AMT6=2000,
)
CLIENTE_CON_ATRASO = dict(
    LIMIT_BAL=50000, SEX=1, EDUCATION=2, MARRIAGE=2, AGE=29,
    PAY_0=2, PAY_2=2, PAY_3=2, PAY_4=1, PAY_5=0, PAY_6=0,
    BILL_AMT1=48000, BILL_AMT2=47000, BILL_AMT3=46000, BILL_AMT4=44000, BILL_AMT5=41000, BILL_AMT6=40000,
    PAY_AMT1=0, PAY_AMT2=1500, PAY_AMT3=0, PAY_AMT4=2000, PAY_AMT5=1500, PAY_AMT6=1500,
)


def cargar_ejemplo(valores):
    for k, v in valores.items():
        st.session_state[k] = v


if 'LIMIT_BAL' not in st.session_state:
    cargar_ejemplo(CLIENTE_AL_DIA)

st.title('💳 Riesgo de incumplimiento de tarjeta de crédito')
st.caption(f"Modelo {meta['modelo']} · versión {meta['version']} · entrenado el {meta['fecha_entrenamiento'][:10]}")

tab1, tab2, tab3, tab4 = st.tabs(['Consulta individual', 'Archivo de clientes', 'Bitácora', 'Acerca del modelo'])

# ---------- Pestaña 1: consulta individual ----------
with tab1:
    st.write('Cargá los datos del cliente (o usá un ejemplo) y consultá su riesgo de no pagar el próximo mes.')
    c1, c2, _ = st.columns([1, 1, 4])
    c1.button('Ejemplo: cliente al día', on_click=cargar_ejemplo, args=(CLIENTE_AL_DIA,))
    c2.button('Ejemplo: cliente con atraso', on_click=cargar_ejemplo, args=(CLIENTE_CON_ATRASO,))

    st.subheader('Datos del cliente')
    a, b, c, d, e = st.columns(5)
    a.number_input('Límite de crédito', min_value=0, max_value=2_000_000, step=10000, key='LIMIT_BAL')
    b.selectbox('Sexo', list(SEXO), format_func=SEXO.get, key='SEX')
    c.selectbox('Educación', list(EDUCACION), format_func=EDUCACION.get, key='EDUCATION')
    d.selectbox('Estado civil', list(ESTADO_CIVIL), format_func=ESTADO_CIVIL.get, key='MARRIAGE')
    e.number_input('Edad', min_value=18, max_value=100, step=1, key='AGE')

    st.subheader('Estado de pago de cada mes')
    cols = st.columns(6)
    for col, nombre, mes in zip(cols, PAY_COLS, MESES):
        col.selectbox(mes.capitalize(), list(ESTADO_PAGO), format_func=ESTADO_PAGO.get, key=nombre)

    st.subheader('Montos facturados')
    cols = st.columns(6)
    for i, (col, mes) in enumerate(zip(cols, MESES), start=1):
        col.number_input(mes.capitalize(), min_value=-1_000_000, max_value=2_000_000, step=1000, key=f'BILL_AMT{i}')

    st.subheader('Montos pagados')
    cols = st.columns(6)
    for i, (col, mes) in enumerate(zip(cols, MESES), start=1):
        col.number_input(mes.capitalize(), min_value=0, max_value=2_000_000, step=500, key=f'PAY_AMT{i}')

    if st.button('Calcular riesgo', type='primary'):
        caso = pd.DataFrame([{c: st.session_state[c] for c in FEATURE_COLS}])
        out, ms = predecir(caso, modelo, meta, origen='app')
        proba = float(out['probabilidad'].iloc[0])
        marcado = int(out['prediccion'].iloc[0])

        r1, r2 = st.columns(2)
        r1.metric('Probabilidad de incumplimiento', f'{proba:.1%}')
        r2.metric('Umbral de contacto', f"{meta['umbral']:.1%}")
        if marcado:
            st.error('**Contactar**: riesgo alto. El cliente está dentro del 20% de mayor riesgo.')
        else:
            st.success('**No contactar**: riesgo por debajo del umbral de contacto.')
        st.caption(f'Calculado en {ms:.1f} ms. La consulta quedó registrada en la bitácora.')

# ---------- Pestaña 2: archivo de clientes ----------
with tab2:
    st.write('Subí un CSV con las mismas columnas del dataset (con o sin `ID` y `default`) '
             'y descargá las predicciones ordenadas por riesgo.')
    archivo = st.file_uploader('Archivo CSV de clientes', type='csv')
    if archivo is not None:
        df = pd.read_csv(archivo)
        try:
            out, ms = predecir(df, modelo, meta, origen='app_archivo')
        except ValueError as err:
            st.error(str(err))
        else:
            res = out.copy()
            if 'ID' in df.columns:
                res.insert(0, 'ID', df['ID'])
            res = res.sort_values('probabilidad', ascending=False)
            st.success(f"{len(df)} clientes procesados; {int(out['prediccion'].sum())} "
                       f"({out['prediccion'].mean():.1%}) marcados como riesgosos. {ms:.0f} ms en total.")
            st.dataframe(res.head(200), use_container_width=True)
            st.download_button('Descargar predicciones (CSV)', res.to_csv(index=False).encode('utf-8'),
                               file_name='predicciones.csv', mime='text/csv')

# ---------- Pestaña 3: bitácora ----------
with tab3:
    st.write('Últimas 50 predicciones registradas.')
    st.dataframe(leer_bitacora(50), use_container_width=True)

# ---------- Pestaña 4: acerca del modelo ----------
with tab4:
    m = meta['metricas_evaluacion']
    st.markdown(f"""
**Qué hace.** Estima la probabilidad de que un cliente de tarjeta de crédito **no pague el mes siguiente**,
a partir de su historial de los últimos 6 meses. Se usa para priorizar a quién contacta Cobranzas: se marca
al 20% de clientes de mayor riesgo (probabilidad ≥ {meta['umbral']:.1%}).

**Desempeño esperado** (conjunto de evaluación): contactando al 20%, detecta alrededor de
{m['Recall@20%']:.0%} de los morosos (intervalo 95%: {meta['ic95_recall_top20'][0]:.0%} – {meta['ic95_recall_top20'][1]:.0%}),
y {m['Precisión@20%']:.0%} de los contactados realmente incumple.

**Limitaciones.** Detecta mal a los morosos que figuran *al día* en su último estado de pago, y no considera
el monto expuesto: un moroso de límite alto cuesta más, pero el modelo lo trata igual.
""")
    st.json(meta)
