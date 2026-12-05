# Riesgo de incumplimiento de tarjetas de crédito (Taiwán)
Trabajo práctico integrador de la materia **Implementación de modelos de aprendizaje automático** (2026).

Estima la probabilidad de que un cliente de tarjeta de crédito **no pague el mes siguiente**, para que Cobranzas decida a quién contactar (capacidad: el 20% de la cartera).

- Aplicación: https://tp-default-tarjetas.streamlit.app
- Backlog (GitHub Projects): https://github.com/users/lucas-propato/projects/1
- Integrantes: Lucas Fabrizio Propato, María Lucía Grevisse, Carlos Andrey Murillo Zamora y Franco Nehuen Montesinos.

## Cómo está hecho
1. Los datos (*Default of Credit Card Clients*, UCI / Kaggle) se preparan con un pipeline de scikit-learn (`src/features.py`).
2. Se entrenan una regresión logística y un LightGBM; se elige LightGBM.
3. El pipeline completo se guarda con `joblib` en `models/`.
4. La app (`app.py`, con **Streamlit**) carga el modelo guardado con `joblib`, permite predecir un cliente y registra cada consulta en `logs/bitacora.csv`.

## Versión del modelo
| Campo | Valor |
|---|---|
| Versión | 1.0.0 |
| Algoritmo | LightGBM |
| Fecha de entrenamiento | 2026-12-05T14:53:44 |
| Umbral de contacto | 0.329 |
| PR-AUC (evaluación) | 0.560 |
| Recall@20% (evaluación) | 0.515 |
| Python | 3.13.18 |
| scikit-learn | 1.6.1 |

## Estructura
```
README.md          qué es y cómo ejecutarlo
app.py             la aplicación (Streamlit)
requirements.txt   librerías con versiones fijas
TP_Integrador_Notebook.ipynb   notebook del trabajo
src/               features.py (pipeline de preparación de datos)
models/            modelo_v1.joblib y su metadata
data/              train.csv, test.csv, prod.csv
logs/              bitacora.csv
monitoreo/         resultados del monitoreo
analisis_errores/  datos de evaluación con las predicciones y notebook del Error Analysis Dashboard
```

## Ejecutarla en una computadora
```bash
pip install -r requirements.txt
streamlit run app.py
```
Usar Python 3.13.18 (la misma versión con la que se guardó el modelo).

## Publicarla
Repositorio público en GitHub → share.streamlit.io → *Create app* → archivo principal `app.py` → en *Advanced settings* elegir Python 3.13.
