# Predicción de incumplimiento de tarjetas de crédito

Trabajo práctico integrador: *Implementación de modelos de aprendizaje automático* (UBA Económicas, ENAP, 2026).

**Problema.** Un banco emisor de tarjetas en Taiwán quiere priorizar, cada mes, a qué clientes contactar para evitar que dejen de pagar el mes siguiente. El modelo estima la probabilidad de incumplimiento de cada cliente y marca al 20% de mayor riesgo (la capacidad de contacto de Cobranzas).

**Datos.** *Default of Credit Card Clients* (30.000 clientes, 23 predictores). Descarga: Kaggle, "Default of Credit Card Clients Dataset" (`UCI_Credit_Card.csv`).

## Estructura del repositorio

```
├── app.py                          # Aplicación web (Streamlit)
├── batch_predict.py                # Predicción por lotes (línea de comandos)
├── requirements.txt
├── src/
│   ├── features.py                 # Limpieza, predictores nuevos y pipeline de preparación
│   └── predict.py                  # Carga del modelo, predicción y bitácora
├── models/
│   ├── modelo_v1.joblib            # Pipeline completo (transformaciones + modelo)
│   └── modelo_v1_metadata.json     # Versión, umbral, métricas, versión de scikit-learn
├── data/                           # train.csv, test.csv, prod.csv (se generan en la etapa 2)
├── logs/bitacora.csv               # Bitácora de predicciones
├── predicciones/                   # Salidas del script por lotes
├── notebook.ipynb                  # Notebook único con todas las etapas
├── monitoreo/                      # Resultados del monitoreo (CSV)
└── interpretacion/                 # Resultados de la interpretación (CSV)
```

## Cómo ejecutar cada parte

**1. Preparación, modelado, monitoreo e interpretación (Google Colab).** Abrir `notebook.ipynb` en Colab y subir `UCI_Credit_Card.csv` cuando lo pida. El notebook recorre todas las etapas: la preparación crea `data/train.csv`, `data/test.csv` y `data/prod.csv` (el lote de producción, que no se toca hasta el monitoreo); el modelado guarda `models/modelo_v1.*`; el monitoreo y la interpretación guardan sus resultados en `monitoreo/` e `interpretacion/`. Requiere `src/features.py` y `src/predict.py`, incluidos en este repositorio.

**2. Instalación local.**
```bash
pip install -r requirements.txt
```

**3. Aplicación web (tiempo real).**
```bash
streamlit run app.py
```
Permite consultar un cliente (con dos ejemplos precargados), subir un archivo de clientes y descargar las predicciones, ver la bitácora y leer las características del modelo.

**4. Predicción por lotes.**
```bash
python batch_predict.py --entrada data/prod.csv --salida predicciones/prod_predicciones.csv
```
Lee un CSV con las columnas del dataset (el `ID` y el `default` son opcionales) y genera un CSV con la probabilidad y la predicción de cada cliente, ordenado por riesgo.

## Versionado del modelo
Cada modelo se guarda como `models/modelo_<versión>.joblib`, junto con `modelo_<versión>_metadata.json`, que registra el número de versión, la fecha de entrenamiento, el umbral de decisión, las métricas de evaluación con sus intervalos de confianza y la versión de scikit-learn. Para publicar una nueva versión (por ejemplo, tras un reentrenamiento) se guardan los archivos como `modelo_v2.*` y se cambia la versión que carga la aplicación.

## Bitácora
Cada predicción, desde la aplicación o desde el script por lotes, agrega una fila a `logs/bitacora.csv` con: fecha y hora, versión del modelo, origen (`app`, `app_archivo` o `lote`), resumen de los datos de entrada (límite, edad, estado de pago del último mes, última factura y último pago), probabilidad, predicción y tiempo de ejecución por caso en milisegundos.

> En Streamlit Community Cloud el sistema de archivos es temporal: la bitácora de la aplicación publicada se reinicia cuando la app se reinicia. La bitácora que se entrega en el repositorio se generó ejecutando el script por lotes.

## Publicar la aplicación
1. Subir el repositorio a GitHub (con `models/`, `src/`, `app.py` y `requirements.txt`).
2. En https://share.streamlit.io, elegir el repositorio y el archivo `app.py`.
3. Verificar que las versiones de `requirements.txt` coincidan con las del entrenamiento.
4. Aplicación publicada: https://tp-default-tarjetas.streamlit.app/

## Organización del trabajo
Backlog y sprints en GitHub Projects: https://github.com/users/lucas-propato/projects/1.

## Integrantes
- Lucas Fabrizio Propato
- Integrante 2
- Integrante 3
- Integrante 4
