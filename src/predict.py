"""Lógica de predicción y bitácora, compartida por la app (app.py) y el script por lotes (batch_predict.py)."""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))   # el modelo guardado referencia al módulo `features`

MODELS_DIR = ROOT / 'models'
LOG_PATH = ROOT / 'logs' / 'bitacora.csv'

PAY_COLS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
BILL_COLS = [f'BILL_AMT{i}' for i in range(1, 7)]
PAYAMT_COLS = [f'PAY_AMT{i}' for i in range(1, 7)]
FEATURE_COLS = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE'] + PAY_COLS + BILL_COLS + PAYAMT_COLS
RESUMEN_COLS = ['LIMIT_BAL', 'AGE', 'PAY_0', 'BILL_AMT1', 'PAY_AMT1']
LOG_FIELDS = ['fecha_hora', 'version_modelo', 'origen', 'resumen_entrada',
              'probabilidad', 'prediccion', 'tiempo_ms']


def cargar_modelo(version='v1'):
    """Carga el pipeline completo (transformaciones + modelo) y sus metadatos."""
    modelo = joblib.load(MODELS_DIR / f'modelo_{version}.joblib')
    with open(MODELS_DIR / f'modelo_{version}_metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return modelo, meta


def validar_entrada(df):
    """Verifica que estén todas las columnas necesarias y que sean numéricas."""
    faltan = [c for c in FEATURE_COLS if c not in df.columns]
    if faltan:
        raise ValueError(f'Faltan columnas en los datos de entrada: {faltan}')
    X = df[FEATURE_COLS].apply(pd.to_numeric, errors='coerce')
    return X


def predecir(df, modelo, meta, origen, registrar_en_bitacora=True):
    """Devuelve (DataFrame con probabilidad y predicción, tiempo de ejecución en ms)."""
    X = validar_entrada(df)
    t0 = time.perf_counter()
    proba = modelo.predict_proba(X)[:, 1]
    ms = (time.perf_counter() - t0) * 1000
    out = pd.DataFrame({
        'probabilidad': proba,
        'prediccion': (proba >= meta['umbral']).astype(int),
        'version_modelo': meta['version'],
    }, index=df.index)
    if registrar_en_bitacora:
        registrar(X, out, ms, origen)
    return out, ms


def _json_seguro(o):
    return o.item() if hasattr(o, 'item') else str(o)


def registrar(X, out, ms_total, origen):
    """Agrega una fila a la bitácora por cada predicción."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    es_nuevo = not LOG_PATH.exists()
    ahora = datetime.now().isoformat(timespec='seconds')
    ms_por_caso = ms_total / max(len(X), 1)
    resumenes = X[RESUMEN_COLS].to_dict(orient='records')
    with open(LOG_PATH, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if es_nuevo:
            w.writeheader()
        for res, p, d, v in zip(resumenes, out['probabilidad'], out['prediccion'], out['version_modelo']):
            w.writerow({
                'fecha_hora': ahora,
                'version_modelo': v,
                'origen': origen,
                'resumen_entrada': json.dumps(res, default=_json_seguro),
                'probabilidad': round(float(p), 6),
                'prediccion': int(d),
                'tiempo_ms': round(ms_por_caso, 4),
            })


def leer_bitacora(ultimas=50):
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=LOG_FIELDS)
    return pd.read_csv(LOG_PATH).tail(ultimas).iloc[::-1].reset_index(drop=True)
