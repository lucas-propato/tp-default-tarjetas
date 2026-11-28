"""Predicción por lotes: lee un CSV de clientes y genera un CSV con las predicciones.

Uso:
    python batch_predict.py --entrada data/prod.csv --salida predicciones/prod_predicciones.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from predict import cargar_modelo, predecir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Predicción por lotes de incumplimiento de tarjeta.')
    ap.add_argument('--entrada', required=True, help='CSV con los clientes (mismas columnas que el dataset).')
    ap.add_argument('--salida', default='predicciones/predicciones.csv', help='CSV de salida.')
    ap.add_argument('--version', default='v1', help='Versión del modelo (carpeta models/).')
    args = ap.parse_args()

    df = pd.read_csv(args.entrada)
    modelo, meta = cargar_modelo(args.version)
    out, ms = predecir(df, modelo, meta, origen='lote')

    resultado = out.copy()
    if 'ID' in df.columns:
        resultado.insert(0, 'ID', df['ID'])
    if 'default' in df.columns:                 # solo existe si se conoce el resultado real
        resultado['default_real'] = df['default']
    resultado = resultado.sort_values('probabilidad', ascending=False)   # lista ordenada por riesgo

    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(args.salida, index=False)

    print(f"Modelo {meta['modelo']} v{meta['version']} (umbral {meta['umbral']:.3f})")
    print(f'Casos procesados: {len(df)}')
    print(f"Clientes marcados como riesgosos: {int(out['prediccion'].sum())} ({out['prediccion'].mean():.1%})")
    print(f'Tiempo de predicción: {ms:.1f} ms en total ({ms / len(df):.3f} ms por caso)')
    print(f'Predicciones guardadas en: {args.salida}')
    print('Bitácora actualizada en: logs/bitacora.csv')


if __name__ == '__main__':
    main()
