import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

PAY_COLS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
BILL_COLS = [f'BILL_AMT{i}' for i in range(1, 7)]
PAYAMT_COLS = [f'PAY_AMT{i}' for i in range(1, 7)]
CAT_COLS = ['SEX', 'EDUCATION', 'MARRIAGE']
NEW_FEATS = ['MAX_DELAY', 'N_MONTHS_DELAYED', 'AVG_DELAY', 'UTILIZATION',
             'AVG_BILL', 'AVG_PAYMENT', 'PAYMENT_RATIO']
NUM_COLS = ['LIMIT_BAL', 'AGE'] + PAY_COLS + BILL_COLS + PAYAMT_COLS + NEW_FEATS


def clean_and_engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Limpieza + predictores nuevos. Se usa igual en entrenamiento y en produccion."""
    X = X.copy()
    # Categorias no documentadas -> "otros"
    X['EDUCATION'] = X['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
    X['MARRIAGE'] = X['MARRIAGE'].replace({0: 3})
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    # Predictores nuevos (todos se conocen al momento de predecir)
    pay = X[PAY_COLS]
    X['MAX_DELAY'] = pay.max(axis=1)
    X['N_MONTHS_DELAYED'] = (pay > 0).sum(axis=1)
    X['AVG_DELAY'] = pay.mean(axis=1)
    X['UTILIZATION'] = X['BILL_AMT1'] / X['LIMIT_BAL'].where(X['LIMIT_BAL'] > 0, np.nan)
    X['AVG_BILL'] = X[BILL_COLS].mean(axis=1)
    X['AVG_PAYMENT'] = X[PAYAMT_COLS].mean(axis=1)
    X['PAYMENT_RATIO'] = (X['AVG_PAYMENT'] / X['AVG_BILL'].where(X['AVG_BILL'] > 0, np.nan)).clip(upper=10)
    return X[CAT_COLS + NUM_COLS]


def _names_out(transformer, input_features):
    return np.array(CAT_COLS + NUM_COLS)


def build_preprocessor() -> Pipeline:
    """Pipeline completo de preparacion (sin entrenar)."""
    cleaner = FunctionTransformer(clean_and_engineer, validate=False, feature_names_out=_names_out)
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    columns = ColumnTransformer([
        ('num', num_pipe, NUM_COLS),
        ('cat', cat_pipe, CAT_COLS),
    ])
    return Pipeline([('features', cleaner), ('transform', columns)])
