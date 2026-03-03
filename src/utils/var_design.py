from __future__ import annotations

import numpy as np
import pandas as pd


def build_var_design(df: pd.DataFrame, columns: list[str], p: int):
    data = df.copy().sort_index()
    data = data[columns].astype(float)

    T = data.shape[0]
    if T <= p:
        raise ValueError("Not enough observations for requested lags.")

    Y = data.iloc[p:].to_numpy()
    M = 1 + len(columns) * p
    X = np.zeros((T - p, M), dtype=float)
    X[:, 0] = 1.0

    for lag in range(1, p + 1):
        start = 1 + (lag - 1) * len(columns)
        end = 1 + lag * len(columns)
        X[:, start:end] = data.shift(lag).iloc[p:].to_numpy()

    dates = data.index[p:]
    reg_names = ["intercept"] + [f"{col}.lag{lag}" for lag in range(1, p + 1) for col in columns]

    return Y, X, dates, reg_names


def coef_blocks_from_B(B: np.ndarray, p: int, K: int):
    """Convert stacked-regressor coefficient matrix to VAR lag blocks.

    B shape: (1 + K*p, K)
    return: list of KxK matrices A_l where y_t = sum_l A_l y_{t-l}
    """
    return [B[1 + (lag - 1) * K : 1 + lag * K, :].T for lag in range(1, p + 1)]
