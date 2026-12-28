"""Has the world changed since the model was trained?"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALERT = 0.2     # common rule of thumb: under 0.1 steady, over 0.2 a real shift


def psi(old: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """Population stability index: how differently two groups are spread out."""
    if pd.api.types.is_numeric_dtype(old):
        edges = np.unique(np.nanquantile(old, np.linspace(0, 1, bins + 1)[1:-1])) if old.notna().any() else []
        a = np.where(old.isna(), -1, np.searchsorted(edges, old, side="left"))
        b = np.where(new.isna(), -1, np.searchsorted(edges, new, side="left"))
        a, b = pd.Series(a), pd.Series(b)
    else:
        a, b = old.fillna("missing").astype(str), new.fillna("missing").astype(str)
        keep = a.value_counts().head(20).index
        a, b = a.where(a.isin(keep), "other"), b.where(b.isin(keep), "other")
    p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
    p, q = p.align(q, fill_value=0)
    p, q = p.clip(lower=1e-4), q.clip(lower=1e-4)
    return float(((q - p) * np.log(q / p)).sum())


def drift_table(train: pd.DataFrame, later: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    table = pd.DataFrame({"feature": columns, "psi": [psi(train[c], later[c]) for c in columns]})
    table["alert"] = table["psi"] > ALERT
    return table.sort_values("psi", ascending=False).reset_index(drop=True)
