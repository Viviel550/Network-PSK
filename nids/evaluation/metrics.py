"""
Metryki: precision, recall i F1 osobno dla dos i probe oraz FPR.

FPR (fałszywe alarmy) = odsetek ruchu normalnego, który model uznał za atak
(dos albo probe). Jeśli w zbiorze testowym nie ma danej klasy, jej metryki
to NaN (w tabelach widoczne jako "n/d").
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

CLASSES = ["normal", "dos", "probe"]
ATTACKS = ["dos", "probe"]


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {"n": len(y_true)}

    for c in ATTACKS:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        support = tp + fn
        if support == 0:  # klasy nie ma w teście
            p = r = f1 = np.nan
        else:
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / support
            f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[f"{c}_precision"] = p
        out[f"{c}_recall"] = r
        out[f"{c}_f1"] = f1
        out[f"{c}_support"] = int(support)

    normal = y_true == "normal"
    out["fpr"] = np.mean(y_pred[normal] != "normal") if normal.any() else np.nan
    out["normal_support"] = int(normal.sum())
    out["accuracy"] = accuracy_score(y_true, y_pred)  # tylko pomocniczo
    return out


def confusion_table(y_true, y_pred):
    """Macierz pomyłek jako DataFrame (wiersze: prawda, kolumny: predykcja)."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(
        cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]
    )
