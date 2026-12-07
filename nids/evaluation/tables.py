"""
Budowa tabel z wyników: macierze trening x test, wskaźnik spadku, ranking.
Wejście: "długa" tabela, jeden wiersz = (model, ziarno, zbiór uczący, zbiór testowy).
"""

import numpy as np
import pandas as pd

MAIN_METRICS = [
    "dos_recall",
    "dos_precision",
    "dos_f1",
    "probe_recall",
    "probe_precision",
    "probe_f1",
    "fpr",
]


def mean_over_seeds(long_df):
    """Średnia z kilku ziaren (przy jednym ziarnie nic nie zmienia)."""
    keys = ["model", "train", "test"]
    num = [c for c in long_df.columns if c not in keys + ["seed", "test_part"]]
    return long_df.groupby(keys, as_index=False)[num].mean()


def matrix(df, model, metric, order):
    """Macierz: wiersze = zbiór uczący, kolumny = zbiór testowy."""
    sub = df[df["model"] == model]
    m = sub.pivot(index="train", columns="test", values=metric)
    return m.reindex(
        index=[o for o in order if o in m.index],
        columns=[o for o in order if o in m.columns],
    )


def drop_summary(df, order, metrics=MAIN_METRICS):
    """Średnia z przekątnej (test własny), średnia poza nią (inne zbiory) i spadek.
    Dla FPR 'spadek' jest ujemny, gdy na innych zbiorach fałszywych alarmów jest więcej."""
    rows = []
    for model in df["model"].unique():
        for metric in metrics:
            m = matrix(df, model, metric, order)
            vals = m.values
            same = [
                vals[i, j]
                for i, r in enumerate(m.index)
                for j, c in enumerate(m.columns)
                if r == c
            ]
            other = [
                vals[i, j]
                for i, r in enumerate(m.index)
                for j, c in enumerate(m.columns)
                if r != c
            ]
            d = np.nanmean(same) if np.isfinite(same).any() else np.nan
            o = np.nanmean(other) if np.isfinite(other).any() else np.nan
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "test_wlasny": d,
                    "inne_zbiory": o,
                    "spadek": d - o,
                }
            )
    return pd.DataFrame(rows)


def ranking(df):
    """Średnia ze wszystkich komórek macierzy dla każdego modelu (wyższa = lepiej,
    poza FPR, gdzie niższa = lepiej)."""
    cols = ["dos_recall", "dos_f1", "probe_recall", "probe_f1", "fpr"]
    r = df.groupby("model")[cols].mean()
    return r.sort_values("dos_f1", ascending=False).reset_index()
