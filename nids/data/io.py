"""Zapis i odczyt przygotowanych danych (data/processed/<zbiór>/)."""

import os

import pandas as pd

from nids import config as C


def save(df, path):
    try:
        df.to_parquet(path, index=False)
    except ImportError:  # brak pyarrow -> CSV
        path = path.replace(".parquet", ".csv.gz")
        df.to_csv(path, index=False)
    return path


def load_split(name, out_dir=C.OUT_DIR):
    """Wczytuje zapisany podział. Zwraca X_train, y_train, X_test, y_test.
    Dla zbioru bez części treningowej (np. kdd99_corrected) X_train i y_train to None."""
    d = os.path.join(out_dir, name)

    def read(part):
        for ext, fn in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv)):
            p = os.path.join(d, part + ext)
            if os.path.exists(p):
                df = fn(p)
                return df.drop(columns="label"), df["label"]
        return None, None

    X_tr, y_tr = read("train")
    X_te, y_te = read("test")
    return X_tr, y_tr, X_te, y_te
