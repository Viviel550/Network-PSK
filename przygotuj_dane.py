"""
Przygotowanie danych: czyszczenie, mapowanie etykiet, próbka, podział train/test.

Użycie:
    python przygotuj_dane.py                      # wszystkie zbiory z config.py
    python przygotuj_dane.py --only kdd99 nf_ton_iot
    python przygotuj_dane.py --sample 500000 --test-size 0.2
    python przygotuj_dane.py --min-per-class 0     # czyste proporcje z pliku
    python przygotuj_dane.py --read-frac 0.1      # gdy brakuje RAM (np. NF-BoT-IoT)
    python przygotuj_dane.py --check              # tylko wypisz klasy, nic nie zapisuj

Wynik dla każdego zbioru, np. data/processed/nf_ton_iot/:
    train.parquet, test.parquet   (cechy + kolumna "label")
    info.json                     (liczności klas, ustawienia)

log1p, skalowanie i one-hot NIE są tu robione. Robi je pipeline modelu
(preprocessing.py), dopasowany tylko na części treningowej.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from loaders import load_dataset


def class_quota(counts, n, min_per_class=None):
    """Ile wierszy wziąć z każdej klasy, żeby razem było n.
    Bez min_per_class: proporcjonalnie. Z min_per_class: małe klasy dostają
    co najmniej tyle (albo wszystko, co mają), reszta dzieli się proporcjonalnie."""
    counts = counts.astype(int)
    if counts.sum() <= n:
        return counts
    fixed = {}
    if min_per_class:
        while True:
            rest = counts.drop(list(fixed))
            left = n - sum(fixed.values())
            prop = rest / rest.sum() * left
            small = [c for c in rest.index if prop[c] < min(min_per_class, counts[c])]
            if not small:
                break
            for c in small:
                fixed[c] = int(min(min_per_class, counts[c]))
    rest = counts.drop(list(fixed))
    left = n - sum(fixed.values())
    q = (rest / rest.sum() * left).astype(int)
    q.iloc[0] += left - q.sum()  # zaokrąglenia
    q = q.clip(upper=rest)
    return pd.concat([q, pd.Series(fixed, dtype=int)])


def stratified_sample(X, y, n, seed, min_per_class=None):
    """Losuje około n wierszy, zachowując proporcje klas (patrz class_quota)."""
    quota = class_quota(y.value_counts(), n, min_per_class)
    idx = np.concatenate(
        [
            y.index[y == c].to_series().sample(int(k), random_state=seed).values
            for c, k in quota.items()
        ]
    )
    idx = np.sort(idx)
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


def save(df, path):
    try:
        df.to_parquet(path, index=False)
    except ImportError:  # brak pyarrow -> CSV
        path = path.replace(".parquet", ".csv.gz")
        df.to_csv(path, index=False)
    return path


def process(name, args):
    data = load_dataset(name, raw_dir=args.raw, read_frac=args.read_frac)
    if data is None:
        return
    X, y = data
    if args.check:
        return

    X, y = stratified_sample(X, y, args.sample, args.seed, args.min_per_class)
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    info = {
        "dataset": name,
        "seed": args.seed,
        "min_per_class": args.min_per_class,
        "n_features": X.shape[1],
        "features": list(X.columns),
    }

    if C.DATASETS[name]["split"]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=args.test_size, stratify=y, random_state=args.seed
        )
        p1 = save(X_tr.assign(label=y_tr.values), os.path.join(out, "train.parquet"))
        p2 = save(X_te.assign(label=y_te.values), os.path.join(out, "test.parquet"))
        info["train_counts"] = y_tr.value_counts().to_dict()
        info["test_counts"] = y_te.value_counts().to_dict()
        print(f"Zapisano: {p1} ({len(y_tr):,}) i {p2} ({len(y_te):,})")
    else:
        p = save(X.assign(label=y.values), os.path.join(out, "test.parquet"))
        info["test_counts"] = y.value_counts().to_dict()
        print(f"Zapisano (tylko test): {p} ({len(y):,})")

    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)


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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", default=C.RAW_DIR, help="folder z pobranymi plikami")
    ap.add_argument("--out", default=C.OUT_DIR, help="folder wynikowy")
    ap.add_argument(
        "--only", nargs="+", choices=list(C.DATASETS), help="przetwórz tylko te zbiory"
    )
    ap.add_argument("--sample", type=int, default=C.SAMPLE_SIZE)
    ap.add_argument("--test-size", type=float, default=C.TEST_SIZE)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument(
        "--min-per-class",
        type=int,
        default=C.MIN_PER_CLASS,
        help="minimum wierszy na klasę w próbce (0 = zwykłe proporcje)",
    )
    ap.add_argument("--read-frac", type=float, default=C.READ_FRAC)
    ap.add_argument(
        "--check",
        action="store_true",
        help="tylko wypisz liczności klas, nic nie zapisuj",
    )
    args = ap.parse_args()

    for name in args.only or C.DATASETS:
        process(name, args)


if __name__ == "__main__":
    main()
