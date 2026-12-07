"""
KROK 1: przygotowanie danych (czyszczenie, mapowanie etykiet, próbka, podział).

Użycie (z głównego folderu projektu):
    python scripts/01_przygotuj_dane.py --check          # tylko pokaż klasy w plikach
    python scripts/01_przygotuj_dane.py                  # wszystkie zbiory
    python scripts/01_przygotuj_dane.py --only kdd99 nf_ton_iot
    python scripts/01_przygotuj_dane.py --sample 500000 --test-size 0.2
    python scripts/01_przygotuj_dane.py --min-per-class 0   # czyste proporcje z pliku
    python scripts/01_przygotuj_dane.py --read-frac 0.1     # gdy brakuje RAM

Wynik: data/processed/<zbiór>/train.parquet, test.parquet, info.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split

from nids import config as C
from nids.data.io import save
from nids.data.loaders import load_dataset
from nids.data.sampling import stratified_sample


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
