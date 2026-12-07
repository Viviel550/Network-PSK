"""
KROK 2: uczenie modeli na części treningowej każdego zbioru.
Jeden sposób uczenia: bez wag klas, jedno ziarno (SEED z config.py).

Użycie (z głównego folderu projektu):
    python scripts/02_trenuj.py                         # wszystkie zbiory i modele
    python scripts/02_trenuj.py --models random_forest --only nf_ton_iot

Modele trafiają do: modele/<zbiór>/<model>.joblib
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib

from nids import config as C
from nids.data.io import load_split
from nids.models.zoo import make_model


def variant_name(class_weight):
    return "wagi_klas" if class_weight else "bez_wag"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    train_sets = C.NETFLOW_SETS + [C.KDD_TRAIN]
    ap.add_argument("--only", nargs="+", choices=train_sets, default=train_sets)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument(
        "--class-weight",
        choices=["balanced"],
        default=None,
        help="domyślnie bez korekty niezbalansowania",
    )
    args = ap.parse_args()

    variant = variant_name(args.class_weight)
    for ds in args.only:
        X_tr, y_tr, _, _ = load_split(ds)
        if X_tr is None:
            print(f"[{ds}] brak data/processed/{ds}/train.* - uruchom najpierw krok 1.")
            continue
        out = os.path.join(C.MODELS_DIR, variant, ds)
        os.makedirs(out, exist_ok=True)
        print(
            f"\n[{ds}] {C.MODELS}: trening na {len(y_tr):,} wierszach, "
            f"{X_tr.shape[1]} cechach"
        )
        m = C.MODELS
        for seed in args.seeds:
            t0 = time.time()
            model = make_model(m, X_tr, seed=seed, class_weight=args.class_weight)
            model.fit(X_tr, y_tr)
            path = os.path.join(out, f"{m}_s{seed}.joblib")
            joblib.dump(model, path)
            print(f"  seed={seed}  {time.time() - t0:6.1f} s  -> {path}")


if __name__ == "__main__":
    main()
