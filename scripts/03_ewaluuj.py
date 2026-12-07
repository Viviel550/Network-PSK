"""
KROK 3: testy i tabele z wynikami.

  - test własny: model na części testowej zbioru, na którym go uczono (także KDD99),
  - test między zbiorami: model uczony na jednym zbiorze NetFlow, testowany na pozostałych,
  - KDD99 dodatkowo na "corrected" (jeśli jest), ale nigdy na NetFlow.

Użycie (z głównego folderu projektu):
    python scripts/03_ewaluuj.py
    python scripts/03_ewaluuj.py --variant wagi_klas
    python scripts/03_ewaluuj.py --cross-on test   # obce zbiory tylko część testowa

Wyniki w wyniki/<wariant>/:
    wyniki_wszystkie.csv           każdy model x ziarno x trening x test, wszystkie metryki
    netflow_srednie.csv            to samo uśrednione po ziarnach (tylko NetFlow)
    macierze/<model>_<metryka>.csv macierz trening x test (np. random_forest_dos_recall.csv)
    spadek.csv                     test własny vs inne zbiory, dla każdego modelu
    ranking.csv                    średnia po wszystkich komórkach macierzy
    kdd99.csv                      wyniki KDD99 (test własny i corrected)
    pomylki/<trening>__<test>__<model>.csv   macierze pomyłek
"""

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import pandas as pd

from nids import config as C
from nids.data.io import load_split
from nids.evaluation.metrics import compute_metrics, confusion_table
from nids.evaluation.tables import (
    MAIN_METRICS,
    drop_summary,
    matrix,
    mean_over_seeds,
    ranking,
)


def align(X, columns):
    """Dopasowuje kolumny obcego zbioru do kolumn treningowych (brakujące = 0)."""
    missing = [c for c in columns if c not in X.columns]
    if missing:
        print(f"    uwaga: brak kolumn {missing}, wstawiam 0")
    return X.reindex(columns=columns, fill_value=0)


def get_test(ds, own, cross_on, cache):
    """Zwraca (X, y, opis części) dla zbioru testowego."""
    key = (ds, own)
    if key not in cache:
        X_tr, y_tr, X_te, y_te = load_split(ds)
        if X_te is None:
            cache[key] = None
        elif own or cross_on == "test" or X_tr is None:
            cache[key] = (X_te, y_te, "test")
        else:
            cache[key] = (
                pd.concat([X_tr, X_te], ignore_index=True),
                pd.concat([y_tr, y_te], ignore_index=True),
                "train+test",
            )
    return cache[key]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", default="bez_wag", choices=["bez_wag", "wagi_klas"])
    ap.add_argument("--cross-on", default=C.CROSS_TEST_ON, choices=["all", "test"])
    args = ap.parse_args()

    mdir = os.path.join(C.MODELS_DIR, args.variant)
    out = os.path.join(C.RESULTS_DIR, args.variant)
    os.makedirs(os.path.join(out, "macierze"), exist_ok=True)
    os.makedirs(os.path.join(out, "pomylki"), exist_ok=True)

    rows, cache = [], {}
    for path in sorted(glob.glob(os.path.join(mdir, "*", f"{C.MODELS}_s*.joblib"))):
        train_ds = os.path.basename(os.path.dirname(path))
        m = re.match(r"(.+)_s(\d+)\.joblib$", os.path.basename(path))
        model_name, seed = m.group(1), int(m.group(2))
        model = joblib.load(path)
        cols = list(model.feature_names_in_)

        if train_ds in C.NETFLOW_SETS:
            tests = C.NETFLOW_SETS
        else:  # KDD99: tylko własny test i corrected
            tests = [train_ds] + C.KDD_EXTRA_TESTS

        print(f"\n{train_ds} / {model_name} / seed {seed}")
        for test_ds in tests:
            data = get_test(test_ds, test_ds == train_ds, args.cross_on, cache)
            if data is None:
                continue
            X, y, part = data
            y_pred = model.predict(align(X, cols))
            res = compute_metrics(y, y_pred)
            res.update(
                model=model_name,
                seed=seed,
                train=train_ds,
                test=test_ds,
                test_part=part,
            )
            rows.append(res)
            print(
                f"  -> {test_ds:<16} dos_R={res['dos_recall']:.3f} "
                f"probe_R={res['probe_recall']:.3f} FPR={res['fpr']:.4f}"
            )
            confusion_table(y, y_pred).to_csv(
                os.path.join(
                    out, "pomylki", f"{train_ds}__{test_ds}__{model_name}_s{seed}.csv"
                )
            )

    if not rows:
        print(f"Brak modeli w {mdir}. Uruchom najpierw scripts/02_trenuj.py.")
        return

    long_df = pd.DataFrame(rows)
    first = ["model", "seed", "train", "test", "test_part"]
    long_df = long_df[first + [c for c in long_df.columns if c not in first]]
    long_df.to_csv(os.path.join(out, "wyniki_wszystkie.csv"), index=False)

    # --- NetFlow: macierze, spadek, ranking ---
    nf = long_df[long_df["train"].isin(C.NETFLOW_SETS)]
    if len(nf):
        avg = mean_over_seeds(nf)
        avg.to_csv(os.path.join(out, "netflow_srednie.csv"), index=False)
        for model_name in avg["model"].unique():
            for metric in MAIN_METRICS:
                matrix(avg, model_name, metric, C.NETFLOW_SETS).round(4).to_csv(
                    os.path.join(out, "macierze", f"{model_name}_{metric}.csv"),
                    na_rep="n/d",
                )
        drop_summary(avg, C.NETFLOW_SETS).round(4).to_csv(
            os.path.join(out, "spadek.csv"), index=False, na_rep="n/d"
        )
        rk = ranking(avg).round(4)
        rk.to_csv(os.path.join(out, "ranking.csv"), index=False, na_rep="n/d")
        print("\nRanking (średnia po macierzy trening x test):")
        print(rk.to_string(index=False))

        for model_name in avg["model"].unique():
            print(
                f"\nMacierz dos_recall, {model_name} (wiersze = trening, kolumny = test):"
            )
            print(
                matrix(avg, model_name, "dos_recall", C.NETFLOW_SETS)
                .round(3)
                .to_string(na_rep="n/d")
            )

    # --- KDD99 osobno ---
    kdd = long_df[~long_df["train"].isin(C.NETFLOW_SETS)]
    if len(kdd):
        k = mean_over_seeds(kdd)[["model", "train", "test"] + MAIN_METRICS].round(4)
        k.to_csv(os.path.join(out, "kdd99.csv"), index=False, na_rep="n/d")
        print("\nKDD99:")
        print(k.to_string(index=False, na_rep="n/d"))

    print(f"\nTabele zapisane w {out}")


if __name__ == "__main__":
    main()
