"""Próbkowanie z zachowaniem proporcji klas."""

import numpy as np
import pandas as pd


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
