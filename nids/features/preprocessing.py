"""
Przekształcenia cech do pipeline'u modelu: log1p, skalowanie, one-hot.
Dopasowywane (fit) tylko na części treningowej, razem z modelem.

Przykład:
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from nids.features.preprocessing import build_preprocessor
    from nids.data.io import load_split

    X_tr, y_tr, X_te, y_te = load_split("nf_ton_iot")
    model = make_pipeline(build_preprocessor(X_tr, scale=True),
                          LogisticRegression(max_iter=1000))
    model.fit(X_tr, y_tr)
    model.score(X_te, y_te)

    # Test między zbiorami: ten sam model na innym zbiorze NetFlow
    _, _, X_b, y_b = load_split("nf_bot_iot")
    model.predict(X_b)

scale=True dla regresji logistycznej / sieci, scale=False dla drzew (RF, boosting).
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Kategorie: liczba w kolumnie to kod, a nie wielkość.
CATEGORICAL = {
    "kdd": ["protocol_type", "service", "flag"],
    "netflow": ["PROTOCOL", "L7_PROTO"],
}

# Cechy z ogromną rozpiętością wartości (0 ... miliony) -> log1p.
LOG_KDD = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "dst_host_count",
    "dst_host_srv_count",
    "hot",
    "num_compromised",
    "num_root",
]
LOG_NETFLOW_KEYS = [
    "BYTES",
    "PKTS",
    "DURATION",
    "THROUGHPUT",
    "IAT",
    "TCP_WIN",
    "PKT",
    "LEN",
]


def _kind(X):
    return "kdd" if "protocol_type" in X.columns else "netflow"


def _safe_log1p(x):
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor(X, scale=True, min_frequency=20):
    """Tworzy ColumnTransformer dla danego zbioru (KDD99 albo NetFlow).
    X służy tylko do odczytania nazw kolumn, nic nie jest tu dopasowywane."""
    kind = _kind(X)
    cat = [c for c in CATEGORICAL[kind] if c in X.columns]
    if kind == "kdd":
        log = [c for c in LOG_KDD if c in X.columns]
    else:
        log = [
            c
            for c in X.columns
            if c not in cat and any(k in c for k in LOG_NETFLOW_KEYS)
        ]
    rest = [c for c in X.columns if c not in cat and c not in log]

    log_steps = [FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")]
    if scale:
        log_steps.append(StandardScaler())

    transformers = [
        ("log", make_pipeline(*log_steps), log),
        ("num", StandardScaler() if scale else "passthrough", rest),
        # nieznany (nowy) kod protokołu w innym zbiorze nie psuje predykcji
        (
            "cat",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                sparse_output=False,
            ),
            cat,
        ),
    ]
    return ColumnTransformer(transformers, remainder="drop")
