"""
Loadery zbiorów. Każdy zwraca (X, y):
  X - DataFrame z cechami (już po usunięciu zbędnych kolumn i złych wierszy),
  y - Series z klasą: "normal", "dos" albo "probe".

Kolejność w każdym loaderze:
  1. wczytanie (kawałkami, żeby nie zabrakło RAM),
  2. mapowanie etykiet na 3 klasy, usunięcie pozostałych ataków,
  3. usunięcie wierszy z NaN / inf,
  4. usunięcie duplikatów.
"""

import glob
import os

import numpy as np
import pandas as pd

from nids import config as C

# 41 cech KDD99 + etykieta (plik nie ma nagłówka)
KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
]
KDD_CATEGORICAL = ["protocol_type", "service", "flag"]

# 53 cechy NetFlow v3 (oficjalna tabela) minus 6 usuwanych = 47 cech wejściowych.
NETFLOW_V3_ALL = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DURATION_IN",
    "DURATION_OUT",
    "MIN_TTL",
    "MAX_TTL",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
]


def _norm_col(c):
    return "_".join(str(c).strip().upper().split())


NETFLOW_FEATURES = [
    c for c in NETFLOW_V3_ALL if c not in {_norm_col(x) for x in C.NETFLOW_DROP}
]


# ----------------------------------------------------------------------------
# Pomocnicze
# ----------------------------------------------------------------------------
def find_file(cfg, raw_dir=C.RAW_DIR):
    """Zwraca ścieżkę do pliku zbioru albo None, jeśli go nie ma."""
    path = os.path.join(raw_dir, cfg["file"])
    if os.path.exists(path):
        return path
    hits = sorted(glob.glob(os.path.join(raw_dir, cfg["glob"])))
    hits = [h for h in hits if os.path.isfile(h)]
    return hits[0] if hits else None


def _norm(s):
    """Ujednolica nazwę klasy: małe litery, bez spacji i kropki na końcu."""
    return s.astype(str).str.strip().str.rstrip(".").str.strip().str.lower()


def _clean(X, y):
    """Usuwa wiersze z NaN/inf, a potem duplikaty (cechy + klasa)."""
    num = X.select_dtypes(include="number")
    bad = num.isna().any(axis=1) | np.isinf(num).any(axis=1)
    bad |= X.isna().any(axis=1)
    X, y = X[~bad], y[~bad]
    n_bad = int(bad.sum())

    df = X.assign(_y=y.values)
    before = len(df)
    df = df.drop_duplicates()
    n_dup = before - len(df)

    y = df.pop("_y")
    return df.reset_index(drop=True), y.reset_index(drop=True), n_bad, n_dup


def _read_chunks(path, label_col, mapping, read_kwargs, rng, read_frac):
    """Czyta CSV kawałkami, mapuje etykiety i od razu wyrzuca niepotrzebne wiersze."""
    raw_counts = pd.Series(dtype="int64")
    parts = []
    for chunk in pd.read_csv(
        path, chunksize=C.CHUNK_SIZE, low_memory=False, **read_kwargs
    ):
        lab = _norm(chunk[label_col])
        raw_counts = raw_counts.add(lab.value_counts(), fill_value=0)

        cls = lab.map(mapping)  # klasy spoza mapy -> NaN
        keep = cls.notna()
        if read_frac < 1.0:
            keep &= rng.random(len(chunk)) < read_frac
        chunk = chunk[keep.values].drop(columns=[label_col])
        chunk["_y"] = cls[keep].values
        parts.append(chunk)

    df = pd.concat(parts, ignore_index=True)
    y = df.pop("_y")
    return df, y, raw_counts.astype("int64").sort_values(ascending=False)


def _report(name, raw_counts, mapping, y, n_bad, n_dup):
    print(f"\n=== {name} ===")
    print("Klasy w pliku (przed mapowaniem):")
    for lab, n in raw_counts.items():
        target = mapping.get(lab, "-- POMINIĘTA")
        print(f"  {lab:<25} {n:>12,}  -> {target}")
    print(f"Usunięte wiersze z NaN/inf: {n_bad:,}")
    print(f"Usunięte duplikaty:         {n_dup:,}")
    print("Po czyszczeniu:")
    vc = y.value_counts()
    for cls in ["normal", "dos", "probe"]:
        n = int(vc.get(cls, 0))
        uwaga = "   <-- BRAK KLASY" if n == 0 else ""
        print(f"  {cls:<8} {n:>12,}  ({n / max(len(y), 1):6.2%}){uwaga}")


# ----------------------------------------------------------------------------
# Loadery
# ----------------------------------------------------------------------------
def load_kdd99(path, name="kdd99", read_frac=C.READ_FRAC, seed=C.SEED):
    """KDD99 (41 cech). Plik bez nagłówka, etykiety typu 'smurf.'."""
    rng = np.random.default_rng(seed)
    mapping = C.KDD_LABELS
    X, y, raw = _read_chunks(
        path,
        "label",
        mapping,
        {"header": None, "names": KDD_COLUMNS},
        rng,
        read_frac,
    )
    for c in KDD_CATEGORICAL:
        X[c] = X[c].astype(str)
    X, y, n_bad, n_dup = _clean(X, y)
    _report(name, raw, mapping, y, n_bad, n_dup)
    return X, y


def load_netflow(path, name, read_frac=C.READ_FRAC, seed=C.SEED):
    """Zbiór NetFlow v3 (53 cechy). Usuwa kolumny identyfikujące środowisko."""
    rng = np.random.default_rng(seed)
    mapping = {k: v for k, v in C.NETFLOW_LABELS[name].items() if v is not None}

    # Nazwy kolumn ujednolicamy do postaci "IN_BYTES" (wielkie litery, podkreślenia),
    # więc zadziała też plik z nagłówkiem "IN BYTES" albo "in_bytes".
    raw_header = pd.read_csv(path, nrows=0).columns.tolist()
    names = [_norm_col(c) for c in raw_header]
    attack_col = _norm_col(C.NETFLOW_ATTACK_COL)
    binary_col = _norm_col(C.NETFLOW_BINARY_COL)
    drop_cols = {_norm_col(c) for c in C.NETFLOW_DROP}

    missing = sorted(drop_cols - set(names))
    if missing:
        print(f"[{name}] Uwaga: brak kolumn do usunięcia {missing} (sprawdź nazwy).")
    if attack_col not in names:
        raise KeyError(
            f"[{name}] Brak kolumny '{C.NETFLOW_ATTACK_COL}'. Dostępne: {raw_header}"
        )

    usecols = [n for n in names if n not in drop_cols | {binary_col}]
    X, y, raw = _read_chunks(
        path,
        attack_col,
        mapping,
        {"header": 0, "names": names, "usecols": usecols},
        rng,
        read_frac,
    )
    extra = sorted(set(X.columns) - set(NETFLOW_FEATURES))
    if extra:
        print(f"[{name}] Uwaga: kolumny spoza listy cech NetFlow v3: {extra}")
    lacking = sorted(set(NETFLOW_FEATURES) - set(X.columns))
    if lacking:
        print(f"[{name}] Uwaga: brak oczekiwanych cech NetFlow v3: {lacking}")

    # Wszystkie pozostałe cechy NetFlow są liczbowe. float32 oszczędza RAM.
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")

    X, y, n_bad, n_dup = _clean(X, y)
    _report(name, raw, mapping, y, n_bad, n_dup)
    return X, y


def load_dataset(name, raw_dir=C.RAW_DIR, read_frac=C.READ_FRAC):
    """Wczytuje zbiór po nazwie z config.DATASETS. Zwraca (X, y) albo None."""
    cfg = C.DATASETS[name]
    path = find_file(cfg, raw_dir)
    if path is None:
        print(f"\n[{name}] Nie znaleziono pliku '{cfg['file']}' w {raw_dir}, pomijam.")
        return None
    print(f"\n[{name}] Wczytuję {path}")
    if cfg["type"] == "kdd":
        return load_kdd99(path, name=name, read_frac=read_frac)
    return load_netflow(path, name, read_frac=read_frac)
