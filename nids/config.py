"""
Ustawienia przygotowania danych. Wszystko, co zwykle trzeba zmienić, jest tutaj.
"""

# --- Foldery -----------------------------------------------------------------
# Ścieżki liczone od głównego folderu projektu, więc skrypty działają z dowolnego miejsca.
import os as _os

ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RAW_DIR = _os.path.join(ROOT, "data", "raw")  # tu wrzucasz pobrane pliki
OUT_DIR = _os.path.join(ROOT, "data", "processed")  # gotowe train/test
MODELS_DIR = _os.path.join(ROOT, "modele")  # wytrenowane modele
RESULTS_DIR = _os.path.join(ROOT, "wyniki")  # tabele z wynikami

# --- Próbkowanie i podział ---------------------------------------------------
SAMPLE_SIZE = 300_000  # ile wierszy zostawić po czyszczeniu (np. 200-500 tys.)
TEST_SIZE = 0.3  # część testowa
SEED = 42  # ziarno losowości
MIN_PER_CLASS = 20_000  # np. 20_000: każda klasa dostaje w próbce co najmniej
# tyle wierszy (albo wszystkie, jeśli ma mniej), kosztem
# pozostałych. Przydatne dla NF-BoT-IoT (0,3% ruchu
# normalnego), NF-UNSW-NB15 (mało DoS) i
# NF-ToN-IoT (mało DoS). None = zwykłe proporcje z pliku.
CHUNK_SIZE = 500_000  # duże CSV wczytujemy kawałkami (oszczędza RAM)
READ_FRAC = 1.0  # <1.0 = przy wczytywaniu losowo bierz tylko ten ułamek
# wierszy (np. 0.1 dla ogromnego NF-BoT-IoT, gdy brakuje RAM)

# --- Pliki zbiorów -----------------------------------------------------------
# "file" to nazwa pliku w RAW_DIR. Może to być .csv, .csv.gz albo .zip z jednym CSV.
# Jeśli pliku o tej nazwie nie ma, skrypt szuka po wzorcu "glob".
DATASETS = {
    "kdd99": {
        "type": "kdd",
        "file": "kddcup.data_10_percent",  # albo "kddcup.data" (pełny zbiór)
        "glob": "kddcup.data*",
        "split": True,
    },
    # Oficjalny zbiór testowy KDD99 z nowymi atakami. Opcjonalny: jeśli go nie ma,
    # zostanie pominięty. Zapisywany w całości jako test (bez podziału).
    "kdd99_corrected": {
        "type": "kdd",
        "file": "corrected",
        "glob": "corrected*",
        "split": False,
    },
    "nf_unsw_nb15": {
        "type": "netflow",
        "file": "NF-UNSW-NB15-v3.csv",
        "glob": "NF-UNSW-NB15-v3*",
        "split": True,
    },
    "nf_ton_iot": {
        "type": "netflow",
        "file": "NF-ToN-IoT-v3.csv",
        "glob": "NF-ToN-IoT-v3*",
        "split": True,
    },
    "nf_bot_iot": {
        "type": "netflow",
        "file": "NF-BoT-IoT-v3.csv",
        "glob": "NF-BoT-IoT-v3*",
        "split": True,
    },
    "nf_cicids2018": {
        "type": "netflow",
        "file": "NF-CICIDS2018-v3.csv",
        "glob": "NF-CICIDS2018-v3*",
        "split": True,
    },
}

# --- Mapowanie etykiet -------------------------------------------------------
# Klucz: nazwa klasy w zbiorze (wielkość liter i spacje nie mają znaczenia).
# Wartość: "normal", "dos" albo "probe".
# Klasy, których tu nie ma, są USUWANE (skrypt wypisze, które to były).
# Po pierwszym uruchomieniu sprawdź wypisane liczności i popraw tę tabelę.

KDD_LABELS = {
    "normal": "normal",
    # DoS
    "back": "dos",
    "land": "dos",
    "neptune": "dos",
    "pod": "dos",
    "smurf": "dos",
    "teardrop": "dos",
    # tylko w "corrected"
    "apache2": "dos",
    "mailbomb": "dos",
    "processtable": "dos",
    "udpstorm": "dos",
    # Probe
    "ipsweep": "probe",
    "nmap": "probe",
    "portsweep": "probe",
    "satan": "probe",
    # tylko w "corrected"
    "mscan": "probe",
    "saint": "probe",
}

# Czy DDoS liczyć jako DoS? Domyślnie tak (ta sama rodzina ataku).
# Zmień na None, jeśli chcesz DDoS pominąć.
DDOS_AS = "dos"

# Nazwy i liczności wg Tabeli 3 z artykułu o NetFlow v3 (arXiv 2503.04404).
NETFLOW_LABELS = {
    "nf_unsw_nb15": {  # 2,37 mln przepływów, 94,6% benign
        "benign": "normal",  # 2 237 731
        "dos": "dos",  #     5 980  (DDoS brak)
        "reconnaissance": "probe",  #    17 074
        # pomijane: backdoor, fuzzers, exploits, analysis, generic, shellcode, worms
    },
    "nf_ton_iot": {  # 27,5 mln przepływów, 61% benign
        "benign": "normal",  # 16 792 214
        "dos": "dos",  #    203 456
        "ddos": DDOS_AS,  #  4 141 256
        "scanning": "probe",  #  1 358 977
        # pomijane: backdoor, xss, password, injection, ransomware, mitm
    },
    "nf_bot_iot": {  # 16,9 mln przepływów, tylko 0,3% benign
        "benign": "normal",  #     51 989
        "dos": "dos",  #  8 034 190
        "ddos": DDOS_AS,  #  7 150 882
        "reconnaissance": "probe",  #  1 695 132
        # pomijane: theft
    },
    "nf_cicids2018": {
        "benign": "normal",
        "dos": "dos",
        "ddos": DDOS_AS,
        "reconnaissance": "probe",
    },
}

# --- Kolumny NetFlow ---------------------------------------------------------
# Kolumna z nazwą ataku i kolumna binarna (0/1) w NetFlow v3.
NETFLOW_ATTACK_COL = "Attack"
NETFLOW_BINARY_COL = "Label"

# Kolumny identyfikujące środowisko, a nie zachowanie ruchu.
NETFLOW_DROP = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "L4_SRC_PORT",
    "DNS_QUERY_ID",
]

# --- Uczenie i testy ---------------------------------------------------------
# Zbiory NetFlow biorące udział w macierzy trening x test (wspólny format cech).
# NETFLOW_SETS = ["nf_unsw_nb15", "nf_ton_iot", "nf_bot_iot", "nf_cicids2018"] - wszystkie możliwe zestawy
NETFLOW_SETS = ["nf_unsw_nb15", "nf_ton_iot", "nf_bot_iot"]
# KDD99: uczony na "kdd99", testowany na swojej części testowej i (jeśli jest) na "corrected".
KDD_TRAIN = "kdd99"
KDD_EXTRA_TESTS = ["kdd99_corrected"]

# Modele: jeden zestaw ustawień, bez strojenia. Nazwy -> nids/models/zoo.py
MODELS = "random_forest"
SEEDS = [42]
# Test między zbiorami: "all" = cała próbka obcego zbioru (train+test),
# bo model jej nie widział; "test" = tylko część testowa.
CROSS_TEST_ON = "all"
