# Przygotowanie danych (NIDS)

## Instalacja
``pip install pandas scikit-learn pyarrow``

lub

``uv sync - rekomendowane``

## Gdzie wrzucić pliki
Do `data/raw/` (folder można zmienić w `config.py`):
- KDD99: `kddcup.data_10_percent` (albo `kddcup.data`), opcjonalnie `corrected`
- NetFlow v3: `NF-UNSW-NB15-v3.csv`, `NF-ToN-IoT-v3.csv`, `NF-BoT-IoT-v3.csv`
  (może być też .zip / .csv.gz, nazwa może się trochę różnić)

## Uruchomienie
### Opcja 1
    python przygotuj_dane.py --check     # 1. do sprawdzenia jakie klasy są w plikach
    python przygotuj_dane.py             # 2. zrób wszystko i zapisz train/test
### Opcja 2
    uv run python przygotuj_dane.py --check
    uv run python przygotuj_dane.py

Opcje: `--only nf_ton_iot`, `--min-per-class 0`, `--sample 500000`, `--test-size 0.2`, `--read-frac 0.1` (gdy brakuje RAM).

## Co robi
1. Usuwa kolumny: adresy IP, znaczniki czasu, port źródłowy, DNS_QUERY_ID (tylko NetFlow).
2. Mapuje etykiety na normal / dos / probe, inne ataki wyrzuca.
3. Usuwa wiersze z NaN/inf i duplikaty.
4. Losuje próbkę (domyślnie 300 tys.) z zachowaniem proporcji klas, ale każda klasa dostaje min. 20 tys. wierszy (albo wszystkie, jeśli ma mniej). Wyłączasz to przez `--min-per-class 0`.
5. Dzieli na train/test (70/30, stratyfikowany) i zapisuje do `data/processed/<zbior>/`.

## Pliki
- `config.py` – foldery, rozmiar próbki, **tabela mapowania etykiet** (tu poprawiasz nazwy klas)
- `loaders.py` – osobny loader dla KDD99 i NetFlow, zwracają X, y
- `przygotuj_dane.py` – główny skrypt + `load_split()` do wczytania gotowych danych
- `preprocessing.py` – log1p, skalowanie, one-hot do pipeline'u modelu (fit tylko na train)

## Użycie w modelu
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier
    from preprocessing import build_preprocessor
    from przygotuj_dane import load_split

    X_tr, y_tr, X_te, y_te = load_split("nf_ton_iot")
    model = make_pipeline(build_preprocessor(X_tr, scale=False), RandomForestClassifier())
    model.fit(X_tr, y_tr)
