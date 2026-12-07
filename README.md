# NIDS (wersja uproszczona, jeden klasyfikator): wykrywanie DoS i probe/scan (KDD99 + NetFlow v3)

## Struktura
```
nids_projekt/
├── data/
│   ├── raw/            <- tu wrzucasz pobrane pliki
│   └── processed/      <- gotowe train/test (krok 1)
├── modele/             <- wytrenowane modele (krok 2)
├── wyniki/             <- tabele z wynikami (krok 3)
├── nids/               <- kod wspólny (nie uruchamiasz go bezpośrednio)
│   ├── config.py       <- WSZYSTKIE ustawienia: foldery, próbka, mapowanie etykiet, modele
│   ├── data/           <- loadery, próbkowanie, zapis/odczyt
│   ├── features/       <- log1p, skalowanie, one-hot (fit tylko na train)
│   ├── models/         <- definicje modeli (LR, RF, gradient boosting)
│   └── evaluation/     <- metryki (P/R/F1, FPR) i tabele
└── scripts/            <- to uruchamiasz, po kolei
    ├── 01_przygotuj_dane.py
    ├── 02_trenuj.py
    └── 03_ewaluuj.py
```

## Instalacja
    pip install -r requirements.txt

## Pliki do data/raw/
- KDD99: `kddcup.data_10_percent` (albo `kddcup.data`), opcjonalnie `corrected`
- NetFlow v3: `NF-UNSW-NB15-v3.csv`, `NF-ToN-IoT-v3.csv`, `NF-BoT-IoT-v3.csv` (może być .zip)

## Uruchomienie (z głównego folderu)
    python scripts/01_przygotuj_dane.py --check   # najpierw: jakie klasy są w plikach
    python scripts/01_przygotuj_dane.py           # czyszczenie, próbka, podział
    python scripts/02_trenuj.py                   # 1 klasyfikator x 4 zbiory
    python scripts/03_ewaluuj.py                  # testy i tabele

Wariant z wagami klas (opcjonalny):

    python scripts/02_trenuj.py --class-weight balanced
    python scripts/03_ewaluuj.py --variant wagi_klas

Kilka uruchomień (średnia z ziaren): `python scripts/02_trenuj.py --seeds 42 43 44`

## Co robi każdy krok
1. **Dane:** usuwa IP, znaczniki czasu, port źródłowy i DNS_QUERY_ID (NetFlow), mapuje
   etykiety na normal/dos/probe, usuwa NaN/inf i duplikaty, losuje próbkę (300 tys., każda
   klasa min. 20 tys.), dzieli 70/30 ze stratyfikacją.
2. **Uczenie:** jeden klasyfikator, `MODEL` w `nids/config.py` (domyślnie Random Forest;
   do wyboru też `"logreg"` i `"grad_boost"`), jedno ustawienie, bez strojenia. Przekształcenia cech są częścią modelu, więc
   dopasowują się tylko na części treningowej.
3. **Testy:**
   - test własny: część testowa tego samego zbioru,
   - test między zbiorami NetFlow: cała próbka obcego zbioru (zmiana: `--cross-on test`),
   - KDD99 tylko na sobie (i na `corrected`, jeśli jest), nigdy na NetFlow.

## Wyniki (wyniki/bez_wag/ lub wyniki/wagi_klas/)
- `macierze/<model>_<metryka>.csv`: macierz trening x test (np. `random_forest_dos_recall.csv`),
  przekątna = test własny
- `spadek.csv`: średnia z przekątnej vs reszta macierzy (mały spadek = dobra generalizacja)
- `ranking.csv`: średnia po całej macierzy (jednoliczbowe podsumowanie klasyfikatora)
- `kdd99.csv`: osobny baseline
- `wyniki_wszystkie.csv`: wszystko w jednej tabeli, `pomylki/`: macierze pomyłek

Metryki: precision/recall/F1 dla dos i probe, FPR = odsetek ruchu normalnego uznanego za atak.
`n/d` = danej klasy nie ma w zbiorze testowym. Accuracy jest tylko w `wyniki_wszystkie.csv`.
