"""
Modele: po jednym zestawie ustawień, bez strojenia.
Każdy model to pipeline: przekształcenia cech (fit tylko na train) + klasyfikator.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from nids.features.preprocessing import build_preprocessor

# Czy model potrzebuje skalowania cech. Drzewa nie potrzebują.
NEEDS_SCALING = {"random_forest": False}


def make_classifier(name, seed, class_weight):
    """Bez korekty niezbalansowania klas (bez wag)."""
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, class_weight=class_weight, n_jobs=-1, random_state=seed
        )
    raise ValueError(f"Nieznany model: {name}")


def make_model(name, X_train, seed=42, class_weight=None):
    """Pełny pipeline dla danego zbioru (KDD99 albo NetFlow)."""
    return Pipeline(
        [
            ("prep", build_preprocessor(X_train, scale=NEEDS_SCALING[name])),
            ("clf", make_classifier(name, seed, class_weight)),
        ]
    )
