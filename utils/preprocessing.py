"""Stratégies de prétraitement (Design Pattern Strategy, famille n°2).

Chaque stratégie de mise à l'échelle expose l'interface scikit-learn
``fit`` / ``transform`` / ``fit_transform`` : le modèle n'a donc pas besoin
de savoir quelle stratégie concrète est utilisée.
"""
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

SCALERS = {
    "standard": StandardScaler,                 # moyenne 0, écart-type 1
    "minmax": MinMaxScaler,                     # valeurs ramenées dans [0, 1]
    "none": lambda: FunctionTransformer(),      # identité (pas de mise à l'échelle)
}


def available_scalers():
    return sorted(SCALERS)


def prepare_scaler(name="standard"):
    """Retourne une stratégie de mise à l'échelle.

    ``name`` peut être une clé de ``SCALERS`` ou un objet déjà instancié
    possédant ``fit_transform`` et ``transform``.
    """
    if not isinstance(name, str):
        if hasattr(name, "fit_transform") and hasattr(name, "transform"):
            return name
        raise TypeError("Le scaler doit être un nom ou un transformeur scikit-learn.")
    try:
        return SCALERS[name.lower()]()
    except KeyError:
        raise ValueError(
            f"Scaler inconnu : {name}. Disponibles : {', '.join(available_scalers())}"
        ) from None
