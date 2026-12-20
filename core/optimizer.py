"""Fabrique de stratégies de classification (registre nom -> classe)."""
from .logistic_regression import LogisticRegressionModel
from .neural_network import NeuralNetworkModel
from .random_forest import RandomForestModel

MODEL_REGISTRY = {
    "logistic": LogisticRegressionModel,
    "logistic_regression": LogisticRegressionModel,
    "neural_network": NeuralNetworkModel,
    "mlp": NeuralNetworkModel,
    "nn": NeuralNetworkModel,
    "random_forest": RandomForestModel,
    "rf": RandomForestModel,
}


def available_models():
    """Noms canoniques des stratégies disponibles."""
    return sorted({cls.name for cls in MODEL_REGISTRY.values()})


def build_model(name, **kwargs):
    try:
        cls = MODEL_REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"Modèle inconnu : {name}. Disponibles : {', '.join(available_models())}"
        ) from None
    return cls(**kwargs)
