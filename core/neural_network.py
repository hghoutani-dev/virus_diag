from sklearn.neural_network import MLPClassifier
from .sklearn_strategy import SklearnStrategy


class NeuralNetworkModel(SklearnStrategy):
    """Stratégie concrète : perceptron multicouche."""

    name = "neural_network"
    default_params = dict(hidden_layer_sizes=(32, 16), activation="relu",
                          solver="adam", max_iter=1000,
                          random_state=42, early_stopping=True)

    def _make_estimator(self, **params):
        return MLPClassifier(**params)
