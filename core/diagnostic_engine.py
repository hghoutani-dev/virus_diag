import numpy as np

from .model import Model


class DiagnosticEngine:
    """Contexte du pattern Strategy.

    Détient une stratégie de classification (``Model``) et lui délègue
    l'apprentissage et la prédiction. La stratégie peut être remplacée à
    l'exécution avec ``set_strategy`` sans toucher au reste du code.

    Le seuil de décision est porté par le moteur : ``predict`` et
    ``ClinicalPredictor`` appliquent ainsi la même règle.
    """

    def __init__(self, strategy, threshold=0.5):
        self.threshold = threshold
        self._strategy = None
        self.fitted = False
        self.set_strategy(strategy)

    @property
    def strategy(self):
        return self._strategy

    @property
    def strategy_name(self):
        return getattr(self._strategy, "name", type(self._strategy).__name__)

    def set_strategy(self, strategy):
        if not isinstance(strategy, Model):
            raise TypeError("La stratégie doit hériter de core.model.Model.")
        self._strategy = strategy
        self.fitted = False  # une nouvelle stratégie doit être réentraînée
        return self

    def fit(self, X, y):
        self._strategy.fit(X, y)
        self.fitted = True
        return self

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError("Moteur non entraîné : appelez fit() d'abord.")

    def predict_proba(self, X):
        self._check_fitted()
        return self._strategy.predict_proba(X)

    def predict(self, X):
        self._check_fitted()
        try:
            proba = self._strategy.predict_proba(X)[:, 1]
            return (proba >= self.threshold).astype(int)
        except NotImplementedError:
            return np.asarray(self._strategy.predict(X))
