from sklearn.linear_model import LogisticRegression
from .sklearn_strategy import SklearnStrategy


class LogisticRegressionModel(SklearnStrategy):
    """Stratégie concrète : régression logistique."""

    name = "logistic"
    default_params = dict(max_iter=1000, random_state=42)

    def _make_estimator(self, **params):
        return LogisticRegression(**params)
