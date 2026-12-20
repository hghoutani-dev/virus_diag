from .model import Model
from utils.preprocessing import prepare_scaler


class SklearnStrategy(Model):
    """Base commune des stratégies adossées à un estimateur scikit-learn.

    Les sous-classes ne définissent que ``name``, ``default_params`` et
    ``_make_estimator`` (Template Method) : ``fit`` / ``predict`` /
    ``predict_proba`` ne sont plus dupliqués.
    """

    name = "sklearn"
    default_params = {}

    def __init__(self, scaler="standard", **kwargs):
        self.params = {**self.default_params, **kwargs}
        self.model = self._make_estimator(**self.params)
        self.scaler = prepare_scaler(scaler)

    def _make_estimator(self, **params):
        raise NotImplementedError

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))
