import unittest

import numpy as np

from core.dataset import PatientDataset
from core.diagnostic_engine import DiagnosticEngine
from core.model import Model
from core.optimizer import available_models, build_model
from core.random_forest import RandomForestModel
from utils.preprocessing import prepare_scaler


class OnlyPredictStrategy(Model):
    """Stratégie sans predict_proba : le moteur doit se rabattre sur predict()."""
    name = "only_predict"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.ones(len(X), dtype=int)


class TestStrategy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = PatientDataset().split()

    def test_registry_lists_three_strategies(self):
        self.assertEqual(available_models(), ["logistic", "neural_network", "random_forest"])

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            build_model("inconnu")

    def test_every_strategy_is_interchangeable(self):
        for name in available_models():
            engine = DiagnosticEngine(build_model(name)).fit(self.X_train, self.y_train)
            preds = engine.predict(self.X_test)
            self.assertEqual(len(preds), len(self.X_test), name)
            self.assertTrue(set(np.unique(preds)) <= {0, 1}, name)
            self.assertEqual(engine.predict_proba(self.X_test).shape, (len(self.X_test), 2), name)

    def test_hyperparameters_override_defaults(self):
        model = build_model("logistic", max_iter=50)
        self.assertEqual(model.model.max_iter, 50)
        self.assertIsInstance(build_model("rf"), RandomForestModel)

    def test_set_strategy_at_runtime_resets_training(self):
        engine = DiagnosticEngine(build_model("logistic")).fit(self.X_train, self.y_train)
        engine.set_strategy(build_model("random_forest"))
        self.assertEqual(engine.strategy_name, "random_forest")
        with self.assertRaises(RuntimeError):
            engine.predict(self.X_test)
        engine.fit(self.X_train, self.y_train)
        self.assertEqual(len(engine.predict(self.X_test)), len(self.X_test))

    def test_engine_rejects_non_strategy(self):
        with self.assertRaises(TypeError):
            DiagnosticEngine(object())

    def test_fallback_without_predict_proba(self):
        engine = DiagnosticEngine(OnlyPredictStrategy()).fit(self.X_train, self.y_train)
        self.assertTrue(np.all(engine.predict(self.X_test) == 1))

    def test_threshold_changes_decisions(self):
        engine = DiagnosticEngine(build_model("logistic"), threshold=.5).fit(self.X_train, self.y_train)
        n_default = engine.predict(self.X_test).sum()
        engine.threshold = .1
        self.assertGreaterEqual(engine.predict(self.X_test).sum(), n_default)

    def test_scaler_strategies(self):
        X = self.X_train
        self.assertAlmostEqual(prepare_scaler("minmax").fit_transform(X).max(), 1.0)
        self.assertTrue(np.allclose(prepare_scaler("none").fit_transform(X), X.values))
        self.assertAlmostEqual(abs(prepare_scaler("standard").fit_transform(X).mean()), 0, places=6)
        with self.assertRaises(ValueError):
            prepare_scaler("inconnu")


if __name__ == "__main__":
    unittest.main()
