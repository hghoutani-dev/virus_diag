import tempfile
import unittest
from pathlib import Path

import joblib

from app.interface_clinique import ClinicalPredictor
from core.logistic_regression import LogisticRegressionModel
from pipeline.builder import DiagnosticDirector, DiagnosticPipeline, DiagnosticPipelineBuilder

PATIENT = {"age": 75, "temperature": 39.5, "cough": 1, "fatigue": 1, "sore_throat": 1,
           "breathing_difficulty": 1, "oxygen_saturation": 91.0, "heart_rate": 110}


class TestBuilder(unittest.TestCase):
    def test_fluent_chain_builds_pipeline(self):
        p = (DiagnosticPipelineBuilder().with_strategy("neural_network", max_iter=200)
             .with_scaler("minmax").with_threshold(.4).with_split(.25, 1).build())
        self.assertIsInstance(p, DiagnosticPipeline)
        self.assertEqual(p.engine.strategy_name, "neural_network")
        self.assertEqual(p.engine.strategy.params["max_iter"], 200)
        self.assertEqual(p.engine.threshold, .4)
        self.assertEqual(p.test_size, .25)

    def test_defaults(self):
        p = DiagnosticPipelineBuilder().build()
        self.assertEqual(p.engine.strategy_name, "logistic")
        self.assertEqual(p.engine.threshold, .5)

    def test_builder_resets_after_build(self):
        b = DiagnosticPipelineBuilder()
        b.with_strategy("random_forest").with_threshold(.2).build()
        p = b.build()
        self.assertEqual(p.engine.strategy_name, "logistic")
        self.assertEqual(p.engine.threshold, .5)

    def test_validation(self):
        b = DiagnosticPipelineBuilder()
        for bad in (lambda: b.with_threshold(0), lambda: b.with_threshold(1.5),
                    lambda: b.with_scaler("x"), lambda: b.with_split(1.2)):
            with self.assertRaises(ValueError):
                bad()
        with self.assertRaises(ValueError):
            b.with_strategy("inconnu").build()
        with self.assertRaises(ValueError):
            b.reset().with_strategy(LogisticRegressionModel(), max_iter=5)

    def test_accepts_ready_made_strategy(self):
        p = DiagnosticPipelineBuilder().with_strategy(LogisticRegressionModel()).build()
        self.assertIsInstance(p.engine.strategy, LogisticRegressionModel)

    def test_train_evaluate_predict(self):
        p = DiagnosticPipelineBuilder().with_strategy("logistic").build().train()
        metrics = p.evaluate()
        self.assertEqual(set(metrics), {"accuracy", "precision", "recall", "f1"})
        self.assertGreater(metrics["accuracy"], .7)
        predictor = p.predictor()
        self.assertIsInstance(predictor, ClinicalPredictor)
        self.assertIn(predictor.diagnose(PATIENT), ("Infecté", "Sain"))

    def test_save_and_reload(self):
        p = DiagnosticPipelineBuilder().with_threshold(.3).build().train()
        with tempfile.TemporaryDirectory() as d:
            path = p.save(Path(d) / "sub" / "m.joblib")
            engine = joblib.load(path)
        self.assertEqual(engine.threshold, .3)
        self.assertEqual(ClinicalPredictor(engine).threshold, .3)  # seuil hérité du moteur

    def test_director_recipes(self):
        d = DiagnosticDirector()
        self.assertEqual((d.screening().engine.strategy_name, d.screening().engine.threshold), ("logistic", .3))
        self.assertEqual(d.confirmation().engine.strategy_name, "neural_network")
        self.assertEqual(d.robust().engine.strategy_name, "random_forest")

    def test_screening_is_at_least_as_sensitive_as_standard(self):
        screening = DiagnosticDirector().screening().train()
        standard = DiagnosticPipelineBuilder().with_strategy("logistic").build().train()
        self.assertGreaterEqual(screening.evaluate()["recall"], standard.evaluate()["recall"])


if __name__ == "__main__":
    unittest.main()
