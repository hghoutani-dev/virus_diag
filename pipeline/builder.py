"""Pattern Builder : construction pas à pas d'un pipeline de diagnostic.

Rôles :
- ``DiagnosticPipeline``        : le Produit (objet complexe à construire)
- ``DiagnosticPipelineBuilder`` : le Builder (interface fluide, validation)
- ``DiagnosticDirector``        : le Director (recettes prêtes à l'emploi)
"""
from pathlib import Path

import joblib

from core.dataset import PatientDataset
from core.diagnostic_engine import DiagnosticEngine
from core.model import Model
from core.optimizer import build_model
from utils.metrics import classification_report_dict
from utils.preprocessing import available_scalers


class DiagnosticPipeline:
    """Produit : jeu de données + moteur (stratégie) + paramètres d'évaluation."""

    def __init__(self, engine, dataset, test_size=.2, random_state=42):
        self.engine = engine
        self.dataset = dataset
        self.test_size = test_size
        self.random_state = random_state
        self.metrics = None

    def train(self):
        X_train, _, y_train, _ = self.dataset.split(self.test_size, self.random_state)
        self.engine.fit(X_train, y_train)
        return self

    def evaluate(self):
        _, X_test, _, y_test = self.dataset.split(self.test_size, self.random_state)
        self.metrics = classification_report_dict(y_test, self.engine.predict(X_test))
        return self.metrics

    def predictor(self):
        from app.interface_clinique import ClinicalPredictor  # import tardif : évite une dépendance pipeline -> app au chargement
        return ClinicalPredictor(self.engine)

    def save(self, path):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.engine, out)
        return out

    def describe(self):
        return (f"strategie={self.engine.strategy_name}, "
                f"scaler={type(self.engine.strategy.scaler).__name__}, "
                f"seuil={self.engine.threshold}, "
                f"test_size={self.test_size}")


class DiagnosticPipelineBuilder:
    """Builder fluide : chaque ``with_*`` renvoie ``self`` et peut être chaîné."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._strategy = "logistic"
        self._hyperparams = {}
        self._scaler = "standard"
        self._threshold = .5
        self._data_path = None
        self._test_size = .2
        self._random_state = 42
        return self

    def with_strategy(self, strategy, **hyperparams):
        """``strategy`` : nom (``"logistic"``...) ou instance de ``Model``."""
        if isinstance(strategy, Model) and hyperparams:
            raise ValueError("Hyperparamètres impossibles avec une stratégie déjà instanciée.")
        self._strategy = strategy
        self._hyperparams = hyperparams
        return self

    def with_scaler(self, scaler):
        if isinstance(scaler, str) and scaler.lower() not in available_scalers():
            raise ValueError(f"Scaler inconnu : {scaler}. Disponibles : {', '.join(available_scalers())}")
        self._scaler = scaler
        return self

    def with_threshold(self, threshold):
        if not 0 < threshold < 1:
            raise ValueError("Le seuil doit être strictement compris entre 0 et 1.")
        self._threshold = threshold
        return self

    def with_data(self, path):
        self._data_path = path
        return self

    def with_split(self, test_size=.2, random_state=42):
        if not 0 < test_size < 1:
            raise ValueError("test_size doit être strictement compris entre 0 et 1.")
        self._test_size = test_size
        self._random_state = random_state
        return self

    def build(self):
        """Assemble le produit puis réinitialise le builder pour une réutilisation propre."""
        if isinstance(self._strategy, Model):
            strategy = self._strategy
        else:
            strategy = build_model(self._strategy, scaler=self._scaler, **self._hyperparams)
        pipeline = DiagnosticPipeline(
            engine=DiagnosticEngine(strategy, self._threshold),
            dataset=PatientDataset(self._data_path),
            test_size=self._test_size,
            random_state=self._random_state,
        )
        self.reset()
        return pipeline


class DiagnosticDirector:
    """Director : encapsule des recettes de construction réutilisables."""

    def __init__(self, builder=None):
        self.builder = builder or DiagnosticPipelineBuilder()

    def screening(self):
        """Dépistage : seuil bas -> on privilégie la sensibilité (peu de faux négatifs)."""
        return (self.builder.with_strategy("logistic")
                .with_scaler("standard").with_threshold(.3).build())

    def confirmation(self):
        """Confirmation : réseau de neurones, seuil standard."""
        return (self.builder.with_strategy("neural_network")
                .with_scaler("standard").with_threshold(.5).build())

    def robust(self):
        """Modèle d'ensemble, insensible à l'échelle des variables."""
        return (self.builder.with_strategy("random_forest")
                .with_scaler("none").with_threshold(.5).build())
