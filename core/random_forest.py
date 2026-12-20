from sklearn.ensemble import RandomForestClassifier
from .sklearn_strategy import SklearnStrategy


class RandomForestModel(SklearnStrategy):
    """Nouvelle stratégie concrète : forêt aléatoire.

    Ajoutée sans modifier le contexte ni le Builder : c'est la preuve de
    l'extensibilité (principe ouvert/fermé) apportée par le pattern Strategy.
    """

    name = "random_forest"
    default_params = dict(n_estimators=200, random_state=42)

    def _make_estimator(self, **params):
        return RandomForestClassifier(**params)
