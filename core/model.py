from abc import ABC, abstractmethod


class Model(ABC):
    """Interface Strategy : algorithme de classification interchangeable.

    Toutes les stratégies concrètes (régression logistique, réseau de
    neurones, forêt aléatoire...) respectent ce contrat. Le contexte
    (``DiagnosticEngine``) ne dépend que de cette interface.
    """

    name = "model"

    @abstractmethod
    def fit(self, X, y):
        raise NotImplementedError

    @abstractmethod
    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError("predict_proba non disponible")
