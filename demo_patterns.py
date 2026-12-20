"""Démonstration des design patterns Builder et Strategy sur VirusDiag.

    python demo_patterns.py
"""
from core.optimizer import available_models
from pipeline.builder import DiagnosticDirector, DiagnosticPipelineBuilder

PATIENT = {"age": 45, "temperature": 39.0, "cough": 1, "fatigue": 1,
           "sore_throat": 1, "breathing_difficulty": 0,
           "oxygen_saturation": 96, "heart_rate": 98}


def show(title, pipeline):
    pipeline.train()
    m = pipeline.evaluate()
    print(f"{title:<28} {pipeline.describe()}")
    print(f"{'':<28} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
          f"rec={m['recall']:.3f} f1={m['f1']:.3f} -> {pipeline.predictor().diagnose_with_score(PATIENT)}")


if __name__ == "__main__":
    print("--- STRATEGY : même code, algorithmes interchangeables ---")
    for name in available_models():
        show(name, DiagnosticPipelineBuilder().with_strategy(name).build())

    print("\n--- BUILDER : construction fluide ---")
    show("builder personnalisé", DiagnosticPipelineBuilder()
         .with_strategy("neural_network", hidden_layer_sizes=(64, 32), max_iter=500)
         .with_scaler("minmax").with_threshold(.4).build())

    print("\n--- DIRECTOR : recettes prédéfinies ---")
    director = DiagnosticDirector()
    show("dépistage (seuil .3)", director.screening())
    show("confirmation", director.confirmation())
    show("robuste", director.robust())

    print("\n--- STRATEGY à l'exécution : set_strategy ---")
    p = DiagnosticPipelineBuilder().with_strategy("logistic").build().train()
    print("avant :", p.engine.strategy_name, round(p.evaluate()["f1"], 3))
    from core.optimizer import build_model
    p.engine.set_strategy(build_model("random_forest"))
    p.train()
    print("après :", p.engine.strategy_name, round(p.evaluate()["f1"], 3))
