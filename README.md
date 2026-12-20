# virus_diag — exercice POO adaptée à l'IA

## Arborescence
```text
virus_diag/
├── data/patient_data.csv
├── core/
│   ├── dataset.py
│   ├── model.py                 # interface Strategy (Model)
│   ├── sklearn_strategy.py      # base commune des stratégies
│   ├── logistic_regression.py   # stratégie concrète
│   ├── neural_network.py        # stratégie concrète
│   ├── random_forest.py         # nouvelle stratégie concrète
│   ├── diagnostic_engine.py     # Context du pattern Strategy
│   └── optimizer.py             # registre / fabrique de stratégies
├── pipeline/
│   ├── builder.py               # Builder + Director + Produit
│   ├── trainer.py
│   └── evaluator.py
├── utils/
│   ├── preprocessing.py         # stratégies de scaling
│   └── metrics.py
├── app/
│   ├── api.py
│   └── interface_clinique.py
├── tests/test_strategy.py, tests/test_builder.py
├── docs/                        # diagrammes UML
└── demo_patterns.py
```

## Design patterns
- **Strategy** : `Model` est l'interface ; `LogisticRegressionModel`, `NeuralNetworkModel`
  et `RandomForestModel` sont interchangeables via `DiagnosticEngine.set_strategy(...)`.
  Le prétraitement (`standard`, `minmax`, `none`) est une seconde famille de stratégies.
- **Builder** : `DiagnosticPipelineBuilder` assemble pas à pas un `DiagnosticPipeline`
  (`with_strategy`, `with_scaler`, `with_threshold`, `with_data`, `with_split`, `build`).
  `DiagnosticDirector` fournit des recettes : `screening()`, `confirmation()`, `robust()`.

```python
pipeline = (DiagnosticPipelineBuilder()
            .with_strategy("neural_network", max_iter=500)
            .with_scaler("minmax").with_threshold(.4).build())
pipeline.train(); print(pipeline.evaluate())
```

```bash
python demo_patterns.py
python -m pytest tests/test_strategy.py tests/test_builder.py
```

## Installation
```bash
pip install -r requirements.txt
```

## Entraîner
```bash
python -m pipeline.trainer --model logistic --output models/logistic.joblib
python -m pipeline.trainer --model neural_network --output models/neural_network.joblib
python -m pipeline.trainer --model random_forest --scaler none --threshold 0.4 --output models/random_forest.joblib
```

## Évaluer
```bash
python -m pipeline.evaluator --model models/logistic.joblib
```

## Diagnostic
```bash
python -m app.interface_clinique --model models/logistic.joblib
```

## API
```bash
python -m app.api
```
