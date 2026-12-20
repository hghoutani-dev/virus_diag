import argparse

from core.optimizer import available_models
from pipeline.builder import DiagnosticPipelineBuilder
from utils.preprocessing import available_scalers


def train(model_name="logistic", data_path=None, output_path="models/model.joblib",
          scaler="standard", threshold=.5):
    pipeline = (DiagnosticPipelineBuilder()
                .with_strategy(model_name)
                .with_scaler(scaler)
                .with_threshold(threshold)
                .with_data(data_path)
                .build())
    pipeline.train()
    out = pipeline.save(output_path)
    print(f"Modèle sauvegardé : {out}")
    print(f"Configuration : {pipeline.describe()}")
    X_train, X_test, _, _ = pipeline.dataset.split(pipeline.test_size, pipeline.random_state)
    print(f"Train={len(X_train)}, Test={len(X_test)}")
    return pipeline.engine


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=available_models(), default="logistic")
    p.add_argument("--scaler", choices=available_scalers(), default="standard")
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--data", default=None)
    p.add_argument("--output", default="models/model.joblib")
    a = p.parse_args()
    train(a.model, a.data, a.output, a.scaler, a.threshold)
