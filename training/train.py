"""Train the RandomForest head on backbone features and write the model card."""
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from app.preprocess import load_image, to_tensor

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
DATA = Path("data")
MODELS = Path("models")


def features_for(split: str, backbone: ort.InferenceSession):
    features, labels = [], []
    for index, name in enumerate(CLASSES):
        files = sorted((DATA / split / name).glob("*.jpg"))
        if not files:
            raise SystemExit(f"No images in {DATA / split / name}. Run training.download_data first.")
        for path in files:
            tensor = to_tensor(load_image(path.read_bytes()))
            features.append(backbone.run(None, {"image": tensor})[0][0])
            labels.append(index)
    return np.stack(features), np.array(labels)


def git_commit():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    start = time.perf_counter()
    config = json.loads(Path("configs/train.json").read_text(encoding="utf-8"))
    backbone = ort.InferenceSession(str(MODELS / "backbone.onnx"), providers=["CPUExecutionProvider"])
    sets = {split: features_for(split, backbone) for split in ("train", "validation", "test")}

    classifier = RandomForestClassifier(**config["params"], random_state=config["seed"])
    classifier.fit(*sets["train"])

    metrics = {}
    for split in ("validation", "test"):
        features, labels = sets[split]
        predicted = classifier.predict(features)
        metrics[split] = {
            "f1_macro": round(float(f1_score(labels, predicted, average="macro")), 4),
            "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        }
    print(classification_report(sets["test"][1], classifier.predict(sets["test"][0]), target_names=CLASSES))

    joblib.dump(classifier, MODELS / "classifier.joblib", compress=3)
    card = {
        "model_version": config["model_version"],
        "architecture": "MobileNetV3-Small + RandomForestClassifier",
        "config": config["config"],
        "params": config["params"],
        "classes": CLASSES,
        "dataset_version": config["dataset_version"],
        "dvc_hash": None,
        "git_commit": git_commit(),
        "mlflow_run_id": None,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Training took {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
