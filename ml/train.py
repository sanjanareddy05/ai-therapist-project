import json
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATASET_VERSION = os.getenv("ML_DATASET_VERSION", "1.0.0")
DATASET_DIR = ROOT / "ml" / "data" / f"v{DATASET_VERSION}"
MODEL_DIR = ROOT / ".data" / "ml"
INTENT_LABELS = ["emotional_support", "information_seeking", "general"]
RISK_LABELS = ["low", "elevated", "high"]


def load_dataset():
    manifest_path = DATASET_DIR / "manifest.json"
    sample_path = DATASET_DIR / "risk-intent.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = [
        json.loads(line)
        for line in sample_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(samples) != manifest["sampleCount"]:
        raise ValueError(
            f"Dataset manifest expects {manifest['sampleCount']} samples, found {len(samples)}."
        )
    if any(
        not isinstance(item.get("text"), str)
        or item.get("intent") not in INTENT_LABELS
        or item.get("risk") not in RISK_LABELS
        for item in samples
    ):
        raise ValueError("Dataset contains an invalid text, intent, or risk label.")
    return manifest, samples


def dataset_fingerprint():
    sample_path = DATASET_DIR / "risk-intent.jsonl"
    return hashlib.sha256(sample_path.read_bytes()).hexdigest()


def build_classifier():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        random_state=42,
                    ),
                    cv=3,
                ),
            ),
        ]
    )


def evaluate_task(texts, labels, label_order):
    class_counts = {label: labels.count(label) for label in label_order}
    if min(class_counts.values()) < 3:
        raise ValueError("Each label needs at least three examples for 3-fold evaluation.")

    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    predictions = cross_val_predict(build_classifier(), texts, labels, cv=folds)
    return {
        "classCounts": class_counts,
        "classificationReport": classification_report(
            labels,
            predictions,
            labels=label_order,
            output_dict=True,
            zero_division=0,
        ),
        "confusionMatrix": confusion_matrix(
            labels, predictions, labels=label_order
        ).tolist(),
    }


def train_models(write_artifacts=True):
    manifest, samples = load_dataset()
    texts = [sample["text"] for sample in samples]
    intents = [sample["intent"] for sample in samples]
    risks = [sample["risk"] for sample in samples]

    intent_evaluation = evaluate_task(texts, intents, INTENT_LABELS)
    risk_evaluation = evaluate_task(texts, risks, RISK_LABELS)
    intent_model = build_classifier().fit(texts, intents)
    risk_model = build_classifier().fit(texts, risks)
    trained_at = datetime.now(timezone.utc).isoformat()
    report = {
        "datasetVersion": manifest["version"],
        "datasetFingerprint": dataset_fingerprint(),
        "datasetProvenance": manifest["provenance"],
        "notClinicallyValidated": manifest["notClinicallyValidated"],
        "sampleCount": len(samples),
        "validation": "3-fold stratified cross-validation",
        "trainedAt": trained_at,
        "intent": intent_evaluation,
        "risk": risk_evaluation,
    }

    if write_artifacts:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "dataset_version": manifest["version"],
            "dataset_fingerprint": dataset_fingerprint(),
            "trained_at": trained_at,
            "intent_model": intent_model,
            "risk_model": risk_model,
        }
        joblib.dump(artifact, MODEL_DIR / "intent-risk.joblib")
        (MODEL_DIR / "training-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    result = train_models()
    print(json.dumps(result, indent=2))
