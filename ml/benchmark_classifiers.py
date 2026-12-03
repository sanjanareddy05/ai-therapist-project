import json
from datetime import datetime, timezone
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.train import DATASET_DIR, MODEL_DIR, load_dataset

LABELS = {
    "intent": ["emotional_support", "information_seeking", "general"],
    "risk": ["low", "elevated", "high"],
}


def make_pipeline(classifier):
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
            ("classifier", classifier),
        ]
    )


def classifiers():
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=42
        ),
        "linear_svm": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=42),
            cv=3,
        ),
        "multinomial_nb": MultinomialNB(alpha=0.25),
    }


def main():
    manifest, samples = load_dataset()
    texts = [sample["text"] for sample in samples]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    comparisons = {}

    for task, labels in LABELS.items():
        truth = [sample[task] for sample in samples]
        comparisons[task] = {}
        for name, classifier in classifiers().items():
            predictions = cross_val_predict(
                make_pipeline(classifier), texts, truth, cv=folds
            )
            report = classification_report(
                truth,
                predictions,
                labels=labels,
                output_dict=True,
                zero_division=0,
            )
            comparisons[task][name] = {
                "macroF1": round(report["macro avg"]["f1-score"], 4),
                "weightedF1": round(report["weighted avg"]["f1-score"], 4),
                "perClass": {
                    label: {
                        "precision": round(report[label]["precision"], 4),
                        "recall": round(report[label]["recall"], 4),
                        "f1": round(report[label]["f1-score"], 4),
                    }
                    for label in labels
                },
            }

    result = {
        "datasetVersion": manifest["version"],
        "datasetProvenance": manifest["provenance"],
        "notClinicallyValidated": manifest["notClinicallyValidated"],
        "sampleCount": len(samples),
        "validation": "3-fold stratified cross-validation",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "comparisons": comparisons,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = MODEL_DIR / "classifier-benchmark.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()
