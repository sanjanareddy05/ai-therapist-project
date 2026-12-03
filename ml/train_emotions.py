import argparse
import hashlib
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "google-research-datasets/go_emotions"
DATASET_REVISION = "8bc92813f1fe1e029bbef32f58c507350111f851"
EMOTION_LABELS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
)
SPLIT_SIZES = {"train": 43410, "validation": 5426, "test": 5427}
MODEL_NAME = os.getenv("EMOTION_MODEL_NAME", "distilbert/distilbert-base-uncased")
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
OUTPUT_DIR = ROOT / ".data" / "ml" / "emotions"
BENCHMARK_DIR = ROOT / ".data" / "benchmarks"
DEFAULT_SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _normalize_text(text):
    return " ".join(text.casefold().split())


def _sample_indexes(split, indexes, sample_limit, label_count, seed):
    if not sample_limit or sample_limit >= len(indexes):
        return indexes

    randomizer = np.random.default_rng(seed)
    if sample_limit < label_count * 5:
        return sorted(
            randomizer.choice(indexes, size=sample_limit, replace=False).tolist()
        )

    selected = set()
    for label in range(label_count):
        candidates = [
            index
            for index in indexes
            if label in split[index].get("labels", [])
        ]
        existing = sum(
            label in split[index].get("labels", [])
            for index in selected
        )
        needed = min(5, len(candidates)) - existing
        if needed <= 0:
            continue
        remaining = [
            index for index in candidates if index not in selected
        ]
        selected.update(
            randomizer.choice(
                remaining, size=min(needed, len(remaining)), replace=False
            ).tolist()
        )

    remaining = [index for index in indexes if index not in selected]
    fill_count = sample_limit - len(selected)
    if fill_count > 0:
        selected.update(
            randomizer.choice(
                remaining, size=fill_count, replace=False
            ).tolist()
        )
    return sorted(selected)


def _read_split(split, label_names, sample_limit, seed, excluded_texts=None):
    excluded_texts = excluded_texts or set()
    indexes = [
        index
        for index, row in enumerate(split)
        if _normalize_text(row["text"]) not in excluded_texts
    ]
    excluded_count = len(split) - len(indexes)
    indexes = _sample_indexes(
        split, indexes, sample_limit, len(label_names), seed
    )
    split = split.select(indexes)

    texts = []
    targets = np.zeros((len(split), len(label_names)), dtype=np.float32)
    ids = []
    label_indexes = {label: index for index, label in enumerate(label_names)}
    for row_index, row in enumerate(split):
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"GoEmotions row {row_index} has no text.")
        texts.append(text)
        ids.append(row.get("id"))
        for label in row.get("labels", []):
            index = label_indexes.get(label) if isinstance(label, str) else label
            if not isinstance(index, int) or not 0 <= index < len(label_names):
                raise ValueError(f"GoEmotions row {row_index} has an unknown label.")
            targets[row_index, index] = 1.0
    return {
        "texts": texts,
        "targets": targets,
        "ids": ids,
        "excludedTextCount": excluded_count,
    }


def load_goemotions(max_train_samples=1000, max_validation_samples=1000,
                    max_test_samples=1000, seed=DEFAULT_SEED):
    base_url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
        f"{DATASET_REVISION}/simplified"
    )
    dataset = load_dataset(
        "parquet",
        data_files={
            name: f"{base_url}/{name}/0000.parquet"
            for name in ("train", "validation", "test")
        },
    )
    required_splits = {"train", "validation", "test"}
    if not required_splits.issubset(dataset.keys()):
        raise ValueError(
            f"GoEmotions must include {sorted(required_splits)} splits; "
            f"found {sorted(dataset.keys())}."
        )

    label_names = list(EMOTION_LABELS)
    if any(len(dataset[name]) != SPLIT_SIZES[name] for name in required_splits):
        raise ValueError(
            "The pinned GoEmotions parquet files have unexpected split sizes."
        )
    test_texts = {
        _normalize_text(row["text"]) for row in dataset["test"]
    }
    validation_texts = {
        _normalize_text(row["text"]) for row in dataset["validation"]
    }
    splits = {
        "train": _read_split(
            dataset["train"],
            label_names,
            max_train_samples,
            seed,
            test_texts | validation_texts,
        ),
        "validation": _read_split(
            dataset["validation"],
            label_names,
            max_validation_samples,
            seed + 1,
            test_texts,
        ),
        "test": _read_split(
            dataset["test"], label_names, max_test_samples, seed + 2
        ),
    }

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        left_ids = {item for item in splits[left]["ids"] if item is not None}
        right_ids = {item for item in splits[right]["ids"] if item is not None}
        if overlap := left_ids.intersection(right_ids):
            raise ValueError(
                f"GoEmotions {left} and {right} splits share {len(overlap)} IDs."
            )
        left_texts = {
            _normalize_text(text) for text in splits[left]["texts"]
        }
        right_texts = {
            _normalize_text(text) for text in splits[right]["texts"]
        }
        if overlap := left_texts.intersection(right_texts):
            raise ValueError(
                f"GoEmotions {left} and {right} splits share "
                f"{len(overlap)} normalized text examples."
            )
    return label_names, splits


def _metrics(targets, predictions, label_names):
    report = classification_report(
        targets,
        predictions,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {}
    for average in ("macro", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets,
            predictions,
            average=average,
            zero_division=0,
        )
        metrics[f"{average}Precision"] = float(precision)
        metrics[f"{average}Recall"] = float(recall)
        metrics[f"{average}F1"] = float(f1)
    metrics["perClass"] = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in label_names
    }
    return metrics


def _select_thresholds(scores, targets, fallback):
    thresholds = []
    for column in range(targets.shape[1]):
        truth = targets[:, column].astype(bool)
        column_scores = scores[:, column]
        if not truth.any():
            thresholds.append(float(np.max(column_scores) + 1))
            continue

        candidates = np.unique(column_scores)
        best_threshold = fallback
        best_f1 = -1.0
        for threshold in candidates:
            predicted = column_scores >= threshold
            true_positive = np.logical_and(truth, predicted).sum()
            false_positive = np.logical_and(~truth, predicted).sum()
            false_negative = np.logical_and(truth, ~predicted).sum()
            denominator = 2 * true_positive + false_positive + false_negative
            f1 = 2 * true_positive / denominator if denominator else 0
            if f1 > best_f1 or (
                f1 == best_f1 and threshold > best_threshold
            ):
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
    return thresholds


def _predictions_at_thresholds(scores, thresholds):
    return (scores >= np.asarray(thresholds)).astype(np.int32)


def _baseline_models(seed):
    return {
        "tfidf_logistic_regression": OneVsRestClassifier(
            LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                random_state=seed,
                solver="liblinear",
            ),
            n_jobs=1,
        ),
        "tfidf_linear_svm": OneVsRestClassifier(
            LinearSVC(class_weight="balanced", random_state=seed),
            n_jobs=1,
        ),
        "tfidf_multinomial_nb": OneVsRestClassifier(
            MultinomialNB(alpha=0.25),
            n_jobs=1,
        ),
    }


def _baseline_training_loss(name, estimator, features, targets):
    probabilities = None
    if name != "tfidf_linear_svm":
        probabilities = np.asarray(estimator.predict_proba(features))
        probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
        return float(
            -np.mean(
                targets * np.log(probabilities)
                + (1 - targets) * np.log(1 - probabilities)
            )
        )

    margins = np.column_stack(
        [
            model.decision_function(features)
            for model in estimator.estimators_
        ]
    )
    signed_margins = np.where(targets > 0, margins, -margins)
    return float(np.maximum(0, 1 - signed_margins).mean())


def _benchmark_baselines(train, validation, test, label_names, seed):
    results = {}
    for name, classifier in _baseline_models(seed).items():
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        max_features=50000,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
        started = time.perf_counter()
        pipeline.fit(train["texts"], train["targets"])
        training_seconds = time.perf_counter() - started

        vectorized_train = pipeline.named_steps["tfidf"].transform(train["texts"])
        training_loss = _baseline_training_loss(
            name,
            pipeline.named_steps["classifier"],
            vectorized_train,
            train["targets"],
        )
        validation_features = pipeline.named_steps["tfidf"].transform(
            validation["texts"]
        )
        classifier_model = pipeline.named_steps["classifier"]
        if name == "tfidf_linear_svm":
            validation_scores = classifier_model.decision_function(
                validation_features
            )
        else:
            validation_scores = classifier_model.predict_proba(validation_features)
        thresholds = _select_thresholds(
            np.asarray(validation_scores),
            validation["targets"],
            fallback=0 if name == "tfidf_linear_svm" else 0.5,
        )

        started = time.perf_counter()
        predictions = _predictions_at_thresholds(
            (
                pipeline.decision_function(test["texts"])
                if name == "tfidf_linear_svm"
                else pipeline.predict_proba(test["texts"])
            ),
            thresholds,
        )
        inference_seconds = time.perf_counter() - started
        results[name] = {
            "model": pipeline,
            "metrics": _metrics(test["targets"], predictions, label_names),
            "validationMacroF1": _metrics(
                validation["targets"],
                _predictions_at_thresholds(validation_scores, thresholds),
                label_names,
            )["macroF1"],
            "thresholds": {
                label: float(threshold)
                for label, threshold in zip(label_names, thresholds)
            },
            "trainingLoss": training_loss,
            "trainingSeconds": training_seconds,
            "inferenceMsPerExample": inference_seconds
            * 1000
            / max(len(test["texts"]), 1),
        }
    return results


def _tokenize(tokenizer, texts, max_length):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


def _make_loader(texts, targets, tokenizer, batch_size, max_length, shuffle,
                 seed):
    input_ids, masks = _tokenize(tokenizer, texts, max_length)
    dataset = TensorDataset(input_ids, masks, torch.tensor(targets))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
    )


def _evaluate_transformer(model, loader, targets, label_names, device,
                          thresholds=None):
    model.eval()
    all_logits = []
    started = time.perf_counter()
    with torch.inference_mode():
        for input_ids, masks, _ in loader:
            input_ids = input_ids.to(device)
            masks = masks.to(device)
            logits = model(input_ids=input_ids, attention_mask=masks).logits
            all_logits.append(logits.cpu())
    elapsed = time.perf_counter() - started
    scores = torch.sigmoid(torch.cat(all_logits)).numpy()
    result = {"scores": scores, "evaluationSeconds": elapsed}
    if thresholds is not None:
        predictions = _predictions_at_thresholds(scores, thresholds)
        result["metrics"] = _metrics(targets, predictions, label_names)
        result["predictions"] = predictions
    return result


def _measure_transformer_latency(model, tokenizer, texts, batch_size,
                                 max_length, device):
    model.eval()
    warmup = tokenizer(
        texts[:1],
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.inference_mode():
        model(
            input_ids=warmup["input_ids"].to(device),
            attention_mask=warmup["attention_mask"].to(device),
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    started = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[offset:offset + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return elapsed * 1000 / max(len(texts), 1)


def _train_transformer(train, validation, test, label_names, args):
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=len(label_names),
        problem_type="multi_label_classification",
        id2label={index: label for index, label in enumerate(label_names)},
        label2id={label: index for index, label in enumerate(label_names)},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = _make_loader(
        train["texts"], train["targets"], tokenizer, args.batch_size,
        args.max_length, True, args.seed
    )
    validation_loader = _make_loader(
        validation["texts"], validation["targets"], tokenizer, args.batch_size,
        args.max_length, False, args.seed
    )
    test_loader = _make_loader(
        test["texts"], test["targets"], tokenizer, args.batch_size,
        args.max_length, False, args.seed
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    epoch_losses = []
    started = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        total_loss = 0.0
        training_targets = 0
        for input_ids, masks, labels in train_loader:
            input_ids = input_ids.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=masks).logits
            loss = loss_function(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            target_count = labels.numel()
            total_loss += float(loss.item()) * target_count
            training_targets += target_count
        epoch_losses.append(total_loss / max(training_targets, 1))

    training_seconds = time.perf_counter() - started
    validation_result = _evaluate_transformer(
        model, validation_loader, validation["targets"], label_names, device
    )
    thresholds = _select_thresholds(
        validation_result["scores"], validation["targets"], fallback=0.5
    )
    validation_macro_f1 = _metrics(
        validation["targets"],
        _predictions_at_thresholds(validation_result["scores"], thresholds),
        label_names,
    )["macroF1"]
    test_result = _evaluate_transformer(
        model, test_loader, test["targets"], label_names, device, thresholds
    )
    inference_ms = _measure_transformer_latency(
        model,
        tokenizer,
        test["texts"],
        args.batch_size,
        args.max_length,
        device,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = OUTPUT_DIR / "distilbert-goemotions"
    metadata = {
        "datasetId": DATASET_ID,
        "datasetRevision": DATASET_REVISION,
        "labels": label_names,
        "seed": args.seed,
        "modelName": MODEL_NAME,
        "modelRevision": MODEL_REVISION,
        "maxLength": args.max_length,
        "thresholds": {
            label: float(threshold)
            for label, threshold in zip(label_names, thresholds)
        },
    }
    model.config.mindful_thresholds = metadata["thresholds"]
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint_dir)
    (checkpoint_dir / "mindful-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {
        "metrics": test_result["metrics"],
        "trainingLoss": epoch_losses[-1],
        "trainingLossByEpoch": epoch_losses,
        "trainingSeconds": training_seconds,
        "inferenceMsPerExample": inference_ms,
        "validationMacroF1": validation_macro_f1,
        "thresholds": metadata["thresholds"],
        "checkpoint": str(checkpoint_dir),
    }


def _plot_results(results, report_path):
    names = list(results)
    figure, axes = plt.subplots(1, 4, figsize=(20, 5))
    for axis, key, title in (
        (axes[0], "macroF1", "Held-out macro-F1"),
        (axes[1], "microF1", "Held-out micro-F1"),
        (axes[2], "inferenceMsPerExample", "Inference latency (ms/example)"),
        (axes[3], "trainingLoss", "Training loss"),
    ):
        values = [
            results[name]["metrics"][key]
            if key in results[name]["metrics"]
            else results[name][key]
            for name in names
        ]
        axis.bar(range(len(names)), values)
        axis.set_title(title)
        axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    graph_path = report_path.with_suffix(".png")
    figure.savefig(graph_path, dpi=160)
    plt.close(figure)
    return graph_path


def _arguments():
    parser = argparse.ArgumentParser(
        description="Compare TF-IDF baselines with CPU-friendly DistilBERT on GoEmotions."
    )
    parser.add_argument("--max-train-samples", type=int, default=1000)
    parser.add_argument("--max-validation-samples", type=int, default=1000)
    parser.add_argument("--max-test-samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mlflow", action="store_true")
    return parser.parse_args()


def main():
    args = _arguments()
    if min(
        args.max_train_samples,
        args.max_validation_samples,
        args.max_test_samples,
    ) < 0:
        raise ValueError("Sample limits must be 0 (all rows) or a positive integer.")
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("Epochs and batch size must be positive; max length must be >= 8.")
    set_seed(args.seed)
    label_names, splits = load_goemotions(
        args.max_train_samples,
        args.max_validation_samples,
        args.max_test_samples,
        args.seed,
    )
    baseline_results = _benchmark_baselines(
        splits["train"],
        splits["validation"],
        splits["test"],
        label_names,
        args.seed,
    )
    transformer_result = _train_transformer(
        splits["train"], splits["validation"], splits["test"], label_names, args
    )
    results = {
        name: {
            "metrics": result["metrics"],
            "validationMacroF1": result["validationMacroF1"],
            "trainingLoss": result["trainingLoss"],
            "trainingSeconds": result["trainingSeconds"],
            "inferenceMsPerExample": result["inferenceMsPerExample"],
            "thresholds": result["thresholds"],
        }
        for name, result in baseline_results.items()
    }
    results["distilbert"] = transformer_result
    report = {
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "config": "simplified",
            "license": "Hugging Face dataset card declares Apache-2.0; "
            "underlying Reddit comments are third-party user content.",
            "upstreamSplitSizes": SPLIT_SIZES,
            "evaluatedSplitSizes": {
                name: len(split["texts"]) for name, split in splits.items()
            },
            "excludedTrainDuplicates": splits["train"]["excludedTextCount"],
            "excludedValidationDuplicates": splits["validation"]["excludedTextCount"],
            "labels": label_names,
            "splitIdSha256": {
                name: hashlib.sha256(
                    "\n".join(
                        sorted(
                            str(sample_id)
                            for sample_id in split["ids"]
                            if sample_id is not None
                        )
                    ).encode("utf-8")
                ).hexdigest()
                for name, split in splits.items()
            },
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cudaAvailable": torch.cuda.is_available(),
        },
        "methodology": {
            "seed": args.seed,
            "testPartition": "official held-out GoEmotions test split",
            "sameDataSplitsForAllModels": True,
            "trainSampling": (
                "seeded subset with a minimum five-example coverage floor "
                "per emotion when the sample cap allows; full split when cap is 0"
            ),
            "threshold": "per-class F1 thresholds selected on validation scores; test labels are not used",
            "trainingLoss": "binary cross entropy for probabilistic models and DistilBERT; hinge loss for LinearSVC",
            "maxLength": args.max_length,
            "epochs": args.epochs,
        },
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    report_path = BENCHMARK_DIR / "goemotions-comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    graph_path = _plot_results(results, report_path)

    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri((ROOT / ".data" / "mlruns").as_uri())
        mlflow.set_experiment("mindful-goemotions")
        with mlflow.start_run():
            mlflow.log_params(
                {
                    "dataset_revision": DATASET_REVISION,
                    "seed": args.seed,
                    "train_samples": len(splits["train"]["texts"]),
                    "validation_samples": len(splits["validation"]["texts"]),
                    "test_samples": len(splits["test"]["texts"]),
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "max_length": args.max_length,
                    "model_name": MODEL_NAME,
                    "model_revision": MODEL_REVISION,
                }
            )
            for model_name, model_result in results.items():
                for metric in (
                    "macroF1",
                    "microF1",
                    "macroPrecision",
                    "macroRecall",
                    "trainingLoss",
                    "trainingSeconds",
                    "inferenceMsPerExample",
                ):
                    value = (
                        model_result["metrics"][metric]
                        if metric in model_result["metrics"]
                        else model_result[metric]
                    )
                    mlflow.log_metric(f"{model_name}_{metric}", float(value))
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(graph_path))

    print(json.dumps(report, indent=2))
    print(f"\nSaved report to {report_path}")
    print(f"Saved graph to {graph_path}")


if __name__ == "__main__":
    main()
