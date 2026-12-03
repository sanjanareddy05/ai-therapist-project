import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ml.train_emotions import (
    DATASET_ID,
    DATASET_REVISION,
    EMOTION_LABELS,
    _metrics,
    _sample_indexes,
    _select_thresholds,
    load_goemotions,
)


LABELS = EMOTION_LABELS


class FakeSplit(list):
    features = {
        "labels": SimpleNamespace(
            feature=SimpleNamespace(names=LABELS)
        )
    }

    def select(self, indexes):
        return FakeSplit(self[index] for index in indexes)


class EmotionTrainingTests(unittest.TestCase):
    def test_loader_pins_revision_and_uses_official_held_out_splits(self):
        fake_dataset = {
            "train": FakeSplit(
                [
                    {"id": "train-1", "text": "joy", "labels": [0, 27]},
                    {"id": "train-2", "text": "sadness", "labels": [25]},
                    {"id": "train-3", "text": "surprise", "labels": [26]},
                ]
            ),
            "validation": FakeSplit(
                [
                    {"id": "validation-1", "text": "anger", "labels": [2]},
                    {"id": "validation-2", "text": "fear", "labels": [14]},
                ]
            ),
            "test": FakeSplit(
                [
                    {"id": "test-1", "text": "gratitude", "labels": [15]},
                    {"id": "test-2", "text": "relief", "labels": [23]},
                ]
            ),
        }
        with patch(
            "ml.train_emotions.load_dataset", return_value=fake_dataset
        ) as load, patch(
            "ml.train_emotions.SPLIT_SIZES",
            {"train": 3, "validation": 2, "test": 2},
        ):
            labels, splits = load_goemotions(2, 1, 2, seed=7)

        args, kwargs = load.call_args
        self.assertEqual(args, ("parquet",))
        self.assertEqual(
            kwargs["data_files"],
            {
                name: (
                    f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
                    f"{DATASET_REVISION}/simplified/{name}/0000.parquet"
                )
                for name in ("train", "validation", "test")
            },
        )
        self.assertEqual(len(labels), 28)
        self.assertEqual(len(splits["train"]["texts"]), 2)
        self.assertEqual(len(splits["validation"]["texts"]), 1)
        self.assertEqual(len(splits["test"]["texts"]), 2)
        self.assertEqual(
            splits["train"]["targets"].shape,
            (2, 28),
        )
        self.assertTrue(
            all(
                sample_id.startswith("train-")
                for sample_id in splits["train"]["ids"]
            )
        )

    def test_loader_removes_train_texts_duplicated_in_held_out_splits(self):
        fake_dataset = {
            "train": FakeSplit(
                [
                    {"id": "train-duplicate", "text": "Repeat  this text",
                     "labels": [0]},
                    {"id": "train-clean", "text": "Unique training example",
                     "labels": [1]},
                ]
            ),
            "validation": FakeSplit(
                [
                    {"id": "validation-id", "text": "Validation only",
                     "labels": [2]}
                ]
            ),
            "test": FakeSplit(
                [
                    {"id": "test-id", "text": "repeat this text",
                     "labels": [3]}
                ]
            ),
        }
        with patch(
            "ml.train_emotions.load_dataset", return_value=fake_dataset
        ), patch(
            "ml.train_emotions.SPLIT_SIZES",
            {"train": 2, "validation": 1, "test": 1},
        ):
            _, splits = load_goemotions(0, 0, 0, seed=7)

        self.assertEqual(splits["train"]["texts"], ["Unique training example"])
        self.assertEqual(splits["train"]["excludedTextCount"], 1)

    def test_metrics_include_multilabel_macro_micro_and_class_scores(self):
        targets = np.array([[1, 0], [1, 1], [0, 1]], dtype=np.int32)
        predictions = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.int32)
        result = _metrics(targets, predictions, ["sadness", "joy"])

        self.assertAlmostEqual(result["microF1"], 6 / 7)
        self.assertIn("macroPrecision", result)
        self.assertIn("macroRecall", result)
        self.assertEqual(result["perClass"]["sadness"]["support"], 2)

    def test_thresholds_are_selected_from_validation_scores(self):
        targets = np.array([[1], [0], [1], [0]], dtype=np.int32)
        validation_scores = np.array([[0.9], [0.8], [0.4], [0.2]])
        thresholds = _select_thresholds(
            validation_scores, targets, fallback=0.5
        )

        self.assertAlmostEqual(thresholds[0], 0.4)

    def test_sampled_training_subset_preserves_minimum_label_coverage(self):
        split = FakeSplit(
            [
                {"labels": [label]}
                for label in range(len(LABELS))
                for _ in range(10)
            ]
        )
        indexes = _sample_indexes(
            split, list(range(len(split))), 140, len(LABELS), seed=11
        )
        label_counts = np.zeros(len(LABELS), dtype=np.int32)
        for index in indexes:
            label_counts[split[index]["labels"][0]] += 1

        self.assertEqual(len(indexes), 140)
        self.assertTrue(np.all(label_counts >= 5))


if __name__ == "__main__":
    unittest.main()
