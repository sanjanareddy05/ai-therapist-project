import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from ml.api import (
    AnalysisRequest,
    RerankRequest,
    analyze,
    rerank,
)
from ml.train import build_classifier, load_dataset


class AnalysisApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, samples = load_dataset()
        texts = [sample["text"] for sample in samples]
        cls.bundle = {
            "dataset_version": "1.0.0",
            "intent_model": build_classifier().fit(
                texts, [sample["intent"] for sample in samples]
            ),
            "risk_model": build_classifier().fit(
                texts, [sample["risk"] for sample in samples]
            ),
        }

    def test_analysis_returns_classifier_signals_and_entity_types_only(self):
        def ner(_text, *, stride):
            self.assertEqual(stride, 128)
            return [
                {"entity_group": "PER"},
                {"entity_group": "LOC"},
            ]
        with (
            patch("ml.api._get_classifier_bundle", return_value=self.bundle),
            patch("ml.api._get_ner_pipeline", return_value=ner),
            patch(
                "ml.api._predict_emotions",
                return_value=[{"label": "sadness", "score": 0.8}],
            ),
        ):
            result = analyze(
                AnalysisRequest(text="I feel stressed while visiting London.")
            )

        self.assertIn(result["intent"], {"emotional_support", "information_seeking", "general"})
        self.assertIn(result["risk"]["level"], {"low", "elevated", "high"})
        self.assertEqual(result["namedEntityTypes"], ["LOC", "PERSON"])
        self.assertEqual(result["emotions"], [{"label": "sadness", "score": 0.8}])
        self.assertNotEqual(result["emotions"][0]["label"], result["risk"]["level"])
        self.assertNotIn("entities", result)

    def test_emotion_prediction_uses_independent_multilabel_outputs(self):
        class FakeTokenizer:
            def __call__(self, _text, **_kwargs):
                return {"input_ids": torch.tensor([[1, 2]]),
                        "attention_mask": torch.tensor([[1, 1]])}

        class FakeModel:
            config = SimpleNamespace(
                id2label={0: "sadness", 1: "joy", 2: "neutral"},
                mindful_thresholds={"sadness": 0.85},
            )

            def __call__(self, **_kwargs):
                return SimpleNamespace(
                    logits=torch.tensor([[2.0, -2.0, -1.0]])
                )

        with patch(
            "ml.api._get_emotion_model",
            return_value=(FakeTokenizer(), FakeModel()),
        ):
            from ml.api import _predict_emotions

            result = _predict_emotions("This feels hard.")

        self.assertEqual(result, [{"label": "sadness", "score": 0.8808}])

    def test_cross_encoder_results_are_ranked_by_relevance(self):
        class FakeTokenizer:
            def __call__(self, pairs, **_kwargs):
                return {"pairs": pairs}

        class FakeModel:
            def __call__(self, **_kwargs):
                return SimpleNamespace(
                    logits=torch.tensor([[0.0, 2.0], [3.0, 0.0]])
                )

        with patch(
            "ml.api._get_reranker",
            return_value=(FakeTokenizer(), FakeModel()),
        ):
            result = rerank(
                RerankRequest(
                    query="How can I find support?",
                    candidates=[
                        {"id": "first", "text": "A supportive note."},
                        {"id": "second", "text": "An unrelated note."},
                    ],
                )
            )

        self.assertEqual(result["results"][0]["id"], "first")
        self.assertGreater(
            result["results"][0]["score"],
            result["results"][1]["score"],
        )

    def test_rerank_accepts_configured_candidate_pool(self):
        request = RerankRequest(
            query="How can I find support?",
            candidates=[
                {"id": str(index), "text": "A supportive note."}
                for index in range(24)
            ],
        )

        self.assertEqual(len(request.candidates), 24)


if __name__ == "__main__":
    unittest.main()
