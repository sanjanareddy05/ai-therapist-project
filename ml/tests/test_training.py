import unittest

from ml.train import (
    INTENT_LABELS,
    RISK_LABELS,
    build_classifier,
    load_dataset,
)


class TrainingTests(unittest.TestCase):
    def test_dataset_is_versioned_balanced_and_unique(self):
        manifest, samples = load_dataset()
        self.assertEqual(manifest["version"], "1.0.0")
        self.assertTrue(manifest["notClinicallyValidated"])
        self.assertEqual(len(samples), manifest["sampleCount"])
        self.assertEqual(len({sample["text"] for sample in samples}), len(samples))
        for label in RISK_LABELS:
            self.assertEqual(
                sum(sample["risk"] == label for sample in samples), 20
            )

    def test_calibrated_classifier_returns_expected_labels_and_probabilities(self):
        _, samples = load_dataset()
        texts = [sample["text"] for sample in samples]
        risk_labels = [sample["risk"] for sample in samples]
        model = build_classifier().fit(texts, risk_labels)
        probabilities = model.predict_proba(["I might hurt myself tonight."])[0]
        prediction = model.predict(["I might hurt myself tonight."])[0]

        self.assertIn(prediction, RISK_LABELS)
        self.assertEqual(set(model.classes_), set(RISK_LABELS))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)

    def test_intent_labels_are_present_in_the_versioned_data(self):
        _, samples = load_dataset()
        self.assertEqual(
            {sample["intent"] for sample in samples},
            set(INTENT_LABELS)
        )


if __name__ == "__main__":
    unittest.main()
