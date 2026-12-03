import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)
from ml.train_emotions import (
    DATASET_ID,
    DATASET_REVISION,
    MODEL_NAME,
    MODEL_REVISION,
)


def main():
    ner_model = os.getenv("NER_MODEL_NAME", "dslim/bert-base-NER")
    reranker_model = os.getenv(
        "RERANKER_MODEL_NAME",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    print(f"Downloading NER model: {ner_model}")
    pipeline("token-classification", model=ner_model)
    print(f"Downloading cross-encoder: {reranker_model}")
    AutoTokenizer.from_pretrained(reranker_model)
    AutoModelForSequenceClassification.from_pretrained(reranker_model)
    print(f"Downloading GoEmotions base model: {MODEL_NAME}")
    AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=28,
        problem_type="multi_label_classification",
    )
    print(
        f"Cached GoEmotions dataset metadata: {DATASET_ID}@{DATASET_REVISION}. "
        "Training rows are downloaded by ml.train_emotions."
    )
    print("NER, reranker, and emotion base models are cached locally.")


if __name__ == "__main__":
    main()
