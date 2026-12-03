import json
import os
import threading

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import joblib
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

from ml.train import DATASET_DIR, MODEL_DIR, dataset_fingerprint

app = FastAPI(
    title="Mindful local ML service",
    description=(
        "Local intent/risk signals, separate GoEmotions classification, NER, "
        "and cross-encoder reranking."
    ),
    version="1.1.0",
)

_classifier_bundle = None
_ner_pipeline = None
_reranker = None
_emotion_model = None
_model_lock = threading.Lock()


class AnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class RerankCandidate(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=5000)


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    candidates: list[RerankCandidate] = Field(min_length=1, max_length=50)


def _get_classifier_bundle():
    global _classifier_bundle
    if _classifier_bundle is None:
        with _model_lock:
            if _classifier_bundle is None:
                artifact_path = MODEL_DIR / "intent-risk.joblib"
                if not artifact_path.is_file():
                    raise RuntimeError("Run `python -m ml.train` before starting the ML service.")
                bundle = joblib.load(artifact_path)
                manifest = json.loads(
                    (DATASET_DIR / "manifest.json").read_text(encoding="utf-8")
                )
                if (
                    bundle.get("dataset_version") != manifest["version"]
                    or bundle.get("dataset_fingerprint") != dataset_fingerprint()
                ):
                    raise RuntimeError(
                        "The classifier artifact is stale. Run `python -m ml.train` again."
                    )
                _classifier_bundle = bundle
    return _classifier_bundle


def _get_ner_pipeline():
    global _ner_pipeline
    if _ner_pipeline is None:
        with _model_lock:
            if _ner_pipeline is None:
                model_name = os.getenv("NER_MODEL_NAME", "dslim/bert-base-NER")
                _ner_pipeline = pipeline(
                    "token-classification",
                    model=model_name,
                    aggregation_strategy="simple",
                    device=-1,
                )
    return _ner_pipeline


def _get_reranker():
    global _reranker
    if _reranker is None:
        with _model_lock:
            if _reranker is None:
                model_name = os.getenv(
                    "RERANKER_MODEL_NAME",
                    "cross-encoder/ms-marco-MiniLM-L-6-v2",
                )
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSequenceClassification.from_pretrained(model_name)
                model.eval()
                _reranker = (tokenizer, model)
    return _reranker


def _get_emotion_model():
    global _emotion_model
    if _emotion_model is None:
        with _model_lock:
            if _emotion_model is None:
                checkpoint = MODEL_DIR / "emotions" / "distilbert-goemotions"
                if not checkpoint.is_dir():
                    raise RuntimeError(
                        "The GoEmotions checkpoint is missing. Run "
                        "`python -m ml.train_emotions` before emotion inference."
                    )
                tokenizer = AutoTokenizer.from_pretrained(
                    checkpoint, local_files_only=True
                )
                model = AutoModelForSequenceClassification.from_pretrained(
                    checkpoint, local_files_only=True
                )
                model.to("cpu")
                model.eval()
                _emotion_model = (tokenizer, model)
    return _emotion_model


def _predict_emotions(text):
    tokenizer, model = _get_emotion_model()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**encoded).logits[0]
        probabilities = torch.sigmoid(logits).tolist()
    thresholds = getattr(model.config, "mindful_thresholds", {})
    predictions = [
        {"label": str(model.config.id2label[index]), "score": round(float(score), 4)}
        for index, score in enumerate(probabilities)
        if score >= float(
            thresholds.get(str(model.config.id2label[index]), 0.5)
        )
    ]
    predictions.sort(key=lambda item: item["score"], reverse=True)
    return predictions[:3]


@app.get("/health")
def health():
    try:
        bundle = _get_classifier_bundle()
    except Exception as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "status": "ok",
        "datasetVersion": bundle["dataset_version"],
        "nerLoaded": _ner_pipeline is not None,
        "rerankerLoaded": _reranker is not None,
        "emotionModelLoaded": _emotion_model is not None,
    }


@app.post("/analyze")
def analyze(request: AnalysisRequest):
    try:
        bundle = _get_classifier_bundle()
        intent_model = bundle["intent_model"]
        risk_model = bundle["risk_model"]
        intent_probabilities = intent_model.predict_proba([request.text])[0]
        risk_probabilities = risk_model.predict_proba([request.text])[0]
        intent_index = int(intent_probabilities.argmax())
        risk_index = int(risk_probabilities.argmax())
        entities = _get_ner_pipeline()(request.text, stride=128)
        emotions = _predict_emotions(request.text)
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "Local ML analysis is unavailable. Train the classifiers and "
                "GoEmotions model, and check the Hugging Face model cache."
            ),
        ) from error

    entity_labels = {
        str(entity.get("entity_group", entity.get("entity", "")))
        .replace("B-", "")
        .replace("I-", "")
        for entity in entities
    }
    if "PER" in entity_labels:
        entity_labels.remove("PER")
        entity_labels.add("PERSON")
    entity_types = sorted(entity_labels)
    intent = str(intent_model.classes_[intent_index])
    risk = str(risk_model.classes_[risk_index])
    return {
        "intent": intent,
        "intentConfidence": round(float(intent_probabilities[intent_index]), 4),
        "risk": {
            "level": risk,
            "confidence": round(float(risk_probabilities[risk_index]), 4),
            "probabilities": {
                str(label): round(float(probability), 4)
                for label, probability in zip(
                    risk_model.classes_, risk_probabilities
                )
            },
        },
        "namedEntityTypes": entity_types,
        "classifierDatasetVersion": bundle["dataset_version"],
        "emotions": emotions,
    }


@app.post("/rerank")
def rerank(request: RerankRequest):
    try:
        tokenizer, model = _get_reranker()
        pairs = [(request.query, candidate.text) for candidate in request.candidates]
        encoded = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
        if logits.shape[-1] == 1:
            scores = torch.sigmoid(logits.squeeze(-1))
        else:
            scores = torch.softmax(logits, dim=-1)[:, -1]
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="The local cross-encoder reranker is unavailable.",
        ) from error

    ranked = sorted(
        (
            {"id": candidate.id, "score": float(score)}
            for candidate, score in zip(request.candidates, scores.tolist())
        ),
        key=lambda item: item["score"],
        reverse=True,
    )
    return {"results": ranked}
