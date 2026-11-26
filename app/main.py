#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI inference service backed by INT8-quantized ONNX Runtime RuBERT-tiny2 classifier."""

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MAX_LEN = 192


class TextRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=8000)


class ClassificationResponse(BaseModel):
    label: str
    confidence: float
    top3: Dict[str, float]
    latency_ms: float


class OnnxTextClassifier:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.tokenizer = AutoTokenizer.from_pretrained(str(artifacts_dir / "tokenizer"))
        self.label_map = json.loads((artifacts_dir / "label_map.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(artifacts_dir / "rubert_tiny2_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, text: str) -> tuple[str, float, Dict[str, float]]:
        enc = self.tokenizer(
            [text],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="np",
        )
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        top_idx = np.argsort(-probs)[:3]
        top3 = {self.label_map[str(int(i))]: round(float(probs[i]), 4) for i in top_idx}
        best_i = int(top_idx[0])
        return self.label_map[str(best_i)], round(float(probs[best_i]), 4), top3


app = FastAPI(title="RuBERT-tiny2 ONNX INT8 Classifier", version="1.0.0")
_clf = None


def get_clf() -> OnnxTextClassifier:
    global _clf
    if _clf is None:
        _clf = OnnxTextClassifier()
    return _clf


@app.get("/health")
def health():
    c = get_clf()
    return {"status": "ok", "classes": len(c.label_map), "runtime": "onnxruntime-int8"}


@app.post("/classify", response_model=ClassificationResponse)
def classify(req: TextRequest):
    t0 = time.perf_counter()
    label, conf, top3 = get_clf().predict(req.text)
    ms = (time.perf_counter() - t0) * 1000.0
    return ClassificationResponse(label=label, confidence=conf, top3=top3, latency_ms=round(ms, 2))
