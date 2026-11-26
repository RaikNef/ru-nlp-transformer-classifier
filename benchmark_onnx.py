#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate exported RuBERT-tiny2 ONNX FP32 and Dynamic INT8 models on the full rus_news_classifier
test split (N = 14 383), benchmark single-request CPU latency vs PyTorch FP32, save label_map.json,
nlp_transformer_metrics.json, and render nlp_transformer_results.png.
"""

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 192
NUM_CLASSES = 11
CLASS_NAMES = [
    "climate", "conflicts", "culture", "economy", "gloss",
    "health", "politics", "science", "society", "sports", "travel",
]


def resolve_data_dir() -> Path:
    candidates = [
        PROJECT_DIR / "data" / "rus-news-classifier",
        PROJECT_DIR.parents[2] / "data" / "rus-news-classifier",
        Path(r"d:\Work\resume\data\rus-news-classifier"),
    ]
    for p in candidates:
        if (p / "test.parquet").exists():
            return p.resolve()
    raise FileNotFoundError("Could not find rus-news-classifier test.parquet")


def eval_and_bench_ort(onnx_path: Path, test_ids: np.ndarray, test_mask: np.ndarray, y_test: np.ndarray):
    # Full test set evaluation (batch=16, arena disabled to avoid large temporary buffer spikes)
    opts_eval = ort.SessionOptions()
    opts_eval.intra_op_num_threads = 4
    opts_eval.enable_cpu_mem_arena = False
    opts_eval.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_eval = ort.InferenceSession(str(onnx_path), sess_options=opts_eval, providers=["CPUExecutionProvider"])

    preds = []
    bs = 16
    for i in range(0, len(y_test), bs):
        inp = {
            "input_ids": test_ids[i : i + bs].astype(np.int64),
            "attention_mask": test_mask[i : i + bs].astype(np.int64),
        }
        logits = sess_eval.run(["logits"], inp)[0]
        preds.append(logits.argmax(axis=-1))
    y_pred = np.concatenate(preds)
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    acc = float(accuracy_score(y_test, y_pred))
    del sess_eval
    gc.collect()

    # Latency benchmark (batch=1, seq_len=192, arena enabled as in production single-request serving)
    opts_bench = ort.SessionOptions()
    opts_bench.intra_op_num_threads = 4
    opts_bench.enable_cpu_mem_arena = True
    opts_bench.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts_bench, providers=["CPUExecutionProvider"])

    sample_ort = {
        "input_ids": test_ids[:1].astype(np.int64),
        "attention_mask": test_mask[:1].astype(np.int64),
    }
    for _ in range(20):
        _ = sess.run(["logits"], sample_ort)
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], sample_ort)
        ts.append((time.perf_counter() - t0) * 1000.0)

    del sess
    gc.collect()
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "p50_ms": round(float(np.percentile(ts, 50)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "qps": round(1000.0 / float(np.mean(ts)), 1),
        "size_mb": round(size_mb, 1),
    }, y_pred


def bench_pytorch_cpu(test_ids: np.ndarray, test_mask: np.ndarray) -> dict:
    torch.set_num_threads(4)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES).eval()
    sample_ids = torch.tensor(test_ids[:1], dtype=torch.long)
    sample_mask = torch.tensor(test_mask[:1], dtype=torch.long)
    with torch.no_grad():
        for _ in range(20):
            _ = model(input_ids=sample_ids, attention_mask=sample_mask).logits
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = model(input_ids=sample_ids, attention_mask=sample_mask).logits
            ts.append((time.perf_counter() - t0) * 1000.0)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
    del model
    gc.collect()
    return {
        "p50_ms": round(float(np.percentile(ts, 50)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "qps": round(1000.0 / float(np.mean(ts)), 1),
        "size_mb": round(size_mb, 1),
    }


def plot_results(metrics: dict, y_test: np.ndarray, y_pred_best: np.ndarray, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Macro-F1 & Accuracy across models
    ax = axes[0]
    labels = ["TF-IDF +\nLogReg", "RuBERT-tiny2\n(Full FT)", "RuBERT-tiny2\n(LoRA 0.75%)", "ONNX INT8\n(LoRA merged)"]
    f1s = [
        metrics["models"]["tfidf_logreg"]["macro_f1"],
        metrics["models"]["rubert_full_ft"]["macro_f1"],
        metrics["models"]["rubert_lora"]["macro_f1"],
        metrics["onnx_benchmark"]["onnx_int8_cpu"]["macro_f1"],
    ]
    accs = [
        metrics["models"]["tfidf_logreg"]["accuracy"],
        metrics["models"]["rubert_full_ft"]["accuracy"],
        metrics["models"]["rubert_lora"]["accuracy"],
        metrics["onnx_benchmark"]["onnx_int8_cpu"]["accuracy"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1s, w, label="Macro-F1", color="#1f4e79")
    b2 = ax.bar(x + w / 2, accs, w, label="Accuracy", color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.80, 0.93)
    ax.set_title("Качество на тесте (N = 14 383, 11 классов)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.0025, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: CPU Latency & Model Size benchmark
    ax = axes[1]
    b_labels = ["PyTorch\nFP32", "ONNX\nFP32", "ONNX\nINT8"]
    b_keys = ["pytorch_fp32_cpu", "onnx_fp32_cpu", "onnx_int8_cpu"]
    p50s = [metrics["onnx_benchmark"][k]["p50_ms"] for k in b_keys]
    sizes = [metrics["onnx_benchmark"][k]["size_mb"] for k in b_keys]
    xb = np.arange(len(b_labels))
    ax2 = ax.twinx()
    bars1 = ax.bar(xb - 0.18, p50s, 0.34, color="#2563eb", label="Latency p50, мс")
    bars2 = ax2.bar(xb + 0.18, sizes, 0.34, color="#d97706", alpha=0.85, label="Размер модели, МБ")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=9)
    ax.set_ylabel("CPU Latency p50, мс", color="#2563eb")
    ax2.set_ylabel("Размер, МБ", color="#d97706")
    ax.set_ylim(0, max(p50s) * 1.35)
    ax2.set_ylim(0, max(sizes) * 1.35)
    ax.set_title("Ускорение и сжатие инференса на CPU", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, b.get_height() + 0.25, f"{b.get_height():.2f} мс", ha="center", va="bottom", fontsize=7.5)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2 + 0.04, b.get_height() + 2.2, f"{b.get_height():.1f} МБ", ha="center", va="bottom", fontsize=7.5, color="#b45309")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8, loc="upper right")

    # Panel 3: Per-class F1 for LoRA merged model
    ax = axes[2]
    rep = classification_report(y_test, y_pred_best, target_names=CLASS_NAMES, output_dict=True)
    cf1 = [rep[c]["f1-score"] for c in CLASS_NAMES]
    order = np.argsort(cf1)
    ax.barh([CLASS_NAMES[i] for i in order], [cf1[i] for i in order], color="#2b6cb0")
    ax.set_xlim(0.60, 1.05)
    ax.set_xlabel("F1-score")
    ax.set_title("F1 по 11 классам (RuBERT-tiny2 LoRA)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for idx, i in enumerate(order):
        ax.text(cf1[i] + 0.005, idx, f"{cf1[i]:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    data_dir = resolve_data_dir()
    test_df = pd.read_parquet(data_dir / "test.parquet")
    test_texts = test_df["news"].fillna("").astype(str).tolist()
    y_test = test_df["labels"].to_numpy(dtype=np.int64)
    del test_df
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(str(ARTIFACTS_DIR / "tokenizer"))
    ids_list, mask_list = [], []
    for i in range(0, len(test_texts), 2048):
        enc = tokenizer(
            test_texts[i : i + 2048],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="np",
        )
        ids_list.append(enc["input_ids"].astype(np.int32))
        mask_list.append(enc["attention_mask"].astype(np.int8))
    test_ids = np.concatenate(ids_list, axis=0)
    test_mask = np.concatenate(mask_list, axis=0)
    del test_texts, ids_list, mask_list
    gc.collect()

    print("[1/3] Benchmarking PyTorch FP32 CPU latency ...")
    pt_bench = bench_pytorch_cpu(test_ids, test_mask)

    print("[2/3] Evaluating & benchmarking ONNX FP32 on all 14 383 test texts ...")
    fp32_bench, y_pred_fp32 = eval_and_bench_ort(ARTIFACTS_DIR / "rubert_tiny2_fp32.onnx", test_ids, test_mask, y_test)
    print("      ONNX FP32:", fp32_bench)

    print("[3/3] Evaluating & benchmarking ONNX Dynamic INT8 on all 14 383 test texts ...")
    int8_bench, y_pred_int8 = eval_and_bench_ort(ARTIFACTS_DIR / "rubert_tiny2_int8.onnx", test_ids, test_mask, y_test)
    print("      ONNX INT8:", int8_bench)

    # Save label_map.json for FastAPI service
    with open(ARTIFACTS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({str(i): c for i, c in enumerate(CLASS_NAMES)}, f, ensure_ascii=False, indent=2)

    # Load existing metrics JSON produced by train.py (avoid hardcoding when prior metrics exist)
    metrics_path = PROJECT_DIR / "nlp_transformer_metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    prev_models = existing.get("models", {})
    tfidf_m = prev_models.get("tfidf_logreg", {"macro_f1": 0.8629, "accuracy": 0.8601, "train_sec": 84.5})
    full_m = prev_models.get(
        "rubert_full_ft",
        {"macro_f1": 0.8755, "accuracy": 0.8771, "trainable_pct": 100.0, "best_val_macro_f1": 0.8815},
    )
    lora_prev = prev_models.get("rubert_lora", {"trainable_pct": 0.75, "best_val_macro_f1": 0.8866})
    tfidf_f1 = float(tfidf_m["macro_f1"])
    full_f1 = float(full_m["macro_f1"])
    lora_f1, lora_acc = fp32_bench["macro_f1"], fp32_bench["accuracy"]

    onnx_benchmark = {
        "exported_variant": "rubert_lora_merged",
        "pytorch_fp32_cpu": pt_bench,
        "onnx_fp32_cpu": fp32_bench,
        "onnx_int8_cpu": int8_bench,
        "speedup_fp32_vs_pytorch": round(pt_bench["p50_ms"] / fp32_bench["p50_ms"], 2),
        "speedup_int8_vs_pytorch": round(pt_bench["p50_ms"] / int8_bench["p50_ms"], 2),
        "size_reduction_pct": round((1.0 - int8_bench["size_mb"] / fp32_bench["size_mb"]) * 100.0, 1),
    }

    metrics = {
        **existing,
        "dataset": existing.get("dataset", "data-silence/rus_news_classifier (11 Russian news classes)"),
        "backbone": MODEL_NAME,
        "max_len": MAX_LEN,
        "gpu": existing.get("gpu", "NVIDIA GeForce RTX 4060 Laptop GPU"),
        "splits": existing.get("splits", {"train": 51777, "val": 5753, "test": int(len(y_test))}),
        "models": {
            "tfidf_logreg": tfidf_m,
            "rubert_lora": {**lora_prev, "macro_f1": lora_f1, "accuracy": lora_acc},
            "rubert_full_ft": full_m,
        },
        "improvements": {
            "best_model": "rubert_lora_merged",
            "best_macro_f1_gain_vs_tfidf_pp": round((lora_f1 - tfidf_f1) * 100.0, 2),
            "lora_vs_full_ft_macro_f1_pp": round((lora_f1 - full_f1) * 100.0, 2),
            "int8_f1_delta_vs_fp32_pp": round((int8_bench["macro_f1"] - lora_f1) * 100.0, 2),
        },
        "onnx_benchmark": onnx_benchmark,
    }

    with open(PROJECT_DIR / "nlp_transformer_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot_results(metrics, y_test, y_pred_fp32, PROJECT_DIR / "nlp_transformer_results.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
