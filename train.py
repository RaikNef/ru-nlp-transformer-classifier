#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Russian Multi-Class Text Classification with Transformers (Full FT vs LoRA PEFT) & ONNX INT8 Quantization.
Dataset: data-silence/rus_news_classifier (57 530 train / 14 383 test real Russian news across 11 classes).
Model: cointegrated/rubert-tiny2 (PyTorch + Hugging Face Transformers + PEFT LoRA + AMP fp16 on GPU).
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 192
NUM_CLASSES = 11
CLASS_NAMES = [
    "climate", "conflicts", "culture", "economy", "gloss",
    "health", "politics", "science", "society", "sports", "travel",
]


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_dir() -> Path:
    candidates = [
        PROJECT_DIR / "data" / "rus-news-classifier",
        PROJECT_DIR.parents[2] / "data" / "rus-news-classifier",
        Path(r"d:\Work\resume\data\rus-news-classifier"),
    ]
    for p in candidates:
        if (p / "train.parquet").exists() and (p / "test.parquet").exists():
            return p.resolve()
    raise FileNotFoundError("Could not find rus-news-classifier parquet files.")


class PreTokenizedDataset(Dataset):
    def __init__(self, input_ids: np.ndarray, attention_mask: np.ndarray, labels: np.ndarray):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.input_ids[idx], dtype=torch.long),
            torch.tensor(self.attention_mask[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def batch_tokenize(tokenizer, texts: list[str], max_len: int = MAX_LEN, chunk_size: int = 4096):
    ids_list, mask_list = [], []
    for i in range(0, len(texts), chunk_size):
        enc = tokenizer(
            texts[i : i + chunk_size],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="np",
        )
        ids_list.append(enc["input_ids"].astype(np.int32))
        mask_list.append(enc["attention_mask"].astype(np.int8))
    return np.concatenate(ids_list, axis=0), np.concatenate(mask_list, axis=0)


@torch.no_grad()
def evaluate_torch(model, loader, device) -> tuple[float, float, np.ndarray]:
    model.eval()
    preds_all, labels_all = [], []
    for ids, mask, y in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        labels_all.append(y.numpy())
    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(labels_all)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    acc = float(accuracy_score(y_true, y_pred))
    return macro_f1, acc, y_pred


def train_transformer(
    train_loader,
    val_loader,
    device,
    use_lora: bool,
    epochs: int,
    lr: float,
):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES)
    if use_lora:
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, lora_cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_steps = epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.08 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y in train_loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = model(input_ids=ids, attention_mask=mask, labels=y)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        val_f1, val_acc, _ = evaluate_torch(model, val_loader, device)
        avg_loss = total_loss / max(len(train_loader), 1)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_f1, 4), "val_acc": round(val_acc, 4)})
        tag = "LoRA" if use_lora else "FullFT"
        print(f"      [{tag}] epoch {ep}/{epochs}: loss={avg_loss:.4f}, val_macro_f1={val_f1:.4f}, val_acc={val_acc:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "train_sec": round(train_sec, 1),
        "history": history,
    }


def export_and_benchmark_onnx(model, tokenizer, test_ids: np.ndarray, test_mask: np.ndarray, y_test: np.ndarray):
    """Export fine-tuned model to ONNX FP32, quantize dynamically to INT8, and benchmark CPU latency & accuracy."""
    model_cpu = model.to("cpu").eval()
    onnx_fp32_path = ARTIFACTS_DIR / "rubert_tiny2_fp32.onnx"
    onnx_int8_path = ARTIFACTS_DIR / "rubert_tiny2_int8.onnx"
    tokenizer.save_pretrained(str(ARTIFACTS_DIR / "tokenizer"))

    dummy_ids = torch.ones((1, MAX_LEN), dtype=torch.long)
    dummy_mask = torch.ones((1, MAX_LEN), dtype=torch.long)

    class LogitsWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = LogitsWrapper(model_cpu).eval()
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(onnx_fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
    )

    # Evaluate ONNX FP32 and INT8 on the full test split (batch=128)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.enable_cpu_mem_arena = False
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def eval_ort(path: Path):
        sess = ort.InferenceSession(str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        preds = []
        bs = 16
        for i in range(0, len(y_test), bs):
            inp = {
                "input_ids": test_ids[i : i + bs].astype(np.int64),
                "attention_mask": test_mask[i : i + bs].astype(np.int64),
            }
            logits = sess.run(["logits"], inp)[0]
            preds.append(logits.argmax(axis=-1))
        y_pred = np.concatenate(preds)
        return sess, float(f1_score(y_test, y_pred, average="macro")), float(accuracy_score(y_test, y_pred))

    def bench_ort(sess):
        for _ in range(20):
            _ = sess.run(["logits"], sample_ort)
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = sess.run(["logits"], sample_ort)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return ts

    # Single-request CPU latency benchmark (batch=1, seq_len=192, 200 runs after 20 warmup)
    torch.set_num_threads(4)
    sample_ids_t = torch.tensor(test_ids[:1], dtype=torch.long)
    sample_mask_t = torch.tensor(test_mask[:1], dtype=torch.long)
    sample_ort = {"input_ids": test_ids[:1].astype(np.int64), "attention_mask": test_mask[:1].astype(np.int64)}

    with torch.no_grad():
        for _ in range(20):
            _ = wrapper(sample_ids_t, sample_mask_t)
        pt_times = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = wrapper(sample_ids_t, sample_mask_t)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    pt_size_mb = sum(p.numel() * p.element_size() for p in model_cpu.parameters()) / (1024 * 1024)
    del wrapper, model_cpu
    gc.collect()

    sess_fp32, f1_fp32, acc_fp32 = eval_ort(onnx_fp32_path)
    ort_fp32_times = bench_ort(sess_fp32)
    del sess_fp32
    gc.collect()

    sess_int8, f1_int8, acc_int8 = eval_ort(onnx_int8_path)
    ort_int8_times = bench_ort(sess_int8)
    del sess_int8
    gc.collect()

    fp32_size_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    int8_size_mb = onnx_int8_path.stat().st_size / (1024 * 1024)

    return {
        "pytorch_fp32_cpu": {
            "p50_ms": round(float(np.percentile(pt_times, 50)), 2),
            "p95_ms": round(float(np.percentile(pt_times, 95)), 2),
            "qps": round(1000.0 / float(np.mean(pt_times)), 1),
            "size_mb": round(pt_size_mb, 1),
        },
        "onnx_fp32_cpu": {
            "macro_f1": round(f1_fp32, 4),
            "accuracy": round(acc_fp32, 4),
            "p50_ms": round(float(np.percentile(ort_fp32_times, 50)), 2),
            "p95_ms": round(float(np.percentile(ort_fp32_times, 95)), 2),
            "qps": round(1000.0 / float(np.mean(ort_fp32_times)), 1),
            "size_mb": round(fp32_size_mb, 1),
        },
        "onnx_int8_cpu": {
            "macro_f1": round(f1_int8, 4),
            "accuracy": round(acc_int8, 4),
            "p50_ms": round(float(np.percentile(ort_int8_times, 50)), 2),
            "p95_ms": round(float(np.percentile(ort_int8_times, 95)), 2),
            "qps": round(1000.0 / float(np.mean(ort_int8_times)), 1),
            "size_mb": round(int8_size_mb, 1),
        },
        "speedup_int8_vs_pytorch": round(float(np.percentile(pt_times, 50)) / float(np.percentile(ort_int8_times, 50)), 2),
        "speedup_fp32_vs_pytorch": round(float(np.percentile(pt_times, 50)) / float(np.percentile(ort_fp32_times, 50)), 2),
        "size_reduction_pct": round((1.0 - int8_size_mb / fp32_size_mb) * 100.0, 1),
    }


def plot_results(metrics: dict, y_test: np.ndarray, y_pred_full: np.ndarray, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Macro-F1 & Accuracy across models
    ax = axes[0]
    labels = ["TF-IDF +\nLogReg", "RuBERT-tiny2\n(LoRA)", "RuBERT-tiny2\n(Full FT)", "ONNX INT8\n(Quantized)"]
    f1s = [
        metrics["models"]["tfidf_logreg"]["macro_f1"],
        metrics["models"]["rubert_lora"]["macro_f1"],
        metrics["models"]["rubert_full_ft"]["macro_f1"],
        metrics["onnx_benchmark"]["onnx_int8_cpu"]["macro_f1"],
    ]
    accs = [
        metrics["models"]["tfidf_logreg"]["accuracy"],
        metrics["models"]["rubert_lora"]["accuracy"],
        metrics["models"]["rubert_full_ft"]["accuracy"],
        metrics["onnx_benchmark"]["onnx_int8_cpu"]["accuracy"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1s, w, label="Macro-F1", color="#1f4e79")
    b2 = ax.bar(x + w / 2, accs, w, label="Accuracy", color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.75, 0.96)
    ax.set_title("Качество на тесте (N = 14 383, 11 классов)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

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
    ax.set_ylim(0, max(p50s) * 1.32)
    ax2.set_ylim(0, max(sizes) * 1.32)
    ax.set_title("Ускорение и сжатие инференса на CPU", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f} мс", ha="center", va="bottom", fontsize=8)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f} МБ", ha="center", va="bottom", fontsize=8, color="#b45309")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8, loc="upper right")

    # Panel 3: Per-class F1 for best model
    ax = axes[2]
    rep = classification_report(y_test, y_pred_full, target_names=CLASS_NAMES, output_dict=True)
    cf1 = [rep[c]["f1-score"] for c in CLASS_NAMES]
    order = np.argsort(cf1)
    ax.barh([CLASS_NAMES[i] for i in order], [cf1[i] for i in order], color="#2b6cb0")
    ax.set_xlim(0.65, 1.0)
    ax.set_xlabel("F1-score")
    ax.set_title("F1 по 11 классам (RuBERT-tiny2 LoRA)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.65, 1.03)
    ax.grid(axis="x", alpha=0.3)
    for idx, i in enumerate(order):
        ax.text(cf1[i] + 0.005, idx, f"{cf1[i]:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/6] Loading rus_news_classifier dataset (device={device}) ...")
    data_dir = resolve_data_dir()
    train_full = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    train_texts_all = train_full["news"].fillna("").astype(str).tolist()
    train_labels_all = train_full["labels"].to_numpy(dtype=np.int64)
    test_texts = test_df["news"].fillna("").astype(str).tolist()
    y_test = test_df["labels"].to_numpy(dtype=np.int64)

    tr_idx, val_idx = train_test_split(
        np.arange(len(train_labels_all)),
        test_size=0.10,
        stratify=train_labels_all,
        random_state=42,
    )
    tr_texts = [train_texts_all[i] for i in tr_idx]
    y_tr = train_labels_all[tr_idx]
    val_texts = [train_texts_all[i] for i in val_idx]
    y_val = train_labels_all[val_idx]

    # Step 2: Strong TF-IDF + LogisticRegression baseline
    print("[2/6] Training TF-IDF + LogisticRegression baseline ...")
    t0 = time.perf_counter()
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)),
            ("clf", LogisticRegression(C=3.0, max_iter=500, random_state=42)),
        ]
    )
    tfidf_pipe.fit(tr_texts, y_tr)
    y_pred_tfidf = tfidf_pipe.predict(test_texts)
    tfidf_f1 = float(f1_score(y_test, y_pred_tfidf, average="macro"))
    tfidf_acc = float(accuracy_score(y_test, y_pred_tfidf))
    tfidf_sec = time.perf_counter() - t0
    print(f"      TF-IDF baseline: macro_f1={tfidf_f1:.4f}, acc={tfidf_acc:.4f} ({tfidf_sec:.1f}s)")
    del tfidf_pipe, y_pred_tfidf
    gc.collect()

    # Step 3: Tokenize once for both LoRA and Full Fine-Tuning
    print(f"[3/6] Tokenizing with {MODEL_NAME} (max_len={MAX_LEN}) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_ids, tr_mask = batch_tokenize(tokenizer, tr_texts, MAX_LEN)
    val_ids, val_mask = batch_tokenize(tokenizer, val_texts, MAX_LEN)
    test_ids, test_mask = batch_tokenize(tokenizer, test_texts, MAX_LEN)

    train_loader = DataLoader(PreTokenizedDataset(tr_ids, tr_mask, y_tr), batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(PreTokenizedDataset(val_ids, val_mask, y_val), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(PreTokenizedDataset(test_ids, test_mask, y_test), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    # Step 4: LoRA PEFT fine-tuning
    print("[4/6] Fine-tuning RuBERT-tiny2 with LoRA (PEFT, AMP fp16) ...")
    lora_model, lora_meta = train_transformer(
        train_loader, val_loader, device, use_lora=True, epochs=4, lr=8e-4
    )
    lora_f1, lora_acc, y_pred_lora = evaluate_torch(lora_model, test_loader, device)
    print(f"      LoRA test: macro_f1={lora_f1:.4f}, acc={lora_acc:.4f} (trainable={lora_meta['trainable_pct']}%)")
    lora_merged_cpu = lora_model.merge_and_unload().to("cpu")
    del lora_model
    torch.cuda.empty_cache()

    # Step 5: Full Fine-Tuning
    print("[5/6] Full Fine-Tuning RuBERT-tiny2 (PyTorch + AMP fp16) ...")
    full_model, full_meta = train_transformer(
        train_loader, val_loader, device, use_lora=False, epochs=4, lr=6e-5
    )
    full_f1, full_acc, y_pred_full = evaluate_torch(full_model, test_loader, device)
    print(f"      Full FT test: macro_f1={full_f1:.4f}, acc={full_acc:.4f}")

    # Select winner on validation Macro-F1 for ONNX export
    best_val_lora = max(h["val_macro_f1"] for h in lora_meta["history"])
    best_val_full = max(h["val_macro_f1"] for h in full_meta["history"])
    if best_val_lora >= best_val_full:
        export_tag = "rubert_lora_merged"
        export_model = lora_merged_cpu
        export_ref_f1 = lora_f1
        y_pred_best = y_pred_lora
        del full_model
    else:
        export_tag = "rubert_full_ft"
        export_model = full_model.to("cpu")
        export_ref_f1 = full_f1
        y_pred_best = y_pred_full
        del lora_merged_cpu
    torch.cuda.empty_cache()
    gc.collect()

    # Free training tensors & loaders before ONNX export/eval to keep RAM footprint small
    del train_loader, val_loader, test_loader, tr_ids, tr_mask, val_ids, val_mask
    del train_full, tr_texts, val_texts, train_texts_all
    torch.cuda.empty_cache()
    gc.collect()

    # Step 6: ONNX FP32 + INT8 Quantization & CPU latency benchmark
    print(f"[6/6] Exporting winner ({export_tag}) to ONNX FP32 + Dynamic INT8 & benchmarking CPU latency ...")
    onnx_bench = export_and_benchmark_onnx(export_model, tokenizer, test_ids, test_mask, y_test)
    onnx_bench["exported_variant"] = export_tag

    # Save class map for FastAPI service
    with open(ARTIFACTS_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({str(i): c for i, c in enumerate(CLASS_NAMES)}, f, ensure_ascii=False, indent=2)

    metrics = {
        "dataset": "data-silence/rus_news_classifier (11 Russian news classes)",
        "backbone": MODEL_NAME,
        "max_len": MAX_LEN,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "splits": {"train": int(len(y_tr)), "val": int(len(y_val)), "test": int(len(y_test))},
        "models": {
            "tfidf_logreg": {
                "macro_f1": round(tfidf_f1, 4),
                "accuracy": round(tfidf_acc, 4),
                "train_sec": round(tfidf_sec, 1),
            },
            "rubert_lora": {
                "macro_f1": round(lora_f1, 4),
                "accuracy": round(lora_acc, 4),
                **lora_meta,
            },
            "rubert_full_ft": {
                "macro_f1": round(full_f1, 4),
                "accuracy": round(full_acc, 4),
                **full_meta,
            },
        },
        "improvements": {
            "best_model": export_tag,
            "best_macro_f1_gain_vs_tfidf_pp": round((export_ref_f1 - tfidf_f1) * 100.0, 2),
            "full_ft_macro_f1_gain_vs_tfidf_pp": round((full_f1 - tfidf_f1) * 100.0, 2),
            "lora_macro_f1_gain_vs_tfidf_pp": round((lora_f1 - tfidf_f1) * 100.0, 2),
            "int8_f1_delta_vs_fp32_pp": round((onnx_bench["onnx_int8_cpu"]["macro_f1"] - export_ref_f1) * 100.0, 2),
        },
        "onnx_benchmark": onnx_bench,
    }

    with open(PROJECT_DIR / "nlp_transformer_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot_results(metrics, y_test, y_pred_best, PROJECT_DIR / "nlp_transformer_results.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
