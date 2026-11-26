# Классификация русскоязычных новостей на RuBERT + LoRA и ONNX INT8

11-классовая классификация текстов на корпусе `data-silence/rus_news_classifier` (71 913 новостей): сравнение `TF-IDF + LogReg`, Full Fine-Tuning и `LoRA` для `cointegrated/rubert-tiny2`, квантование в `ONNX Runtime INT8` и REST API на `FastAPI`.

![Результаты классификации и бенчмарк ONNX](nlp_transformer_results.png)

## Что сделано

* Сплиты: `train = 51 777`, `val = 5 753`, официальный `test = 14 383`, длина последовательности `max_len = 192`.
* Сравнил три подхода (`train.py`, PyTorch + `AMP fp16` на RTX 4060):
  * `TF-IDF` (80 000 1–2-грамм, `sublinear_tf=True`) + `LogisticRegression`.
  * `RuBERT-tiny2` Full Fine-Tuning (100% весов, 4 эпохи, `lr = 6e-5`).
  * `RuBERT-tiny2 + LoRA` (`peft`, `r = 16`, `alpha = 32` на `query/key/value/dense` + классификатор; **0.75%** обучаемых параметров при замороженных эмбеддингах, 4 эпохи).
* Лучшую по валидации модель (`LoRA`) объединил через `merge_and_unload()`, экспортировал в `ONNX FP32`, квантовал в `Dynamic INT8` и обернул в `FastAPI` (`/health`, `/classify`, `Pydantic v2`, `Dockerfile`, `pytest`).

## Результаты (test `N = 14 383`)

| Модель | Обуч. весов | Macro-F1 | Accuracy | ΔMacro-F1 к TF-IDF |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + LogisticRegression | — | 0.8629 | 0.8601 | — |
| RuBERT-tiny2 (Full FT) | 100.0% | 0.8755 | 0.8771 | +1.26 п.п. |
| RuBERT-tiny2 + LoRA (FP32) | **0.75%** | **0.8804** | **0.8833** | **+1.75 п.п.** |
| RuBERT-tiny2 + LoRA (ONNX INT8) | **0.75%** | **0.8802** | **0.8829** | **+1.73 п.п.** |

`LoRA` обошла Full Fine-Tuning на **+0.49 п.п.** по `Macro-F1`, меньше переобучаясь на 3–4 эпохах.

**In-process CPU-инференс (`batch = 1`, `seq_len = 192`, 4 потока):**

| Runtime | Macro-F1 | p50 | p95 | QPS | Ускорение | Размер |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 0.8804 | 14.15 мс | 15.56 мс | 71.1 | 1.00× | 111.4 МБ |
| ONNX Runtime FP32 | 0.8804 | 8.35 мс | 8.76 мс | 123.9 | 1.69× | 111.5 МБ |
| ONNX Runtime INT8 | **0.8802** | **6.01 мс** | **6.39 мс** | **169.3** | **2.35×** | **28.0 МБ (-74.9%)** |

Квантование `INT8` сжало модель в 4 раза и ускорило CPU-инференс в **2.35 раза** при потере `Macro-F1` всего `-0.02 п.п.`.

## Запуск

Файлы: `train.py`, `benchmark_onnx.py`, `app/main.py`, `tests/test_service.py`, `Dockerfile`, `nlp_transformer_metrics.json`.

```bash
pip install -r requirements.txt
python train.py
python benchmark_onnx.py
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
