# Predictive Multitask Learning for Streaming Code-Switching

This project predicts code-switch events on [SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).
At token *t*, a causal multilingual transformer sees only the prefix *x₁…xₜ* and makes two predictions:
- whether *xₜ₊₁* switches language;
- if it does, how long the new-language segment will be: Small (1–2 words), Medium (3–6), or Large (7+).

The study covers five language pairs: zh-en, hi-en, ar-en, ja-en, and ru-en. Results for Project Update 1 are in
`reports/update1_results.md`.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
hf auth login   # the dataset is gated
hf download Shelton1013/SwitchLingua_text --repo-type dataset \
  --include "Chinese_eng.csv" "Hindi_eng.csv" "Arabic_eng.csv" "Japanese_eng.csv" "Russian_eng.csv" --local-dir data
```

## Run

```bash
.venv/bin/python scripts/build_dataset.py      # data/processed/*.jsonl, results/data_stats.json
.venv/bin/python scripts/run_baselines.py      # results/baselines.json
.venv/bin/python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base
.venv/bin/python scripts/train.py --backbone FacebookAI/xlm-roberta-base --train-per-pair 4000 --epochs 1 --tag xlmr-causal-prelim
.venv/bin/python -m pytest -q                  # label tests and causal-leakage tests
```

## Layout

| Path | Contents |
|---|---|
| `src/cswitch/data.py` | Loading, script-based LID, word segmentation, label generation |
| `src/cswitch/streaming.py` | Sub-word alignment, dataset and batching, streaming windows |
| `src/cswitch/model.py` | Causal backbone with switch and duration heads, multitask loss |
| `src/cswitch/metrics.py` | Anticipatory F1, duration accuracy, σ_universality |
| `scripts/` | Entry points for dataset building, baselines, and training |
| `tests/` | Unit tests |
| `results/` | Metrics, label statistics, and loss logs |
| `reports/` | Update reports |
