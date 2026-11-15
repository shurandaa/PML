# Predictive Multitask Learning for Streaming Code-Switching

This project predicts code-switch events on [SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).
At token *t*, a causal multilingual transformer sees only the prefix *x₁…xₜ* and makes two predictions:
- whether *xₜ₊₁* switches language;
- if it does, how long the new-language segment will be: Small (1–2 words), Medium (3–6), or Large (7+).

The study covers five language pairs: zh-en, hi-en, ar-en, ja-en, and ru-en. Results for Project Update 1 are in
`reports/update1_results.md`. Update 2 results are written to `results/update2/`.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
hf auth login   # the dataset is gated
hf download Shelton1013/SwitchLingua_text \
  Chinese_eng.csv Hindi_eng.csv Arabic_eng.csv Japanese_eng.csv Russian_eng.csv --repo-type dataset --local-dir data
.venv/bin/python scripts/build_dataset.py      # data/processed/*.jsonl, results/data_stats.json
.venv/bin/python -m pytest -q                  # labels, alignment, thresholds, causal leakage
```

## Update 2: full-data comparison of causal-masked encoders and native decoders

| Name | Backbone | Paradigm | Seeds |
|---|---|---|---|
| `xlmr` | `FacebookAI/xlm-roberta-base` | bidirectional encoder + causal mask | 13, 14, 15 |
| `mbert` | `google-bert/bert-base-multilingual-cased` | bidirectional encoder + causal mask | 13, 14, 15 |
| `qwen` | `Qwen/Qwen2.5-0.5B` | natively causal decoder LM | 13, 14, 15 |
| `bloom` | `bigscience/bloom-560m` | natively causal decoder LM | 13, 14, 15 |

Every run trains on the full training split of all 5 pairs (80% of conversations) for 2 epochs. The best epoch is
picked on dev (10%), the switch threshold is tuned on dev, and test (10%) is scored once. Mixed precision is used
on CUDA. Every run keeps its weights (`model.pt`) and per-decision dev/test predictions with switch and duration
probabilities (`pred_dev.csv.gz`, `pred_test.csv.gz`), so later analysis never needs retraining. The experiment
grid lives in `scripts/run_experiments.py`.

```bash
python scripts/run_experiments.py --speed-test   # ~100 steps per backbone, prints minutes per epoch
python scripts/run_experiments.py                # all runs, spread over the available GPUs; rerun to resume
python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base,google-bert/bert-base-multilingual-cased,Qwen/Qwen2.5-0.5B,bigscience/bloom-560m
python scripts/aggregate.py                      # results/update2/summary.{json,md}
python scripts/error_analysis.py                 # results/update2/error_analysis.{json,md}
python scripts/make_figures.py                   # results/update2/figures/*.png|pdf
python scripts/stream_demo.py --run results/runs/update2/xlmr-s13 --lang zh --text "我今天好 busy，等下还要开个 meeting。"
```

**Running on RunPod (what we used).** One pod with 2× L40S (Secure Cloud), the official RunPod PyTorch 2.8 template
(`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), 30 GB container disk, 60 GB volume at `/workspace`.
Copy the repo to `/workspace/PML`, run `hf auth login`, then:

```bash
cd /workspace/PML && bash scripts/setup_pod.sh          # venv at /workspace/venv, data, tests (once)
export HF_HOME=/workspace/.cache/huggingface
/workspace/venv/bin/python scripts/run_experiments.py --speed-test     # check minutes per epoch first
nohup /workspace/venv/bin/python scripts/run_experiments.py > results/runs/runner.log 2>&1 &   # survives SSH drops
```

Measured on the L40S with bf16: 0.05–0.06 s/step for XLM-R and mBERT (about 6 min for 2 epochs) and about
0.12–0.17 s/step for Qwen and BLOOM (about 13 min). All 12 runs took about 2 hours of pod time.
The scoring, error analysis, figures and demo run on a laptop CPU from the saved predictions and weights.

**Fair comparison.** Each tokenizer drops a slightly different set of decision points during sub-word alignment
(several words inside one piece, truncation). `aggregate.py` scores every model and every baseline on the
*common* set: the test decisions kept by all four tokenizers.

**Interrupted runs.** `train.py` writes `ckpt.pt` every 30 minutes and after each epoch; `--resume` continues from
it. `run_experiments.py` always passes `--resume` and skips finished runs.

## Update 1 commands

```bash
.venv/bin/python scripts/run_baselines.py      # results/baselines.json
.venv/bin/python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base
.venv/bin/python scripts/train.py --backbone FacebookAI/xlm-roberta-base --train-per-pair 4000 --epochs 1 --tag xlmr-causal-prelim
```

## Layout

| Path | Contents |
|---|---|
| `src/cswitch/data.py` | Loading, script-based LID, word segmentation, label generation |
| `src/cswitch/streaming.py` | Sub-word alignment (cached per tokenizer), dataset and batching, streaming windows |
| `src/cswitch/model.py` | Causal backbone (masked encoder or native decoder) with switch and duration heads, multitask loss |
| `src/cswitch/metrics.py` | Anticipatory F1, exact dev threshold sweep, duration accuracy, σ_universality |
| `src/cswitch/baselines.py` | Current-token baselines B0–B3 and duration baselines D0–D1 |
| `src/cswitch/evaluation.py` | Per-decision prediction files, common decision set, per-pair scoring |
| `scripts/train.py` | One training run: mixed precision, best-epoch selection on dev, checkpoint/resume, test predictions |
| `scripts/run_experiments.py` | The Update-2 grid, balanced over GPUs |
| `scripts/aggregate.py` | Mean ± sd over seeds on the common set, baselines on the same set, paired bootstrap |
| `scripts/error_analysis.py` | Recall by cue/direction/burst length, data factors, top missed contexts |
| `scripts/make_figures.py` | Report and slide figures |
| `scripts/stream_demo.py` | Word-by-word streaming demo |
| `tests/` | Unit tests |
| `results/` | Metrics, label statistics, loss logs, predictions |
| `reports/` | Update reports |
