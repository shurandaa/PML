# Predictive Multitask Learning for Streaming Code-Switching

This project predicts code-switch events on [SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).
At token *t*, a causal multilingual transformer sees only the prefix *x₁…xₜ* and makes two predictions:
- whether *xₜ₊₁* switches language;
- if it does, how long the new-language segment will be: Small (1–2 words), Medium (3–6), or Large (7+).

Updates 1 and 2 cover five language pairs: zh-en, hi-en, ar-en, ja-en, and ru-en. Results for Project Update 1 are
in `reports/update1_results.md`. Update 2 results are written to `results/update2/`.

The final stage uses 12 pairs. Seven have their own script, so a word's language is read off Unicode: the five
above plus ko-en (Hangul) and yue-en (Cantonese, Han script; 1 conversation in 14 is kept so the file is the size of
the others). Five share the Latin script with English: es-en, fr-en, de-en, it-en, vi-en. Their words get a lexical
LID (`src/cswitch/latin_lid.py`: wordfreq frequencies, a Vietnamese syllable check, Viterbi with a switch prior).
On 50 hand-checked dev utterances per pair (`annotations/lid/`, of which `heldout/` was not seen while the rules
were written) its word accuracy is 0.997–1.000 with named entities left out (`python scripts/lid_check.py score`).
The gold labels were corrected by an LLM assistant from the decoder's output and should be spot-checked by a person.

| Pair | LID | Train utt. | Dev utt. | Test utt. | Decisions | Switch rate | Small / Medium / Large | Common test set |
|---|---|---|---|---|---|---|---|---|
| zh-en | script | 23,443 | 3,216 | 2,902 | 531,231 | 7.6% | 35 / 21 / 43% | 46,079 |
| hi-en | script | 8,585 | 1,113 | 1,056 | 177,318 | 16.7% | 58 / 22 / 19% | 17,216 |
| ar-en | script | 21,613 | 2,716 | 2,462 | 357,841 | 9.1% | 41 / 24 / 35% | 32,407 |
| ja-en | script | 22,314 | 2,889 | 2,674 | 620,507 | 6.3% | 34 / 15 / 51% | 47,577 |
| ru-en | script | 19,573 | 2,579 | 2,473 | 350,722 | 9.3% | 40 / 26 / 34% | 35,161 |
| ko-en | script | 20,395 | 2,599 | 2,384 | 346,782 | 10.6% | 40 / 22 / 38% | 32,178 |
| yue-en | script | 34,304 | 4,516 | 4,361 | 537,091 | 10.4% | 47 / 29 / 24% | 50,463 |
| es-en | lexical | 19,383 | 2,594 | 2,540 | 420,418 | 6.7% | 32 / 25 / 43% | 42,042 |
| fr-en | lexical | 18,984 | 2,242 | 2,330 | 398,185 | 6.7% | 34 / 22 / 44% | 39,334 |
| de-en | lexical | 15,501 | 2,125 | 1,953 | 311,303 | 6.9% | 34 / 22 / 44% | 31,184 |
| it-en | lexical | 19,294 | 2,418 | 2,453 | 404,179 | 6.4% | 31 / 23 / 46% | 40,273 |
| vi-en | lexical | 21,669 | 2,541 | 2,586 | 546,843 | 8.6% | 44 / 22 / 35% | 53,394 |
| Total | | 245,058 | 31,548 | 30,174 | 5,002,420 | 8.3% | | 467,308 |

The common test set is the decisions all four tokenizers keep (`results/baselines_common.json` scores the
baselines on it). The five Update-2 pairs keep exactly their Update-2 data, labels and common set.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
hf auth login   # the dataset is gated
hf download Shelton1013/SwitchLingua_text \
  Chinese_eng.csv Hindi_eng.csv Arabic_eng.csv Japanese_eng.csv Russian_eng.csv Korean_eng.csv Can_Eng.csv \
  Spanish_eng.csv French_eng.csv German_Eng.csv Italian_eng.csv Vietnamese_eng.csv --repo-type dataset --local-dir data
.venv/bin/python scripts/build_dataset.py      # data/processed/*.jsonl, results/data_stats.json
.venv/bin/python -m pytest -q                  # labels, alignment, thresholds, causal leakage
```

## Final stage: 12 pairs and the multitask ablation

Two grids in `scripts/run_experiments.py`, same training protocol as Update 2 (2 epochs, best epoch on dev,
thresholds tuned on dev, test scored once):

| Grid | Runs | What it answers |
|---|---|---|
| `final` | `xlmr`, `mbert`, `qwen`, `bloom` × seeds 13–15 on all 12 pairs → `results/runs/final/` | the paradigm comparison and σ_universality over 12 pairs |
| `ablation` | XLM-R × seeds 13–15 → `results/runs/ablation/`: `xlmr-swonly` (λ_dur = 0), `xlmr-duronly` (λ_sw = 0), `xlmr-dur0.5`, `xlmr-dur2`, `xlmr-uncert` (learned weights, Kendall et al. 2018) | does sharing the backbone between the two heads help, and how should the heads be weighted; λ = (1, 1) is `final/xlmr` |

A duration-only run picks its best epoch by dev duration accuracy, since its switch head is not trained. Learned
task weights are logged per step (`w_switch`, `w_duration` in `loss_log.csv`) and at the end (`task_weights_final`
in `results.json`). Ablation runs keep their predictions but not `model.pt`, to save pod disk.

On the pod (after `setup_pod.sh`, which now downloads and builds all 12 pairs):

```bash
/workspace/venv/bin/python scripts/run_experiments.py --speed-test                  # minutes per epoch on 12 pairs
/workspace/venv/bin/python scripts/run_experiments.py --grid final,ablation --dry-run
nohup /workspace/venv/bin/python scripts/run_experiments.py --grid final,ablation > results/runs/runner_final.log 2>&1 &
```

`scripts/pod_final.sh` does all of this in one go (disk and login checks, setup, speed test, both grids in the
background). On 2× L40S both grids took about 5 hours (0.07 s/step for XLM-R, 0.05 for mBERT, 0.13 for Qwen and
BLOOM). The 12 `final` checkpoints take about 18 GB of the volume; only `final/xlmr-s13/model.pt` was kept, for
the demo.

Scoring, error analysis and figures run on a laptop CPU from the saved predictions:

```bash
python scripts/aggregate.py --runs results/runs/final,results/runs/ablation --out results/final
python scripts/error_analysis.py --runs results/runs/final --out results/final
python scripts/make_figures.py --summary results/final --runs results/runs/final
```

Results (`results/final/summary.md`, common test set of 467,308 decisions, mean of 3 seeds):

| Model | Switch F1 | σ_universality | Duration acc. |
|---|---|---|---|
| B3 current-token identity | 0.664 | 0.089 | |
| XLM-R (causal mask) | 0.760 | 0.070 | 0.681 |
| mBERT (causal mask) | 0.760 | 0.069 | 0.679 |
| Qwen2.5-0.5B | 0.764 | 0.069 | 0.675 |
| BLOOM-560m | 0.765 | 0.066 | 0.675 |

The native decoders beat the causal-masked encoders by about 0.005 F1 (paired bootstrap CI excludes 0). In the
ablation, training the duration head alongside does not help switch prediction: switch-only reaches 0.767, and a
larger duration weight costs switch F1 (λ_dur = 2: 0.753). Learned uncertainty weights settle at about 5 : 1.4
for switch : duration and match the best of both heads.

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
python scripts/run_experiments.py --speed-test     # ~100 steps per backbone, prints minutes per epoch
python scripts/run_experiments.py --grid update2   # all runs (5 pairs), spread over the available GPUs; rerun to resume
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
nohup /workspace/venv/bin/python scripts/run_experiments.py --grid update2 > results/runs/runner.log 2>&1 &   # survives SSH drops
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
| `src/cswitch/latin_lid.py` | Word-level LID for the Latin-script pairs |
| `scripts/lid_check.py` | Draws LID annotation samples and scores the LID against them |
| `annotations/lid/` | Hand-checked LID samples for the Latin-script pairs (dev split) |
| `src/cswitch/streaming.py` | Sub-word alignment (cached per tokenizer), dataset and batching, streaming windows |
| `src/cswitch/model.py` | Causal backbone (masked encoder or native decoder) with switch and duration heads, multitask loss |
| `src/cswitch/metrics.py` | Anticipatory F1, exact dev threshold sweep, duration accuracy, σ_universality |
| `src/cswitch/baselines.py` | Current-token baselines B0–B3 and duration baselines D0–D1 |
| `src/cswitch/evaluation.py` | Per-decision prediction files, common decision set, per-pair scoring |
| `scripts/train.py` | One training run: mixed precision, best-epoch selection on dev, checkpoint/resume, test predictions |
| `scripts/run_experiments.py` | The Update-2, final and ablation grids, balanced over GPUs |
| `scripts/aggregate.py` | Mean ± sd over seeds on the common set, baselines on the same set, paired bootstrap |
| `scripts/error_analysis.py` | Recall by cue/direction/burst length, data factors, top missed contexts |
| `scripts/make_figures.py` | Report and slide figures |
| `scripts/stream_demo.py` | Word-by-word streaming demo |
| `tests/` | Unit tests |
| `results/` | Metrics, label statistics, loss logs, predictions |
| `reports/` | Update reports |
