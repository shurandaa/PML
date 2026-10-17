# Project Update 1: Streaming Data & Causal Baselines (Results)

*Predictive Multitask Learning for Streaming Code-Switching on SwitchLingua.*
Every number below was produced by the code in this repository. See "Reproduce" at the end.

---

## 1. Objectives & Language Selection

**Task.** At token *t* the model sees only the prefix *x₁…xₜ* and predicts two things:
1. **Switch** `y_sw(t)`: whether the next lexical word *xₜ₊₁* is in a different language from the current one.
2. **Duration** `y_dur(t)`: if a switch is coming, the length of the new-language burst. The bins are Small (1–2
   words), Medium (3–6) and Large (7+).

**Selected pairs (5).** All pairs are *X*–English and come from `Shelton1013/SwitchLingua_text`.

| Pair | Script of X | Word order | Morphology | Spaces between words | Why it is in the set |
|---|---|---|---|---|---|
| Chinese–English | Han (Simp./Trad. mixed) | SVO | Isolating | **No** | Needs word segmentation; tests the unit-of-length question |
| Hindi–English | Devanagari | **SOV** | Fusional | Yes | Verb-final; switches cluster at different positions |
| Arabic–English | Arabic (RTL abjad) | VSO/SVO | Root-and-pattern, clitics | Yes | Most distant script and morphology |
| Japanese–English | Kana + Kanji | **SOV** | Agglutinative | **No** | Second unsegmented language; contrasts with Chinese |
| Russian–English | Cyrillic | Free | Highly fusional | Yes | Rich inflection, heavy sub-word fragmentation |

**Universality rationale.** The 5 pairs span 5 scripts, 3 basic word orders, 4 morphological types, and both
spaced and unspaced writing. A predictor with low variance of F1 across this set (σ_universality) is robust to
typology, not just tuned to one pair.

All 5 pairs also have **script-disjoint L1 and English**, so token-level LID can be derived deterministically from
Unicode script. SwitchLingua ships no token-level LID labels. Latin–Latin pairs (e.g. Spanish–English) and romanized
Hindi would require a learned LID model and are deferred (see §5).

---

## 2. Data Engineering

### 2.1 Pipeline

```
CSV row ──► list of turns (json / Python-literal) ──► NFKC normalize
        ──► per-char script LID {L1, en, neutral} ──► word segmentation
              zh: jieba   ja: fugashi+UniDic   others: whitespace (keep ' ’ - inside words)
        ──► tokens [text, start, end, lid] ──► decision points (y_sw, y_dur)
        ──► sub-word alignment for the backbone ──► causal batches
```

- **Neutral tokens** (punctuation, digits, symbols, other scripts) never trigger a switch and never count toward
  burst length.
- **Split.** 80/10/10 by CSV row (= conversation), using a deterministic md5 hash. All turns of one conversation stay
  in the same split.
- **Hindi.** We keep only the 10,754 utterances that contain Devanagari. The other 15,929 (60%) are romanized
  Hinglish, whose LID can't be read off the script.

### 2.2 Label definition: where a prediction is made

For every lexical word *w_{k+1}* (*k ≥ 1*), the decision is attached to the **last token before *w_{k+1}***. That
token may be punctuation, so the prefix includes everything typed up to the moment the next word begins.

- `y_sw = 1` iff `LID(w_{k+1}) ≠ LID(w_k)`.
- If `y_sw = 1`, `y_dur` = bin(number of lexical words in the same-language run starting at *w_{k+1}*); otherwise −1.

**Worked example (ja–en).** `−1` means no label.

| t | token xₜ | LID | next lexical word | y_sw | y_dur |
|---|---|---|---|---|---|
| 2 | 政権 | ja | は | 0 | −1 |
| 3 | は | ja | **CHIPS** | **1** | **0** (Small: 1 word) |
| 4 | CHIPS | en | **法** | **1** | **2** (Large: 8 words, 法…いる) |
| 5 | 法 | ja | の | 0 | −1 |
| … | … | … | … | 0 | −1 |
| 12 | いる | ja | by | −1 | −1 (punctuation follows) |
| 13 | 、 | neutral | **by** | **1** | **1** (Medium: "by the way") |
| 14 | by | en | the | 0 | −1 |
| 16 | way | en | — | −1 | −1 (no next word) |

### 2.3 Label statistics (all splits)

| Pair | Utterances (train/dev/test) | Decision points | Switch rate | Small / Medium / Large | L1→en : en→L1 |
|---|---|---|---|---|---|
| zh-en | 23,443 / 3,216 / 2,902 | 531,231 | 7.6% | 35% / 21% / 43% | 80 : 20 |
| hi-en | 8,585 / 1,113 / 1,056 | 177,318 | 16.7% | 58% / 22% / 19% | 63 : 37 |
| ar-en | 21,613 / 2,716 / 2,462 | 357,841 | 9.1% | 41% / 24% / 35% | 80 : 20 |
| ja-en | 22,314 / 2,889 / 2,674 | 620,507 | 6.3% | 34% / 15% / 51% | 79 : 21 |
| ru-en | 19,573 / 2,579 / 2,473 | 350,722 | 9.3% | 40% / 26% / 34% | 77 : 23 |

Switches are rare: 6–17% of decision points. We therefore report the F1 of the SWITCH class, never accuracy, and
use a class-weighted loss (weight √(neg/pos) for the switch class).

### 2.4 Streaming DataLoader

- **Training** runs one forward pass per utterance under a causal mask. Because of the mask, the hidden state at
  sub-word *t* is exactly what the model would compute from the prefix alone. All prefix predictions come out of one
  pass, and the decision-point labels sit on their aligned sub-words (`IGNORE = −1` elsewhere). Batches are
  length-bucketed and right-padded.
- **Inference / demo** uses `stream_windows(ids, N)`, which yields the literal window `[x_{t−N+1}, …, x_t]` that a
  streaming client sees. A unit test confirms that the windowed outputs equal the full-pass outputs.
- **Sub-word alignment** uses `return_offsets_mapping`. Each word-level decision moves onto the last sub-word that
  ends at or before the next word's first character.

---

## 3. Causal Constraints

- The backbones (XLM-R, mBERT) are bidirectional encoders. We load them with `is_decoder=True`, which makes every
  self-attention layer apply a lower-triangular look-ahead mask combined with the padding mask. Two linear heads
  (switch: 2-way, duration: 3-way) read the hidden state at *t*.
- Loss: `L = λ₁·CE(switch, class-weighted) + λ₂·CE(duration, ignore_index=−1)`, with λ₁ = λ₂ = 1. Duration is
  learned only at positions where a switch truly follows.

**Verification (`tests/test_causal.py`).**

| Test | Bidirectional XLM-R | Causal XLM-R (ours) |
|---|---|---|
| Replace all tokens after *t*; max change of hidden states at ≤ *t* | **1.74** (leaks) | **0.0** |
| Full-pass logits = streaming-window logits at every *t* | — | pass |
| Right padding leaves real-token logits unchanged | — | pass |

The test also checks that positions after *t* *do* change, so it really is sensitive to the perturbation.

---

## 4. Baseline Metrics

**Protocol.**
- Test split; for each pair, the decision threshold is tuned on dev to maximize SWITCH F1.
- All methods are scored on **the same decision points**: those that survive XLM-R sub-word alignment (see §5). On
  the full word-level set the baseline numbers are identical to 3 decimals.
- σ_universality is the population standard deviation of per-pair F1 (lower is more universal).

### 4.1 Naive "current-token" baselines

These estimate *P(switch | feature of the current token)* on train, with m-estimate smoothing:

- **B0 all-switch**: predict a switch everywhere (reference floor).
- **B1 current-LID**: the feature is the language of the current word.
- **B2 current-LID + is-punctuation**: the feature is the current word's language plus whether the current token is
  punctuation.
- **B3 current-token identity**: the feature is the current token itself (lower-cased) plus its language. This is the
  "naive model" asked about in the brief.

### 4.2 Anticipatory F1 (SWITCH class, test)

| Method | zh-en | hi-en | ar-en | ja-en | ru-en | **Mean F1** | **σ_univ** |
|---|---|---|---|---|---|---|---|
| B0 all-switch | 0.151 | 0.284 | 0.163 | 0.141 | 0.175 | 0.183 | 0.052 |
| B1 current-LID | 0.188 | 0.284 | 0.163 | 0.141 | 0.200 | 0.195 | 0.049 |
| B2 current-LID + is-punct | 0.562 | 0.444 | 0.638 | 0.604 | 0.516 | 0.553 | 0.068 |
| B3 current-token identity | 0.621 | 0.591 | 0.703 | 0.684 | 0.539 | 0.628 | 0.060 |
| **Causal XLM-R (prelim.)** | **0.686** | **0.700** | **0.732** | **0.769** | **0.588** | **0.695** | **0.060** |

Precision and recall for causal XLM-R (prelim.):

| | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| Precision | 0.671 | 0.693 | 0.796 | 0.801 | 0.638 |
| Recall | 0.702 | 0.707 | 0.676 | 0.739 | 0.546 |

**Preliminary model setup.**
- Backbone: `xlm-roberta-base` with a causal mask.
- Data: 4,000 training utterances per pair (20,000 total, about 21% of train), 1 epoch, 625 steps.
- Optimization: batch 32; learning rate 3e-5 for the encoder and 1e-3 for the heads; linear warmup and decay.
- Run: single seed, about 45 minutes on an Apple M4 (MPS).

### 4.3 By switch type (F1, mean over the 5 pairs)

Switch types come from SwitchLingua's utterance-level `cs_type`.

| Method | Intrasentential | Intersentential | Tag / extra-sentential | Macro-avg | σ of macro across pairs |
|---|---|---|---|---|---|
| B2 | 0.409 | 0.585 | 0.689 | 0.557 | 0.061 |
| B3 | 0.489 | 0.657 | 0.751 | 0.633 | 0.058 |
| Causal XLM-R | **0.557** | **0.778** | **0.785** | **0.707** | 0.057 |

### 4.4 Duration accuracy (at gold switch points, test)

| Method | zh-en | hi-en | ar-en | ja-en | ru-en | Mean | σ |
|---|---|---|---|---|---|---|---|
| D0 majority bin | 0.430 | 0.576 | 0.417 | 0.505 | 0.408 | 0.467 | 0.064 |
| D1 majority bin per switch direction | 0.430 | 0.576 | 0.449 | 0.505 | 0.476 | 0.487 | 0.051 |
| **Causal XLM-R (prelim.)** | **0.644** | **0.688** | **0.604** | **0.757** | **0.618** | **0.662** | 0.055 |

Training-loss trend (mean per 125 steps), switch / duration:
0.495 / 0.911 → 0.352 / 0.826 → 0.302 / 0.804 → 0.303 / 0.802 → 0.298 / 0.772.
Both heads are still decreasing at the end of the epoch. Full per-step log: `results/runs/xlmr-causal-prelim/loss_log.csv`.

### 4.5 Takeaways

1. **The current token alone is a strong cue.** Knowing only the language of the current word is near chance
   (B1 0.195). Adding *is-punctuation* nearly triples F1 (B2 0.553): in SwitchLingua, many switches happen right
   after a comma or full stop. Token identity adds more (B3 0.628). The lexical tokens with the highest switch rate on
   train are:
   - one-word insertions that switch straight back, e.g. "AI": 70% in zh-en, 75% in ja-en;
   - connectives and prepositions that open an English phrase: zh 用/因为/关于 (28/21/13%) and ru но/просто/что
     (18/18/16%);
   - prenominal modifiers: ja 新しい "new" (13%).
2. **The causal transformer helps everywhere** (+0.067 mean F1 over B3). It still gains on intrasentential switches
   (+0.068), the case where punctuation offers no cue. Duration accuracy rises from 0.49 to 0.66.
3. **Universality has not improved yet.** σ = 0.060 for both B3 and XLM-R. Russian is the hardest pair for every
   method (XLM-R recall 0.546), and Japanese is the easiest. The between-pair spread therefore seems to come from the
   data, not the model. Explaining this is the main question for the next phase.

---

## 5. Challenges & Next Steps

**Sub-word tokenization vs. word-level LID.**
- XLM-R SentencePiece pieces often span segmenter word boundaries in the unspaced languages, e.g. `を見` and
  `している` (= し|て|いる). When several decisions fall inside one piece they share one prediction point:
  - 7% of zh and 17% of ja decision points collapse this way (`dropped_collision`).
  - A further 4k zh and 11k ja test decisions move one piece earlier (`shifted_straddle`).
  - **No gold switch is ever lost**, because pieces never cross scripts. mBERT, which tokenizes CJK per character,
    loses only 0–7%.
- When we compare backbones we must score them on a common decision set. The `run_baselines.py --align-to` mechanism
  generalizes to this.

**LID mapping to segments.**
- Script-based LID labels named entities and titles by their script. The romanized Hindi film title "Hera Pheri", for
  example, is labeled `en`.
- Romanized Hindi (60% of hi-en) and Latin–Latin pairs (Spanish/French/German–English) need a learned word-level LID.
  This is the planned stress test for universality.

**Next steps.**
1. Train on the full training set for 3 or more epochs and 3 seeds; report mean ± sd.
2. Add the comparison paradigms: mBERT (causal), and natively causal multilingual LMs (e.g. mGPT / BLOOM-560m /
   Qwen-0.5B). Causal masking of a bidirectionally *pretrained* encoder creates a pretrain–finetune mismatch that
   native decoders don't have.
3. Error analysis of Russian vs. Japanese to explain σ.
4. Tune λ₁/λ₂ and use multi-turn context (previous turns as prefix).
5. Build the word-by-word streaming demo on top of `stream_windows`.

---

## Reproduce

```bash
.venv/bin/python scripts/build_dataset.py                       # data/processed/*.jsonl, results/data_stats.json
.venv/bin/python scripts/run_baselines.py                       # results/baselines.json (all word-level points)
.venv/bin/python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base
.venv/bin/python scripts/train.py --backbone FacebookAI/xlm-roberta-base --train-per-pair 4000 --epochs 1 --tag xlmr-causal-prelim
.venv/bin/python -m pytest -q                                   # 9 tests: labels, causal leakage, streaming equivalence
```
