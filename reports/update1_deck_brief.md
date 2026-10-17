# Update 1: Streaming Data & Causal Baselines

**Presentation:** Feb 25, 2026, in class · 10 minutes · every team member presents · graded out of 10 points

## Summary

- 5 language pairs, 122k utterances, about 2M labeled prediction points.
- The switch and duration labels, the streaming loader, and the causal mask are implemented; 9 unit tests pass.
- 4 naive baselines and 1 causal XLM-R model are evaluated on all 5 pairs.
- The XLM-R results are **preliminary**: about 21% of the training data, 1 epoch, a single seed.

## Rubric → slides

| Rubric item | Points | Slides |
|---|---:|---|
| Objectives & language selection | 2 | 2, 3 |
| Data engineering: Streaming DataLoader, y_sw / y_dur for x_{t+1} | 3 | 4, 5 |
| Causal constraints | 2 | 6 |
| Baseline metrics: initial Anticipatory F1, naive current-token model | 2 | 7, 8 |
| Next steps: sub-word / LID mapping challenges | 1 | 9 |

---

## Slide plan (9 slides, 10:00 total)

### Slide 1: Title (0:20)

Predictive Multitask Learning for Streaming Code-Switching: Update 1

### Slide 2: The task: predict, don't detect (0:50) · *Objectives, 2 pts*

At token t the model sees only x₁…xₜ. It predicts whether xₜ₊₁ switches language and, if it does, how long the new
segment will be.

- Example: `我今天好 ▸ busy`. At "好", the target is "switch coming, Small (1–2 words)".
- There are two heads: Switch (binary) and Duration (Small 1–2 / Medium 3–6 / Large 7+ words).
- Applications include predictive text for bilingual users and real-time dialogue systems.

### Slide 3: Language pairs and universality (1:20) · *Objectives, 2 pts*

The five pairs differ in script, word order, morphology, and spacing. A universal predictor keeps F1 steady across all
of them.

| Pair | Script | Order | Morphology | Spaces |
|---|---|---|---|---|
| Chinese–English | Han | SVO | Isolating | No |
| Hindi–English | Devanagari | SOV | Fusional | Yes |
| Arabic–English | Arabic (RTL) | VSO/SVO | Root-and-pattern | Yes |
| Japanese–English | Kana + Kanji | SOV | Agglutinative | No |
| Russian–English | Cyrillic | Free | Highly fusional | Yes |

- SwitchLingua has no word-level language labels. Each of these languages uses a script different from English, so
  every word's language follows directly from its Unicode script, with no learned model.
- Universality is measured as σ, the standard deviation of F1 across pairs. Lower is better.

### Slide 4: Data pipeline & Streaming DataLoader (1:30) · *Data, 3 pts*

Raw CSV → word-level language IDs → labels for the next word → alignment to sub-words → causal batches.

```mermaid
flowchart LR
  A[SwitchLingua CSV] --> B[Split turns + NFKC]
  B --> C[Script LID per char<br/>L1 / en / neutral]
  C --> D[Word segmentation<br/>zh: jieba · ja: fugashi · others: spaces]
  D --> E[Labels y_sw, y_dur<br/>for next word]
  E --> F[Align to sub-words<br/>via char offsets]
  F --> G[Causal batches]
```

- Punctuation and digits are neutral. They never count as a switch and never add to burst length.
- Training runs one forward pass per sentence. Under the causal mask, position t equals a prefix-only run, so every
  prefix is trained at once.
- At inference, `stream_windows` feeds the literal window [x_{t−N} … x_t]. Its outputs are identical to the full-pass
  outputs, and a unit test verifies this.
- The 80/10/10 split is by conversation, so turns from one dialogue never cross splits.
- For Hindi we use only the Devanagari utterances (10.7k). The other 60% of the file is romanized Hinglish.

### Slide 5: Label generation for xₜ₊₁ (1:20) · *Data, 3 pts*

Each prediction sits on the last token before the next word, so the prefix includes any punctuation typed so far.

Sentence: `トランプ政権はCHIPS法の助成条件を見直している、by the way。`

| t | xₜ | LID | next word | y_sw | y_dur |
|---|---|---|---|---:|---:|
| 2 | 政権 | ja | は | 0 | −1 |
| **3** | **は** | ja | **CHIPS** | **1** | **0 · Small** |
| **4** | **CHIPS** | en | **法** | **1** | **2 · Large** |
| 5 | 法 | ja | の | 0 | −1 |
| **13** | **、** | neutral | **by** | **1** | **1 · Medium** |

| Pair | Prediction points | Switch rate | Small / Med / Large |
|---|---:|---:|---:|
| zh-en | 531k | 7.6% | 35 / 21 / 43% |
| hi-en | 177k | 16.7% | 58 / 22 / 19% |
| ar-en | 358k | 9.1% | 41 / 24 / 35% |
| ja-en | 621k | 6.3% | 34 / 15 / 51% |
| ru-en | 351k | 9.3% | 40 / 26 / 34% |

- Switches are rare: only 6–17% of prediction points. We therefore report F1 of the switch class, not accuracy.
- Duration is set to −1, which the loss ignores, wherever no switch follows.

### Slide 6: Enforcing prefix-only context (1:20) · *Causal, 2 pts*

XLM-R is bidirectional. We add a look-ahead mask, and a test shows that no future information leaks.

- The backbone is loaded with `is_decoder=True`, which adds a lower-triangular attention mask on top of the padding mask.
- Two heads read the hidden state at t: Linear(h→2) for switch and Linear(h→3) for duration.
- The loss is `L = λ₁·CE_switch + λ₂·CE_duration (ignore_index = −1)` with λ₁ = λ₂ = 1. The switch class is weighted by √(neg/pos).

| Leakage test: replace every token after t | Max change at positions ≤ t |
|---|---:|
| Bidirectional XLM-R (no mask) | 1.74 (leaks) |
| **Our causal XLM-R** | **0.0** |

### Slide 7: Baseline results: Anticipatory F1 (1:30) · *Baselines, 2 pts*

A naive current-token model reaches 0.63 mean F1. The preliminary causal XLM-R beats it on every pair, with 0.70 mean F1.

| Method | zh | hi | ar | ja | ru | **Mean** | **σ** |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 always predict switch | .151 | .284 | .163 | .141 | .175 | .183 | .052 |
| B1 current-word language | .188 | .284 | .163 | .141 | .200 | .195 | .049 |
| B2 + is-punctuation | .562 | .444 | .638 | .604 | .516 | .553 | .068 |
| B3 current token (naive) | .621 | .591 | .703 | .684 | .539 | .628 | .060 |
| **Causal XLM-R (prelim.)** | **.686** | **.700** | **.732** | **.769** | **.588** | **.695** | **.060** |

- The naive models estimate P(switch | current token) from the training data; each decision threshold is tuned on dev.
- All methods are scored on exactly the same test points.
- XLM-R setup: xlm-roberta-base, 4k sentences per pair, 1 epoch.

### Slide 8: What the baselines show (0:50) · *Baselines, 2 pts*

- **Punctuation is the strongest single cue.** Knowing only the current word's language gives F1 0.19. Also knowing
  whether the current token is punctuation raises it to 0.55.
- **Some words predict a switch.** "AI" is followed by a switch 70–75% of the time. Others include zh 因为 "because"
  and ru но "but".
- **Universality is not solved yet.** σ is 0.060 for both B3 and XLM-R. Russian is the hardest pair and Japanese the
  easiest for every method.

| F1 by switch type (mean of 5 pairs) | Intra-sentential | Inter-sentential | Tag |
|---|---:|---:|---:|
| B3 naive | .489 | .657 | .751 |
| **Causal XLM-R** | **.557** | **.778** | **.785** |

At real switches, duration accuracy is 0.49 for the majority-class baseline and 0.66 for XLM-R.

### Slide 9: Challenges & next steps (1:00) · *Next steps, 1 pt*

**Challenges**
- **Sub-words cross word boundaries.** An XLM-R piece such as `している` spans three Japanese words, so prediction
  points that fall inside one piece get merged. This affects 17% of ja and 7% of zh points. No real switch is lost,
  because a piece never mixes scripts.
- **Script-based LID has limits.** A Hindi film title written in Latin letters is labeled English. Romanized Hindi
  and Spanish–English need a learned word-level LID.

**Next**
- Train on the full training set, with more epochs and 3 seeds.
- Compare paradigms: causal mBERT vs. natively causal multilingual LMs.
- Run an error analysis on why Russian lags.
- Build a word-by-word streaming demo.

---

## Anticipated questions

**Why not use a model that is already causal, like GPT?**
That comparison is planned for the next phase. Masking a bidirectionally pretrained encoder creates a mismatch between
pretraining and fine-tuning, and comparing the two approaches is part of the study.

**How do you know there is no future leakage?**
A unit test replaces every token after t and checks that the outputs at t are unchanged (difference 0.0). Without the
mask, the difference is 1.74.

**Isn't the data synthetic?**
Yes. SwitchLingua is generated by an LLM under linguistic constraints. This explains why punctuation is such a strong
cue, and it is a limitation of the study.

**How is burst length counted for Chinese and Japanese?**
In words after segmentation (jieba, fugashi), not in characters or sub-words. Every model and every language uses
the same unit.

## Sources

- `reports/update1_results.md`: the full write-up with every table
- `results/baselines_aligned_xlm-roberta-base.json` and `results/runs/xlmr-causal-prelim/results.json`: raw numbers
- `results/runs/xlmr-causal-prelim/loss_log.csv`: per-step training loss
