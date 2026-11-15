# Update 2 results (common decision set: 178,440 test decisions)

Scored on the test decisions kept by every tokenizer (FacebookAI/xlm-roberta-base, Qwen/Qwen2.5-0.5B, bigscience/bloom-560m, google-bert/bert-base-multilingual-cased). Thresholds tuned on dev. Mean ± sd over seeds.

## Switch F1 per pair

| Method | zh-en | hi-en | ar-en | ja-en | ru-en | Mean F1 | σ_universality |
|---|---|---|---|---|---|---|---|
| B0 all-switch | 0.159 | 0.285 | 0.163 | 0.144 | 0.175 | 0.185 | 0.051 |
| B1 current-LID | 0.203 | 0.285 | 0.211 | 0.172 | 0.200 | 0.214 | 0.038 |
| B2 current-LID + is-punct | 0.562 | 0.444 | 0.673 | 0.605 | 0.516 | 0.560 | 0.078 |
| B3 current-token identity | 0.622 | 0.583 | 0.703 | 0.684 | 0.539 | 0.626 | 0.061 |
| XLM-R (causal mask) (n=3) | 0.729 ± 0.003 | 0.729 ± 0.004 | 0.772 ± 0.001 | 0.807 ± 0.004 | 0.665 ± 0.004 | 0.741 ± 0.003 | 0.048 ± 0.001 |
| mBERT (causal mask) (n=3) | 0.730 ± 0.003 | 0.726 ± 0.003 | 0.778 ± 0.002 | 0.805 ± 0.002 | 0.665 ± 0.002 | 0.741 ± 0.002 | 0.048 ± 0.001 |
| Qwen2.5-0.5B (native causal) (n=3) | 0.718 ± 0.001 | 0.736 ± 0.002 | 0.779 ± 0.003 | 0.820 ± 0.001 | 0.675 ± 0.001 | 0.745 ± 0.000 | 0.050 ± 0.001 |
| BLOOM-560m (native causal) (n=3) | 0.741 ± 0.004 | 0.740 ± 0.002 | 0.784 ± 0.005 | 0.814 ± 0.001 | 0.664 ± 0.002 | 0.749 ± 0.002 | 0.051 ± 0.000 |

## Precision / recall per pair

| Model | | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|---|
| XLM-R (causal mask) | precision | 0.742 ± 0.009 | 0.758 ± 0.014 | 0.806 ± 0.010 | 0.861 ± 0.015 | 0.698 ± 0.005 |
| XLM-R (causal mask) | recall | 0.716 ± 0.003 | 0.703 ± 0.017 | 0.741 ± 0.007 | 0.760 ± 0.018 | 0.634 ± 0.005 |
| mBERT (causal mask) | precision | 0.751 ± 0.013 | 0.760 ± 0.009 | 0.823 ± 0.009 | 0.873 ± 0.013 | 0.686 ± 0.009 |
| mBERT (causal mask) | recall | 0.709 ± 0.007 | 0.696 ± 0.010 | 0.738 ± 0.005 | 0.747 ± 0.012 | 0.646 ± 0.006 |
| Qwen2.5-0.5B (native causal) | precision | 0.749 ± 0.012 | 0.728 ± 0.029 | 0.813 ± 0.011 | 0.879 ± 0.005 | 0.710 ± 0.009 |
| Qwen2.5-0.5B (native causal) | recall | 0.689 ± 0.009 | 0.744 ± 0.028 | 0.748 ± 0.014 | 0.767 ± 0.002 | 0.643 ± 0.007 |
| BLOOM-560m (native causal) | precision | 0.777 ± 0.010 | 0.747 ± 0.020 | 0.834 ± 0.018 | 0.876 ± 0.011 | 0.693 ± 0.013 |
| BLOOM-560m (native causal) | recall | 0.709 ± 0.011 | 0.733 ± 0.016 | 0.740 ± 0.005 | 0.761 ± 0.008 | 0.637 ± 0.010 |

## Duration accuracy at gold switch points

| Method | zh-en | hi-en | ar-en | ja-en | ru-en | Mean | σ |
|---|---|---|---|---|---|---|---|
| D0 duration majority | 0.430 | 0.576 | 0.417 | 0.505 | 0.408 | 0.467 | 0.064 |
| D1 duration majority given direction | 0.430 | 0.576 | 0.449 | 0.505 | 0.476 | 0.487 | 0.051 |
| XLM-R (causal mask) | 0.670 ± 0.002 | 0.699 ± 0.001 | 0.645 ± 0.004 | 0.778 ± 0.002 | 0.645 ± 0.002 | 0.687 ± 0.001 | 0.050 ± 0.000 |
| mBERT (causal mask) | 0.665 ± 0.004 | 0.697 ± 0.001 | 0.644 ± 0.003 | 0.780 ± 0.001 | 0.636 ± 0.004 | 0.685 ± 0.001 | 0.052 ± 0.001 |
| Qwen2.5-0.5B (native causal) | 0.668 ± 0.005 | 0.701 ± 0.001 | 0.631 ± 0.001 | 0.770 ± 0.002 | 0.630 ± 0.003 | 0.680 ± 0.002 | 0.052 ± 0.000 |
| BLOOM-560m (native causal) | 0.667 ± 0.005 | 0.696 ± 0.002 | 0.641 ± 0.003 | 0.782 ± 0.001 | 0.635 ± 0.004 | 0.684 ± 0.001 | 0.054 ± 0.001 |

## F1 by switch type (mean over pairs)

| Method | Extra-sentential / Tag switching | Intersentential | Intrasentential | Macro |
|---|---|---|---|---|
| B2 current-LID + is-punct | 0.687 | 0.608 | 0.402 | 0.566 |
| B3 current-token identity | 0.747 | 0.648 | 0.496 | 0.630 |
| XLM-R (causal mask) | 0.822 ± 0.004 | 0.815 ± 0.001 | 0.617 ± 0.005 | 0.751 ± 0.003 |
| mBERT (causal mask) | 0.823 ± 0.002 | 0.817 ± 0.003 | 0.613 ± 0.002 | 0.751 ± 0.002 |
| Qwen2.5-0.5B (native causal) | 0.810 ± 0.003 | 0.823 ± 0.004 | 0.633 ± 0.004 | 0.755 ± 0.000 |
| BLOOM-560m (native causal) | 0.825 ± 0.001 | 0.823 ± 0.005 | 0.629 ± 0.001 | 0.759 ± 0.002 |

## Paired bootstrap, mean F1 difference (first seed of each model)

| A − B | Difference | 95% CI | P(A ≤ B) |
|---|---|---|---|
| xlmr - mbert | +0.001 | [-0.001, +0.004] | 0.143 |
| xlmr - qwen | -0.003 | [-0.006, +0.001] | 0.938 |
| xlmr - bloom | -0.007 | [-0.011, -0.004] | 1.000 |
| mbert - qwen | -0.004 | [-0.008, -0.001] | 0.991 |
| mbert - bloom | -0.009 | [-0.012, -0.006] | 1.000 |
| qwen - bloom | -0.005 | [-0.008, -0.001] | 0.997 |

## Training

| Model | Seed | Device | Train utterances | Steps | Hours | Best epoch | Dev F1 per epoch |
|---|---|---|---|---|---|---|---|
| XLM-R (causal mask) | 13 | NVIDIA L40S | 95,528 | 5,972 | 0.10 | 1 | 0.737, 0.744 |
| XLM-R (causal mask) | 14 | NVIDIA L40S | 95,528 | 5,972 | 0.10 | 1 | 0.731, 0.742 |
| XLM-R (causal mask) | 15 | NVIDIA L40S | 95,528 | 5,972 | 0.10 | 1 | 0.727, 0.744 |
| mBERT (causal mask) | 13 | NVIDIA L40S | 95,528 | 5,972 | 0.07 | 1 | 0.737, 0.744 |
| mBERT (causal mask) | 14 | NVIDIA L40S | 95,528 | 5,972 | 0.07 | 1 | 0.739, 0.745 |
| mBERT (causal mask) | 15 | NVIDIA L40S | 95,528 | 5,972 | 0.08 | 1 | 0.738, 0.745 |
| Qwen2.5-0.5B (native causal) | 13 | NVIDIA L40S | 95,528 | 5,972 | 0.21 | 1 | 0.748, 0.749 |
| Qwen2.5-0.5B (native causal) | 14 | NVIDIA L40S | 95,528 | 5,972 | 0.21 | 1 | 0.746, 0.748 |
| Qwen2.5-0.5B (native causal) | 15 | NVIDIA L40S | 95,528 | 5,972 | 0.21 | 1 | 0.744, 0.749 |
| BLOOM-560m (native causal) | 13 | NVIDIA L40S | 95,528 | 5,972 | 0.20 | 1 | 0.750, 0.751 |
| BLOOM-560m (native causal) | 14 | NVIDIA L40S | 95,528 | 5,972 | 0.21 | 1 | 0.745, 0.753 |
| BLOOM-560m (native causal) | 15 | NVIDIA L40S | 95,528 | 5,972 | 0.21 | 1 | 0.748, 0.753 |

Update 1 preliminary XLM-R (4k utt/pair, 1 epoch, own aligned set): mean F1 0.695, σ 0.060, duration 0.662.
