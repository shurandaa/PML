# Error analysis (common test decision set)

## Data factors per pair

| Factor | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| switch rate | 0.086 | 0.166 | 0.088 | 0.078 | 0.096 |
| switches after punctuation | 0.674 | 0.327 | 0.622 | 0.704 | 0.576 |
| en->L1 share of switches | 0.211 | 0.368 | 0.183 | 0.214 | 0.251 |
| Small / Medium / Large | 0.35 / 0.22 / 0.43 | 0.58 / 0.22 / 0.20 | 0.42 / 0.23 / 0.35 | 0.34 / 0.15 / 0.51 | 0.41 / 0.27 / 0.33 |
| capitalized 1-2 word en insertions | 0.074 | 0.046 | 0.078 | 0.079 | 0.068 |
| pieces/word L1 (xlm-roberta-base) | 2.056 | 1.196 | 1.550 | 2.160 | 1.427 |
| pieces/word en (xlm-roberta-base) | 1.210 | 1.254 | 1.228 | 1.217 | 1.201 |
| pieces/word L1 (Qwen2.5-0.5B) | 1.124 | 3.769 | 2.177 | 1.311 | 2.560 |
| pieces/word en (Qwen2.5-0.5B) | 1.263 | 1.322 | 1.278 | 1.258 | 1.258 |
| pieces/word L1 (bloom-560m) | 1.122 | 1.490 | 1.853 | 1.567 | 3.179 |
| pieces/word en (bloom-560m) | 1.333 | 1.399 | 1.366 | 1.331 | 1.343 |
| pieces/word L1 (bert-base-multilingual-cased) | 1.746 | 1.778 | 2.105 | 1.526 | 1.887 |
| pieces/word en (bert-base-multilingual-cased) | 1.202 | 1.248 | 1.222 | 1.219 | 1.199 |

## XLM-R (causal mask): recall and false-alarm rate by group

| Group | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| false alarm: at a word | 0.004 | 0.034 | 0.009 | 0.003 | 0.010 |
| false alarm: at punctuation | 0.283 | 0.397 | 0.283 | 0.127 | 0.290 |
| recall: L1->en | 0.695 | 0.606 | 0.749 | 0.744 | 0.632 |
| recall: Large burst | 0.862 | 0.938 | 0.862 | 0.889 | 0.789 |
| recall: Medium burst | 0.696 | 0.822 | 0.644 | 0.751 | 0.587 |
| recall: Small burst | 0.550 | 0.576 | 0.692 | 0.575 | 0.541 |
| recall: after punctuation | 0.905 | 0.959 | 0.970 | 0.874 | 0.914 |
| recall: en->L1 | 0.795 | 0.871 | 0.707 | 0.820 | 0.641 |
| recall: no punctuation cue | 0.325 | 0.579 | 0.365 | 0.491 | 0.255 |

Pearson r between per-pair F1 and data factor (5 pairs, descriptive only): switch rate: -0.28; switches after punctuation: +0.36; en->L1 share of switches: -0.35; capitalized 1-2 word en insertions: +0.43; pieces/word L1 (xlm-roberta-base): +0.54; pieces/word en (xlm-roberta-base): +0.27; pieces/word L1 (Qwen2.5-0.5B): -0.41; pieces/word en (Qwen2.5-0.5B): -0.03; pieces/word L1 (bloom-560m): -0.63; pieces/word en (bloom-560m): -0.09; pieces/word L1 (bert-base-multilingual-cased): -0.32; pieces/word en (bert-base-multilingual-cased): +0.36

ru-en, missed switches (current token, misses, of total switches there): `,` 143/1291, `что` 92/128, `и` 34/47, `будет` 22/22, `на` 17/17, `но` 15/15, `о` 13/13, `для` 11/11, `как` 11/12, `с` 10/10, `очень` 9/9, `в` 8/8

ru-en, false alarms (current token, false alarms, of total non-switch there): `,` 576/1864, `что` 36/606, `.` 17/37, `компания` 11/16, `и` 9/397, `—` 6/55, `'` 5/34, `5` 4/8, `experts` 4/17, `"` 4/21, `fans` 3/8, `:` 3/4

ja-en, missed switches (current token, misses, of total switches there): `、` 234/998, `の` 72/72, `は` 66/70, `が` 41/41, `に` 28/28, `も` 22/22, `,` 21/277, `新しい` 19/20, `で` 17/17, `『` 13/18, `て` 12/12, `。` 9/1104

ja-en, false alarms (current token, false alarms, of total non-switch there): `、` 270/1352, `。` 48/95, `ai` 4/10, `16` 4/6, `や` 3/90, `『` 3/49, `macbook` 3/3, `,` 3/532, `nintendo` 2/2, `security` 2/10, `128` 2/2, `amazing` 2/23

## mBERT (causal mask): recall and false-alarm rate by group

| Group | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| false alarm: at a word | 0.004 | 0.033 | 0.008 | 0.003 | 0.011 |
| false alarm: at punctuation | 0.272 | 0.405 | 0.251 | 0.106 | 0.298 |
| recall: L1->en | 0.687 | 0.597 | 0.751 | 0.727 | 0.644 |
| recall: Large burst | 0.862 | 0.929 | 0.857 | 0.874 | 0.804 |
| recall: Medium burst | 0.677 | 0.812 | 0.630 | 0.726 | 0.592 |
| recall: Small burst | 0.543 | 0.569 | 0.696 | 0.568 | 0.556 |
| recall: after punctuation | 0.895 | 0.956 | 0.964 | 0.857 | 0.919 |
| recall: en->L1 | 0.792 | 0.864 | 0.677 | 0.818 | 0.655 |
| recall: no punctuation cue | 0.326 | 0.569 | 0.366 | 0.484 | 0.276 |

Pearson r between per-pair F1 and data factor (5 pairs, descriptive only): switch rate: -0.31; switches after punctuation: +0.39; en->L1 share of switches: -0.40; capitalized 1-2 word en insertions: +0.47; pieces/word L1 (xlm-roberta-base): +0.54; pieces/word en (xlm-roberta-base): +0.25; pieces/word L1 (Qwen2.5-0.5B): -0.42; pieces/word en (Qwen2.5-0.5B): -0.05; pieces/word L1 (bloom-560m): -0.62; pieces/word en (bloom-560m): -0.10; pieces/word L1 (bert-base-multilingual-cased): -0.26; pieces/word en (bert-base-multilingual-cased): +0.33

ru-en, missed switches (current token, misses, of total switches there): `,` 139/1291, `что` 89/128, `и` 33/47, `будет` 22/22, `на` 16/17, `но` 15/15, `о` 13/13, `—` 12/17, `для` 11/11, `как` 11/12, `с` 10/10, `в` 8/8

ru-en, false alarms (current token, false alarms, of total non-switch there): `,` 584/1864, `что` 48/606, `.` 16/37, `и` 11/397, `компания` 11/16, `"` 8/21, `'` 5/34, `plans` 4/5, `ведь` 3/16, `goals` 3/5, `fans` 3/8, `5` 3/8

ja-en, missed switches (current token, misses, of total switches there): `、` 300/998, `の` 72/72, `は` 69/70, `が` 41/41, `に` 28/28, `も` 22/22, `,` 21/277, `新しい` 20/20, `で` 17/17, `『` 12/18, `と` 12/13, `て` 12/12

ja-en, false alarms (current token, false alarms, of total non-switch there): `、` 191/1352, `。` 48/95, `や` 5/90, `ai` 4/10, `16` 4/6, `『` 4/49, `"` 3/5, `security` 2/10, `128` 2/2, `大` 2/16, `25` 2/2, `still` 2/29

## Qwen2.5-0.5B (native causal): recall and false-alarm rate by group

| Group | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| false alarm: at a word | 0.011 | 0.045 | 0.009 | 0.003 | 0.011 |
| false alarm: at punctuation | 0.175 | 0.430 | 0.241 | 0.102 | 0.251 |
| recall: L1->en | 0.653 | 0.662 | 0.762 | 0.742 | 0.639 |
| recall: Large burst | 0.845 | 0.938 | 0.864 | 0.888 | 0.795 |
| recall: Medium burst | 0.657 | 0.849 | 0.650 | 0.768 | 0.584 |
| recall: Small burst | 0.518 | 0.636 | 0.703 | 0.589 | 0.560 |
| recall: after punctuation | 0.825 | 0.971 | 0.963 | 0.872 | 0.901 |
| recall: en->L1 | 0.826 | 0.885 | 0.684 | 0.860 | 0.654 |
| recall: no punctuation cue | 0.408 | 0.634 | 0.394 | 0.519 | 0.293 |

Pearson r between per-pair F1 and data factor (5 pairs, descriptive only): switch rate: -0.25; switches after punctuation: +0.32; en->L1 share of switches: -0.31; capitalized 1-2 word en insertions: +0.41; pieces/word L1 (xlm-roberta-base): +0.47; pieces/word en (xlm-roberta-base): +0.28; pieces/word L1 (Qwen2.5-0.5B): -0.33; pieces/word en (Qwen2.5-0.5B): -0.02; pieces/word L1 (bloom-560m): -0.52; pieces/word en (bloom-560m): -0.06; pieces/word L1 (bert-base-multilingual-cased): -0.31; pieces/word en (bert-base-multilingual-cased): +0.39

ru-en, missed switches (current token, misses, of total switches there): `,` 184/1291, `что` 84/128, `и` 35/47, `будет` 21/22, `на` 16/17, `о` 13/13, `но` 13/15, `для` 10/11, `как` 10/12, `компания` 9/9, `в` 8/8, `очень` 8/9

ru-en, false alarms (current token, false alarms, of total non-switch there): `,` 502/1864, `что` 39/606, `.` 14/37, `"` 5/21, `и` 5/397, `byd` 4/4, `будет` 4/125, `просто` 4/23, `'` 3/34, `но` 3/87, `2` 3/6, `fans` 3/8

ja-en, missed switches (current token, misses, of total switches there): `、` 280/998, `の` 71/72, `は` 65/70, `が` 40/41, `に` 27/28, `も` 22/22, `新しい` 20/20, `で` 17/17, `て` 12/12, `と` 11/13, `『` 10/18, `。` 9/1104

ja-en, false alarms (current token, false alarms, of total non-switch there): `、` 197/1352, `。` 48/95, `ai` 4/10, `,` 4/532, `や` 4/90, `16` 4/6, `と` 4/288, `『` 4/49, `が` 3/1031, `&` 3/3, `に` 3/765, `も` 3/513

## BLOOM-560m (native causal): recall and false-alarm rate by group

| Group | zh-en | hi-en | ar-en | ja-en | ru-en |
|---|---|---|---|---|---|
| false alarm: at a word | 0.005 | 0.040 | 0.008 | 0.003 | 0.011 |
| false alarm: at punctuation | 0.214 | 0.390 | 0.214 | 0.113 | 0.285 |
| recall: L1->en | 0.678 | 0.653 | 0.756 | 0.738 | 0.639 |
| recall: Large burst | 0.850 | 0.928 | 0.862 | 0.886 | 0.787 |
| recall: Medium burst | 0.675 | 0.839 | 0.631 | 0.758 | 0.581 |
| recall: Small burst | 0.558 | 0.625 | 0.697 | 0.577 | 0.555 |
| recall: after punctuation | 0.863 | 0.958 | 0.956 | 0.870 | 0.910 |
| recall: en->L1 | 0.825 | 0.872 | 0.667 | 0.849 | 0.631 |
| recall: no punctuation cue | 0.390 | 0.625 | 0.385 | 0.502 | 0.266 |

Pearson r between per-pair F1 and data factor (5 pairs, descriptive only): switch rate: -0.25; switches after punctuation: +0.34; en->L1 share of switches: -0.34; capitalized 1-2 word en insertions: +0.41; pieces/word L1 (xlm-roberta-base): +0.53; pieces/word en (xlm-roberta-base): +0.30; pieces/word L1 (Qwen2.5-0.5B): -0.40; pieces/word en (Qwen2.5-0.5B): +0.01; pieces/word L1 (bloom-560m): -0.68; pieces/word en (bloom-560m): -0.06; pieces/word L1 (bert-base-multilingual-cased): -0.29; pieces/word en (bert-base-multilingual-cased): +0.38

ru-en, missed switches (current token, misses, of total switches there): `,` 133/1291, `что` 83/128, `и` 36/47, `будет` 20/22, `на` 15/17, `о` 13/13, `как` 12/12, `но` 11/15, `для` 10/11, `"` 9/25, `очень` 9/9, `в` 8/8

ru-en, false alarms (current token, false alarms, of total non-switch there): `,` 622/1864, `что` 60/606, `и` 12/397, `.` 12/37, `компания` 9/16, `'` 6/34, `просто` 5/23, `byd` 4/4, `но` 4/87, `"` 4/21, `—` 4/55, `important` 3/24

ja-en, missed switches (current token, misses, of total switches there): `、` 303/998, `の` 71/72, `は` 66/70, `が` 41/41, `に` 28/28, `も` 22/22, `新しい` 20/20, `,` 18/277, `で` 17/17, `と` 13/13, `『` 12/18, `て` 12/12

ja-en, false alarms (current token, false alarms, of total non-switch there): `、` 163/1352, `。` 48/95, `『` 5/49, `ai` 4/10, `,` 4/532, `や` 3/90, `16` 3/6, `amazing` 3/23, `128` 2/2, `effective` 2/5, `scientists` 2/9, `?` 2/2
