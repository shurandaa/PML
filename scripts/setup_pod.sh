#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (PyTorch template). Run from the repo root, e.g. /workspace/PML:
#     bash scripts/setup_pod.sh
# Needs the Hugging Face login first (`hf auth login`, or a token in $HF_HOME/token), because the dataset is gated.
# Afterwards use /workspace/venv/bin/python for everything.
set -euo pipefail

# keep model downloads on the persistent volume
export HF_HOME=/workspace/.cache/huggingface

# the image's system Python is "externally managed", so use a venv that still sees the template's CUDA torch
python3 -m venv --system-site-packages /workspace/venv
PY=/workspace/venv/bin/python
$PY -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| gpus', torch.cuda.device_count())"

# keep the template's CUDA build of torch, install everything else at the pinned versions
grep -v '^torch==' requirements.txt > /tmp/requirements_no_torch.txt
$PY -m pip install -q -r /tmp/requirements_no_torch.txt
$PY -c "import torch, transformers; assert torch.cuda.is_available(); print('transformers', transformers.__version__)"

# data: the 12 language pairs used in the project
/workspace/venv/bin/hf download Shelton1013/SwitchLingua_text \
  Chinese_eng.csv Hindi_eng.csv Arabic_eng.csv Japanese_eng.csv Russian_eng.csv Korean_eng.csv Can_Eng.csv \
  Spanish_eng.csv French_eng.csv German_Eng.csv Italian_eng.csv Vietnamese_eng.csv --repo-type dataset --local-dir data
$PY scripts/build_dataset.py

# all tests, including the no-leakage check on the four real backbones
CS_BACKBONES=FacebookAI/xlm-roberta-base,google-bert/bert-base-multilingual-cased,Qwen/Qwen2.5-0.5B,bigscience/bloom-560m \
  $PY -m pytest -q
echo "setup done"
