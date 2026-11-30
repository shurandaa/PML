#!/usr/bin/env bash
# Final-stage GPU runs on a RunPod pod, in one go. From the repo root (e.g. /workspace/PML):
#     bash scripts/pod_final.sh            # check disk + login, set up, speed test, start the final + ablation grids
#     VOLUME_GB=100 bash scripts/pod_final.sh   # if the /workspace volume is not 60 GB
#     MIN_FREE_GB=20 bash scripts/pod_final.sh  # accept less free space (at your own risk)
# The grids run in the background (nohup), so closing the terminal or losing SSH does not stop them.
set -euo pipefail

VOLUME_GB=${VOLUME_GB:-60}
MIN_FREE_GB=${MIN_FREE_GB:-30}
export HF_HOME=/workspace/.cache/huggingface

echo "== 1/5 GPUs"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "== 2/5 free space on /workspace"
# a network volume reports the whole storage pool in df, so also count what is used against the volume size
df_free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
used=$( (du -s -BG /workspace 2>/dev/null || true) | cut -f1 | tr -dc 0-9)  # du exits 1 on unreadable files
if [ -z "$df_free" ] || [ -z "$used" ]; then
  echo "Could not read the disk usage; check by hand:  df -h /workspace ; du -sh /workspace"
  exit 1
fi
quota_free=$((VOLUME_GB - used))
free=$(( df_free < quota_free ? df_free : quota_free ))
echo "df says ${df_free} GB available; ${used} GB used of a ${VOLUME_GB} GB volume -> ${free} GB free"
if [ "$free" -lt "$MIN_FREE_GB" ]; then
  echo "Not enough space: the final runs need about ${MIN_FREE_GB} GB (12 model.pt ~18 GB, checkpoints, data)."
  echo "Largest folders:"
  du -sh /workspace/* /workspace/.cache/* /workspace/PML/results/runs/* 2>/dev/null | sort -h | tail -12
  echo "Update-2 weights (~18 GB) can go once the ones you still need are copied off the pod:"
  ls -lh /workspace/PML/results/runs/update2/*/model.pt 2>/dev/null || true
  exit 1
fi

echo "== 3/5 Hugging Face login (the dataset is gated)"
if [ ! -s "$HF_HOME/token" ] && [ -z "${HF_TOKEN:-}" ]; then
  echo "No token in $HF_HOME/token. Run:  HF_HOME=$HF_HOME hf auth login   (then run this script again)"
  exit 1
fi

echo "== 4/5 setup: venv, packages, 12-pair data, tests"
bash scripts/setup_pod.sh
PY=/workspace/venv/bin/python

echo "== 5/5 speed test, then the final + ablation grids in the background"
$PY scripts/run_experiments.py --speed-test 2>&1 | tee results/runs/speedtest_final.log | grep -E "GPU|speed test|done|FAILED" || true
grep -h "speed test" results/runs/speedtest/*.log 2>/dev/null || true
$PY scripts/run_experiments.py --grid final,ablation --dry-run | head -2
nohup $PY scripts/run_experiments.py --grid final,ablation > results/runs/runner_final.log 2>&1 &
echo "started (pid $!). Progress:"
echo "    tail -f results/runs/runner_final.log            # which run started / finished"
echo "    tail -f results/runs/final/xlmr-s13.log          # one run's steps and ETA"
echo "    nvidia-smi                                       # both GPUs busy?"
echo "If the pod restarts, run the same nohup line again: finished runs are skipped, interrupted ones resume."
