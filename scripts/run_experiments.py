"""Run an experiment grid on all available GPUs.

Every run uses the FULL training set of every pair in cswitch.data.PAIRS and full dev/test. Jobs are spread over
the GPUs (one job per GPU at a time, longest jobs first). Finished runs (results.json present) are skipped and
interrupted runs continue from their checkpoint, so the script can simply be started again in a new session.

Grids (--grid, several can be given comma-separated):
    final     4 backbones x 3 seeds on the 12 final-stage pairs -> results/runs/final/
    ablation  loss weighting on XLM-R, 3 seeds each              -> results/runs/ablation/
              (lambda = (1, 1) is final/xlmr, so it is not trained again)
    update2   the Update-2 grid (5 pairs)                        -> results/runs/update2/

    python scripts/run_experiments.py --grid final,ablation --dry-run   # show the plan
    python scripts/run_experiments.py --grid final,ablation             # run everything
    python scripts/run_experiments.py --grid final --only xlmr,mbert    # a subset
    python scripts/run_experiments.py --speed-test                      # 100 steps per backbone, time per epoch
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs" / "update2"

EPOCHS = 2
# name, backbone, seeds, extra train.py args, relative cost per run (used to balance the GPU queues)
SEEDS = [13, 14, 15]
XLMR = "FacebookAI/xlm-roberta-base"
UPDATE2_PAIRS = ["--pairs", "zh-en,hi-en,ar-en,ja-en,ru-en"]
BACKBONES = [
    # bidirectionally pretrained encoders + causal mask
    ("xlmr", XLMR, SEEDS, [], 1.0),
    ("mbert", "google-bert/bert-base-multilingual-cased", SEEDS, [], 0.9),
    # natively causal decoder LMs (larger, so a lower backbone learning rate)
    ("qwen", "Qwen/Qwen2.5-0.5B", SEEDS, ["--lr", "2e-5"], 4.0),
    ("bloom", "bigscience/bloom-560m", SEEDS, ["--lr", "2e-5"], 4.0),
]
GRIDS = {
    "update2": [(n, b, s, extra + UPDATE2_PAIRS, c) for n, b, s, extra, c in BACKBONES],
    "final": BACKBONES,
    # L = lam_sw * L_switch + lam_dur * L_duration on XLM-R: single-task heads, other fixed weights, learned weights
    "ablation": [
        ("xlmr-swonly", XLMR, SEEDS, ["--lam-dur", "0"], 1.0),
        ("xlmr-duronly", XLMR, SEEDS, ["--lam-sw", "0"], 1.0),
        ("xlmr-dur0.5", XLMR, SEEDS, ["--lam-dur", "0.5"], 1.0),
        ("xlmr-dur2", XLMR, SEEDS, ["--lam-dur", "2"], 1.0),
        ("xlmr-uncert", XLMR, SEEDS, ["--loss-weighting", "uncertainty"], 1.0),
    ],
}


def build_jobs(args):
    only = set(args.only.split(",")) if args.only else None
    jobs = []
    grid = [("speedtest", g) for g in BACKBONES] if args.speed_test else \
        [(group, g) for group in args.grid.split(",") for g in GRIDS[group]]
    for group, (name, backbone, seeds, extra, cost) in grid:
        if only and name not in only:
            continue
        if args.speed_test:
            tag = f"speedtest/{name}"
            cmd = ["--backbone", backbone, "--epochs", str(EPOCHS), "--max-steps", "100", "--eval-per-pair", "20",
                   "--tag", tag] + extra
            jobs.append({"tag": tag, "cmd": cmd, "cost": 1.0})
            continue
        for seed in seeds:
            tag = f"{group}/{name}-s{seed}"
            # --save keeps the weights, so later evaluation or the demo never needs retraining. Ablation runs
            # keep only their predictions (15 more XLM-R checkpoints would be ~16 GB on the pod volume).
            cmd = ["--backbone", backbone, "--epochs", str(EPOCHS), "--seed", str(seed), "--tag", tag,
                   "--resume"] + (["--save"] if group != "ablation" else []) + extra
            jobs.append({"tag": tag, "cmd": cmd, "cost": cost})
    return jobs


def is_done(tag):
    res = ROOT / "results" / "runs" / tag / "results.json"
    if not res.exists():
        return False
    return not json.load(open(res)).get("speed_test", False)


def assign(jobs, n_gpus):
    """Longest job first, always to the GPU queue with the least total cost so far."""
    queues = [[] for _ in range(n_gpus)]
    load = [0.0] * n_gpus
    for job in sorted(jobs, key=lambda j: -j["cost"]):
        g = load.index(min(load))
        queues[g].append(job)
        load[g] += job["cost"]
    return queues


def run_queue(gpu, queue, failed):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)  # one GPU per queue (ignored on a Mac)
    for job in queue:
        log_path = ROOT / "results" / "runs" / (job["tag"] + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[gpu {gpu}] start {job['tag']}  (log: {log_path.relative_to(ROOT)})", flush=True)
        with open(log_path, "a") as log:
            rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "train.py")] + job["cmd"],
                                 stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        status = "done" if rc == 0 else f"FAILED (exit {rc})"
        if rc != 0:
            failed.append(job["tag"])
        print(f"[gpu {gpu}] {status} {job['tag']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="final", help=f"comma-separated, from {sorted(GRIDS)}")
    ap.add_argument("--only", default=None, help="comma-separated run names from the grid (xlmr, mbert, ...)")
    ap.add_argument("--gpus", type=int, default=None, help="number of GPUs to use (default: all)")
    ap.add_argument("--speed-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    n_gpus = args.gpus
    if n_gpus is None:
        import torch
        n_gpus = max(torch.cuda.device_count(), 1)

    jobs = [j for j in build_jobs(args) if args.speed_test or not is_done(j["tag"])]
    queues = assign(jobs, n_gpus)
    for g, q in enumerate(queues):
        print(f"GPU {g}: " + ", ".join(j["tag"] for j in q))
    if args.dry_run:
        for j in jobs:
            print("python scripts/train.py " + " ".join(j["cmd"]))
        return

    failed = []
    threads = []
    for g, q in enumerate(queues):
        t = threading.Thread(target=run_queue, args=(g, q, failed))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    print("all jobs finished" if not failed else f"failed: {failed} (run again to resume)")


if __name__ == "__main__":
    main()
