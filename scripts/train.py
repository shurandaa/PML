"""Train a causal multitask switch predictor and evaluate per pair.

Example (Update-1 preliminary run):
    python scripts/train.py --backbone FacebookAI/xlm-roberta-base --train-per-pair 3000 --epochs 1
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.data import IGNORE, PAIRS, read_processed  # noqa: E402
from cswitch.metrics import accuracy, best_threshold, macro_f1_by_group, prf, universality  # noqa: E402
from cswitch.model import CausalSwitchModel, multitask_loss  # noqa: E402
from cswitch.streaming import SwitchDataset, collate, length_bucketed_batches  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="FacebookAI/xlm-roberta-base")
ap.add_argument("--train-per-pair", type=int, default=0, help="0 = all training utterances")
ap.add_argument("--eval-per-pair", type=int, default=0, help="0 = full dev/test")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--head-lr", type=float, default=1e-3)
ap.add_argument("--lam-sw", type=float, default=1.0)
ap.add_argument("--lam-dur", type=float, default=1.0)
ap.add_argument("--max-len", type=int, default=128)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--tag", default=None)
ap.add_argument("--save", action="store_true", help="save model weights to results/runs/<tag>/model.pt")
args = ap.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tag = args.tag or args.backbone.split("/")[-1]
out = ROOT / "results" / "runs" / tag
out.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.backbone)
pairs = [p for p, *_ in PAIRS.values()]


def load(split, cap):
    utts = []
    for p in pairs:
        u = list(read_processed(ROOT / "data" / "processed" / f"{p}.jsonl", split))
        random.Random(args.seed).shuffle(u)
        utts += u[:cap] if cap else u
    return SwitchDataset(utts, tok, args.max_len)


train_ds, dev_ds, test_ds = load("train", args.train_per_pair), load("dev", args.eval_per_pair), load("test", args.eval_per_pair)
print("alignment (train):", dict(train_ds.stats))

model = CausalSwitchModel(args.backbone).to(device)
pos = sum(y == 1 for x in train_ds.items for y in x["y_sw"])
neg = sum(y == 0 for x in train_ds.items for y in x["y_sw"])
sw_weight = torch.tensor([1.0, (neg / pos) ** 0.5], device=device)
head_params = list(model.switch_head.parameters()) + list(model.duration_head.parameters())
opt = torch.optim.AdamW([
    {"params": model.encoder.parameters(), "lr": args.lr},
    {"params": head_params, "lr": args.head_lr},
], weight_decay=0.01)
steps = args.epochs * ((len(train_ds) + args.batch_size - 1) // args.batch_size)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

log = open(out / "loss_log.csv", "w", newline="")
logw = csv.writer(log)
logw.writerow(["step", "epoch", "loss", "loss_switch", "loss_duration", "sec"])
step, t0 = 0, time.time()
for ep in range(args.epochs):
    model.train()
    for b in length_bucketed_batches(train_ds, args.batch_size, args.seed + ep):
        batch = collate([train_ds[i] for i in b], tok.pad_token_id)
        sw, dur = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        loss, l_sw, l_dur = multitask_loss(sw, dur, batch["y_sw"].to(device), batch["y_dur"].to(device),
                                           args.lam_sw, args.lam_dur, sw_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        logw.writerow([step, ep, f"{loss.item():.4f}", f"{l_sw.item():.4f}", f"{l_dur.item():.4f}", f"{time.time() - t0:.0f}"])
        if step % 50 == 0:
            log.flush()
            print(f"step {step}/{steps} loss={loss.item():.3f} sw={l_sw.item():.3f} dur={l_dur.item():.3f} {time.time() - t0:.0f}s")
log.close()
if args.save:
    torch.save(model.state_dict(), out / "model.pt")


@torch.no_grad()
def predict(ds):
    model.eval()
    rec = defaultdict(lambda: defaultdict(list))
    for i in range(0, len(ds), 64):
        batch = collate(ds.items[i:i + 64], tok.pad_token_id)
        sw, dur = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        p_sw = sw.softmax(-1)[..., 1].cpu()
        d_hat = dur.argmax(-1).cpu()
        for r in range(len(batch["pair"])):
            m = batch["y_sw"][r] != IGNORE
            R = rec[batch["pair"][r]]
            R["gold"] += batch["y_sw"][r][m].tolist()
            R["score"] += p_sw[r][m].tolist()
            R["dur_gold"] += batch["y_dur"][r][m].tolist()
            R["dur_pred"] += d_hat[r][m].tolist()
            R["cs_type"] += [batch["cs_type"][r]] * int(m.sum())
    return rec


dev, test = predict(dev_ds), predict(test_ds)
results = {}
for p in pairs:
    thr = best_threshold(dev[p]["gold"], dev[p]["score"])
    T = test[p]
    pred = [int(s >= thr) for s in T["score"]]
    macro, per_type = macro_f1_by_group(T["gold"], pred, T["cs_type"])
    sw_idx = [i for i, g in enumerate(T["gold"]) if g == 1]
    results[p] = {**prf(T["gold"], pred), "threshold": thr, "macro_f1_cs_type": macro, "f1_by_cs_type": per_type,
                  "duration_acc": accuracy([T["dur_gold"][i] for i in sw_idx], [T["dur_pred"][i] for i in sw_idx]),
                  "n_test_decisions": len(T["gold"])}
summary = {"switch": universality({p: r["f1"] for p, r in results.items()}),
           "duration": universality({p: r["duration_acc"] for p, r in results.items()})}
json.dump({"args": vars(args), "alignment": {"train": train_ds.stats, "test": test_ds.stats},
           "train_size": len(train_ds), "steps": step, "train_seconds": time.time() - t0,
           "per_pair": results, "summary": summary}, open(out / "results.json", "w"), indent=1)
for p, r in results.items():
    print(f"{p}: F1={r['f1']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} dur_acc={r['duration_acc']:.3f}")
print(summary)
