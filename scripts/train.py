"""Train a causal multitask switch predictor and evaluate it per language pair.

Examples
    # Update-1 preliminary run
    python scripts/train.py --backbone FacebookAI/xlm-roberta-base --train-per-pair 4000 --epochs 1 --tag xlmr-causal-prelim
    # Update-2 full-data run (one seed)
    python scripts/train.py --backbone FacebookAI/xlm-roberta-base --epochs 2 --seed 13 --tag update2/xlmr-s13
    # loss-weighting ablations: one task only, other fixed weights, or learned (uncertainty) weights
    python scripts/train.py --epochs 2 --lam-dur 0 --tag ablation/xlmr-swonly-s13
    python scripts/train.py --epochs 2 --loss-weighting uncertainty --tag ablation/xlmr-uncert-s13
    # speed test: 100 steps, small eval, prints the projected time per epoch
    python scripts/train.py --backbone Qwen/Qwen2.5-0.5B --max-steps 100 --eval-per-pair 50 --tag speedtest

Model selection: after every epoch the model is scored on dev (mean switch F1 over pairs, each pair at
its dev-best threshold); the best epoch is kept. Thresholds are tuned on dev, then applied once to test.
A duration-only run (--lam-sw 0) has no trained switch head, so it picks its epoch by dev duration accuracy.

Outputs in results/runs/<tag>/: results.json, loss_log.csv, pred_dev.csv.gz and pred_test.csv.gz (one row per decision),
and model.pt with --save. ckpt.pt is written during training (every --ckpt-minutes and after each
epoch) so --resume can continue after an interrupted session; it is removed when the run finishes.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.data import IGNORE, PAIRS  # noqa: E402
from cswitch.evaluation import cs_type_map, score_predictions, write_predictions  # noqa: E402
from cswitch.metrics import best_threshold, prf, universality  # noqa: E402
from cswitch.model import CausalSwitchModel, UncertaintyWeighting, multitask_loss  # noqa: E402
from cswitch.streaming import SwitchDataset, aligned_split, collate, length_bucketed_batches  # noqa: E402

PAIR_IDS = [p for p, *_ in PAIRS.values()]
PROCESSED = ROOT / "data" / "processed"


def parse_args():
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
    ap.add_argument("--loss-weighting", choices=["fixed", "uncertainty"], default="fixed",
                    help="fixed: lam_sw / lam_dur; uncertainty: learned task weights (Kendall et al., 2018)")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--pairs", default=None, help="comma-separated pair ids (default: every pair in PAIRS)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tag", default=None, help="run folder under results/runs/")
    ap.add_argument("--amp", choices=["auto", "off"], default="auto", help="mixed precision on CUDA")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (speed test)")
    ap.add_argument("--ckpt-minutes", type=float, default=30,
                    help="save a resume checkpoint this often (0 = only after each epoch)")
    ap.add_argument("--resume", action="store_true", help="continue from results/runs/<tag>/ckpt.pt")
    ap.add_argument("--save", action="store_true", help="keep the best weights as results/runs/<tag>/model.pt")
    ap.add_argument("--no-cache", action="store_true", help="don't cache aligned data in data/cache/")
    return ap.parse_args()


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_split(split, tok, args, cap, sample_seed):
    """Aligned dataset for one split over all pairs. cap > 0 keeps a random cap utterances per pair."""
    items = []
    stats = Counter()
    cache = None if args.no_cache else ROOT / "data" / "cache"
    for p in PAIR_IDS:
        its, st = aligned_split(PROCESSED / f"{p}.jsonl", split, tok, args.max_len, cache)
        its = list(its)
        if cap:
            # same subset as Update 1: shuffle all utterances of the split with the seed, take the first cap
            random.Random(sample_seed).shuffle(its)
            its = its[:cap]
            st = Counter(aligned=sum(len(x["kept"]) for x in its))
        items += its
        stats.update(st)
    return SwitchDataset(items, stats)


@torch.no_grad()
def predict(model, ds, tok, device, amp_ctx, batch_size=64):
    """One record per kept decision point: key, gold labels, P(switch), predicted duration bin."""
    model.eval()
    records = []
    # sort by length so batches have little padding (records carry their own keys, order doesn't matter)
    order = sorted(range(len(ds)), key=lambda j: len(ds.items[j]["input_ids"]))
    for i in range(0, len(order), batch_size):
        items = [ds.items[j] for j in order[i:i + batch_size]]
        batch = collate(items, tok.pad_token_id)
        with amp_ctx():
            sw, dur = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        p_sw = sw.float().softmax(-1)[..., 1].cpu()
        p_dur = dur.float().softmax(-1).cpu()
        d_hat = p_dur.argmax(-1)
        for r, item in enumerate(items):
            m = batch["y_sw"][r] != IGNORE
            ys = batch["y_sw"][r][m].tolist()
            ps = p_sw[r][m].tolist()
            yd = batch["y_dur"][r][m].tolist()
            dp = d_hat[r][m].tolist()
            pd = p_dur[r][m].tolist()
            # label positions are increasing in k, so they line up with item["kept"]
            for j, k in enumerate(item["kept"]):
                records.append({"pair": item["pair"], "row": item["row"], "turn": item["turn"], "k": k,
                                "y_sw": ys[j], "p_sw": ps[j], "y_dur": yd[j], "dur_pred": dp[j], "p_dur": pd[j]})
    model.train()
    return records


def dev_score(records):
    """Mean over pairs of the dev-best switch F1, plus duration accuracy (used to pick the best epoch)."""
    f1s = {}
    dur = {}
    for p in PAIR_IDS:
        recs = [r for r in records if r["pair"] == p]
        if not recs:
            continue
        gold = [r["y_sw"] for r in recs]
        score = [r["p_sw"] for r in recs]
        thr = best_threshold(gold, score)
        f1s[p] = prf(gold, [int(s >= thr) for s in score])["f1"]
        sw = [r for r in recs if r["y_sw"] == 1]
        dur[p] = sum(r["y_dur"] == r["dur_pred"] for r in sw) / max(len(sw), 1)
    return {"switch_f1": sum(f1s.values()) / len(f1s), "duration_acc": sum(dur.values()) / len(dur),
            "per_pair_f1": f1s}


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    global PAIR_IDS
    if args.pairs:  # e.g. the 5 Update-2 pairs
        PAIR_IDS = [p for p in PAIR_IDS if p in args.pairs.split(",")]
        assert len(PAIR_IDS) == len(args.pairs.split(",")), f"unknown pair in {args.pairs}"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    tag = args.tag or args.backbone.split("/")[-1]
    out = ROOT / "results" / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)

    # mixed precision: bf16 on Ampere+ GPUs, fp16 + grad scaling on older ones (T4, P100)
    use_amp = device == "cuda" and args.amp == "auto"
    amp_dtype = torch.float16
    if use_amp and torch.cuda.get_device_capability()[0] >= 8:
        amp_dtype = torch.bfloat16

    def amp_ctx():
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    t_data = time.time()
    # capped eval sets use a fixed sampling seed, so different training seeds are scored on the same points
    train_ds = load_split("train", tok, args, args.train_per_pair, args.seed)
    dev_ds = load_split("dev", tok, args, args.eval_per_pair, 13)
    test_ds = load_split("test", tok, args, args.eval_per_pair, 13)
    print(f"data: train={len(train_ds)} dev={len(dev_ds)} test={len(test_ds)} utterances "
          f"({time.time() - t_data:.0f}s)  alignment(train)={dict(train_ds.stats)}")

    model = CausalSwitchModel(args.backbone).to(device)
    pos = sum(y == 1 for x in train_ds.items for y in x["y_sw"])
    neg = sum(y == 0 for x in train_ds.items for y in x["y_sw"])
    sw_weight = torch.tensor([1.0, (neg / pos) ** 0.5], device=device)
    uncertainty = UncertaintyWeighting().to(device) if args.loss_weighting == "uncertainty" else None
    groups = [
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": model.head_parameters(), "lr": args.head_lr},
    ]
    if uncertainty is not None:  # no weight decay: it would pull the learned weights toward 1
        groups.append({"params": uncertainty.parameters(), "lr": args.head_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    select_by = "switch_f1" if args.lam_sw > 0 or uncertainty is not None else "duration_acc"
    steps_per_epoch = (len(train_ds) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    # training state (restored on --resume)
    state = {"epoch": 0, "batch": 0, "step": 0, "train_seconds": 0.0, "best_dev": -1.0, "best_epoch": -1,
             "dev_history": []}
    ckpt_path = out / "ckpt.pt"
    best_path = out / "best.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if uncertainty is not None:
            uncertainty.load_state_dict(ck["uncertainty"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"resumed from {ckpt_path}: epoch {state['epoch']} batch {state['batch']} step {state['step']}")

    def save_ckpt():
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "state": state,
                     "uncertainty": uncertainty.state_dict() if uncertainty is not None else None}, ckpt_path)

    def task_weights():
        return uncertainty.weights().tolist() if uncertainty is not None else [args.lam_sw, args.lam_dur]

    # loss log: on resume keep only the rows up to the checkpoint (steps after it get redone)
    old_rows = []
    if args.resume and state["step"] > 0 and (out / "loss_log.csv").exists():
        with open(out / "loss_log.csv") as f:
            old_rows = [r for r in csv.reader(f)][1:]
        old_rows = [r for r in old_rows if int(r[0]) <= state["step"]]
    log = open(out / "loss_log.csv", "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["step", "epoch", "loss", "loss_switch", "loss_duration", "sec", "w_switch", "w_duration"])
    logw.writerows(old_rows)

    print(f"device={device} amp={use_amp and str(amp_dtype)} steps/epoch={steps_per_epoch} total={total_steps}")
    model.train()
    stop = False
    t_start = time.time() - state["train_seconds"]
    last_ckpt = time.time()
    while state["epoch"] < args.epochs and not stop:
        ep = state["epoch"]
        batches = length_bucketed_batches(train_ds, args.batch_size, args.seed + ep)
        t_epoch = time.time()
        steps_this_session = 0
        for bi in range(state["batch"], len(batches)):
            batch = collate([train_ds[i] for i in batches[bi]], tok.pad_token_id)
            with amp_ctx():
                sw, dur = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss, l_sw, l_dur = multitask_loss(sw, dur, batch["y_sw"].to(device), batch["y_dur"].to(device),
                                                   args.lam_sw, args.lam_dur, sw_weight, uncertainty)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # the 2 uncertainty weights are not clipped
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state["step"] += 1
            state["batch"] = bi + 1
            steps_this_session += 1
            elapsed = time.time() - t_start
            w_sw, w_dur = task_weights()
            logw.writerow([state["step"], ep, f"{loss.item():.4f}", f"{l_sw.item():.4f}", f"{l_dur.item():.4f}",
                           f"{elapsed:.0f}", f"{w_sw:.4f}", f"{w_dur:.4f}"])
            if state["step"] % 50 == 0:
                log.flush()
                sec_step = (time.time() - t_epoch) / steps_this_session
                print(f"step {state['step']}/{total_steps} loss={loss.item():.3f} sw={l_sw.item():.3f} "
                      f"dur={l_dur.item():.3f} {sec_step:.2f}s/step, epoch ETA "
                      f"{sec_step * (len(batches) - bi - 1) / 60:.0f} min", flush=True)
            if args.max_steps and state["step"] >= args.max_steps:
                sec_step = (time.time() - t_epoch) / steps_this_session
                print(f"[speed test] {sec_step:.3f} s/step -> about {sec_step * steps_per_epoch / 60:.0f} min "
                      f"per full epoch, {sec_step * total_steps / 60:.0f} min for {args.epochs} epochs")
                state["sec_per_step"] = sec_step
                stop = True
                break
            if args.ckpt_minutes > 0 and (time.time() - last_ckpt) / 60 >= args.ckpt_minutes:
                state["train_seconds"] = time.time() - t_start
                save_ckpt()
                last_ckpt = time.time()
        if stop:
            break
        state["sec_per_step"] = (time.time() - t_epoch) / max(steps_this_session, 1)

        # end of epoch: score on dev, keep the best epoch
        dev = dev_score(predict(model, dev_ds, tok, device, amp_ctx))
        dev["epoch"] = ep
        state["dev_history"].append(dev)
        dev["task_weights"] = task_weights()
        print(f"epoch {ep} dev: switch F1={dev['switch_f1']:.4f} duration acc={dev['duration_acc']:.4f} "
              f"task weights={dev['task_weights']}", flush=True)
        if dev[select_by] > state["best_dev"]:
            state["best_dev"] = dev[select_by]
            state["best_epoch"] = ep
            save_atomic(model.state_dict(), best_path)
        state["epoch"] = ep + 1
        state["batch"] = 0
        state["train_seconds"] = time.time() - t_start
        save_ckpt()
        last_ckpt = time.time()
    log.close()
    state["train_seconds"] = time.time() - t_start

    # final evaluation with the best epoch (speed tests just use the current weights)
    if best_path.exists() and not stop:
        model.load_state_dict(torch.load(best_path, map_location=device))
    dev_recs = predict(model, dev_ds, tok, device, amp_ctx)
    test_recs = predict(model, test_ds, tok, device, amp_ctx)
    thresholds = {}
    for p in PAIR_IDS:
        recs = [r for r in dev_recs if r["pair"] == p]
        thresholds[p] = best_threshold([r["y_sw"] for r in recs], [r["p_sw"] for r in recs])
    write_predictions(out / "pred_dev.csv.gz", dev_recs)
    write_predictions(out / "pred_test.csv.gz", test_recs)
    preds = {(r["pair"], r["row"], r["turn"], r["k"]): r for r in test_recs}
    per_pair = score_predictions(preds, thresholds, cs_type_map(PROCESSED, PAIR_IDS, "test"))
    per_pair = {p: per_pair[p] for p in PAIR_IDS if p in per_pair}
    summary = {"switch": universality({p: r["f1"] for p, r in per_pair.items()}),
               "duration": universality({p: r["duration_acc"] for p, r in per_pair.items()})}
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else device
    json.dump({"args": vars(args), "device": gpu, "amp": bool(use_amp), "speed_test": stop,
               "alignment": {"train": train_ds.stats, "test": test_ds.stats},
               "train_size": len(train_ds), "steps": state["step"], "train_seconds": state["train_seconds"],
               "sec_per_step": state.get("sec_per_step"), "best_epoch": state["best_epoch"], "select_by": select_by,
               "task_weights_final": task_weights(),
               "dev_history": state["dev_history"], "per_pair": per_pair, "summary": summary},
              open(out / "results.json", "w"), indent=1)
    for p, r in per_pair.items():
        print(f"{p}: F1={r['f1']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} dur_acc={r['duration_acc']:.3f}")
    print(summary)

    # clean up the big files
    if ckpt_path.exists():
        ckpt_path.unlink()
    if best_path.exists():
        if args.save:
            os.replace(best_path, out / "model.pt")
        else:
            best_path.unlink()
    elif args.save:
        torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
