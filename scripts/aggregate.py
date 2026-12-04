"""Combine training runs into report tables -> <out>/summary.json + summary.md

- Every run is re-scored on the COMMON decision set (decisions kept by every backbone's tokenizer),
  with the threshold that run tuned on its own dev set. Baselines are scored on the same set.
- Seeds of the same backbone are combined as mean ± sd.
- Paired bootstrap (resampling test decisions within each pair) gives a 95% CI for the difference in
  mean F1 between two backbones.

    python scripts/aggregate.py                      # results/runs/update2 -> results/update2
    python scripts/aggregate.py --runs results/runs/final,results/runs/ablation --out results/final
    python scripts/aggregate.py --runs results/runs/smoke --out results/smoke_summary
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.baselines import run_baselines  # noqa: E402
from cswitch.data import PAIRS  # noqa: E402
from cswitch.evaluation import common_keys, cs_type_map, read_predictions, score_predictions  # noqa: E402
from cswitch.metrics import mean_sd, universality  # noqa: E402

PAIR_IDS = [p for p, *_ in PAIRS.values()]
PROCESSED = ROOT / "data" / "processed"
MODEL_ORDER = ["xlmr", "mbert", "qwen", "bloom"]
MODEL_LABEL = {"xlmr": "XLM-R (causal mask)", "mbert": "mBERT (causal mask)",
               "qwen": "Qwen2.5-0.5B (native causal)", "bloom": "BLOOM-560m (native causal)"}
# loss-weighting ablation on XLM-R (lambda = (1, 1) is "xlmr" itself)
ABLATION = {"xlmr-swonly": "switch only (λ_dur = 0)", "xlmr-duronly": "duration only (λ_sw = 0)",
            "xlmr-dur0.5": "λ_dur = 0.5", "xlmr-dur2": "λ_dur = 2", "xlmr-uncert": "learned (uncertainty)"}
MODEL_LABEL.update({k: f"XLM-R, {v}" for k, v in ABLATION.items()})


def load_runs(runs_dir):
    """{model name: [run, ...]} for every finished run folder named <model>-s<seed> (runs_dir: comma-separated)."""
    runs = defaultdict(list)
    for res_path in sorted(p for d in str(runs_dir).split(",") for p in Path(d).glob("*/results.json")):
        res = json.load(open(res_path))
        if res.get("speed_test"):
            continue
        name, _, seed = res_path.parent.name.rpartition("-s")
        runs[name].append({
            "dir": res_path.parent, "seed": int(seed), "backbone": res["args"]["backbone"], "res": res,
            "thresholds": {p: r["threshold"] for p, r in res["per_pair"].items()},
            "preds": read_predictions(res_path.parent / "pred_test.csv.gz"),
        })
    return dict(runs)


def run_pairs(runs):
    """The pairs every run was scored on, in PAIRS order (Update 2 runs have 5, final-stage runs 12)."""
    return [p for p, *_ in PAIRS.values() if all(p in r["thresholds"] for rs in runs.values() for r in rs)]


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def paired_bootstrap(run_a, run_b, keys, n_boot=1000, seed=0):
    """95% CI of mean-over-pairs F1(A) - F1(B), resampling decisions within each pair."""
    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_boot)
    point = 0.0
    for pair in PAIR_IDS:
        ks = sorted(k for k in keys if k[0] == pair)  # sorted: set order changes with PYTHONHASHSEED
        gold = np.array([run_a["preds"][k]["y_sw"] for k in ks], dtype=bool)
        pa = np.array([run_a["preds"][k]["p_sw"] >= run_a["thresholds"][pair] for k in ks])
        pb = np.array([run_b["preds"][k]["p_sw"] >= run_b["thresholds"][pair] for k in ks])
        n = len(ks)

        def f1(g, p):
            return f1_from_counts((g & p).sum(-1), (~g & p).sum(-1), (g & ~p).sum(-1))

        point += (f1(gold, pa) - f1(gold, pb)) / len(PAIR_IDS)
        for start in range(0, n_boot, 100):  # chunks keep memory small
            idx = rng.integers(0, n, size=(min(100, n_boot - start), n))
            g = gold[idx]
            diffs[start:start + len(idx)] += (f1(g, pa[idx]) - f1(g, pb[idx])) / len(PAIR_IDS)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "p_a_not_better": float((diffs <= 0).mean())}


def fmt(ms, digits=3):
    if ms["n"] > 1:
        return f"{ms['mean']:.{digits}f} ± {ms['sd']:.{digits}f}"
    return f"{ms['mean']:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs" / "update2"))
    ap.add_argument("--out", default=str(ROOT / "results" / "update2"))
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs)
    global PAIR_IDS
    PAIR_IDS = run_pairs(runs)
    models = [m for m in MODEL_ORDER if m in runs] + [m for m in runs if m not in MODEL_ORDER]
    backbones = sorted({r["backbone"] for m in models for r in runs[m]})
    print("runs:", {m: [r["seed"] for r in runs[m]] for m in models}, "pairs:", PAIR_IDS)

    # common decision set
    cache = ROOT / "data" / "cache"
    test_common = common_keys(PROCESSED, PAIR_IDS, "test", backbones, args.max_len, cache)
    dev_common = common_keys(PROCESSED, PAIR_IDS, "dev", backbones, args.max_len, cache)
    n_tokenizer_common = len(test_common)
    for m in models:
        for r in runs[m]:
            cover = len(test_common & r["preds"].keys()) / max(len(test_common), 1)
            if cover < 0.99:
                print(f"warning: {r['dir'].name} covers only {cover:.1%} of the common set (capped eval?)")
            test_common &= r["preds"].keys()
    print(f"common test decisions: {len(test_common)} (tokenizer-common {n_tokenizer_common})")
    cs_type_of = cs_type_map(PROCESSED, PAIR_IDS, "test")

    # per run scores on the common set
    summary = {"common_set": {"test_decisions": len(test_common), "backbones": backbones,
                              "per_pair": {p: sum(k[0] == p for k in test_common) for p in PAIR_IDS}},
               "models": {}}
    for m in models:
        per_run = []
        for r in runs[m]:
            pp = score_predictions(r["preds"], r["thresholds"], cs_type_of, test_common)
            per_run.append({"seed": r["seed"], "per_pair": pp,
                            "switch": universality({p: pp[p]["f1"] for p in PAIR_IDS}),
                            "duration": universality({p: pp[p]["duration_acc"] for p in PAIR_IDS})})
        agg = {"label": MODEL_LABEL.get(m, m), "backbone": runs[m][0]["backbone"], "seeds": [r["seed"] for r in runs[m]],
               "per_pair": {}, "cs_type": {}}
        for p in PAIR_IDS:
            agg["per_pair"][p] = {k: mean_sd([x["per_pair"][p][k] for x in per_run])
                                  for k in ("f1", "precision", "recall", "duration_acc", "macro_f1_cs_type")}
        agg["mean_f1"] = mean_sd([x["switch"]["mean_f1"] for x in per_run])
        agg["sigma_universality"] = mean_sd([x["switch"]["sigma_universality"] for x in per_run])
        agg["mean_duration_acc"] = mean_sd([x["duration"]["mean_f1"] for x in per_run])
        agg["sigma_duration"] = mean_sd([x["duration"]["sigma_universality"] for x in per_run])
        agg["macro_f1_cs_type"] = mean_sd([np.mean([x["per_pair"][p]["macro_f1_cs_type"] for p in PAIR_IDS])
                                           for x in per_run])
        types = sorted({t for x in per_run for p in PAIR_IDS for t in x["per_pair"][p]["f1_by_cs_type"]})
        for t in types:
            agg["cs_type"][t] = mean_sd([np.mean([x["per_pair"][p]["f1_by_cs_type"][t] for p in PAIR_IDS
                                                  if t in x["per_pair"][p]["f1_by_cs_type"]]) for x in per_run])
        # own aligned set + training info, straight from results.json
        agg["own_set_mean_f1"] = mean_sd([r["res"]["summary"]["switch"]["mean_f1"] for r in runs[m]])
        agg["training"] = [{"seed": r["seed"], "device": r["res"].get("device"), "train_utterances": r["res"]["train_size"],
                            "steps": r["res"]["steps"], "hours": r["res"]["train_seconds"] / 3600,
                            "best_epoch": r["res"].get("best_epoch"), "dev_history": r["res"].get("dev_history")}
                           for r in runs[m]]
        agg["task_weights_final"] = [r["res"].get("task_weights_final") for r in runs[m]]
        agg["runs"] = per_run
        summary["models"][m] = agg

    # baselines on the same decisions
    print("baselines on the common set ...")
    summary["baselines"] = run_baselines(PROCESSED, PAIR_IDS, dev_common, test_common, verbose=False)

    # paired bootstrap (first seed of each): between backbones, and each ablation run against lambda = (1, 1)
    summary["bootstrap"] = {}
    backbone_models = [m for m in models if m in MODEL_ORDER]
    pairs = [(a, b) for i, a in enumerate(backbone_models) for b in backbone_models[i + 1:]]
    pairs += [(a, "xlmr") for a in models if a in ABLATION and a != "xlmr-duronly" and "xlmr" in runs]
    for a, b in pairs:
        ra = min(runs[a], key=lambda r: r["seed"])
        rb = min(runs[b], key=lambda r: r["seed"])
        summary["bootstrap"][f"{a} - {b}"] = paired_bootstrap(ra, rb, test_common, args.n_boot)

    # Update-1 preliminary run for reference (scored on its own aligned set, 4k utt/pair, 1 epoch)
    prelim = ROOT / "results" / "runs" / "xlmr-causal-prelim" / "results.json"
    if prelim.exists() and all(p in json.load(open(prelim))["per_pair"] for p in PAIR_IDS):
        pr = json.load(open(prelim))
        summary["update1_prelim"] = {"per_pair_f1": {p: pr["per_pair"][p]["f1"] for p in PAIR_IDS},
                                     **pr["summary"]["switch"],
                                     "duration_mean": pr["summary"]["duration"]["mean_f1"]}

    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    write_markdown(summary, models, out / "summary.md")
    print("wrote", out / "summary.json", "and", out / "summary.md")


def write_markdown(s, models, path):
    L = []
    cs = s["common_set"]
    L.append(f"# Results on {len(PAIR_IDS)} pairs (common decision set: {cs['test_decisions']:,} test decisions)\n")
    L.append("Scored on the test decisions kept by every tokenizer (" + ", ".join(cs["backbones"]) + "). "
             "Thresholds tuned on dev. Mean ± sd over seeds.\n")

    L.append("## Switch F1 per pair\n")
    L.append("| Method | " + " | ".join(PAIR_IDS) + " | Mean F1 | σ_universality |")
    L.append("|---" * (len(PAIR_IDS) + 3) + "|")
    bl = s["baselines"]
    for name in ("B0 all-switch", "B1 current-LID", "B2 current-LID + is-punct", "B3 current-token identity"):
        per = bl["per_pair"][name]
        L.append(f"| {name} | " + " | ".join(f"{per[p]['f1']:.3f}" for p in PAIR_IDS) +
                 f" | {bl['summary'][name]['mean_f1']:.3f} | {bl['summary'][name]['sigma_universality']:.3f} |")
    for m in models:
        a = s["models"][m]
        L.append(f"| {a['label']} (n={len(a['seeds'])}) | " + " | ".join(fmt(a["per_pair"][p]["f1"]) for p in PAIR_IDS) +
                 f" | {fmt(a['mean_f1'])} | {fmt(a['sigma_universality'])} |")

    L.append("\n## Precision / recall per pair\n")
    L.append("| Model | | " + " | ".join(PAIR_IDS) + " |")
    L.append("|---" * (len(PAIR_IDS) + 2) + "|")
    for m in models:
        a = s["models"][m]
        for k in ("precision", "recall"):
            L.append(f"| {a['label']} | {k} | " + " | ".join(fmt(a["per_pair"][p][k]) for p in PAIR_IDS) + " |")

    L.append("\n## Duration accuracy at gold switch points\n")
    L.append("| Method | " + " | ".join(PAIR_IDS) + " | Mean | σ |")
    L.append("|---" * (len(PAIR_IDS) + 3) + "|")
    for name in ("D0 duration majority", "D1 duration majority | direction"):
        per = bl["per_pair"][name]
        label = name.replace("|", "given")  # a raw | would break the markdown table
        L.append(f"| {label} | " + " | ".join(f"{per[p]['acc']:.3f}" for p in PAIR_IDS) +
                 f" | {bl['summary'][name]['mean_f1']:.3f} | {bl['summary'][name]['sigma_universality']:.3f} |")
    for m in models:
        a = s["models"][m]
        L.append(f"| {a['label']} | " + " | ".join(fmt(a["per_pair"][p]["duration_acc"]) for p in PAIR_IDS) +
                 f" | {fmt(a['mean_duration_acc'])} | {fmt(a['sigma_duration'])} |")

    types = sorted({t for m in models for t in s["models"][m]["cs_type"]})
    if types:
        L.append("\n## F1 by switch type (mean over pairs)\n")
        L.append("| Method | " + " | ".join(types) + " | Macro |")
        L.append("|---" * (len(types) + 2) + "|")
        for name in ("B2 current-LID + is-punct", "B3 current-token identity"):
            per = bl["per_pair"][name]
            vals = [np.mean([per[p]["f1_by_cs_type"].get(t, np.nan) for p in PAIR_IDS]) for t in types]
            macro = np.mean([per[p]["macro_f1_cs_type"] for p in PAIR_IDS])
            L.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {macro:.3f} |")
        for m in models:
            a = s["models"][m]
            L.append(f"| {a['label']} | " + " | ".join(fmt(a["cs_type"][t]) if t in a["cs_type"] else "–" for t in types) +
                     f" | {fmt(a['macro_f1_cs_type'])} |")

    abl = [m for m in models if m in ABLATION or m == "xlmr"]
    if any(m in ABLATION for m in abl):
        L.append("\n## Loss-weighting ablation (XLM-R, L = λ_sw·L_switch + λ_dur·L_duration)\n")
        L.append("A head that is not trained is shown as –. Learned weights are exp(−s) at the end of training, "
                 "mean over seeds.\n")
        L.append("| Setting | Switch F1 | σ_universality | Duration acc. | σ_duration | Final weights (switch, duration) |")
        L.append("|---|---|---|---|---|---|")
        for m in abl:
            a = s["models"][m]
            sw = "–" if m == "xlmr-duronly" else fmt(a["mean_f1"])
            sg = "–" if m == "xlmr-duronly" else fmt(a["sigma_universality"])
            du = "–" if m == "xlmr-swonly" else fmt(a["mean_duration_acc"])
            sd = "–" if m == "xlmr-swonly" else fmt(a["sigma_duration"])
            w = [x for x in a.get("task_weights_final", []) if x]
            ws = f"{np.mean([x[0] for x in w]):.2f}, {np.mean([x[1] for x in w]):.2f}" if w else "1, 1"
            label = "λ = (1, 1) (main run)" if m == "xlmr" else ABLATION[m]
            L.append(f"| {label} | {sw} | {sg} | {du} | {sd} | {ws} |")

    if s["bootstrap"]:
        L.append("\n## Paired bootstrap, mean F1 difference (first seed of each model)\n")
        L.append("| A − B | Difference | 95% CI | P(A ≤ B) |")
        L.append("|---|---|---|---|")
        for k, v in s["bootstrap"].items():
            L.append(f"| {k} | {v['diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p_a_not_better']:.3f} |")

    L.append("\n## Training\n")
    L.append("| Model | Seed | Device | Train utterances | Steps | Hours | Best epoch | Dev F1 per epoch |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in models:
        for t in s["models"][m]["training"]:
            hist = ", ".join(f"{h['switch_f1']:.3f}" for h in (t["dev_history"] or []))
            L.append(f"| {s['models'][m]['label']} | {t['seed']} | {t['device']} | {t['train_utterances']:,} | {t['steps']:,} | "
                     f"{t['hours']:.2f} | {t['best_epoch']} | {hist} |")

    if "update1_prelim" in s:
        u = s["update1_prelim"]
        L.append(f"\nUpdate 1 preliminary XLM-R (4k utt/pair, 1 epoch, own aligned set): mean F1 {u['mean_f1']:.3f}, "
                 f"σ {u['sigma_universality']:.3f}, duration {u['duration_mean']:.3f}.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
