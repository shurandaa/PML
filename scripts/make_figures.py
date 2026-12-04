"""Report and slide figures -> <summary>/figures/*.png and *.pdf (default: Update 2; final stage:
    python scripts/make_figures.py --summary results/final --runs results/runs/final)

Reads results/update2/summary.json, error_analysis.json and the loss logs of the runs.
Run scripts/aggregate.py and scripts/error_analysis.py first.

    python scripts/make_figures.py
    python scripts/make_figures.py --summary results/smoke_summary --runs results/runs/smoke
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAIR_IDS = ["zh-en", "hi-en", "ar-en", "ja-en", "ru-en"]  # replaced in main() by the summary's own pairs

# models get the first four categorical slots in fixed order (validated for adjacent bars and lines);
# baselines stay gray. No scatter of 4 colors: 4 hues cannot all be told apart pairwise.
MODEL_COLOR = {"xlmr": "#2a78d6", "mbert": "#eb6834", "qwen": "#1baf7a", "bloom": "#eda100"}
BASELINE_STYLE = {"B2 current-LID + is-punct": ("#c9c8c2", "//"), "B3 current-token identity": ("#8f8d86", None),
                  "D1 duration majority | direction": ("#8f8d86", None)}
BASELINE_SHORT = {"B2 current-LID + is-punct": "B2 LID + punct", "B3 current-token identity": "B3 token identity",
                  "D1 duration majority | direction": "D1 majority | direction"}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def grouped_bars(ax, groups, series, ylabel):
    """series: list of (label, values, errors or None, color, hatch)."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (label, vals, errs, color, hatch) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=1.5, label=label)
        if errs is not None and any(e > 0 for e in errs):
            ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    style_axes(ax)


def model_series(s, models, getter):
    out = []
    for m in models:
        a = s["models"][m]
        vals, errs = getter(a)
        label = a["label"] + (f" (n={len(a['seeds'])})" if len(a["seeds"]) > 1 else "")
        out.append((label, vals, errs, MODEL_COLOR.get(m, "#6250d6"), None))
    return out


def fig_f1_per_pair(s, models, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    series = []
    for name in ("B2 current-LID + is-punct", "B3 current-token identity"):
        color, hatch = BASELINE_STYLE[name]
        series.append((BASELINE_SHORT[name], [s["baselines"]["per_pair"][name][p]["f1"] for p in PAIR_IDS], None,
                       color, hatch))
    series += model_series(s, models, lambda a: ([a["per_pair"][p]["f1"]["mean"] for p in PAIR_IDS],
                                                 [a["per_pair"][p]["f1"]["sd"] for p in PAIR_IDS]))
    grouped_bars(ax, PAIR_IDS, series, "Switch F1 (test)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_title("Anticipatory switch F1 per language pair", fontsize=10, color=INK, loc="left")
    save(fig, out, "f1_per_pair")


def fig_universality(s, models, out):
    """Two panels with methods on the y axis: mean F1 (higher is better) and σ_universality (lower is better)."""
    names, colors, hatches = [], [], []
    f1_m, f1_e, sg_m, sg_e = [], [], [], []
    for name in ("B2 current-LID + is-punct", "B3 current-token identity"):
        b = s["baselines"]["summary"][name]
        names.append(BASELINE_SHORT[name])
        colors.append(BASELINE_STYLE[name][0])
        hatches.append(BASELINE_STYLE[name][1])
        f1_m.append(b["mean_f1"])
        f1_e.append(0.0)
        sg_m.append(b["sigma_universality"])
        sg_e.append(0.0)
    for m in models:
        a = s["models"][m]
        names.append(MODEL_LABEL_SHORT.get(m, m))
        colors.append(MODEL_COLOR.get(m))
        hatches.append(None)
        f1_m.append(a["mean_f1"]["mean"])
        f1_e.append(a["mean_f1"]["sd"])
        sg_m.append(a["sigma_universality"]["mean"])
        sg_e.append(a["sigma_universality"]["sd"])
    y = np.arange(len(names))[::-1]  # first method on top
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.45 * len(names) + 1.2), sharey=True)
    panels = [(axes[0], f1_m, f1_e, f"Mean switch F1 over {len(PAIR_IDS)} pairs (higher is better)"),
              (axes[1], sg_m, sg_e, "σ_universality across pairs (lower is better)")]
    for ax, vals, errs, title in panels:
        for i in range(len(names)):
            ax.barh(y[i], vals[i], 0.7, color=colors[i], hatch=hatches[i], edgecolor=SURFACE, linewidth=1.5)
            if errs[i] > 0:
                ax.errorbar(vals[i], y[i], xerr=errs[i], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            ax.text(vals[i] + errs[i], y[i], f"  {vals[i]:.3f}", va="center", fontsize=8, color=INK_2)
        style_axes(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.25)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9, color=INK)
    save(fig, out, "universality")


def fig_duration(s, models, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    name = "D1 duration majority | direction"
    color, hatch = BASELINE_STYLE[name]
    series = [(BASELINE_SHORT[name], [s["baselines"]["per_pair"][name][p]["acc"] for p in PAIR_IDS], None, color, hatch)]
    series += model_series(s, models, lambda a: ([a["per_pair"][p]["duration_acc"]["mean"] for p in PAIR_IDS],
                                                 [a["per_pair"][p]["duration_acc"]["sd"] for p in PAIR_IDS]))
    grouped_bars(ax, PAIR_IDS, series, "Duration accuracy at gold switches")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_title("Burst-length prediction (Small / Medium / Large)", fontsize=10, color=INK, loc="left")
    save(fig, out, "duration_per_pair")


def fig_cs_type(s, models, out):
    types = sorted({t for m in models for t in s["models"][m]["cs_type"]})
    if not types:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    name = "B3 current-token identity"
    per = s["baselines"]["per_pair"][name]
    b_vals = [float(np.mean([per[p]["f1_by_cs_type"].get(t, np.nan) for p in PAIR_IDS])) for t in types]
    series = [(BASELINE_SHORT[name], b_vals, None, BASELINE_STYLE[name][0], None)]
    series += model_series(s, models, lambda a: ([a["cs_type"][t]["mean"] for t in types],
                                                 [a["cs_type"][t]["sd"] for t in types]))
    grouped_bars(ax, [t.replace(" / ", "/\n") for t in types], series, "Switch F1 (mean over pairs)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_title("F1 by SwitchLingua switch type", fontsize=10, color=INK, loc="left")
    save(fig, out, "f1_by_cs_type")


def read_loss(path):
    """Per-step losses smoothed with a moving average (window = 1/40 of the run, at most 100 steps)."""
    steps, sw, dur = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            steps.append(int(r["step"]))
            sw.append(float(r["loss_switch"]))
            dur.append(float(r["loss_duration"]))
    window = max(1, min(100, len(steps) // 40))

    def smooth(v):
        return np.convolve(np.asarray(v), np.ones(window) / window, mode="valid")

    return np.asarray(steps[window - 1:]), smooth(sw), smooth(dur)


def fig_loss(s, models, runs_dir, out):
    """Two panels (switch, duration) instead of one chart with two y-axes."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), sharex=True)
    for m in models:
        seed = min(s["models"][m]["seeds"])
        path = Path(runs_dir) / f"{m}-s{seed}" / "loss_log.csv"
        if not path.exists():
            continue
        steps, sw, dur = read_loss(path)
        for ax, v in zip(axes, (sw, dur)):
            ax.plot(steps, v, color=MODEL_COLOR.get(m), linewidth=2, label=s["models"][m]["label"])
    # y range from the part after the first 5% of steps, so one model's large starting loss (BLOOM)
    # doesn't flatten every curve; the clipped start is noted in the x label
    for ax in axes:
        tops = []
        for line in ax.get_lines():
            x, y = line.get_xdata(), line.get_ydata()
            if len(y):
                tops.append(np.max(y[x >= x.max() * 0.05]))
        if tops:
            ax.set_ylim(0, max(tops) * 1.15)
    for ax, title in zip(axes, ("Switch loss (weighted CE)", "Duration loss (masked CE)")):
        style_axes(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Training step (y axis clipped during warm-up)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    save(fig, out, "loss_curves")


def fig_error(ea, models, out):
    """Recall by cue and by direction for the first model, one panel each."""
    m = models[0]
    rec = ea["models"][m]
    panels = [
        ("Punctuation cue", [("recall: after punctuation", "after punctuation", "#2a78d6"),
                             ("recall: no punctuation cue", "no cue", "#eb6834")]),
        ("Switch direction", [("recall: L1->en", "L1 → en", "#2a78d6"), ("recall: en->L1", "en → L1", "#eb6834")]),
        ("Upcoming burst length", [("recall: Small burst", "Small", "#2a78d6"), ("recall: Medium burst", "Medium", "#eb6834"),
                                   ("recall: Large burst", "Large", "#1baf7a")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, (title, groups) in zip(axes, panels):
        series = [(lab, [rec[p].get(g, np.nan) for p in PAIR_IDS], None, color, None) for g, lab, color in groups]
        grouped_bars(ax, PAIR_IDS, series, "Recall" if ax is axes[0] else "")
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Where {MODEL_LABEL_SHORT.get(m, m)} misses switches", fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "error_recall_breakdown")


MODEL_LABEL_SHORT = {"xlmr": "XLM-R", "mbert": "mBERT", "qwen": "Qwen2.5-0.5B", "bloom": "BLOOM-560m"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results" / "update2"))
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs" / "update2"))
    args = ap.parse_args()
    sdir = Path(args.summary)
    out = sdir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    s = json.load(open(sdir / "summary.json"))
    global PAIR_IDS  # the pairs this summary was scored on (Update 2 has 5, later summaries more)
    PAIR_IDS = list(s["common_set"]["per_pair"])
    models = [m for m in s["models"] if m in MODEL_LABEL_SHORT]  # the four backbones; ablation runs are in the tables
    fig_f1_per_pair(s, models, out)
    fig_universality(s, models, out)
    fig_duration(s, models, out)
    fig_cs_type(s, models, out)
    fig_loss(s, models, args.runs, out)
    if (sdir / "error_analysis.json").exists():
        fig_error(json.load(open(sdir / "error_analysis.json")), models, out)


if __name__ == "__main__":
    main()
