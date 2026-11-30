"""Word-by-word streaming demo.

The sentence is revealed one token at a time. At each step the model only gets the text typed so far
(the prefix is re-encoded from scratch, like a real streaming client) and predicts whether the NEXT
word switches language, and if so how long the new-language burst will be.

    python scripts/stream_demo.py --run results/runs/update2/xlmr-s13 --lang zh --text "我今天好 busy，等下还要开个 meeting。"
    python scripts/stream_demo.py --run results/runs/update2/xlmr-s13 --lang ru     # type sentences, empty line quits

Needs a run trained with --save (model.pt). Columns: the token just typed, its language, P(switch next),
the predicted burst length, and what actually came next (known here because the full sentence is given).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # hide the weight-loading report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.data import PAIRS, make_decisions, tokenize  # noqa: E402
from cswitch.model import CausalSwitchModel  # noqa: E402

DUR_NAMES = ["Small (1-2)", "Medium (3-6)", "Large (7+)"]


def load(run_dir, device):
    res = json.load(open(run_dir / "results.json"))
    backbone = res["args"]["backbone"]
    tok = AutoTokenizer.from_pretrained(backbone)
    model = CausalSwitchModel(backbone)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    model.to(device).eval()
    thresholds = {p: r["threshold"] for p, r in res["per_pair"].items()}
    return tok, model, thresholds


@torch.no_grad()
def predict_prefix(model, tok, prefix, device):
    """P(switch) and duration-bin probabilities at the last real sub-word of the prefix."""
    enc = tok(prefix, return_offsets_mapping=True)
    special = set(tok.all_special_ids)
    last = max(i for i, (tid, (s, e)) in enumerate(zip(enc["input_ids"], enc["offset_mapping"]))
               if tid not in special and e > s)
    ids = torch.tensor([enc["input_ids"]], device=device)
    sw, dur = model(ids, torch.ones_like(ids))
    return sw[0, last].softmax(-1)[1].item(), dur[0, last].softmax(-1).tolist()


def run_sentence(text, l1, tok, model, threshold, device):
    text, toks = tokenize(text, l1)
    start_to_tok = {t.start: t for t in toks}
    print(f"\n{'typed so far ends with':<24}{'lang':<6}{'P(switch)':>10}  {'prediction':<26}actual next word")
    # same decision points as in training: the last token before each next word
    for d in make_decisions(toks):
        t = toks[d.pos]
        p_sw, p_dur = predict_prefix(model, tok, text[:t.end], device)
        if p_sw >= threshold:
            b = max(range(3), key=lambda k: p_dur[k])
            guess = f"SWITCH, {DUR_NAMES[b]}"
        else:
            guess = "same language"
        nxt = start_to_tok[d.next_start]
        actual = nxt.text
        if d.y_sw:
            actual += f"  <- switch to {nxt.lid}, {DUR_NAMES[d.y_dur]}"
        print(f"{t.text:<24}{(t.lid or '-'):<6}{p_sw:>10.3f}  {guess:<26}{actual}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with results.json and model.pt")
    ap.add_argument("--lang", required=True, choices=[l1 for _, l1, _ in PAIRS.values()], help="the non-English language")
    ap.add_argument("--text", default=None)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, thresholds = load(Path(args.run), device)
    threshold = thresholds[f"{args.lang}-en"]
    print(f"threshold for {args.lang}-en (tuned on dev): {threshold:.3f}")
    if args.text:
        run_sentence(args.text, args.lang, tok, model, threshold, device)
        return
    while True:
        line = input("\nsentence> ").strip()
        if not line:
            break
        run_sentence(line, args.lang, tok, model, threshold, device)


if __name__ == "__main__":
    main()
