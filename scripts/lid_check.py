"""Check the lexical LID of the Latin-script pairs against hand-corrected labels.

    python scripts/lid_check.py sample                # annotations/lid/<pair>.tsv, gold column = prediction
    (correct the gold column by hand: L1 code, en, or ne for a named entity, one row per lexical word)
    python scripts/lid_check.py score                 # word accuracy + switch-label agreement per pair
    python scripts/lid_check.py score --p-word 0.05   # same gold, other decoder settings
    python scripts/lid_check.py sample --set heldout --skip 30 --per-pair 20   # fresh utterances, for a
                                                      # check not seen while the rules were written

Utterances are drawn from the dev split, so the check never looks at test data. Named entities (ne) have no
language of their own: they are left out of word accuracy, and switch labels are compared on the word sequence
without them.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch import latin_lid  # noqa: E402
from cswitch.data import PAIRS, load_utterances, make_decisions, tokenize  # noqa: E402

OUT = ROOT / "annotations" / "lid"
LATIN = {fname: (pair, l1) for fname, (pair, l1, _) in PAIRS.items() if l1 in latin_lid.LATIN_L1}


def sample(out: Path, per_pair: int, skip: int):
    out.mkdir(parents=True, exist_ok=True)
    for fname, (pair, l1) in LATIN.items():
        dev = [u for u in load_utterances(ROOT / "data" / fname) if u["split"] == "dev"]
        dev.sort(key=lambda u: hashlib.md5(f"lid:{pair}:{u['row']}:{u['turn']}".encode()).hexdigest())
        with open(out / f"{pair}.tsv", "w", encoding="utf-8") as f:
            f.write("# utterance\tword\tpred\tgold\n")
            for u in dev[skip:skip + per_pair]:
                text, toks = tokenize(u["text"], l1)
                f.write(f"## {u['row']}:{u['turn']}\t{json.dumps(text, ensure_ascii=False)}\n")
                for t in toks:
                    if t.lid is not None:
                        f.write(f"{u['row']}:{u['turn']}\t{t.text}\t{t.lid}\t{t.lid}\n")
        print(f"{pair}: {per_pair} utterances -> {out / f'{pair}.tsv'}")


def read_gold(path: Path):
    """utterance id -> (text, [(word, gold)])"""
    utts = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            uid, text = line[3:].split("\t", 1)
            utts[uid] = (json.loads(text), [])
        elif line and not line.startswith("#"):
            uid, word, _, gold = line.split("\t")
            utts[uid][1].append((word, gold))
    return utts


def switch_labels(lids):
    return [int(a != b) for a, b in zip(lids, lids[1:])]


def score(out: Path, p_word: float, p_punct: float):
    latin_lid.P_WORD, latin_lid.P_PUNCT = p_word, p_punct
    print(f"P_WORD={p_word}  P_PUNCT={p_punct}")
    print("| Pair | Words | Word acc | L1->en errors | en->L1 errors | Switch P | Switch R | Switch F1 |")
    print("|---|---|---|---|---|---|---|---|")
    for pair, l1 in LATIN.values():
        path = out / f"{pair}.tsv"
        if not path.exists():
            continue
        n = ok = l1_as_en = en_as_l1 = tp = fp = fn = 0
        for text, gold in read_gold(path).values():
            _, toks = tokenize(text, l1)
            pred = [t for t in toks if t.lid is not None]
            assert [t.text for t in pred] == [w for w, _ in gold], f"{pair}: tokens changed for {text!r}"
            g = [x for _, x in gold if x != "ne"]
            p = [t.lid for t, (_, x) in zip(pred, gold) if x != "ne"]
            n += len(g)
            ok += sum(a == b for a, b in zip(p, g))
            l1_as_en += sum(a == "en" and b == l1 for a, b in zip(p, g))
            en_as_l1 += sum(a == l1 and b == "en" for a, b in zip(p, g))
            gs, ps = switch_labels(g), switch_labels(p)
            tp += sum(a and b for a, b in zip(ps, gs))
            fp += sum(a and not b for a, b in zip(ps, gs))
            fn += sum(b and not a for a, b in zip(ps, gs))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"| {pair} | {n} | {ok / n:.3f} | {l1_as_en} | {en_as_l1} | {prec:.3f} | {rec:.3f} | {f1:.3f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--set", default="", help="subfolder of annotations/lid/ (default: the main sample)")
    ap.add_argument("--per-pair", type=int, default=30)
    ap.add_argument("--skip", type=int, default=0, help="skip the first n utterances of the sample order")
    ap.add_argument("--p-word", type=float, default=latin_lid.P_WORD)
    ap.add_argument("--p-punct", type=float, default=latin_lid.P_PUNCT)
    args = ap.parse_args()
    out = OUT / args.set
    if args.cmd == "sample":
        sample(out, args.per_pair, args.skip)
    else:
        score(out, args.p_word, args.p_punct)


if __name__ == "__main__":
    main()
