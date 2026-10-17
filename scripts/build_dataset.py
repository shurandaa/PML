"""Tokenize + label every selected SwitchLingua pair -> data/processed/<pair>.jsonl, results/data_stats.json."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.data import PAIRS, keep, load_utterances, process  # noqa: E402

out_dir = ROOT / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)
stats = {}

for fname, (pair, _, _) in PAIRS.items():
    s = defaultdict(Counter)
    with open(out_dir / f"{pair}.jsonl", "w", encoding="utf-8") as f:
        for utt in load_utterances(ROOT / "data" / fname):
            s["utterances"]["raw"] += 1
            if not keep(utt):
                s["utterances"]["dropped"] += 1
                continue
            u = process(utt)
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
            sp = u["split"]
            s["utterances"][sp] += 1
            s["lexical_words"][sp] += sum(t[3] is not None for t in u["tokens"])
            s["decisions"][sp] += len(u["decisions"])
            n_sw = sum(d[3] for d in u["decisions"])
            s["switches"][sp] += n_sw
            s["switches_per_utt"][str(min(n_sw, 5))] += 1
            for d in u["decisions"]:
                if d[3]:
                    s["dur_bin"][str(d[4])] += 1
                    s["direction"][d[5]] += 1
                    s["dur_by_direction"][f"{d[5]}:{d[4]}"] += 1
            s["cs_type_switch_rate_num"][u["cs_type"]] += n_sw
            s["cs_type_switch_rate_den"][u["cs_type"]] += len(u["decisions"])
    stats[pair] = {k: dict(v) for k, v in s.items()}
    tr = s["decisions"]["train"]
    print(f"{pair}: utts={dict(s['utterances'])} switch_rate(train)={s['switches']['train'] / tr:.3f} "
          f"dur={dict(sorted(s['dur_bin'].items()))}")

json.dump(stats, open(ROOT / "results" / "data_stats.json", "w"), indent=1, ensure_ascii=False)
