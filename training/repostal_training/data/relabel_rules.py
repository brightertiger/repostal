"""Relabel rules that bring 2017 training lines to Senzing's label convention, and the
counts of lines they change.

python -m repostal_training.data.relabel_rules CONVENTIONS.json POOL_DIR RULES_OUT.json COUNTS_OUT.json

Evidence (repostal_training.data.conventions): addresses found in both the 2017 pool and the Senzing
pool, compared token by token, per (country, 2017 label). For a pair with at least
MIN_TOKENS tokens of evidence:
  - Senzing gives the same label to >= KEEP of them: keep (disagreement at noise level);
  - else one other label takes >= SAFE of them: relabel to it (a safe rule);
  - else: the conventions conflict without a safe mapping: drop lines that use it.
Pairs with less evidence are kept. Counts come from the 1 % Bernoulli samples of the
2017 files and are scaled to the full files by the sample rate.
"""
import collections
import glob
import json
import os
import sys

import repostal_py

MIN_TOKENS, KEEP, SAFE = 30, 0.80, 0.80
conv, pool, rules_out, counts_out = sys.argv[1:5]
d = json.load(open(conv))
rules = collections.defaultdict(dict)
evidence = {}
for key, c in d["per_cc"].items():
    cc, lab = key.split("|")
    tot = sum(c.values())
    if tot < MIN_TOKENS:
        continue
    same = c.get(lab, 0) / tot
    other, n = max(((k, v) for k, v in c.items() if k != lab), key=lambda kv: kv[1], default=(None, 0))
    if same >= KEEP:
        continue
    if n / tot >= SAFE:
        rules[cc][lab] = other
        action = f"relabel to {other}"
    else:
        rules[cc][lab] = "DROP"
        action = "drop"
    evidence[key] = {"tokens": tot, "same": round(same, 3), "top_other": other,
                     "top_other_share": round(n / tot, 3), "action": action}
json.dump({"thresholds": {"min_tokens": MIN_TOKENS, "keep": KEEP, "safe": SAFE},
           "rules": rules, "evidence": evidence}, open(rules_out, "w"), indent=1, sort_keys=True)
print(len(evidence), "rules:", sum(1 for e in evidence.values() if e["action"] != "drop"), "relabel,",
      sum(1 for e in evidence.values() if e["action"] == "drop"), "drop")

counts = {}
for fn in sorted(glob.glob(f"{pool}/ia_*.bern.tsv")):
    c = collections.Counter()
    by_rule = collections.Counter()
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            c["lines"] += 1
            new, changed = repostal_py.relabel_line(line, rules)
            if new is None:
                c["dropped"] += 1
                cc = line.split("\t")[1]
                for lab in {t.rsplit("/", 1)[-1] for t in line.rstrip("\r\n").split("\t")[2].split(" ")}:
                    if rules.get(cc, {}).get(lab) == "DROP":
                        by_rule[f"{cc}|{lab}"] += 1
            elif changed:
                c["relabelled"] += 1
            else:
                c["unchanged"] += 1
    counts[os.path.basename(fn)] = {**c, "top_drop_rules": by_rule.most_common(8)}
    print(os.path.basename(fn), dict(c), flush=True)
tot = collections.Counter()
for v in counts.values():
    for k in ("lines", "dropped", "relabelled", "unchanged"):
        tot[k] += v.get(k, 0)
counts["total_sample"] = dict(tot)
counts["sample_rate"] = 0.01
counts["full_files_estimate"] = {k: int(v / 0.01) for k, v in tot.items()}
json.dump(counts, open(counts_out, "w"), indent=1)
print("total", dict(tot), "full files (est.)", counts["full_files_estimate"])
