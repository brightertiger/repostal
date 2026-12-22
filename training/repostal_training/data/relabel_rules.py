"""Relabel rules that bring 2017 training lines to Senzing's label convention, and the
counts of lines they change.

python -m repostal_training.data.relabel_rules CONVENTIONS.json POOL_DIR RULES_OUT.json COUNTS_OUT.json

Evidence (repostal_training.data.conventions): addresses found in both the 2017 pool and the Senzing
pool, compared token by token, per (country, 2017 label). For a pair with at least
MIN_TOKENS tokens of evidence:
  - Senzing gives the same label to >= KEEP of them: keep (disagreement at noise level);
  - else one other label takes >= SAFE of them: relabel to it (a safe rule);
  - else: the conventions conflict without a safe mapping: drop lines that use it.
Pairs with less evidence are kept. Counts come from the 1 % Bernoulli samples of the 2017
files. Divided by the sample rate they estimate the lines pass 1 read, which for the
byte-capped sources (all but ia_uk_openaddresses, see scripts/run_pool.sh) is a prefix of
the file, not all of it.
"""
import collections
import glob
import json
import os
import sys

import repostal_py

from .lines import SAMPLE_RATE, parse_tokens, split_line

MIN_TOKENS, KEEP, SAFE = 30, 0.80, 0.80


def make_rules(per_cc):
    """({country: {2017 label: new label or "DROP"}}, evidence per rule) from the per_cc
    counts of conventions.py."""
    rules = collections.defaultdict(dict)
    evidence = {}
    for key, c in per_cc.items():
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
    return rules, evidence


def line_labels(line):
    """(country, set of labels) of a line (str) that has three fields."""
    _, cc, tagged = split_line(line.rstrip("\r\n"))
    # Unlike the other scripts, text after a third tab is ignored, and a token without "/"
    # counts as a label ("cut"; its word is not used). Kept so the counts stay comparable.
    tagged = tagged.split("\t", 1)[0]
    return cc, {label for _, label in parse_tokens(tagged, split="space", bare="cut")}


def count_file(fn, rules):
    """What the rules do to one sample file: line counts, and the DROP rules hit most."""
    c = collections.Counter()
    by_rule = collections.Counter()
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            c["lines"] += 1
            new, changed = repostal_py.relabel_line(line, rules)
            if new is None:
                c["dropped"] += 1
                cc, labels = line_labels(line)
                for lab in labels:
                    if rules.get(cc, {}).get(lab) == "DROP":
                        by_rule[f"{cc}|{lab}"] += 1
            elif changed:
                c["relabelled"] += 1
            else:
                c["unchanged"] += 1
    print(os.path.basename(fn), dict(c), flush=True)
    return {**c, "top_drop_rules": by_rule.most_common(8)}


def main():
    conv, pool, rules_out, counts_out = sys.argv[1:5]
    with open(conv) as f:
        rules, evidence = make_rules(json.load(f)["per_cc"])
    with open(rules_out, "w") as f:
        json.dump({"thresholds": {"min_tokens": MIN_TOKENS, "keep": KEEP, "safe": SAFE},
                   "rules": rules, "evidence": evidence}, f, indent=1, sort_keys=True)
    print(len(evidence), "rules:", sum(1 for e in evidence.values() if e["action"] != "drop"), "relabel,",
          sum(1 for e in evidence.values() if e["action"] == "drop"), "drop")

    counts = {os.path.basename(fn): count_file(fn, rules) for fn in sorted(glob.glob(f"{pool}/ia_*.bern.tsv"))}
    tot = collections.Counter()
    for v in counts.values():
        for k in ("lines", "dropped", "relabelled", "unchanged"):
            tot[k] += v.get(k, 0)
    counts["total_sample"] = dict(tot)
    counts["sample_rate"] = SAMPLE_RATE
    # The key's name is kept for existing readers; it estimates the lines read (see above).
    counts["full_files_estimate"] = {k: int(v / SAMPLE_RATE) for k, v in tot.items()}
    with open(counts_out, "w") as f:
        json.dump(counts, f, indent=1)
    print("total", dict(tot), "lines read by pass 1 (est.)", counts["full_files_estimate"])


if __name__ == "__main__":
    main()
