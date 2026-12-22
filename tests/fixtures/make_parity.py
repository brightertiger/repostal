"""Recompute the expected output in parity.json, from the repository root, after the pinned
revision of the `small` model changes (or after adding a case with just its "text"):

    python tests/fixtures/make_parity.py && pytest && (cd js && npm test)

The values come from the Python package; the Node suite then has to agree with them.
"""
import json
from pathlib import Path

import repostal
from repostal.bundle import MODELS

PATH = Path(__file__).with_name("parity.json")
# Below this score another CPU's int8 rounding could change a label, so none are stored.
MIN_SCORE = 0.7


def main():
    data = json.loads(PATH.read_text(encoding="utf-8"))
    data["revision"] = MODELS["small"][1]
    parser = repostal.Parser("small")
    lines = []
    for case in data.pop("cases"):
        r = parser.parse(case["text"])
        case["truncated"] = r.truncated
        case["components"] = [[c.label, c.value, c.start, c.end] for c in r.components]
        if any(c.score < MIN_SCORE for c in r.components):
            case["components"] = None
        lines.append("  " + json.dumps(case, ensure_ascii=False))
    head = json.dumps(data, ensure_ascii=False, indent=1).removesuffix("\n}")
    PATH.write_text(head + ',\n "cases": [\n' + ",\n".join(lines) + "\n ]\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
