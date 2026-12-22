"""noisy3: noise from a generator the training never uses (independent of the crate's
training noise). Per held-out line, 1 to 3 distinct ops of: ocr, translit, trunc, swap,
join, drawn from random.Random(f"{seed}:{line index}"). Rows are rendered with
repostal_py.render_labelled; build_sets.py writes them with "ops": the ops applied.
"""
import random
import unicodedata

import repostal_py

from .lines import SEPARATORS, parse_tokens, split_line

OCR = {
    "0": ["O"], "O": ["0"], "1": ["l", "I"], "l": ["1", "I"], "I": ["l", "1"],
    "5": ["S"], "S": ["5"], "8": ["B"], "B": ["8"],
    "rn": ["m"], "m": ["rn"], "cl": ["d"], "d": ["cl"], "vv": ["w"], "w": ["vv"],
}
SPECIAL = {"ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O",
           "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "þ": "th", "ı": "i"}
_CYR = dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґўАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯІЇЄҐЎ",
    ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t",
     "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya", "i", "yi", "ye", "g", "u",
     "A", "B", "V", "G", "D", "E", "E", "Zh", "Z", "I", "Y", "K", "L", "M", "N", "O", "P", "R", "S", "T",
     "U", "F", "Kh", "Ts", "Ch", "Sh", "Shch", "", "Y", "", "E", "Yu", "Ya", "I", "Yi", "Ye", "G", "U"]))
_GRK = dict(zip(
    "αβγδεζηθικλμνξοπρσςτυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
    ["a", "v", "g", "d", "e", "z", "i", "th", "i", "k", "l", "m", "n", "x", "o", "p", "r", "s", "s", "t",
     "y", "f", "ch", "ps", "o", "A", "V", "G", "D", "E", "Z", "I", "Th", "I", "K", "L", "M", "N", "X", "O",
     "P", "R", "S", "T", "Y", "F", "Ch", "Ps", "O"]))
TABLE = {**SPECIAL, **_CYR, **_GRK}
OPS = ["ocr", "translit", "trunc", "swap", "join"]


def translit(s):
    """Latin, Cyrillic and Greek letters to plain letters (TABLE) without their combining marks.
    Every other script keeps its letters and marks (kana voicing, Thai tones, Indic viramas).
    Returns composed (NFC) text."""
    out, plain = [], False  # plain: the last letter was one of the three scripts
    for c in unicodedata.normalize("NFC", s):
        d = unicodedata.normalize("NFKD", TABLE.get(c, c))
        if c in TABLE or unicodedata.name(d[0], "").startswith(("LATIN ", "CYRILLIC ", "GREEK ")):
            plain = True
            out += [TABLE.get(x, x) for x in d if not unicodedata.combining(x)]
        elif not unicodedata.combining(c):
            plain = False
            out.append(c)
        elif not plain:
            out.append(c)
    return unicodedata.normalize("NFC", "".join(out))


def is_word(t):
    return t[1] not in SEPARATORS


def split_fields(toks):
    fields, cur = [], []
    for t in toks:
        if t[1] == "FSEP":
            fields.append(cur)
            cur = []
        else:
            cur.append(t)
    fields.append(cur)
    return [f for f in fields if f]


def join_fields(fields):
    out = []
    for i, f in enumerate(fields):
        if i:
            out.append(("|", "FSEP"))
        out.extend(f)
    return out


def op_ocr(toks, rng):
    cands = []
    for i, (t, l) in enumerate(toks):
        if is_word((t, l)):
            for k in OCR:
                p = t.find(k)
                while p >= 0:
                    cands.append((i, p, k))
                    p = t.find(k, p + 1)
    if not cands:
        return None
    toks = list(toks)
    for i, p, k in rng.sample(cands, min(len(cands), rng.randint(1, 3))):
        t, l = toks[i]
        if t[p:p + len(k)] != k:  # an earlier edit moved this token
            continue
        toks[i] = (t[:p] + rng.choice(OCR[k]) + t[p + len(k):], l)
    return toks


def op_translit(toks, rng):
    new = [(translit(t) if is_word((t, l)) else t, l) for t, l in toks]
    # composing alone is no visible change, so it does not count as noise
    return new if any(n != unicodedata.normalize("NFC", t) for (n, l), (t, _) in zip(new, toks)
                      if is_word((t, l))) else None


def op_trunc(toks, rng):
    fields = split_fields(toks)
    opts = []
    if len(fields) >= 2:
        opts.append("fields")
    words = [i for i, t in enumerate(toks) if is_word(t)]
    last = words[-1] if words else None
    if last is not None and len(toks[last][0]) >= 4:
        opts.append("word")
    if not opts:
        return None
    if rng.choice(opts) == "fields":
        k = rng.randint(1, min(2, len(fields) - 1))
        return join_fields(fields[:-k])
    toks = list(toks)
    t, l = toks[last]
    toks[last] = (t[:rng.randint(3, len(t) - 1)], l)
    return toks


def op_swap(toks, rng):
    fields = split_fields(toks)
    if len(fields) < 2:
        return None
    i, j = rng.sample(range(len(fields)), 2)
    fields[i], fields[j] = fields[j], fields[i]
    return join_fields(fields)


def op_join(toks, rng):
    cands = [i for i in range(len(toks) - 1)
             if is_word(toks[i]) and is_word(toks[i + 1]) and toks[i][1] == toks[i + 1][1]]
    if not cands:
        return None
    i = rng.choice(cands)
    return list(toks[:i]) + [(toks[i][0] + toks[i + 1][0], toks[i][1])] + list(toks[i + 2:])


FUNCS = {"ocr": op_ocr, "translit": op_translit, "trunc": op_trunc, "swap": op_swap, "join": op_join}


def noisy_line(line, i, seed):
    """One held-out line (`lang \\t cc \\t token/label ...`, index i) -> (text, labels,
    ops applied), or the reason it is dropped (a string)."""
    parts = split_line(line.rstrip("\n"))
    if parts is None:
        return "unparseable"
    # space + "drop": a token without "/" (an empty one too) is left out and the rest of the
    # line is used. Kept because another reading changes noisy3's rows (NOISY3_VERSION).
    toks = parse_tokens(parts[2], split="space", bare="drop")
    if not toks:
        return "unparseable"
    rng = random.Random(f"{seed}:{i}")
    want = rng.randint(1, 3)
    order = OPS[:]
    rng.shuffle(order)
    applied = []
    for op in order:
        if len(applied) == want:
            break
        r = FUNCS[op](toks, rng)
        if r is not None and r:
            toks = r
            applied.append(op)
    if not applied:
        return "no_op_feasible"
    res = repostal_py.render_labelled(toks)
    if isinstance(res, str):
        return res
    text, labels = res
    return text, list(labels), applied
