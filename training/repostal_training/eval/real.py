"""The real-address score (5,000 Overture places in 20 countries, six text forms each),
scored on the parser's output alone. Fields are compared as text (the truth is Overture's
field values, without word positions), unlike four_field in repostal_training.eval.score.

Strict: a row counts when every Overture field present (city, state, postcode, country)
equals the parsed part after `norm` (postcode: `pc_norm`).
Ward-lenient: also accepts the city when the parse put the query's city text in
city_district (alone, or after the larger city: 大阪市 as city + 都島区 as city_district for
大阪市都島区) and that city text is a ward of a larger city: it ends in a ward marker
(区, 區, 구, -ku, ward) or the truth names a different, larger city for it (truth city_kind
"city", e.g. 中央区 in Tokyo, Venustiano Carranza in Mexico City, Jakarta Barat in Jakarta).

Predictions ("raws") are, per query id, the parsed parts as [(text, label name), ...].
"""
import collections
import re
import unicodedata

from . import LABELS, load_set

FIELDS = ("city", "state", "postcode", "country")
WARD_END = ("区", "區", "구", "-ku", " ku", " ward")


def norm(s):  # the real-address set's normalisation
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def pc_norm(s):
    return re.sub(r"[\W_]", "", norm(s))


def load_queries(name="real"):
    """{id: query row} of the real-address set."""
    return {q["id"]: q for q in load_set(name)}


def _parts(raw):
    p = {}
    for v, k in raw:
        p[k] = (p[k] + " " + v) if k in p else v
    return p


def parse_ok(q, raw):
    p, f = _parts(raw), q["fields"]
    o = {}
    for k in FIELDS:
        if k in f:
            o[k] = (pc_norm(p.get(k, "")) == pc_norm(f[k])) if k == "postcode" else (norm(p.get(k, "")) == norm(f[k]))
    o["all"] = all(o.values())
    return o


def is_ward(q):
    c = q["fields"].get("city")
    if not c:
        return False
    if c.strip().lower().endswith(WARD_END):
        return True
    t = q.get("truth", {})
    return t.get("city_kind") == "city" and bool(t.get("city_name")) and norm(t["city_name"]) != norm(c)


def lenient_ok(q, raw):
    o = parse_ok(q, raw)
    if o.get("city") is False and is_ward(q):
        p = _parts(raw)
        want = norm(q["fields"]["city"])
        cd, c = p.get("city_district", ""), p.get("city", "")
        if cd and want in (norm(cd), norm(c + cd), norm(c + " " + cd)):
            o["city"] = True
            o["all"] = all(o[k] for k in FIELDS if k in o)
    return o


def score_real(queries, raws):
    """-> {n, strict, lenient, city (strict city share), per_cc: {cc: {n, strict, lenient}}}."""
    n, s, l = collections.Counter(), collections.Counter(), collections.Counter()
    city = city_n = 0
    for i, q in queries.items():
        raw = raws.get(i, [])
        o = parse_ok(q, raw)
        cc = q["cc_box"]
        n[cc] += 1
        s[cc] += o["all"]
        l[cc] += lenient_ok(q, raw)["all"]
        if "city" in o:
            city += o["city"]; city_n += 1
    N = sum(n.values())
    return {"n": N, "strict": sum(s.values()) / max(N, 1), "lenient": sum(l.values()) / max(N, 1),
            "city": city / max(city_n, 1),
            "per_cc": {cc: {"n": n[cc], "strict": s[cc] / n[cc], "lenient": l[cc] / n[cc]} for cc in sorted(n)}}


def raws_from_parse(queries, parse):
    """parse(text) -> [(start_byte, end_byte, label name or id)]; -> {id: [(text, label)]}."""
    out = {}
    for i, q in queries.items():
        b = q["text"].encode()
        out[i] = [(b[s:e].decode("utf-8", "replace"), LABELS[k] if isinstance(k, int) else k)
                  for s, e, k in parse(q["text"])]
    return out
