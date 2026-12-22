"""translit noise spares scripts it cannot transliterate; libpostal's composed output lands on the words of a decomposed text; words a model never
saw (None) are left out of its parts. Heavy imports are stubbed: only pure functions run."""
import os
import sys
import types
import unicodedata
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from repostal_training.eval import LABEL_ID as L  # noqa: E402

STUBS = {"repostal_py": {}, "postal": {}, "postal.parser": {"parse_address": None}, "torch": {},
         "transformers": {"AutoModelForTokenClassification": None, "AutoTokenizer": None},
         "repostal_training.data.loader": {"encode_pieces": None, "pieces": None}}
mods = {}
for name, attrs in STUBS.items():
    mods[name] = types.ModuleType(name)
    vars(mods[name]).update(attrs)
import numpy  # noqa: E402,F401  before the patch: it drops modules first imported inside it

with mock.patch.dict(sys.modules, mods):
    from repostal_training.data.hard_noise import op_translit, translit
    from repostal_training.eval.libpostal_preds import align
    from repostal_training.eval.predict import merge_spans


def spans(text):
    out, pos = [], 0
    for w in text.split(" "):
        out.append([pos, pos + len(w.encode())])
        pos += len(w.encode()) + 1
    return out


def test_align_decomposed_text():
    comps = [("서울특별시", "city"), ("zürich", "road"), ("12", "house_number")]
    want = (["city", "road", "house_number"], True)
    for form in ("NFC", "NFD"):
        text = unicodedata.normalize(form, "서울특별시 Zürich 12")
        assert align(text, spans(text), comps) == want


def test_unlabelled_words_are_left_out():
    text = "New York USA cut off"
    lab = [L["city"], L["city"], L["country"], None, None]
    assert merge_spans(text, spans(text), lab) == [("New York", "city"), ("USA", "country")]


def test_translit():
    for s in ("서울특별시", "ガ", "หมู่บ้าน", "दिल्ली"):  # not its scripts: a no-op, also when decomposed
        for form in ("NFC", "NFD"):
            t = unicodedata.normalize(form, s)
            assert translit(t) == unicodedata.normalize("NFC", s)
            assert op_translit([(t, "city")], None) is None
    for form in ("NFC", "NFD"):
        assert translit(unicodedata.normalize(form, "Café Zürich")) == "Cafe Zurich"
        assert translit(unicodedata.normalize(form, "Αθήνα")) == "Athina"
        assert translit(unicodedata.normalize(form, "Нижний")) == "Nizhniy"
