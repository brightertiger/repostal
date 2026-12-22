"""Pack a trained model into the bundle directory the `repostal` package loads (format 1):
model.onnx (an export from repostal_training.export), tokenizer.json, repostal.json.

  python -m repostal_training.bundle HF_DIR OUT [--onnx MODEL.onnx] [--name N] [--version V]
         [--licence L] [--max-length N] [--sets clean ...] [--limit N]

repostal.json carries the word pattern: repostal's tokeniser rules (native/repostal/src/
tokenize.rs) as two Oniguruma regexes, which the client runs on raw text with a tokenizers
`Split` pre-tokenizer before handing the words to the model's unchanged tokenizer. The
check encodes the test sets with the package's own code and with the training path
(repostal_py.tokenize, then the model's tokenizer on the words) and requires equal piece
ids and word spans on at least 99.9 % of the lines of each set it checks: the held-out sets by
default, others (the real-address set) only when --sets names them. The rates go into
repostal.json, and OUT is written only if the check passes. `commit` there is the training
commit from HF_DIR/run_info.json, or without one the commit at bundling, which is always in
`bundle_commit`.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

import onnxruntime as ort
import yaml
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoTokenizer

from .eval import HELDOUT, load_set

from . import REPO, runtime
from .constants import MAX_LENGTH
from .data.loader import encode_pieces, pieces

# the package's own code is what gets checked
FORMAT, Encoder = runtime("repostal.bundle").FORMAT, runtime("repostal.encode").Encoder

MIN_MATCH = 0.999

# Unicode scripts that Oniguruma (the tokenizers regex engine) knows, without Common and
# Inherited (their letters are script-neutral, like digits and marks) and Han (one word per
# ideograph, which the pattern's single-character fallback gives).
SCRIPTS = """Adlam Caucasian_Albanian Ahom Arabic Imperial_Aramaic Armenian Avestan Balinese Bamum
Bassa_Vah Batak Bengali Bhaiksuki Bopomofo Brahmi Braille Buginese Buhid Chakma
Canadian_Aboriginal Carian Cham Cherokee Chorasmian Coptic Cypro_Minoan Cypriot Cyrillic
Devanagari Dives_Akuru Dogra Deseret Duployan Egyptian_Hieroglyphs Elbasan Elymaic Ethiopic
Garay Georgian Glagolitic Gunjala_Gondi Masaram_Gondi Gothic Grantha Greek Gujarati
Gurung_Khema Gurmukhi Hangul Hanunoo Hatran Hebrew Hiragana Anatolian_Hieroglyphs Pahawh_Hmong
Nyiakeng_Puachue_Hmong Old_Hungarian Old_Italic Javanese Kayah_Li Katakana Kawi Kharoshthi
Khmer Khojki Khitan_Small_Script Kannada Kirat_Rai Kaithi Tai_Tham Lao Latin Lepcha Limbu
Linear_A Linear_B Lisu Lycian Lydian Mahajani Makasar Mandaic Manichaean Marchen Medefaidrin
Mende_Kikakui Meroitic_Cursive Meroitic_Hieroglyphs Malayalam Modi Mongolian Mro Meetei_Mayek
Multani Myanmar Nag_Mundari Nandinagari Old_North_Arabian Nabataean Newa Nko Nushu Ogham
Ol_Chiki Ol_Onal Old_Turkic Oriya Osage Osmanya Old_Uyghur Palmyrene Pau_Cin_Hau Old_Permic
Phags_Pa Inscriptional_Pahlavi Psalter_Pahlavi Phoenician Miao Inscriptional_Parthian Rejang
Hanifi_Rohingya Runic Samaritan Old_South_Arabian Saurashtra SignWriting Shavian Sharada
Siddham Khudawadi Sinhala Sogdian Old_Sogdian Sora_Sompeng Soyombo Sundanese Sunuwar
Syloti_Nagri Syriac Tagbanwa Takri Tai_Le New_Tai_Lue Tamil Tangut Tai_Viet Telugu Tifinagh
Tagalog Thaana Thai Tibetan Tirhuta Tangsa Todhri Toto Tulu_Tigalari Ugaritic Vai Vithkuqi
Warang_Citi Wancho Old_Persian Cuneiform Yezidi Yi Zanabazar_Square""".split()


def word_pattern():
    """tokenize.rs as regexes. `space` (dropped): whitespace, separators, non-ASCII control
    and format characters. `token`, tried in order: letters of one script with any neutral
    characters (digits, marks, Common/Inherited letters) before or among them; neutral
    characters only; any other single character (punctuation, symbols, ASCII controls, Han
    ideographs)."""
    sp = r"\t-\r \x{85}\p{Z}\x{80}-\x{9f}\p{Cf}"
    # an alternation, not one class: Oniguruma applies `&&` to the whole enclosing class
    neutral = r"(?:[\p{N}\p{M}]|[\p{L}&&[\p{Common}\p{Inherited}]])"
    runs = "|".join(r"[\p{L}&&\p{%s}](?:[\p{L}&&\p{%s}]|%s)*+" % (s, s, neutral) for s in SCRIPTS)
    return {"space": f"[{sp}]+", "token": f"{neutral}*+(?:{runs})|{neutral}++|[^{sp}]"}


def match_rate(tok, encoder, texts, max_length):
    """Share of texts whose client encoding (piece ids, spans of the words that own a first
    piece) equals the training path's."""
    ok = 0
    for text, got in zip(texts, encoder.encode_batch(texts)):
        strs, isword, byte_spans = pieces(text)
        ref = encode_pieces(tok, strs, isword, None, max_length)  # labels = word index
        b = text.encode()
        spans = [(len(b[:byte_spans[w][0]].decode()), len(b[:byte_spans[w][1]].decode()))
                 for w in ref["labels"] if w >= 0]
        ok += ref["input_ids"] == got.ids and spans == got.spans
    return ok / max(len(texts), 1)


def meta_for(hf_dir, a, labels, words):
    run_cfg = os.path.join(hf_dir, "..", "config.yaml")
    cfg = yaml.safe_load(open(run_cfg)) if os.path.exists(run_cfg) else {}
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    run_info = os.path.join(hf_dir, "run_info.json")
    trained = json.load(open(run_info)).get("commit") if os.path.exists(run_info) else None
    return {"format": FORMAT, "name": a.name or cfg.get("name") or os.path.basename(hf_dir),
            "version": a.version, "labels": labels, "max_length": a.max_length,
            "base_model": cfg.get("model"), "licence": a.licence,
            "commit": trained or commit, "bundle_commit": commit,
            "data_mix": [{"name": s["name"], "weight": s["weight"]} for s in cfg.get("sources", [])],
            "words": words}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--onnx", help="default: HF_DIR/onnx/model.int8.onnx")
    ap.add_argument("--name")
    ap.add_argument("--version", default=datetime.date.today().strftime("%Y.%m.%d"))
    ap.add_argument("--licence", default="unreleased")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)
    ap.add_argument("--sets", nargs="*", default=list(HELDOUT),
                    help="test sets to check (default: the held-out sets, not real)")
    ap.add_argument("--limit", type=int, help="check only the first N lines of each of them")
    a = ap.parse_args()

    config = AutoConfig.from_pretrained(a.hf_dir)
    labels = [config.id2label[i] for i in range(config.num_labels)]
    onnx = a.onnx or os.path.join(a.hf_dir, "onnx", "model.int8.onnx")
    out_shape = ort.InferenceSession(onnx).get_outputs()[0].shape
    if out_shape[-1] != len(labels):
        sys.exit(f"{onnx}: {out_shape[-1]} outputs per piece, config has {len(labels)} labels")
    hf_tok = AutoTokenizer.from_pretrained(a.hf_dir)

    tmp = a.out.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copyfile(onnx, os.path.join(tmp, "model.onnx"))
    tok = Tokenizer.from_file(os.path.join(a.hf_dir, "tokenizer.json"))
    tok.enable_truncation(a.max_length)
    tok.save(os.path.join(tmp, "tokenizer.json"))
    meta = meta_for(a.hf_dir, a, labels, word_pattern())

    encoder = Encoder(tmp, meta)
    meta["match"], failed = {}, []
    for s in a.sets:
        texts = [r["text"] for r in load_set(s, a.limit)]
        rate = match_rate(hf_tok, encoder, texts, a.max_length)
        meta["match"][s] = {"lines": len(texts), "rate": rate}
        print(f"{s}: {len(texts)} lines, match {rate:.5%}", flush=True)
        if rate < MIN_MATCH:
            failed.append(s)
    if failed:
        shutil.rmtree(tmp)
        sys.exit(f"match below {MIN_MATCH:.1%} on {', '.join(failed)}; no bundle written")
    with open(os.path.join(tmp, "repostal.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    if os.path.exists(os.path.join(a.out, "repostal.json")):
        shutil.rmtree(a.out)  # replace an older bundle, never some other directory
    os.replace(tmp, a.out)
    print(f"bundle written to {a.out}")


if __name__ == "__main__":
    main()
