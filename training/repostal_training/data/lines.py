"""The tagged training line `lang \\t cc \\t token/label token/label ...`, for the data scripts:
its parser, the address key, and the constants of the published pool and split.

The scripts read malformed lines in different ways, and the published data was made with
those readings. They are options here, not unified: each caller names the one it needs and
says why. Every function takes bytes or str and returns the same type.
(The training side parses in Rust: native/repostal/src/train/line.rs, and the held-out rule
in train/heldout.rs.)
"""
SEPARATORS = ("FSEP", "SEP", b"FSEP", b"SEP")  # labels of separator tokens, which are not words

# Pass 1 (sample_pool.py): the sampling hash is xxh64(tagged text, SAMPLE_SEED), and a line is
# in the Bernoulli sample when it is below SAMPLE_RATE of the hash space.
SAMPLE_SEED = 0
SAMPLE_RATE = 0.01
# Held out: xxh64(address key, HELD_SEED) % 100 < HELD_PCT. The published evaluation sets and
# the Rust in_heldout_region depend on both; do not change them.
HELD_SEED = 7
HELD_PCT = 5


def split_line(line):
    """(language, country, tagged text), or None with fewer than three fields. The text is
    everything after the second tab, further tabs and the line end included."""
    parts = line.split(b"\t" if isinstance(line, bytes) else "\t", 2)
    return parts if len(parts) == 3 else None


def parse_tokens(tagged, *, split, bare):
    """[(word, label), ...] of a tagged text, cut at each token's last "/". Separators included.

    split: "whitespace": at runs of whitespace, so there are no empty tokens;
           "space": at every single space, so two in a row give an empty token (which is
           bare), and a tab or line end stays in its token.
    bare (a token without "/"): "drop": left out;
           "cut": label = the whole token, word = the token without its last character
           (what slicing at rfind's -1 gives).
    """
    slash, space = (b"/", b" ") if isinstance(tagged, bytes) else ("/", " ")
    toks = tagged.split(None if split == "whitespace" else space)
    if bare == "drop":
        toks = [t for t in toks if slash in t]
    return [(t[:(i := t.rfind(slash))], t[i + 1:]) for t in toks]


def address_key(tokens):
    """An address's identity: its words (bytes; separators left out) joined by spaces, casefolded."""
    words = [w for w, label in tokens if label not in SEPARATORS]
    return b" ".join(words).decode("utf-8", "replace").casefold()
