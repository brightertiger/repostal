// Text to model input, exactly as the Python package and the trainer build it.
//
// The text is split into repostal's words and separators by the bundle's two patterns, run
// by a tokenizers `Split` pre-tokenizer (the same Rust code and regex engine as in Python).
// The pieces are then encoded as pre-tokenized input with the bundle's unchanged tokenizer:
// each piece on its own, joined, cut to the tokenizer's length, then the template's special
// tokens around them. A word's label is the prediction at its first piece.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { runtime } from "./runtime.js";

const WORD_CHAR = /^[\p{L}\p{M}\p{N}]$/u;

/** False for separators: the split yields a separator only as one character that is not a
 * letter, mark or digit; words never are such a character. */
export function isWord(token) {
  return [...token].length > 1 || WORD_CHAR.test(token);
}

export class Encoder {
  /** The length limit is the truncation length in tokenizer.json; repostal.json's
   * `max_length` is not read.
   * @param {string} path bundle directory  @param {object} meta its repostal.json */
  static async load(path, meta) {
    const { Tokenizer } = await runtime();
    const file = join(path, "tokenizer.json");
    const tokenizer = Tokenizer.fromFile(file);
    const maxLength = JSON.parse(readFileSync(file, "utf8")).truncation?.max_length ?? Infinity;
    tokenizer.disablePadding(); // a tokenizer.json may carry padding; rows run unpadded
    tokenizer.disableTruncation(); // applied below to the joined pieces
    const split = (pattern, behavior) => ({ type: "Split", pattern: { Regex: pattern }, behavior, invert: false });
    // The binding builds a Regex split only from JSON, so the split rides on a stub tokenizer.
    const splitter = Tokenizer.fromString(JSON.stringify({
      version: "1.0",
      truncation: null,
      padding: null,
      added_tokens: [],
      normalizer: null,
      pre_tokenizer: {
        type: "Sequence",
        pretokenizers: [split(meta.words.space, "Removed"), split(meta.words.token, "Isolated")],
      },
      post_processor: null,
      decoder: null,
      model: { type: "WordLevel", vocab: { "[UNK]": 0 }, unk_token: "[UNK]" },
    })).getPreTokenizer();
    // The special tokens the template puts before and after one sequence.
    const bare = await tokenizer.encode("x", null, { addSpecialTokens: false });
    const full = tokenizer.postProcess(bare, null, true);
    const ids = full.getIds();
    const mask = full.getSpecialTokensMask();
    const before = ids.slice(0, mask.indexOf(0));
    const after = ids.slice(mask.lastIndexOf(0) + 1);
    return new Encoder(tokenizer, splitter, maxLength, before, after);
  }

  constructor(tokenizer, splitter, maxLength, before, after) {
    Object.assign(this, { tokenizer, splitter, maxLength, before, after });
  }

  /**
   * @param {string} text
   * @returns {Promise<{ids: number[], spans: [number, number][], first: number[], truncated: boolean}>}
   *   piece ids; per word its code-point span and the index of its first piece.
   */
  async encode(text) {
    const pieces = this.splitter.preTokenizeString(text); // [piece, [start, end]], code points
    const encs = pieces.length
      ? await this.tokenizer.encodeBatch(pieces.map((p) => p[0]), { addSpecialTokens: false })
      : [];
    const ids = [];
    const starts = encs.map((e) => {
      const at = ids.length;
      for (const id of e.getIds()) ids.push(id);
      return at < ids.length ? at : -1; // -1: the piece encodes to nothing
    });
    const room = this.maxLength - this.before.length - this.after.length;
    const truncated = ids.length > room;
    if (truncated) ids.length = room;
    const spans = [];
    const first = [];
    pieces.forEach(([piece, span], i) => {
      if (starts[i] >= 0 && starts[i] < ids.length && isWord(piece)) {
        spans.push(span);
        first.push(this.before.length + starts[i]);
      }
    });
    return { ids: [...this.before, ...ids, ...this.after], spans, first, truncated };
  }
}
