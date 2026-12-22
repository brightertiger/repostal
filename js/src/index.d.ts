/** One labelled part of an address. */
export declare class Component {
  private constructor();
  /** Label name, one of `Parser.labels`. */
  readonly label: string;
  /** The input text from `start` to `end`. */
  readonly value: string;
  /** Offset of the first character, counted in Unicode code points (as Python counts),
   * not UTF-16 code units: use `Array.from(text).slice(start, end).join("")`, not
   * `text.slice(start, end)`, when the text may hold characters outside the BMP. */
  readonly start: number;
  /** Offset after the last character, in code points (see `start`). */
  readonly end: number;
  /** The lowest label probability among the component's words, in (0, 1]. */
  readonly score: number;
}

/** A parsed address. */
export declare class Parsed {
  private constructor();
  /** The input text. */
  readonly text: string;
  /** Labelled parts in text order. A component is a run of words with the same label,
   * including the separators between them. */
  readonly components: readonly Component[];
  /** True if the text was longer than the model reads; words past that point get no label. */
  readonly truncated: boolean;
  /** Label to value, keeping the first component of each label. */
  toDict(): Record<string, string>;
  /** Value of the first component with this label, or null. */
  get(label: string): string | null;
}

export interface LoadOptions {
  /** Hub revision (branch, tag or commit); default: the revision pinned for the model. */
  revision?: string;
  /** How many addresses `parseBatch` runs at once; default: the cores, at most 4. Above 1
   * they run on worker threads, each with its own copy of the model. */
  threads?: number;
  /** Hugging Face Hub cache folder; default: the standard one, shared with Python. */
  cacheDir?: string;
  /** Never download: a Hub model that is not fully cached rejects with an Error whose
   * `code` is "MODEL_NOT_CACHED". Default false. */
  localFilesOnly?: boolean;
  /** Hub access token, for private or gated bundles; default: the `HF_TOKEN` environment
   * variable, when it starts with `hf_`. */
  token?: string;
}

/** Labels the parts of address texts. One Parser can serve many concurrent calls. */
export declare class Parser {
  /** Use `Parser.load`. */
  private constructor();
  /**
   * Load a parser.
   * @param model `"small"` (default), `"large"`, a bundle directory, or a Hub repo id. The
   * two names always mean the built-in models; a directory called so is `"./small"`.
   * Hub models are downloaded once into the Hub cache; a cached model needs no network.
   * On a platform where ONNX Runtime or tokenizers has no build, rejects with an Error whose
   * `code` is "UNSUPPORTED_PLATFORM".
   */
  static load(model?: string, options?: LoadOptions): Promise<Parser>;
  /** Label names, from the model. */
  readonly labels: readonly string[];
  /** Model name and version, e.g. "repostal-small 0.1.0". */
  readonly model: string;
  /** How many addresses `parseBatch` runs at once. */
  readonly threads: number;
  /** Parse one address. */
  parse(text: string): Promise<Parsed>;
  /** Parse many addresses; results are in input order and equal to `parse` of each text.
   * A single string is not a list: it rejects with a TypeError. */
  parseBatch(texts: Iterable<string> & object): Promise<Parsed[]>;
  /** Wait for the calls in progress, then stop `parseBatch`'s worker threads (they also stop
   * on their own when idle) and free the model. Calls made after `close` reject. */
  close(): Promise<void>;
}

/** Parse one address with the default model, loaded on first use. */
export declare function parse(text: string): Promise<Parsed>;
