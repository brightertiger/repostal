// The parser: a bundle's tokenizer and ONNX model on CPU, word labels to components.
import { availableParallelism } from "node:os";
import { join } from "node:path";
import Piscina from "piscina";
import { readMeta, resolve } from "./bundle.js";
import { Encoder } from "./encode.js";
import { Component, Parsed } from "./results.js";
import { runtime } from "./runtime.js";

export class Parser {
  /**
   * Load a parser. model: a bundle directory, a model name ("small", "large") or a Hugging
   * Face Hub repo id (undefined: the default model). threads: how many addresses
   * `parseBatch` runs at once (default: the cores, at most 4); above 1 they run on worker
   * threads, each with its own copy of the model, started by the first `parseBatch`.
   * localFilesOnly: never download; a Hub model that is not fully cached is an Error with
   * code "MODEL_NOT_CACHED". token: Hub access token for private or gated bundles
   * (default: the HF_TOKEN environment variable).
   *
   * Every address runs through the model alone, unpadded, so its result never depends on
   * what else is in the list (int8 models quantise activations with one scale per run).
   */
  static async load(model, { revision, threads, cacheDir, localFilesOnly = false, token } = {}) {
    if (threads !== undefined && !(Number.isInteger(threads) && threads > 0)) {
      throw new RangeError(`threads must be a positive integer, got ${threads}`);
    }
    const path = await resolve(model, { revision, cacheDir, localFilesOnly, token });
    const meta = readMeta(path);
    const { ort } = await runtime();
    const encoder = await Encoder.load(path, meta);
    const session = await ort.InferenceSession.create(join(path, "model.onnx"), {
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
      executionProviders: ["cpu"],
    });
    return new Parser(path, meta, ort, encoder, session, threads ?? Math.min(availableParallelism(), 4));
  }

  /** Use `Parser.load`. */
  constructor(path, meta, ort, encoder, session, threads) {
    this.labels = Object.freeze([...meta.labels]);
    this.model = `${meta.name} ${meta.version}`;
    this.threads = threads;
    this._path = path;
    this._encoder = encoder;
    this._ort = ort;
    this._session = session;
    this._pool = null; // worker threads, made by the first parseBatch that needs them
    this._running = new Set(); // parse and parseBatch calls in progress, for close()
    this._closed = false;
  }

  /** Parse one address. */
  async parse(text) {
    return this._track(async () => this._row(checked(text)));
  }

  /** Parse many addresses, `threads` at a time; results are in input order and equal to
   * `parse` of each text. */
  async parseBatch(texts) {
    // A string is iterable too: it would be parsed as one address per character.
    if (typeof texts === "string") throw new TypeError("parseBatch expects a list of strings, got a string");
    return this._track(() => this._batch(Array.from(texts, checked)));
  }

  async _batch(texts) {
    if (this.threads < 2 || texts.length < 2) {
      const out = [];
      for (const t of texts) out.push(await this._row(t));
      return out;
    }
    // ONNX Runtime's Node binding runs a model on the calling thread, so the parallel
    // addresses run on worker threads, in chunks small enough to keep them all busy.
    this._pool ??= new Piscina({
      filename: new URL("./worker.js", import.meta.url).href,
      workerData: this._path,
      minThreads: 0, // so that idleTimeout can stop every worker
      maxThreads: this.threads,
      idleTimeout: 10_000,
    });
    const size = Math.min(64, Math.ceil(texts.length / this.threads));
    const chunks = [];
    for (let i = 0; i < texts.length; i += size) chunks.push(this._pool.run(texts.slice(i, i + size)));
    return (await Promise.all(chunks)).flat().map(revive);
  }

  /** Wait for the calls in progress, then stop the worker threads and free the model.
   * Calls made after `close` fail. */
  close() {
    this._closed = true;
    this._closing ??= (async () => {
      while (this._running.size) await Promise.allSettled([...this._running]);
      await this._pool?.destroy();
      this._pool = null;
      await this._session.release();
    })();
    return this._closing;
  }

  async _track(work) {
    if (this._closed) throw new Error("this repostal Parser is closed");
    const p = work();
    this._running.add(p);
    try {
      return await p;
    } finally {
      this._running.delete(p);
    }
  }

  async _row(text) {
    const enc = await this._encoder.encode(text);
    if (!enc.spans.length) return new Parsed(text, [], enc.truncated);
    const n = enc.ids.length;
    const data = {
      input_ids: BigInt64Array.from(enc.ids, BigInt),
      attention_mask: new BigInt64Array(n).fill(1n),
      token_type_ids: new BigInt64Array(n),
    };
    const feed = {};
    for (const name of this._session.inputNames) feed[name] = new this._ort.Tensor("int64", data[name], [1, n]);
    const { logits } = await this._session.run(feed, ["logits"]);
    return parsed(text, enc, logits.data, logits.dims[2], this.labels);
  }
}

/** A result back from a worker thread (a plain object) as a Parsed. */
function revive(r) {
  const comps = r.components.map((c) => new Component(c.label, c.value, c.start, c.end, c.score));
  return new Parsed(r.text, comps, r.truncated);
}

function checked(text) {
  if (typeof text !== "string") throw new TypeError(`expected string, got ${text === null ? "null" : typeof text}`);
  return text;
}

/** Join adjacent words with the same label into components. A component runs from its first
 * word's start to its last word's end, so separators between its words stay in it. */
function parsed(text, enc, logits, k, labels) {
  const chars = Array.from(text); // spans count code points
  const runs = []; // [label id, start, end, score]
  enc.first.forEach((row, w) => {
    const z = logits.subarray(row * k, row * k + k);
    let best = 0;
    for (let j = 1; j < k; j++) if (z[j] > z[best]) best = j;
    let sum = 0;
    for (let j = 0; j < k; j++) sum += Math.exp(z[j] - z[best]);
    const score = 1 / sum; // softmax probability of the best label
    const [start, end] = enc.spans[w];
    const last = runs.at(-1);
    if (last && last[0] === best) {
      last[2] = end;
      last[3] = Math.min(last[3], score);
    } else {
      runs.push([best, start, end, score]);
    }
  });
  const comps = runs.map(([lab, s, e, sc]) => new Component(labels[lab], chars.slice(s, e).join(""), s, e, sc));
  return new Parsed(text, comps, enc.truncated);
}
