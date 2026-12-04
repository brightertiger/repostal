// A worker thread of Parser.parseBatch: its own parser on the same bundle, one address at a time.
import { workerData } from "node:worker_threads";
import { Parser } from "./parser.js";

const parser = Parser.load(workerData, { threads: 1 });

export default async function parseChunk(texts) {
  const p = await parser;
  const out = [];
  for (const t of texts) out.push(await p.parse(t));
  return out;
}
