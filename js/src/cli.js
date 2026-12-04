#!/usr/bin/env node
// Command line, as the Python one.
//
//   repostal parse "221B Baker Street, London"   # or one address per line on stdin
//   repostal download [model]                    # fetch a bundle, print its directory
//
// `parse` prints one JSON object per address: text, components, truncated.
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import { resolve } from "./bundle.js";
import { Parser } from "./parser.js";

const USAGE = `usage: repostal parse [TEXT ...] [--model M] [--threads N] [--revision R] [--cache-dir D]
       repostal download [MODEL] [--revision R] [--cache-dir D]

parse     parse addresses (default: lines on stdin) to JSON lines
download  download a model bundle and print its directory`;

async function* lines(texts) {
  if (texts.length) yield* texts;
  else for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) yield line;
}

async function main(argv) {
  console.debug = console.error; // download progress from @huggingface/hub: stderr, not stdout
  const { values: o, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      model: { type: "string" },
      threads: { type: "string" },
      revision: { type: "string" },
      "cache-dir": { type: "string" },
      help: { type: "boolean", short: "h" },
    },
  });
  const [command, ...rest] = positionals;
  if (o.help || !["parse", "download"].includes(command) || (command === "download" && rest.length > 1)) {
    console.log(USAGE);
    process.exit(o.help ? 0 : 2);
  }
  const options = { revision: o.revision, cacheDir: o["cache-dir"] };
  let parser;
  try {
    if (command === "download") {
      console.log(await resolve(rest[0], options));
      return;
    }
    parser = await Parser.load(o.model, { ...options, threads: o.threads && Number(o.threads) });
  } catch (e) {
    console.error(`repostal: ${e.message}`); // no bundle: a message, not a stack trace
    process.exit(1);
  }
  let chunk = [];
  const flush = async () => {
    for (const r of await parser.parseBatch(chunk)) process.stdout.write(`${JSON.stringify(r)}\n`);
    chunk = [];
  };
  for await (const text of lines(rest)) {
    chunk.push(text);
    if (chunk.length === 1024) await flush();
  }
  await flush();
}

main(process.argv.slice(2)).catch((e) => {
  console.error(`repostal: ${e.message}`);
  process.exit(1);
});
