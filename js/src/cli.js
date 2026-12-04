#!/usr/bin/env node
// Command line, as the Python one.
//
//   repostal parse "221B Baker Street, London"   # or one address per line on stdin
//   repostal download [model]                    # fetch a bundle, print its directory
//
// `parse` prints one JSON object per address: text, components, truncated.
import process from "node:process";
import { parseArgs } from "node:util";
import { resolve } from "./bundle.js";
import { Parser } from "./parser.js";

const USAGE = `usage: repostal parse [TEXT ...] [--model M] [--threads N] [--revision R] [--cache-dir D]
       repostal download [MODEL] [--revision R] [--cache-dir D]

parse     parse addresses (default: lines on stdin) to JSON lines
download  download a model bundle and print its directory`;

const HUB = { revision: { type: "string" }, "cache-dir": { type: "string" }, help: { type: "boolean", short: "h" } };
const COMMANDS = {
  parse: { ...HUB, model: { type: "string" }, threads: { type: "string" } },
  download: HUB,
};

function usageError(message) {
  console.error(`${USAGE}\n\nrepostal: error: ${message}`);
  process.exit(2);
}

/** Lines of stdin split on "\n" only, without their line ending, as Python reads them. */
async function* stdinLines() {
  let rest = "";
  process.stdin.setEncoding("utf8");
  for await (const chunk of process.stdin) {
    const parts = (rest + chunk).split("\n");
    rest = parts.pop();
    for (const line of parts) yield line.replace(/[\r\n]+$/, "");
  }
  if (rest) yield rest.replace(/[\r\n]+$/, "");
}

async function main(argv) {
  // download messages from @huggingface/hub: stderr, so stdout holds only the results
  console.debug = console.info = console.error;
  const [command, ...args] = argv;
  if (command === "-h" || command === "--help") {
    console.log(USAGE);
    return;
  }
  if (!COMMANDS[command]) usageError(command ? `unknown command "${command}"` : "a command is required");
  let o, rest;
  try {
    ({ values: o, positionals: rest } = parseArgs({ args, options: COMMANDS[command], allowPositionals: true }));
  } catch (e) {
    usageError(e.message);
  }
  if (o.help) {
    console.log(USAGE);
    return;
  }
  if (command === "download" && rest.length > 1) usageError(`download takes one model, got ${rest.length}`);
  const threads = o.threads === undefined ? undefined : Number(o.threads);
  if (threads !== undefined && !(/^\d+$/.test(o.threads) && threads > 0)) {
    usageError(`--threads must be a positive integer, got "${o.threads}"`);
  }
  const options = { revision: o.revision, cacheDir: o["cache-dir"] };
  let parser;
  try {
    if (command === "download") {
      process.stdout.write(`${await resolve(rest[0], options)}\n`);
      return;
    }
    parser = await Parser.load(o.model, { ...options, threads });
  } catch (e) {
    console.error(`repostal: ${e.message}`); // no bundle: a message, not a stack trace
    process.exit(1);
  }
  let chunk = [];
  const flush = async () => {
    for (const r of await parser.parseBatch(chunk)) process.stdout.write(`${JSON.stringify(r)}\n`);
    chunk = [];
  };
  for await (const text of rest.length ? rest : stdinLines()) {
    chunk.push(text);
    if (chunk.length === 1024) await flush();
  }
  await flush();
  await parser.close();
}

main(process.argv.slice(2)).catch((e) => {
  console.error(`repostal: ${e.message}`);
  process.exit(1);
});
