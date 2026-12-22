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

let outputClosed = false; // stdout failed: nothing more can be printed

/** Stop reading when stdout fails. A closed pipe (`repostal parse | head -1`) is a normal
 * end (EPIPE; on Windows also EOF); any other error is reported. */
function onOutputError(e) {
  if (!outputClosed && e.code !== "EPIPE" && e.code !== "EOF") {
    console.error(`repostal: ${e.message}`);
    process.exitCode = 1;
  }
  outputClosed = true;
  process.stdin.destroy();
}

/** The lines that each chunk of stdin completes, as a list: split on "\n" only, without
 * their line ending, as Python reads them. */
async function* stdinLines() {
  let rest = "";
  process.stdin.setEncoding("utf8");
  for await (const chunk of process.stdin) {
    const parts = (rest + chunk).split("\n");
    rest = parts.pop();
    yield parts.map((line) => line.replace(/[\r\n]+$/, ""));
  }
  if (rest) yield [rest.replace(/[\r\n]+$/, "")];
}

async function main(argv) {
  // download messages from @huggingface/hub: stderr, so stdout holds only the results
  console.debug = console.info = console.error;
  process.stdout.on("error", onOutputError);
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
  try {
    // Every line received so far is answered before more input is awaited.
    for await (const texts of rest.length ? [rest] : stdinLines()) {
      for (let i = 0; i < texts.length && !outputClosed; i += 1024) {
        const results = await parser.parseBatch(texts.slice(i, i + 1024));
        process.stdout.write(results.map((r) => `${JSON.stringify(r)}\n`).join(""));
      }
      if (outputClosed) break;
    }
  } catch (e) {
    if (!outputClosed) throw e; // else: the read that onOutputError ended
  }
  await parser.close();
}

main(process.argv.slice(2)).catch((e) => {
  console.error(`repostal: ${e.message}`);
  process.exit(1);
});
