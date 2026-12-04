// repostal: address text in, labelled address parts out.
//
//   import { parse } from "repostal";
//   (await parse("221B Baker Street, London")).toDict();
import { Parser } from "./parser.js";

export { Parser } from "./parser.js";
export { Component, Parsed } from "./results.js";

let shared;

/** Parse one address with the default model, loaded on first use. */
export async function parse(text) {
  shared ??= Parser.load().catch((e) => {
    shared = undefined; // let a later call retry, e.g. after a network error
    throw e;
  });
  return (await shared).parse(text);
}
