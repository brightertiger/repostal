// Behaviour test against a real model: the default model (downloaded on first use), or a
// local bundle given as  REPOSTAL_TEST_BUNDLE=/path/to/bundle npm test
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { MODELS } from "../src/bundle.js";
import { Parser } from "../src/index.js";

const PARITY = JSON.parse(readFileSync(new URL("../../tests/fixtures/parity.json", import.meta.url), "utf8"));
const TEXTS = PARITY.cases.map((c) => c.text); // the same inputs as tests/test_parse.py
const BUNDLE = process.env.REPOSTAL_TEST_BUNDLE;

// tests/test_parse.py compares the Python package with the same file.
test("same output as Python", { skip: BUNDLE && "the fixture holds the small model's output" }, async () => {
  assert.equal(PARITY.revision, MODELS.small[1], "run tests/fixtures/make_parity.py");
  const parser = await Parser.load("small");
  for (const { text, truncated, components } of PARITY.cases) {
    const r = await parser.parse(text);
    assert.equal(r.truncated, truncated, text);
    if (components) assert.deepEqual(r.components.map((c) => [c.label, c.value, c.start, c.end]), components);
  }
  await parser.close();
});

test("parse", async () => {
  const parser = await Parser.load(BUNDLE, { threads: 2 });
  const single = [];
  for (const t of TEXTS) single.push(await parser.parse(t));
  single.forEach((r, i) => {
    const t = TEXTS[i];
    assert.equal(r.text, t);
    assert.ok(r.components.length || !t.trim());
    const starts = r.components.map((c) => c.start);
    assert.deepEqual(starts, [...starts].sort((a, b) => a - b));
    for (const c of r.components) {
      assert.equal(c.value, Array.from(t).slice(c.start, c.end).join("")); // code points
      assert.equal(c.value, c.value.trim());
      assert.ok(parser.labels.includes(c.label) && c.score > 0 && c.score <= 1);
    }
  });
  assert.equal(single[0].get("city"), "London");
  assert.equal(single[0].toDict().postcode, "NW1 6XE");

  assert.deepEqual(await parser.parseBatch(TEXTS), single); // on two worker threads
  const many = await Promise.all(TEXTS.concat(TEXTS, TEXTS).map((t) => parser.parse(t)));
  assert.deepEqual(many, single.concat(single, single));
  await assert.rejects(parser.parse(null), TypeError);

  const emptyCache = mkdtempSync(join(tmpdir(), "repostal-"));
  await assert.rejects(Parser.load("small", { cacheDir: emptyCache, localFilesOnly: true }), { code: "MODEL_NOT_CACHED" });

  const batch = parser.parseBatch(TEXTS); // close waits for work in progress
  await parser.close();
  assert.deepEqual(await batch, single);
  await assert.rejects(parser.parse(TEXTS[0]), /closed/);
});
