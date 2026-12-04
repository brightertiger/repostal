// Behaviour test against a real model: the default model (downloaded on first use), or a
// local bundle given as  REPOSTAL_TEST_BUNDLE=/path/to/bundle npm test
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { Parser } from "../src/index.js";

const TEXTS = [
  "221B Baker Street, London NW1 6XE, UK",
  "Lerchenrain 20, 8046 Zürich, ZH",
  "ул.Ленина 12, кв. 5, Москва, 101000",
  "東京都新宿区西新宿2-8-1",
  "100 Main St.,Suite #4B , Springfield IL 62701 , USA",
  "วัดช่องเขาเทพประสิทธิ์, ระนอง, Thailand",
  "شارع الملك فهد، الرياض 12271",
  "🏠 12 Rue de Rivoli, 75001 Paris",
  "",
  "   ",
  "Hauptstraße 5 ".repeat(300), // longer than the model reads
];

test("parse", async () => {
  const parser = await Parser.load(process.env.REPOSTAL_TEST_BUNDLE, { threads: 2 });
  const single = [];
  for (const t of TEXTS) single.push(await parser.parse(t));
  single.forEach((r, i) => {
    const t = TEXTS[i];
    assert.equal(r.text, t);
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
  assert.deepEqual(single[8].components, []);
  assert.deepEqual(single[9].components, []);
  assert.ok(single.at(-1).truncated && !single[0].truncated);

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
