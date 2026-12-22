// Finding and downloading bundles, against a mocked Hub: no network.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { hostname, tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { FILES, resolve } from "../src/bundle.js";

const HEAD = "f".repeat(40);

/** A Hub where every file was last changed in a different commit; records the requests. */
function mockHub(t) {
  const requests = [];
  const json = (o) => new Response(JSON.stringify(o), { headers: { "Content-Type": "application/json" } });
  t.mock.method(globalThis, "fetch", async (url, init) => {
    url = String(url);
    const auth = new Headers(init?.headers).get("Authorization");
    requests.push({ url, auth });
    if (auth === "Bearer hf_bad") return new Response("{}", { status: 401 });
    if (url.includes("/api/models/me/bundle/revision/main")) return json({ id: "me/bundle", sha: HEAD });
    if (url.includes("/paths-info/")) {
      const [path] = JSON.parse(init.body).paths;
      const n = FILES.indexOf(path) + 1;
      return json([{ path, type: "file", oid: `blob${n}`, size: 4, lastCommit: { id: String(n).repeat(40), title: "", date: 0 } }]);
    }
    return new Response("data", { headers: { "Content-Range": "bytes 0-3/4", ETag: '"x"' } });
  });
  return requests;
}

test("a branch downloads into one snapshot, once, and is then used offline", async (t) => {
  const requests = mockHub(t);
  const cacheDir = mkdtempSync(join(tmpdir(), "repostal-"));
  const options = { revision: "main", cacheDir, token: "hf_option" };
  const [dir, same] = await Promise.all([resolve("me/bundle", options), resolve("me/bundle", options)]);
  assert.equal(same, dir);
  assert.ok(FILES.every((f) => existsSync(join(dir, f))));
  assert.ok(requests.length && requests.every((r) => r.auth === "Bearer hf_option"));

  requests.length = 0;
  assert.equal(await resolve("me/bundle", { cacheDir }), dir);
  assert.equal(await resolve("me/bundle", { cacheDir, localFilesOnly: true }), dir);
  assert.equal(requests.length, 0);
});

test("a bad token fails only its own caller; a placeholder HF_TOKEN is not sent", async (t) => {
  const requests = mockHub(t);
  const cacheDir = mkdtempSync(join(tmpdir(), "repostal-"));
  const [bad, good] = await Promise.allSettled(
    ["hf_bad", "hf_good"].map((token) => resolve("me/bundle", { cacheDir, token })));
  assert.deepEqual([bad.status, good.status], ["rejected", "fulfilled"]);

  const before = process.env.HF_TOKEN;
  t.after(() => (before === undefined ? delete process.env.HF_TOKEN : (process.env.HF_TOKEN = before)));
  process.env.HF_TOKEN = "abc";
  requests.length = 0;
  await resolve("small", { cacheDir });
  assert.ok(requests.length && requests.every((r) => r.auth === null));
});

test("the lock of a dead process does not block a download, and no lock remains", { timeout: 30_000 }, async (t) => {
  mockHub(t);
  const cacheDir = mkdtempSync(join(tmpdir(), "repostal-"));
  const locks = join(cacheDir, ".locks");
  mkdirSync(locks);
  const { pid } = spawnSync(process.execPath, ["--version"]); // has exited
  writeFileSync(join(locks, "models--me--bundle.repostal.lock"), `${pid} ${hostname()} id`);
  const [dir] = await Promise.all(["main", HEAD].map((revision) => resolve("me/bundle", { cacheDir, revision })));
  assert.ok(FILES.every((f) => existsSync(join(dir, f))));
  assert.deepEqual(readdirSync(locks), []);
});

test("a built-in name wins over a directory; local paths are absolute", async (t) => {
  const cwd = process.cwd();
  t.after(() => process.chdir(cwd));
  process.chdir(mkdtempSync(join(tmpdir(), "repostal-")));
  mkdirSync("small");
  mkdirSync("other");
  await assert.rejects(resolve("small", { cacheDir: "empty", localFilesOnly: true }), { code: "MODEL_NOT_CACHED" });
  assert.equal(await resolve("./small"), join(process.cwd(), "small"));
  assert.equal(await resolve("other"), join(process.cwd(), "other"));
});
