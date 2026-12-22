// The command line on a pipe, with the default model (or REPOSTAL_TEST_BUNDLE).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const CLI = fileURLToPath(new URL("../src/cli.js", import.meta.url));

test("parse answers each line before stdin ends, and a closed stdout ends it quietly", { timeout: 60_000 }, async (t) => {
  const model = process.env.REPOSTAL_TEST_BUNDLE ?? "small";
  const cli = spawn(process.execPath, [CLI, "parse", "--model", model]);
  t.after(() => cli.kill());
  let stderr = "";
  cli.stderr.on("data", (d) => (stderr += d));
  cli.stdin.on("error", () => {}); // it stops reading
  cli.stdin.write("London\n");
  const [out] = await once(cli.stdout, "data"); // stdin is still open
  assert.equal(JSON.parse(out).text, "London");

  cli.stdout.destroy();
  cli.stdin.write("Paris\nBerlin\n".repeat(1000)); // stdin stays open
  const [code] = await once(cli, "close");
  assert.equal(code, 0, stderr);
  // Not "is empty": the Hub client and ONNX Runtime may print warnings.
  assert.doesNotMatch(stderr, /EPIPE|Napi::Error|libc\+\+abi|Error:|Unhandled/);
});
