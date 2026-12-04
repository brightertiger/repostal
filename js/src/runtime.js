// The two native libraries, loaded on first use, so that a platform without a build gets an
// error naming the platform rather than a raw loader error (and `import "repostal"` works).
import process from "node:process";

/** Where both onnxruntime-node and tokenizers ship a build. */
export const PLATFORMS = "Linux x64 and arm64 (glibc), macOS arm64, Windows x64 and arm64";

let loaded;

/** @returns {Promise<{ort: object, Tokenizer: Function}>} */
export function runtime() {
  loaded ??= Promise.all([import("onnxruntime-node"), import("tokenizers")]).then(
    ([ort, tokenizers]) => ({ ort: ort.default ?? ort, Tokenizer: (tokenizers.default ?? tokenizers).Tokenizer }),
    (cause) => {
      loaded = undefined;
      const musl = process.platform === "linux" && !process.report?.getReport().header.glibcVersionRuntime;
      const here = `${process.platform}-${process.arch}${musl ? " (musl)" : ""}`;
      const e = new Error(`repostal cannot load ONNX Runtime and tokenizers on ${here}: ${cause.message.split("\n")[0]}\n` +
        `repostal runs on ${PLATFORMS}.`, { cause });
      e.code = "UNSUPPORTED_PLATFORM";
      throw e;
    },
  );
  return loaded;
}
