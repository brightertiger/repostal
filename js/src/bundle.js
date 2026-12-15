// Find and open a model bundle: a local directory, or a Hugging Face Hub repository that
// @huggingface/hub downloads once into the Hub cache (the same folder Python uses).
//
// A bundle (format 1) holds model.onnx, tokenizer.json and repostal.json; everything
// model-specific (labels, word pattern, length limit) is read from it, never from code.
import { existsSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join } from "node:path";
import { downloadFileToCacheDir, getHFHubCachePath, getRepoFolderName } from "@huggingface/hub";

export const FORMAT = 1;
export const FILES = ["model.onnx", "tokenizer.json", "repostal.json"];

/** Model name -> [Hub repository, pinned commit], so an installed version always runs the
 * same weights. Keep equal to MODELS in src/repostal/bundle.py. */
export const MODELS = {
  small: ["brightertiger/repostal-small", "093e05465baa3fb4f2946f292c93eaeb514a3324"],
  large: ["brightertiger/repostal-large", "c3369ee0472d7f495b1efba51ec56cb45ce9fbf0"],
};
export const DEFAULT = "small";

const expand = (p) => (p === "~" || p.startsWith("~/") ? join(homedir(), p.slice(1)) : p);

function isDir(p) {
  try {
    return statSync(p).isDirectory();
  } catch {
    return false;
  }
}

/** True for anything that can only be meant as a directory, never a Hub repo id. */
function isPath(model) {
  return isAbsolute(model) || /^[.~]/.test(model) || model.split("/").length > 2 || model.includes("\\");
}

/** The cached snapshot of `repo` at `revision` if all bundle files are there, else null. */
function cached(cacheDir, repo, revision) {
  const root = join(cacheDir, getRepoFolderName({ name: repo, type: "model" }));
  let commit = revision;
  if (!/^[0-9a-f]{40}$/.test(revision)) {
    try {
      commit = readFileSync(join(root, "refs", revision), "utf8").trim();
    } catch {
      return null;
    }
  }
  const dir = join(root, "snapshots", commit);
  return FILES.every((f) => existsSync(join(dir, f))) ? dir : null;
}

/**
 * Local directory of `model`: a bundle directory, a name in MODELS or a Hub repo id.
 * A complete cached snapshot is used without any network call. With `localFilesOnly`,
 * nothing is downloaded: a Hub model that is not fully cached is an Error with code
 * "MODEL_NOT_CACHED".
 */
export async function resolve(model, { revision, cacheDir, localFilesOnly = false } = {}) {
  model = model || DEFAULT;
  if (isDir(expand(model))) return expand(model);
  if (isPath(model)) throw new Error(`no bundle directory at ${model}`);
  const [repo, pinned] = MODELS[model] ?? [model, undefined];
  if (!repo.includes("/")) {
    throw new Error(`"${model}" is not a bundle directory or a known model (${Object.keys(MODELS).join(", ")})`);
  }
  revision = revision || pinned || "main";
  cacheDir = cacheDir || getHFHubCachePath();
  const hit = cached(cacheDir, repo, revision);
  if (hit) return hit;
  if (localFilesOnly) {
    const e = new Error(`${repo} at revision ${revision} is not fully cached in ${cacheDir}`);
    e.code = "MODEL_NOT_CACHED";
    throw e;
  }
  let file;
  for (const path of FILES) file = await downloadFileToCacheDir({ repo, path, revision, cacheDir });
  // Also fetched, not read: config.json is the file the Hub counts downloads by. A
  // repository or revision without it still loads.
  await downloadFileToCacheDir({ repo, path: "config.json", revision, cacheDir }).catch(() => {});
  return dirname(file);
}

/** The bundle's repostal.json, after checking its format number. */
export function readMeta(path) {
  const meta = JSON.parse(readFileSync(join(path, "repostal.json"), "utf8"));
  if (meta.format !== FORMAT) {
    throw new Error(`${path}: bundle format ${meta.format}, this repostal reads format ${FORMAT}; ` +
      "upgrade repostal or use a matching bundle");
  }
  return meta;
}
