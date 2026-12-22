// Find and open a model bundle: a local directory, or a Hugging Face Hub repository that
// @huggingface/hub downloads once into the Hub cache (the same folder Python uses).
//
// A bundle (format 1) holds model.onnx, tokenizer.json and repostal.json; everything
// model-specific is read from it, never from code: the labels and word pattern from
// repostal.json, the length limit from the truncation block of tokenizer.json.
import { randomUUID } from "node:crypto";
import {
  closeSync, existsSync, mkdirSync, openSync, readFileSync, rmdirSync, rmSync, statSync, utimesSync, writeFileSync,
} from "node:fs";
import { homedir, hostname } from "node:os";
import { dirname, isAbsolute, join, resolve as absolute } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { downloadFileToCacheDir, getHFHubCachePath, getRepoFolderName, modelInfo } from "@huggingface/hub";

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

const COMMIT = /^[0-9a-f]{40}$/;
const repoRoot = (cacheDir, repo) => join(cacheDir, getRepoFolderName({ name: repo, type: "model" }));

/** The cached snapshot of `repo` at `revision` if all bundle files are there, else null. */
function cached(cacheDir, repo, revision) {
  const root = repoRoot(cacheDir, repo);
  let commit = revision;
  if (!COMMIT.test(revision)) {
    try {
      commit = readFileSync(join(root, "refs", revision), "utf8").trim();
    } catch {
      return null;
    }
  }
  const dir = join(root, "snapshots", commit);
  return FILES.every((f) => existsSync(join(dir, f))) ? dir : null;
}

/** Download the bundle files of `repo` at `revision` into one snapshot directory. */
async function download(cacheDir, repo, revision, accessToken) {
  // A branch or tag is resolved to its commit first: given a branch,
  // downloadFileToCacheDir stores each file under the last commit that changed that file.
  const commit = COMMIT.test(revision)
    ? revision
    : (await modelInfo({ name: repo, revision, additionalFields: ["sha"], accessToken })).sha;
  const get = (path) => downloadFileToCacheDir({ repo, path, revision: commit, cacheDir, accessToken });
  for (const path of FILES) await get(path);
  // Also fetched, not read: config.json is the file the Hub counts downloads by. A
  // repository or revision without it still loads.
  await get("config.json").catch(() => {});
  if (commit !== revision) { // lets cached() find the snapshot by branch or tag name
    const ref = join(repoRoot(cacheDir, repo), "refs", revision);
    mkdirSync(dirname(ref), { recursive: true });
    writeFileSync(ref, commit);
  }
  return join(repoRoot(cacheDir, repo), "snapshots", commit);
}

// One process at a time downloads a repository into a cache: @huggingface/hub writes each
// file to a fixed `<blob>.incomplete` path, which two processes would overwrite and rename
// under each other. The lock file holds "<pid> <host> <random id>".
const POLL_MS = 250;
const REFRESH_MS = 5_000; // the holder touches its lock this often
const STALE_MS = 120_000; // a lock left untouched this long has no living holder
const WAIT_MS = 60 * 60_000;

/** The lock's content and modification time, or null if there is no lock. */
function readLock(lock) {
  try {
    return { text: readFileSync(lock, "utf8"), mtime: statSync(lock).mtimeMs };
  } catch (e) {
    if (e.code === "ENOENT") return null;
    throw e;
  }
}

/** Create the lock file; false if it exists. */
function createLock(lock, text) {
  let fd;
  try {
    fd = openSync(lock, "wx");
  } catch (e) {
    if (e.code === "EEXIST") return false;
    throw e;
  }
  try {
    writeFileSync(fd, text);
  } catch (e) {
    rmSync(lock, { force: true });
    throw e;
  } finally {
    closeSync(fd);
  }
  return true;
}

/** True if the holder ran on this host and its process is gone. */
function holderIsDead(text) {
  const [pid, host] = text.split(" ");
  if (host !== hostname()) return false;
  try {
    process.kill(Number(pid), 0);
    return false;
  } catch (e) {
    return e.code === "ESRCH";
  }
}

/** Remove the stale lock last seen as `seen`. The guard directory lets one waiter at a time
 * compare and remove, so none removes the lock another has just taken in its place. */
function removeStaleLock(lock, seen) {
  const guard = `${lock}.steal`;
  try {
    mkdirSync(guard);
  } catch (e) {
    if (e.code !== "EEXIST") throw e;
    // Held for a few synchronous calls only: an old guard is from a process killed in between.
    try {
      if (Date.now() - statSync(guard).mtimeMs > STALE_MS) rmdirSync(guard);
    } catch {}
    return;
  }
  try {
    const now = readLock(lock);
    if (now && now.text === seen.text && now.mtime === seen.mtime) rmSync(lock, { force: true });
  } finally {
    rmdirSync(guard);
  }
}

/** Run `fn` while holding the lock file `lock`, waiting for another holder to finish. */
async function withLock(lock, fn) {
  const text = `${process.pid} ${hostname()} ${randomUUID()}`;
  mkdirSync(dirname(lock), { recursive: true });
  const deadline = Date.now() + WAIT_MS;
  // Staleness counts this process's own polls, not the file's age: that needs no common
  // clock between hosts, and a computer waking from sleep does not make a live lock stale.
  for (let seen = null, polls = 0; !createLock(lock, text); await sleep(POLL_MS)) {
    const now = readLock(lock);
    if (!now) continue;
    if (Date.now() > deadline) {
      throw new Error(`timed out waiting for another process to finish downloading; lock file ${lock} ` +
        `is held by "${now.text}" (process id, host). If that process is gone, delete the file`);
    }
    polls = seen && now.text === seen.text && now.mtime === seen.mtime ? polls + 1 : 0;
    seen = now;
    if (holderIsDead(now.text) || polls * POLL_MS >= STALE_MS) removeStaleLock(lock, now);
  }
  const release = () => {
    try { // not if another process took the lock over
      if (readLock(lock)?.text === text) rmSync(lock);
    } catch {}
  };
  const refresh = setInterval(() => {
    try {
      if (readLock(lock)?.text === text) utimesSync(lock, new Date(), new Date());
    } catch {}
  }, REFRESH_MS).unref();
  process.once("exit", release); // process.exit() during the download
  try {
    return await fn();
  } finally {
    clearInterval(refresh);
    process.off("exit", release);
    release();
  }
}

// Downloads in progress in this process, shared by concurrent calls.
// Key -> { accessToken, promise }.
const downloads = new Map();

/**
 * Absolute local directory of `model`: a name in MODELS, else an existing bundle directory,
 * else a Hub repo id (a directory called "small" is reachable as "./small").
 * A complete cached snapshot is used without any network call. With `localFilesOnly`,
 * nothing is downloaded: a Hub model that is not fully cached is an Error with code
 * "MODEL_NOT_CACHED". `token`: Hub access token, default the HF_TOKEN environment variable
 * if that starts with "hf_" (@huggingface/hub throws on any other token).
 */
export async function resolve(model, { revision, cacheDir, localFilesOnly = false, token } = {}) {
  model = model || DEFAULT;
  const builtIn = Object.hasOwn(MODELS, model);
  if (!builtIn && isDir(expand(model))) return absolute(expand(model));
  if (isPath(model)) throw new Error(`no bundle directory at ${model}`);
  const [repo, pinned] = builtIn ? MODELS[model] : [model, undefined];
  if (!repo.includes("/")) {
    throw new Error(`"${model}" is not a bundle directory or a known model (${Object.keys(MODELS).join(", ")})`);
  }
  revision = revision || pinned || "main";
  cacheDir = absolute(cacheDir || getHFHubCachePath());
  const hit = cached(cacheDir, repo, revision);
  if (hit) return hit;
  if (localFilesOnly) {
    const e = new Error(`${repo} at revision ${revision} is not fully cached in ${cacheDir}`);
    e.code = "MODEL_NOT_CACHED";
    throw e;
  }
  const key = JSON.stringify([repo, revision, cacheDir]);
  const envToken = process.env.HF_TOKEN?.startsWith("hf_") ? process.env.HF_TOKEN : undefined;
  const accessToken = token || envToken;
  // A download that another token started may fail only because of that token: wait for it,
  // then try with this one.
  for (let other; (other = downloads.get(key)) && other.accessToken !== accessToken; ) {
    try {
      return await other.promise;
    } catch {}
  }
  if (!downloads.has(key)) {
    // Beside the locks of Python's huggingface_hub (.locks/<repo folder>/<etag>.lock).
    const lock = join(cacheDir, ".locks", `${getRepoFolderName({ name: repo, type: "model" })}.repostal.lock`);
    // Another process may have finished this download while this one waited.
    const promise = withLock(lock, () => cached(cacheDir, repo, revision) ?? download(cacheDir, repo, revision, accessToken))
      .finally(() => downloads.delete(key));
    downloads.set(key, { accessToken, promise });
  }
  return downloads.get(key).promise;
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
