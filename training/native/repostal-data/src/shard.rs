//! repostal-shard: shuffle published training files that are NOT in random order (the
//! Senzing v1.2.0 files are grouped by source and country) into K shuffled gz shards,
//! without unpacking them to disk. The streaming loader reads files in order, so this
//! is what gives it a random stream over those files.
//!
//!   repostal-shard OUT_DIR K SEED THREADS FILE...
//!
//! Pass 1: one thread per input file decompresses it (.tgz/.tar.gz members, .gz,
//! plain) and sends each line to temporary shard xxh64(line, SEED) % K (buffered, gz
//! level 1). Pass 2: THREADS at a time, each temporary shard is read into memory,
//! shuffled (SplitMix64 seeded by SEED and the shard number) and written as
//! OUT_DIR/shard-NNNN.tsv.gz; the temporary file is deleted. The lines are sorted before the
//! shuffle, so the same (files, K, SEED) always give the same shards.
//!
//! Rerunning the same job skips finished shards (marked by OUT_DIR/.done-NNNN), redoes
//! pass 1 only if it did not finish (OUT_DIR/tmp/.pass1-done), and does nothing when every
//! shard is finished. OUT_DIR/.manifest records K, SEED and the files; a run that differs
//! from it is refused. Pick K so a shard (total raw bytes / K) fits in memory THREADS times
//! over.
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use repostal::rng::SplitMix;
use std::error::Error;
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::OnceLock;
use std::thread;
use xxhash_rust::xxh64::xxh64;

const FLUSH: usize = 1 << 16;
/// Exit code of a failed run (I/O); refused arguments exit with 2.
const FAILED: i32 = 101;

/// Attach the path to an I/O error.
fn at(path: impl Display) -> impl FnOnce(io::Error) -> io::Error {
    move |e| io::Error::new(e.kind(), format!("{path}: {e}"))
}

/// The first error of a group of threads; the others stop when they see it.
#[derive(Default)]
struct Failure(OnceLock<io::Error>);

impl Failure {
    fn record(&self, r: io::Result<()>) {
        if let Err(e) = r {
            let _ = self.0.set(e); // a later error is most likely a consequence of the first
        }
    }
    fn seen(&self) -> bool {
        self.0.get().is_some()
    }
    fn into_result(self) -> io::Result<()> {
        self.0.into_inner().map_or(Ok(()), Err)
    }
}

/// Call `f` with every line (ending in a newline) until it breaks.
fn for_lines(path: &str, mut f: impl FnMut(&[u8]) -> ControlFlow<()>) -> io::Result<ControlFlow<()>> {
    let r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut each = |rd: &mut dyn BufRead| -> io::Result<ControlFlow<()>> {
        let mut buf = Vec::with_capacity(512);
        loop {
            buf.clear();
            if rd.read_until(b'\n', &mut buf)? == 0 {
                return Ok(ControlFlow::Continue(()));
            }
            if buf.last() != Some(&b'\n') {
                buf.push(b'\n');
            }
            if f(&buf).is_break() {
                return Ok(ControlFlow::Break(()));
            }
        }
    };
    if path.ends_with(".tgz") || path.ends_with(".tar.gz") {
        let mut ar = tar::Archive::new(MultiGzDecoder::new(r));
        for e in ar.entries()? {
            let e = e?;
            if !e.header().entry_type().is_file() {
                continue;
            }
            let name = e.path()?.to_string_lossy().to_string();
            let base = name.rsplit('/').next().unwrap_or("").to_string();
            if base.starts_with('.') {
                continue;
            }
            if each(&mut BufReader::with_capacity(1 << 20, e))?.is_break() {
                return Ok(ControlFlow::Break(()));
            }
        }
        Ok(ControlFlow::Continue(()))
    } else if path.ends_with(".gz") {
        each(&mut BufReader::with_capacity(1 << 20, MultiGzDecoder::new(r)))
    } else {
        each(&mut BufReader::with_capacity(1 << 20, r))
    }
}

fn die(msg: &str) -> ! {
    eprintln!("repostal-shard: {msg}");
    std::process::exit(2);
}

fn num<T: std::str::FromStr>(name: &str, s: &str) -> T {
    s.parse().unwrap_or_else(|_| die(&format!("{name} must be a non-negative integer, got {s:?}")))
}

/// Record what this output directory is made from, or refuse to continue when it already
/// holds shards made from something else.
fn check_manifest(out: &str, k: usize, seed: u64, files: &[String]) -> io::Result<()> {
    // the order of the files does not change the output
    let mut fs_abs: Vec<String> =
        files.iter().map(|f| std::path::absolute(f).unwrap_or_else(|e| die(&format!("{f:?}: {e}"))).to_string_lossy().into_owned()).collect();
    fs_abs.sort();
    let want = format!("K={k}\nSEED={seed}\n{}\n", fs_abs.join("\n"));
    let path = format!("{out}/.manifest");
    match fs::read_to_string(&path) {
        Ok(have) if have == want => return Ok(()),
        Ok(_) => die(&format!("{out} was started with a different K, SEED or file list (see {path}); use the same arguments or a new OUT_DIR")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => die(&format!("{path}: {e}")),
    }
    let mut old = false;
    for e in fs::read_dir(out).map_err(at(out))? {
        let n = e.map_err(at(out))?.file_name().to_string_lossy().into_owned();
        old |= n.starts_with(".done-") || n.starts_with("shard-");
    }
    if old || Path::new(&format!("{out}/tmp/.pass1-done")).exists() {
        die(&format!("{out} holds shards but no .manifest, so their K, SEED and files are unknown; use a new OUT_DIR"));
    }
    // a mistyped input must not end up in the manifest
    for f in files {
        File::open(f).unwrap_or_else(|e| die(&format!("{f}: {e}")));
    }
    let new = format!("{path}.tmp");
    fs::write(&new, want).map_err(at(&new))?;
    fs::rename(&new, &path).map_err(at(&path))
}

/// Pass 1: split the lines of `files` over the K temporary shards; returns their number.
/// Readers decompress and route; `nw` writer threads compress (writer w owns the shards s
/// with s % nw == w).
fn partition(files: &[String], tmp: &str, k: usize, seed: u64, nw: usize) -> io::Result<usize> {
    let failure = Failure::default();
    let lines = AtomicUsize::new(0);
    thread::scope(|scope| {
        let mut txs = Vec::new();
        for w in 0..nw {
            let (tx, rx) = sync_channel(64);
            txs.push(tx);
            let failure = &failure;
            // `rx` closes after the error is recorded, so readers never fail first
            scope.spawn(move || failure.record(write_temporary(&rx, tmp, w, k, nw)));
        }
        for path in files {
            let (txs, failure, lines) = (txs.clone(), &failure, &lines);
            scope.spawn(move || match route(path, &txs, k, seed, failure) {
                Ok(Some(n)) => {
                    lines.fetch_add(n, Ordering::Relaxed);
                    eprintln!("read {path}: {n} lines");
                }
                Ok(None) => {}
                Err(e) => failure.record(Err(at(path)(e))),
            });
        }
        // `txs` drops here; the writers finish when the last reader drops its clone
    });
    failure.into_result()?;
    Ok(lines.into_inner())
}

/// Lines for temporary shard `.0`.
type Batch = (usize, Vec<u8>);

/// Send each line of one file to the writer of its shard; returns the number of lines, or
/// None when another thread failed.
fn route(path: &str, txs: &[SyncSender<Batch>], k: usize, seed: u64, failure: &Failure) -> io::Result<Option<usize>> {
    let send = |s: usize, b: Vec<u8>| {
        if failure.seen() || txs[s % txs.len()].send((s, b)).is_err() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    };
    let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); k];
    let mut n = 0usize;
    let read = for_lines(path, |l| {
        let s = (xxh64(l, seed) % k as u64) as usize;
        bufs[s].extend_from_slice(l);
        n += 1;
        if bufs[s].len() < FLUSH {
            return ControlFlow::Continue(());
        }
        send(s, std::mem::replace(&mut bufs[s], Vec::with_capacity(FLUSH + 1024)))
    })?;
    if read.is_break() {
        return Ok(None);
    }
    for (s, b) in bufs.into_iter().enumerate() {
        if !b.is_empty() && send(s, b).is_break() {
            return Ok(None);
        }
    }
    Ok(Some(n))
}

fn temporary(tmp: &str, s: usize) -> String {
    format!("{tmp}/t-{s:04}.tsv.gz")
}

/// Writer `w` of `nw`: compress what arrives for its shards until the readers are done.
fn write_temporary(rx: &Receiver<Batch>, tmp: &str, w: usize, k: usize, nw: usize) -> io::Result<()> {
    let mut enc = Vec::new(); // shard s is at s / nw
    for s in (w..k).step_by(nw) {
        let path = temporary(tmp, s);
        let f = File::create(&path).map_err(at(&path))?;
        enc.push((GzEncoder::new(BufWriter::with_capacity(1 << 18, f), Compression::fast()), path));
    }
    for (s, buf) in rx {
        let (e, path) = &mut enc[s / nw];
        e.write_all(&buf).map_err(at(path))?;
    }
    for (e, path) in enc {
        e.finish().and_then(|mut f| f.flush()).map_err(at(&path))?;
    }
    Ok(())
}

/// Pass 2 for one shard: read temporary shard `i`, shuffle it, write it under its final name
/// and mark it done.
fn shuffle_shard(out: &str, tmp: &str, i: usize, seed: u64) -> io::Result<()> {
    let src = temporary(tmp, i);
    let mut raw = Vec::new();
    File::open(&src).and_then(|f| MultiGzDecoder::new(BufReader::new(f)).read_to_end(&mut raw)).map_err(at(&src))?;
    let mut lines: Vec<&[u8]> = raw.split_inclusive(|&b| b == b'\n').collect();
    lines.sort_unstable(); // pass 1 leaves them in thread arrival order
    let mut rng = SplitMix::new(seed, i as u64);
    for j in (1..lines.len()).rev() {
        lines.swap(j, rng.below(j + 1));
    }
    let dst = format!("{out}/shard-{i:04}.tsv.gz");
    let part = format!("{dst}.tmp");
    write_shard(&part, &lines).map_err(at(&part))?;
    fs::rename(&part, &dst).map_err(at(&dst))?;
    let done = done_marker(out, i);
    File::create(&done).map_err(at(&done))?;
    let _ = fs::remove_file(&src);
    Ok(())
}

fn write_shard(path: &str, lines: &[&[u8]]) -> io::Result<()> {
    let mut w = GzEncoder::new(BufWriter::with_capacity(1 << 20, File::create(path)?), Compression::fast());
    for l in lines {
        w.write_all(l)?;
    }
    w.finish()?.flush()
}

fn done_marker(out: &str, i: usize) -> String {
    format!("{out}/.done-{i:04}")
}

/// Pass 2: shuffle the shards that are not finished yet, `threads` at a time.
fn shuffle_all(out: &str, tmp: &str, k: usize, seed: u64, threads: usize) -> io::Result<()> {
    let failure = Failure::default();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while !failure.seen() {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= k {
                        return;
                    }
                    if !Path::new(&done_marker(out, i)).exists() {
                        failure.record(shuffle_shard(out, tmp, i, seed));
                    }
                }
            });
        }
    });
    failure.into_result()
}

fn run() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: repostal-shard OUT_DIR K SEED THREADS FILE...");
        std::process::exit(2);
    }
    let (out, k, seed, threads) = (&a[1], num::<usize>("K", &a[2]), num::<u64>("SEED", &a[3]), num::<usize>("THREADS", &a[4]).max(1));
    if k == 0 {
        die("K must be at least 1");
    }
    let files = &a[5..];
    let tmp = format!("{out}/tmp");
    fs::create_dir_all(out).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    check_manifest(out, k, seed, files)?;
    if (0..k).all(|i| Path::new(&done_marker(out, i)).exists()) {
        let _ = fs::remove_dir_all(&tmp);
        eprintln!("{out}: all {k} shards already finished");
        return Ok(());
    }
    fs::create_dir_all(&tmp).map_err(at(&tmp))?;
    let t0 = std::time::Instant::now();
    let pass1_done = format!("{tmp}/.pass1-done");
    if !Path::new(&pass1_done).exists() {
        let lines = partition(files, &tmp, k, seed, threads)?;
        File::create(&pass1_done).map_err(at(&pass1_done))?;
        eprintln!("pass 1: {lines} lines in {:.0}s", t0.elapsed().as_secs_f64());
    }
    shuffle_all(out, &tmp, k, seed, threads)?;
    let _ = fs::remove_dir_all(&tmp);
    eprintln!("done in {:.0}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("repostal-shard: {e}");
        std::process::exit(FAILED);
    }
}
