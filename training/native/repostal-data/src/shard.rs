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
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use xxhash_rust::xxh64::xxh64;

const FLUSH: usize = 1 << 16;

fn for_lines(path: &str, mut f: impl FnMut(&[u8])) -> std::io::Result<()> {
    let r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut each = |rd: &mut dyn BufRead| -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(512);
        loop {
            buf.clear();
            if rd.read_until(b'\n', &mut buf)? == 0 {
                return Ok(());
            }
            if buf.last() != Some(&b'\n') {
                buf.push(b'\n');
            }
            f(&buf);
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
            each(&mut BufReader::with_capacity(1 << 20, e))?;
        }
        Ok(())
    } else if path.ends_with(".gz") {
        each(&mut BufReader::with_capacity(1 << 20, MultiGzDecoder::new(r)))
    } else {
        each(&mut BufReader::with_capacity(1 << 20, r))
    }
}

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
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
fn check_manifest(out: &str, k: usize, seed: u64, files: &[String]) {
    // the order of the files does not change the output
    let mut fs_abs: Vec<String> =
        files.iter().map(|f| std::path::absolute(f).unwrap_or_else(|e| die(&format!("{f:?}: {e}"))).to_string_lossy().into_owned()).collect();
    fs_abs.sort();
    let want = format!("K={k}\nSEED={seed}\n{}\n", fs_abs.join("\n"));
    let path = format!("{out}/.manifest");
    match fs::read_to_string(&path) {
        Ok(have) if have == want => return,
        Ok(_) => die(&format!("{out} was started with a different K, SEED or file list (see {path}); use the same arguments or a new OUT_DIR")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => die(&format!("{path}: {e}")),
    }
    let old = fs::read_dir(out).unwrap().any(|e| {
        let n = e.unwrap().file_name().to_string_lossy().into_owned();
        n.starts_with(".done-") || n.starts_with("shard-")
    });
    if old || Path::new(&format!("{out}/tmp/.pass1-done")).exists() {
        die(&format!("{out} holds shards but no .manifest, so their K, SEED and files are unknown; use a new OUT_DIR"));
    }
    // a mistyped input must not end up in the manifest
    for f in files {
        File::open(f).unwrap_or_else(|e| die(&format!("{f}: {e}")));
    }
    fs::write(format!("{path}.tmp"), want).unwrap();
    fs::rename(format!("{path}.tmp"), &path).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: repostal-shard OUT_DIR K SEED THREADS FILE...");
        std::process::exit(2);
    }
    let (out, k, seed, threads) = (a[1].clone(), num::<usize>("K", &a[2]), num::<u64>("SEED", &a[3]), num::<usize>("THREADS", &a[4]));
    if k == 0 {
        die("K must be at least 1");
    }
    let files: Vec<String> = a[5..].to_vec();
    let tmp = format!("{out}/tmp");
    fs::create_dir_all(&out).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    check_manifest(&out, k, seed, &files);
    if (0..k).all(|i| Path::new(&format!("{out}/.done-{i:04}")).exists()) {
        let _ = fs::remove_dir_all(&tmp);
        eprintln!("{out}: all {k} shards already finished");
        return;
    }
    fs::create_dir_all(&tmp).unwrap();
    let t0 = std::time::Instant::now();
    if !Path::new(&format!("{tmp}/.pass1-done")).exists() {
        // readers decompress and route; THREADS writer threads compress (writer w owns
        // the shards s with s % THREADS == w)
        let nw = threads.max(1);
        let mut txs = Vec::new();
        let mut whs = Vec::new();
        for w in 0..nw {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<u8>)>(64);
            txs.push(tx);
            let tmp = tmp.clone();
            whs.push(thread::spawn(move || {
                let mut enc: Vec<Option<GzEncoder<BufWriter<File>>>> = (0..k).map(|_| None).collect();
                for s in (w..k).step_by(nw) {
                    let f = File::create(format!("{tmp}/t-{s:04}.tsv.gz")).unwrap();
                    enc[s] = Some(GzEncoder::new(BufWriter::with_capacity(1 << 18, f), Compression::fast()));
                }
                for (s, buf) in rx {
                    enc[s].as_mut().unwrap().write_all(&buf).unwrap();
                }
                for e in enc.into_iter().flatten() {
                    e.finish().unwrap().flush().unwrap();
                }
            }));
        }
        let txs = Arc::new(txs);
        let lines = Arc::new(AtomicUsize::new(0));
        let hs: Vec<_> = files
            .iter()
            .cloned()
            .map(|path| {
                let (txs, lines) = (txs.clone(), lines.clone());
                thread::spawn(move || {
                    let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); k];
                    let mut n = 0usize;
                    for_lines(&path, |l| {
                        let s = (xxh64(l, seed) % k as u64) as usize;
                        bufs[s].extend_from_slice(l);
                        n += 1;
                        if bufs[s].len() >= FLUSH {
                            let b = std::mem::replace(&mut bufs[s], Vec::with_capacity(FLUSH + 1024));
                            txs[s % nw].send((s, b)).unwrap();
                        }
                    })
                    .unwrap_or_else(|e| panic!("{path}: {e}"));
                    for (s, b) in bufs.into_iter().enumerate() {
                        if !b.is_empty() {
                            txs[s % nw].send((s, b)).unwrap();
                        }
                    }
                    lines.fetch_add(n, Ordering::Relaxed);
                    eprintln!("read {path}: {n} lines");
                })
            })
            .collect();
        for h in hs {
            h.join().expect("a reader failed");
        }
        drop(txs);
        for h in whs {
            h.join().expect("a writer failed");
        }
        File::create(format!("{tmp}/.pass1-done")).unwrap();
        eprintln!("pass 1: {} lines in {:.0}s", lines.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
    }
    let next = Arc::new(AtomicUsize::new(0));
    let hs: Vec<_> = (0..threads.max(1))
        .map(|_| {
            let (next, out, tmp) = (next.clone(), out.clone(), tmp.clone());
            thread::spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= k {
                    return;
                }
                let done = format!("{out}/.done-{i:04}");
                if Path::new(&done).exists() {
                    continue;
                }
                let src = format!("{tmp}/t-{i:04}.tsv.gz");
                let mut raw = Vec::new();
                MultiGzDecoder::new(BufReader::new(File::open(&src).unwrap())).read_to_end(&mut raw).unwrap();
                let mut ls: Vec<&[u8]> = raw.split_inclusive(|&b| b == b'\n').collect();
                ls.sort_unstable(); // pass 1 leaves them in thread arrival order
                let mut r = SplitMix(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i as u64);
                for j in (1..ls.len()).rev() {
                    let x = (r.next() % (j as u64 + 1)) as usize;
                    ls.swap(j, x);
                }
                let dst = format!("{out}/shard-{i:04}.tsv.gz");
                let mut w = GzEncoder::new(BufWriter::with_capacity(1 << 20, File::create(format!("{dst}.tmp")).unwrap()), Compression::fast());
                for l in &ls {
                    w.write_all(l).unwrap();
                }
                w.finish().unwrap().flush().unwrap();
                fs::rename(format!("{dst}.tmp"), &dst).unwrap();
                File::create(&done).unwrap();
                let _ = fs::remove_file(&src);
            })
        })
        .collect();
    for h in hs {
        h.join().expect("a shuffler failed");
    }
    let _ = fs::remove_dir_all(&tmp);
    eprintln!("done in {:.0}s", t0.elapsed().as_secs_f64());
}
