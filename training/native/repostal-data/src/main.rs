//! Pass 1 sampler, the same rule as repostal_training/data/sample_pool.py but fast enough to keep
//! up with gzip: keep a line when xxh64(tagged text) < RATE * 2^64, or when it is among
//! the BOTTOM_K smallest hashes of its (country, language) stratum.
//! Usage: <stream> | repostal-sample-pool OUTPREFIX SOURCE [RATE] [BOTTOM_K]
use std::collections::{BinaryHeap, HashMap};
use std::io::{BufRead, BufReader, BufWriter, Write};
use xxhash_rust::xxh64::xxh64;

/// What is kept per (country, language).
#[derive(Default)]
struct Stratum {
    lines: u64,
    /// the lines with the smallest hashes so far, largest hash on top
    bottom: BinaryHeap<(u64, Vec<u8>)>,
}

fn usage(msg: &str) -> ! {
    eprintln!("repostal-sample-pool: {msg}; usage: <stream> | repostal-sample-pool OUTPREFIX SOURCE [RATE] [BOTTOM_K]");
    std::process::exit(2);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        usage("missing arguments");
    }
    let (out, source) = (&a[1], &a[2]);
    let rate: f64 = a.get(3).map(|s| s.parse().unwrap_or_else(|_| usage("RATE must be a number"))).unwrap_or(0.01);
    let k: usize = a.get(4).map(|s| s.parse().unwrap_or_else(|_| usage("BOTTOM_K must be a positive integer"))).unwrap_or(1000);
    if k == 0 {
        usage("BOTTOM_K must be a positive integer");
    }
    let thresh = (rate * 18446744073709551616.0) as u64;
    // keyed by the line's first two fields as they stand, "language \t country"
    let mut strata: HashMap<Vec<u8>, Stratum> = HashMap::new();
    let mut bern = BufWriter::with_capacity(1 << 20, std::fs::File::create(format!("{out}.bern.tsv")).unwrap());
    let stdin = std::io::stdin();
    let mut r = BufReader::with_capacity(1 << 22, stdin.lock());
    let mut line = Vec::with_capacity(512);
    let (mut n, mut bad) = (0u64, 0u64);
    let t0 = std::time::Instant::now();
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line).unwrap() == 0 {
            break;
        }
        n += 1;
        if line.last() != Some(&b'\n') {
            bad += 1;
            continue;
        }
        let mut it = line.splitn(3, |&b| b == b'\t');
        let (lang, cc, rest) = match (it.next(), it.next(), it.next()) {
            (Some(l), Some(c), Some(r)) => (l, c, r),
            _ => {
                bad += 1;
                continue;
            }
        };
        let h = xxh64(rest, 0);
        let key = &line[..lang.len() + 1 + cc.len()];
        let stratum = match strata.get_mut(key) {
            Some(s) => s,
            None => strata.entry(key.to_vec()).or_default(),
        };
        stratum.lines += 1;
        if h < thresh {
            bern.write_all(&line).unwrap();
        }
        let hp = &mut stratum.bottom;
        if hp.len() < k {
            hp.push((h, line.clone()));
        } else if hp.peek().unwrap().0 > h {
            hp.pop();
            hp.push((h, line.clone()));
        }
        if n % 100_000_000 == 0 {
            eprintln!("{source} {n} lines {}s strata={}", t0.elapsed().as_secs(), strata.len());
        }
    }
    bern.flush().unwrap();
    let mut b = BufWriter::new(std::fs::File::create(format!("{out}.bottom.tsv")).unwrap());
    for s in strata.values() {
        for (_, l) in s.bottom.iter() {
            b.write_all(l).unwrap();
        }
    }
    b.flush().unwrap();
    let mut c: Vec<(&[u8], u64)> = strata.iter().map(|(key, s)| (key.as_slice(), s.lines)).collect();
    c.sort_by_key(|&(_, lines)| std::cmp::Reverse(lines));
    let mut f = BufWriter::new(std::fs::File::create(format!("{out}.counts.tsv")).unwrap());
    for (key, lines) in c {
        let key = String::from_utf8_lossy(key);
        let (lang, cc) = key.split_once('\t').expect("a key holds one tab");
        writeln!(f, "{source}\t{cc}\t{lang}\t{lines}").unwrap();
    }
    f.flush().unwrap();
    eprintln!("DONE {source} lines={n} bad={bad} secs={}", t0.elapsed().as_secs());
}
