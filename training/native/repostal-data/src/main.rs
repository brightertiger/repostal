//! Pass 1 sampler, the same rule as repostal_training/data/sample_pool.py but fast enough to keep
//! up with gzip: keep a line when xxh64(tagged text) < RATE * 2^64, or when it is among
//! the BOTTOM_K smallest hashes of its (country, language) stratum.
//! Usage: <stream> | repostal-sample-pool OUTPREFIX SOURCE [RATE] [BOTTOM_K]
use std::collections::{BinaryHeap, HashMap};
use std::io::{BufRead, BufReader, BufWriter, Write};
use xxhash_rust::xxh64::xxh64;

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
    let mut counts: HashMap<(Vec<u8>, Vec<u8>), u64> = HashMap::new();
    let mut heaps: HashMap<(Vec<u8>, Vec<u8>), BinaryHeap<(u64, Vec<u8>)>> = HashMap::new();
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
        let key = (cc.to_vec(), lang.to_vec());
        *counts.entry(key.clone()).or_insert(0) += 1;
        if h < thresh {
            bern.write_all(&line).unwrap();
        }
        let hp = heaps.entry(key).or_default();
        if hp.len() < k {
            hp.push((h, line.clone()));
        } else if hp.peek().unwrap().0 > h {
            hp.pop();
            hp.push((h, line.clone()));
        }
        if n % 100_000_000 == 0 {
            eprintln!("{source} {n} lines {}s strata={}", t0.elapsed().as_secs(), counts.len());
        }
    }
    bern.flush().unwrap();
    let mut b = BufWriter::new(std::fs::File::create(format!("{out}.bottom.tsv")).unwrap());
    for hp in heaps.values() {
        for (_, l) in hp.iter() {
            b.write_all(l).unwrap();
        }
    }
    b.flush().unwrap();
    let mut c: Vec<_> = counts.into_iter().collect();
    c.sort_by(|x, y| y.1.cmp(&x.1));
    let mut f = BufWriter::new(std::fs::File::create(format!("{out}.counts.tsv")).unwrap());
    for ((cc, lang), v) in c {
        writeln!(f, "{source}\t{}\t{}\t{v}", String::from_utf8_lossy(&cc), String::from_utf8_lossy(&lang)).unwrap();
    }
    f.flush().unwrap();
    eprintln!("DONE {source} lines={n} bad={bad} secs={}", t0.elapsed().as_secs());
}
