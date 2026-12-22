//! repostal-shard end to end: reproducible output, a rerun that does nothing, and refusal
//! to continue with other parameters.
use flate2::read::MultiGzDecoder;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn shard(out: &Path, k: &str, files: &[PathBuf]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_repostal-shard")).arg(out).args([k, "7", "4"]).args(files).output().unwrap()
}

fn shards(out: &Path, k: usize) -> Vec<Vec<u8>> {
    (0..k).map(|i| std::fs::read(out.join(format!("shard-{i:04}.tsv.gz"))).unwrap()).collect()
}

#[test]
fn reproducible_and_safe_to_rerun() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("shard");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut want = Vec::new();
    let files: Vec<PathBuf> = (0..4)
        .map(|f| {
            let ls: Vec<String> = (0..20_000).map(|i| format!("en\tus\t{i}/house_number file{f}/road")).collect();
            let p = dir.join(format!("in{f}.tsv"));
            std::fs::write(&p, ls.join("\n")).unwrap();
            want.extend(ls);
            p
        })
        .collect();
    let (a, b) = (dir.join("a"), dir.join("b"));
    assert!(shard(&a, "3", &files).status.success());
    assert!(shard(&b, "3", &files).status.success());
    let first = shards(&a, 3);
    assert!(first == shards(&b, 3), "same inputs, different shards");

    let mut got = String::new();
    for s in &first {
        MultiGzDecoder::new(&s[..]).read_to_string(&mut got).unwrap();
    }
    let mut got: Vec<&str> = got.lines().collect();
    got.sort_unstable();
    want.sort_unstable();
    assert!(got == want, "lines lost or added");

    let again = shard(&a, "3", &files);
    assert!(again.status.success());
    let err = String::from_utf8_lossy(&again.stderr).into_owned();
    assert!(err.contains("already finished") && !err.contains("pass 1"), "{err}");

    // other K, other files, no K: refused, and the finished shards stay as they were
    for (k, fs) in [("2", &files[..]), ("5", &files[..]), ("3", &files[..2]), ("0", &files[..])] {
        assert_eq!(shard(&a, k, fs).status.code(), Some(2), "K={k}, {} files", fs.len());
    }
    assert!(first == shards(&a, 3));
}
