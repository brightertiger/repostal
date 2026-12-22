//! Values that Python and Rust each define, compared so that a change to one side fails here.
//! The Python side is read as text; a file or constant that cannot be found is a failure.
use repostal::train::{in_heldout_region, LABELS};
use xxhash_rust::xxh64::xxh64;

/// A file under `training/`.
fn read(path: &str) -> String {
    let full = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

/// The integer of the module-level line `NAME = 123  # comment`.
fn python_int(path: &str, name: &str) -> u64 {
    let src = read(path);
    let value = src
        .lines()
        .find_map(|l| l.strip_prefix(name)?.trim_start().strip_prefix('='))
        .unwrap_or_else(|| panic!("no {name} in {path}"));
    let value = value.split('#').next().unwrap().trim().replace('_', "");
    value.parse().unwrap_or_else(|_| panic!("{name} in {path} is not a plain integer: {value}"))
}

#[test]
fn labels_match_python() {
    let src = read("repostal_training/constants.py");
    let list = src.split_once("\nLABELS = [").expect("no LABELS in constants.py").1.split_once(']').unwrap().0;
    let python: Vec<&str> = list
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| item.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or_else(|| panic!("not a plain string: {item}")))
        .collect();
    assert_eq!(python, LABELS);
}

/// The Rust seed and percentage are literals inside `in_heldout_region`, so the rule is
/// compared by what it does: enough addresses that every bucket of 100 is hit, the ones at
/// the threshold included.
#[test]
fn heldout_rule_matches_python() {
    let lines_py = "repostal_training/data/lines.py";
    let (seed, pct) = (python_int(lines_py, "HELD_SEED"), python_int(lines_py, "HELD_PCT"));
    let mut hit = [false; 100];
    for i in 0..5000 {
        let bucket = xxh64(format!("{i} main st").as_bytes(), seed) % 100;
        hit[bucket as usize] = true;
        let line = format!("en\tus\t{i}/house_number |/FSEP Main/road St/road\n");
        assert_eq!(in_heldout_region(&line), bucket < pct, "HELD_SEED {seed}, HELD_PCT {pct}, bucket {bucket}: {line}");
    }
    assert!(hit.iter().all(|&h| h));
}

/// Malformed lines, where the reading of the published split matters. The bucket is Python's,
/// `bucket(split_key(tagged))` of build_splits.py run on the line's bytes; the key is in the
/// comment. Each pair is one shape on both sides of the threshold.
#[test]
fn heldout_rule_matches_python_on_malformed_lines() {
    for (line, bucket) in [
        // no `/`: the word loses its last byte. Tabs and line ends separate tokens
        ("en\tus\t7/house_number Main\tSt/road\n", 4), // "7 mai st"
        ("en\tus\t100/house_number Main\tSt/road\n", 99), // "100 mai st"
        ("en\tus\t7/house_number Main\r\nSt/road\r\n", 4), // "7 mai st"
        ("en\tus\t100/house_number Main\r\nSt/road\r\n", 99), // "100 mai st"
        // the last byte is inside a character
        ("ja\tjp\t4/house_number 東京\x0b都/city\n", 4), // "4 東\u{fffd} 都"
        ("ja\tjp\t7/house_number 東京\x0b都/city\n", 41), // "7 東\u{fffd} 都"
        // a no-break space does not separate tokens
        ("en\tus\t24/house_number Main\u{a0}St\x0cW/road\n", 3), // "24 main\u{a0}s w"
        ("en\tus\t18/house_number Main\u{a0}St\x0cW/road\n", 11), // "18 main\u{a0}s w"
    ] {
        assert_eq!(in_heldout_region(line), bucket < 5, "bucket {bucket}: {line:?}");
    }
}

/// Here and not in `repostal-data`, whose tests CI does not run. That crate is a binary, so
/// its default is read from the source: the fallback of argument 4.
#[test]
fn sample_pool_default_matches_python() {
    let main_rs = read("native/repostal-data/src/main.rs");
    let arg = main_rs.lines().find(|l| l.contains("a.get(4)")).expect("no a.get(4) in main.rs");
    let default = arg.rsplit_once(".unwrap_or(").expect("no default for a.get(4)").1.split_once(')').unwrap().0;
    let rust: u64 = default.replace('_', "").parse().expect("the default of a.get(4) is not a plain integer");
    assert_eq!(rust, python_int("repostal_training/data/sample_pool.py", "BOTTOM_K"));
}
