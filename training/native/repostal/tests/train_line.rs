//! The Rust training-line path (noise, rendering, projection) against a committed
//! fixture: 200 published training lines with the text and labels the retired Python
//! reference produced for them (seed 7, line id = position, noise drawn per line).
use repostal::train::{casefold, in_heldout_region, prepare_line, DropReason, LABELS};

#[test]
fn matches_python_reference_fixture() {
    let data = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/train_lines.jsonl")).unwrap();
    let mut n = 0;
    for (i, row) in data.lines().enumerate() {
        let v: serde_json::Value = serde_json::from_str(row).unwrap();
        let line = v["line"].as_str().unwrap();
        let got = match prepare_line(line, 7, i as u64, &[0.5, 0.3, 0.2], None) {
            Ok((t, l)) => serde_json::json!({"text": t, "labels": l.iter().map(|&x| LABELS[x as usize]).collect::<Vec<_>>()}),
            Err(DropReason::Unparseable) => serde_json::json!("unparseable"),
            Err(DropReason::Inexact) => serde_json::json!("inexact"),
            Err(DropReason::Empty) => serde_json::json!("empty"),
        };
        assert_eq!(got, v["want"], "line {i}: {line}");
        n += 1;
    }
    assert!(n >= 200);
}

/// Kana glued to kana or digits is one word to the tokeniser, so a label change there needs
/// a space; where the tokeniser splits anyway (Han) or the label is the same, no space.
#[test]
fn label_change_inside_a_kana_run_gets_a_space() {
    let clean = |line: &str| match prepare_line(line, 0, 0, &[1.0, 0.0, 0.0], Some(0)) {
        Ok((t, l)) => (t, l.iter().map(|&x| LABELS[x as usize]).collect::<Vec<_>>()),
        Err(_) => panic!("dropped: {line}"),
    };
    assert_eq!(clean("ja\tjp\t5/house_number ビル/house"), ("5 ビル".into(), vec!["house_number", "house"]));
    assert_eq!(clean("ja\tjp\tひばり/city がおか/suburb"), ("ひばり がおか".into(), vec!["city", "suburb"]));
    assert_eq!(clean("ja\tjp\tひばり/city が/city 丘/suburb 5/house_number"), ("ひばりが丘5".into(), vec!["city", "suburb", "house_number"]));
}

/// The held-out rule hashes Python's str.casefold; these characters once folded differently.
#[test]
fn casefold_is_pythons() {
    for (c, want) in [
        ("ΐ", "\u{3b9}\u{308}\u{301}"),
        ("ΰ", "\u{3c5}\u{308}\u{301}"),
        ("ᾶ", "\u{3b1}\u{342}"),
        ("ᾀ", "\u{1f00}\u{3b9}"),
        ("ǰ", "j\u{30c}"),
        ("ẖ", "h\u{331}"),
        ("ﬓ", "\u{574}\u{576}"),
        ("ᲀ", "в"),
        ("ꭰ", "\u{13a0}"),
        ("Ꭰ", "\u{13a0}"),
        ("Straße ΟΔΟΣ", "strasse οδοσ"),
    ] {
        assert_eq!(casefold(c), want, "{c}");
    }
    // bucket 3 of 100 in Python: held out
    assert!(in_heldout_region("el\tcy\tΠρωταΐας/road 6/house_number |/FSEP Αθήνα/city\n"));
}
