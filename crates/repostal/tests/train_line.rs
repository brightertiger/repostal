//! The Rust training-line path (noise, rendering, projection) against a committed
//! fixture: 200 published training lines with the text and labels the retired Python
//! reference produced for them (seed 7, line id = position, noise drawn per line).
use repostal::train::{prepare_line, Prepared, LABELS};

#[test]
fn matches_python_reference_fixture() {
    let data = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/train_lines.jsonl")).unwrap();
    let mut n = 0;
    for (i, row) in data.lines().enumerate() {
        let v: serde_json::Value = serde_json::from_str(row).unwrap();
        let line = v["line"].as_str().unwrap();
        let got = match prepare_line(line, 7, i as u64, &[0.5, 0.3, 0.2], None) {
            Prepared::Ok(t, l) => serde_json::json!({"text": t, "labels": l.iter().map(|&x| LABELS[x as usize]).collect::<Vec<_>>()}),
            Prepared::Unparseable => serde_json::json!("unparseable"),
            Prepared::Inexact => serde_json::json!("inexact"),
            Prepared::Empty => serde_json::json!("empty"),
        };
        assert_eq!(got, v["want"], "line {i}: {line}");
        n += 1;
    }
    assert!(n >= 200);
}
