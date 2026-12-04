//! Python binding (`repostal_py`) used by training and data preparation: the one word
//! splitter, the label-preserving noise and label projection, the 2017 relabel rules and
//! the held-out split rule.
use pyo3::prelude::*;

/// Tokens of `text`: (start byte, end byte, is a word) per token.
#[pyfunction]
fn tokenize(text: &str) -> Vec<(usize, usize, bool)> {
    repostal::tokenize::tokenize(text)
        .into_iter()
        .map(|t| (t.start, t.end, t.kind == repostal::tokenize::Kind::Word))
        .collect()
}

/// One training line -> (text, word label ids), or a string saying why it was dropped
/// ("unparseable", "inexact", "empty"). level None = draw it from `weights`.
#[pyfunction]
#[pyo3(signature = (line, seed, line_id, weights=(0.5, 0.3, 0.2), level=None))]
fn prepare_line(py: Python<'_>, line: &str, seed: u64, line_id: u64, weights: (f64, f64, f64), level: Option<usize>) -> PyObject {
    use repostal::train::{prepare_line as prep, Prepared};
    match prep(line, seed, line_id, &[weights.0, weights.1, weights.2], level) {
        Prepared::Ok(t, l) => (t, l).into_py(py),
        Prepared::Unparseable => "unparseable".into_py(py),
        Prepared::Inexact => "inexact".into_py(py),
        Prepared::Empty => "empty".into_py(py),
    }
}

/// Render tokens [(text, label name)] (already edited by an evaluation-only noise
/// generator) and project labels: -> (text, word label ids) or the reason it failed.
#[pyfunction]
fn render_labelled(py: Python<'_>, toks: Vec<(String, String)>) -> PyObject {
    match repostal::train::render_labelled(&toks) {
        Ok((t, l)) => (t, l).into_py(py),
        Err(e) => e.into_py(py),
    }
}

/// Apply a label convention map {cc: {label: new label | "DROP"}} to one line:
/// -> the line (changed or not) or None when it is dropped; plus whether it changed.
#[pyfunction]
fn relabel_line(line: &str, rules: repostal::train::Rules) -> (Option<String>, bool) {
    use repostal::train::Relabel;
    match repostal::train::relabel_line(line, &rules) {
        Relabel::Same => (Some(line.to_string()), false),
        Relabel::Changed(s) => (Some(s), true),
        Relabel::Drop => (None, false),
    }
}

/// Whether a published training line's address lies in the held-out region (the
/// split rule of repostal_training/data/build_splits.py); training sources with `heldout: true` skip them.
#[pyfunction]
fn in_heldout_region(line: &str) -> bool {
    repostal::train::in_heldout_region(line)
}

#[pymodule]
fn repostal_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_line, m)?)?;
    m.add_function(wrap_pyfunction!(render_labelled, m)?)?;
    m.add_function(wrap_pyfunction!(relabel_line, m)?)?;
    m.add_function(wrap_pyfunction!(in_heldout_region, m)?)?;
    Ok(())
}
