//! Per-country label convention maps (the 2017 relabel rules).
use super::line::{split_header, split_label, Header};
use std::collections::HashMap;

/// country (lower case) -> label -> new label, or "DROP" to drop the line.
pub type Rules = HashMap<String, HashMap<String, String>>;

pub enum Relabel {
    Same,
    Changed(String),
    Drop,
}

/// Apply a per-country label convention map to one training line.
///
/// Only labels change: a line without three fields is left as it is, and so are empty tokens
/// (extra spaces) and tokens without a slash. A changed line loses its line ending.
pub fn relabel_line(line: &str, rules: &Rules) -> Relabel {
    let Some(Header { lang, cc, tokens }) = split_header(line) else { return Relabel::Same };
    let Some(map) = rules.get(cc).or_else(|| rules.get("*")) else { return Relabel::Same };
    let mut out = String::with_capacity(line.len() + 16);
    out.push_str(lang);
    out.push('\t');
    out.push_str(cc);
    out.push('\t');
    let mut changed = false;
    for (k, t) in tokens.split(' ').enumerate() {
        if k > 0 {
            out.push(' ');
        }
        match split_label(t).and_then(|(w, label)| Some((w, map.get(label)?))) {
            Some((_, new)) if new == "DROP" => return Relabel::Drop,
            Some((w, new)) => {
                out.push_str(w);
                out.push('/');
                out.push_str(new);
                changed = true;
            }
            None => out.push_str(t),
        }
    }
    if changed {
        Relabel::Changed(out)
    } else {
        Relabel::Same
    }
}
