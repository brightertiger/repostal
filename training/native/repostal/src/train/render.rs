//! Tokens -> text with label spans (`render`), and spans -> one label per word (`project`).
use super::line::{Tag, Toks};
use crate::tokenize::{tokenize, Kind};
use unicode_general_category::{get_general_category, GeneralCategory};

/// Bytes `start..end` of the rendered text carry `label`.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub start: usize,
    pub end: usize,
    pub label: u8,
}

/// Kana and Han: written without spaces between words.
#[inline]
fn nospace(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F
    )
}

#[inline]
fn is_digit(c: char) -> bool {
    get_general_category(c) == GeneralCategory::DecimalNumber
}

#[inline]
fn joinless(a: char, b: char) -> bool {
    (nospace(a) && (nospace(b) || is_digit(b))) || (is_digit(a) && nospace(b))
}

/// Whether the tokeniser would read across the end of `run` when `w` is glued to it.
fn one_word(run: &str, w: &str) -> bool {
    let cut = run.len();
    tokenize(&format!("{run}{w}")).iter().any(|t| t.start < cut && cut < t.end)
}

/// Render tokens as text; returns the text and the labelled byte spans.
pub(super) fn render(toks: &Toks) -> (String, Vec<Span>) {
    let mut out = String::with_capacity(64);
    let mut spans: Vec<Span> = Vec::with_capacity(toks.len());
    // text of the separator before the next word; the first one wins, except that a SEP
    // replaces a comma
    let mut pending: Option<&str> = None;
    let mut last = '\0';
    let mut run = 0; // start of the text glued together since the last separator
    for (w, tag) in toks {
        let label = match *tag {
            Tag::FieldSep => {
                pending = pending.or(Some(","));
                continue;
            }
            Tag::Sep => {
                if matches!(pending, None | Some(",")) {
                    pending = Some(w);
                }
                continue;
            }
            Tag::Label(l) => l,
        };
        let (Some(first), Some(end)) = (w.chars().next(), w.chars().next_back()) else {
            continue; // empty token text cannot happen after parse; guard anyway
        };
        let mut glued = false;
        if !out.is_empty() {
            match pending {
                Some(",") => out.push_str(if joinless(last, first) { " " } else { ", " }),
                Some(p) => {
                    out.push(' ');
                    out.push_str(p);
                    out.push(' ');
                }
                None => {
                    // glued, unless that would put two labels in one word
                    glued = joinless(last, first)
                        && (spans.last().is_some_and(|s| s.label == label) || !one_word(&out[run..], w));
                    if !glued {
                        out.push(' ');
                    }
                }
            }
        }
        let start = out.len();
        if !glued {
            run = start;
        }
        out.push_str(w);
        spans.push(Span { start, end: out.len(), label });
        last = end;
        pending = None;
    }
    (out, spans)
}

/// Word labels for `text` from the spans, or None when a word touches two labels or none.
pub(super) fn project(text: &str, spans: &[Span]) -> Option<Vec<u8>> {
    let mut label_at: Vec<Option<u8>> = vec![None; text.len()];
    for s in spans {
        label_at[s.start..s.end].fill(Some(s.label));
    }
    tokenize(text)
        .into_iter()
        .filter(|t| t.kind == Kind::Word)
        .map(|t| {
            let mut labels = label_at[t.start..t.end].iter().copied().flatten();
            let label = labels.next()?;
            labels.all(|l| l == label).then_some(label)
        })
        .collect()
}
