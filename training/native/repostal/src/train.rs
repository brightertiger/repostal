//! The training-line path: parse a libpostal-format training line, apply
//! label-preserving noise, render it as text, tokenise it with the one tokeniser and
//! project the labels onto our word tokens. Noise is seeded per line (see `rng`).
mod heldout;
mod line;
mod noise;
mod relabel;
mod render;

pub use heldout::{casefold, in_heldout_region};
pub use line::LABELS;
pub use relabel::{relabel_line, Relabel, Rules};

use crate::rng::SplitMix;
use line::{parse_line, Tag, Toks};
use noise::{noisy, pick_level, Level};
use render::{project, render};

/// Why a line gives no training example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropReason {
    /// Not `lang\tcc\ttoken/label ...`, or a label we do not know.
    Unparseable,
    /// A word touches two labels, or text without a label.
    Inexact,
    /// No words left.
    Empty,
}

impl DropReason {
    /// The name Python sees.
    pub fn as_str(self) -> &'static str {
        match self {
            DropReason::Unparseable => "unparseable",
            DropReason::Inexact => "inexact",
            DropReason::Empty => "empty",
        }
    }
}

/// Rendered text and one label id (an index into `LABELS`) per word.
pub type Example = (String, Vec<u8>);

fn render_and_project(toks: &Toks) -> Result<Example, DropReason> {
    let (text, spans) = render(toks);
    let labels = project(&text, &spans).ok_or(DropReason::Inexact)?;
    if labels.is_empty() {
        return Err(DropReason::Empty);
    }
    Ok((text, labels))
}

/// One training line -> rendered text and word labels. `level` None = draw from `weights`.
pub fn prepare_line(line: &str, seed: u64, line_id: u64, weights: &[f64; 3], level: Option<usize>) -> Result<Example, DropReason> {
    let toks = parse_line(line).ok_or(DropReason::Unparseable)?;
    let mut rng = SplitMix::new(seed, line_id);
    let level = level.map_or_else(|| pick_level(&mut rng, weights), Level::from_number);
    render_and_project(&noisy(toks, level, &mut rng))
}

/// Render already-noised tokens (text, label name) and project: for the evaluation-only
/// noise generator, which edits tokens itself and must not reuse the training noise.
pub fn render_labelled(toks: &[(String, String)]) -> Result<Example, DropReason> {
    let toks = toks
        .iter()
        .filter(|(w, _)| !w.is_empty())
        .map(|(w, l)| Some((w.clone(), Tag::from_name(l)?)))
        .collect::<Option<Toks>>()
        .ok_or(DropReason::Unparseable)?;
    render_and_project(&toks)
}
