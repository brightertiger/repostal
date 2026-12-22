//! repostal's training-side Rust: the one word splitter (`tokenize`), the training-line
//! path (`train`: parsing a libpostal-format line, label-preserving noise, rendering,
//! label projection, the 2017 relabel rules and the held-out split rule), used from Python
//! through the `repostal-py` binding, and the seeded generator (`rng`) that `repostal-data`
//! shares.
mod casefold_table;
pub mod rng;
pub mod tokenize;
pub mod train;
