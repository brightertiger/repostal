//! The tagged-line format: `lang \t cc \t token/label token/label ...`, where a label is
//! one of `LABELS`, or `FSEP` / `SEP` for a separator between fields.

pub const LABELS: [&str; 20] = [
    "house", "category", "near", "house_number", "road", "unit", "level", "staircase",
    "entrance", "po_box", "postcode", "suburb", "city_district", "city", "island",
    "state_district", "state", "country_region", "country", "world_region",
];

/// Index of a label known at compile time; an unknown name does not compile when used in a
/// `const`.
pub(super) const fn label_index(name: &str) -> u8 {
    let mut i = 0;
    while i < LABELS.len() {
        if same(LABELS[i].as_bytes(), name.as_bytes()) {
            return i as u8;
        }
        i += 1;
    }
    panic!("not in LABELS")
}

/// `a == b`, which is not yet available in a `const fn`.
const fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// What the part after a token's last `/` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tag {
    /// An index into `LABELS`.
    Label(u8),
    /// `FSEP`: a field boundary, whatever its text; rendered as a comma.
    FieldSep,
    /// `SEP`: a separator whose own text is rendered.
    Sep,
}

impl Tag {
    pub(super) fn from_name(s: &str) -> Option<Tag> {
        match s {
            "FSEP" => Some(Tag::FieldSep),
            "SEP" => Some(Tag::Sep),
            _ => LABELS.iter().position(|l| *l == s).map(|i| Tag::Label(i as u8)),
        }
    }

    #[inline]
    pub(super) fn is_sep(self) -> bool {
        !matches!(self, Tag::Label(_))
    }
}

pub(super) type Toks = Vec<(String, Tag)>;

pub(super) struct Header<'a> {
    pub lang: &'a str,
    pub cc: &'a str,
    /// The tagged tokens, without the line ending; further tabs stay in here.
    pub tokens: &'a str,
}

/// Split a line into its three fields; None when it has fewer. What to do then, and how
/// `tokens` splits into tokens, is up to each caller (they differ, see there).
pub(super) fn split_header(line: &str) -> Option<Header<'_>> {
    let mut it = line.trim_end_matches(['\n', '\r']).splitn(3, '\t');
    Some(Header { lang: it.next()?, cc: it.next()?, tokens: it.next()? })
}

/// `token/label` at the last slash; None without a slash. The token may be empty.
pub(super) fn split_label(t: &str) -> Option<(&str, &str)> {
    t.rsplit_once('/')
}

/// The tokens of a line, strictly: only a space separates tokens (runs of them count as
/// one), and one token without text, slash or known label makes the whole line unparseable.
pub(super) fn parse_line(line: &str) -> Option<Toks> {
    let mut toks = Vec::with_capacity(16);
    for t in split_header(line)?.tokens.split(' ').filter(|t| !t.is_empty()) {
        let (w, label) = split_label(t)?;
        if w.is_empty() {
            return None;
        }
        toks.push((w.to_string(), Tag::from_name(label)?));
    }
    Some(toks)
}
