//! The training-line path: parse a libpostal-format training line, apply
//! label-preserving noise, render it as text, tokenise it with the one tokeniser and
//! project the labels onto our word tokens.
//!
//! Randomness: SplitMix64 seeded per line from (seed, line id), with simple draws
//! (`below` = next % n, `unit` = top 53 bits), so a line's noise does not depend on the
//! batch it falls in or on the worker that reads it.

use crate::tokenize::{tokenize, Kind};
use unicode_general_category::{get_general_category, GeneralCategory as G};

pub const LABELS: [&str; 20] = [
    "house", "category", "near", "house_number", "road", "unit", "level", "staircase",
    "entrance", "po_box", "postcode", "suburb", "city_district", "city", "island",
    "state_district", "state", "country_region", "country", "world_region",
];
const FSEP: u8 = 254;
const SEP: u8 = 255;

fn label_id(s: &str) -> Option<u8> {
    match s {
        "FSEP" => Some(FSEP),
        "SEP" => Some(SEP),
        _ => LABELS.iter().position(|l| *l == s).map(|i| i as u8),
    }
}
#[inline]
fn is_sep(l: u8) -> bool {
    l >= FSEP
}

// ---------------------------------------------------------------- rng
pub struct SplitMix(u64);
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
impl SplitMix {
    pub fn new(seed: u64, line: u64) -> Self {
        SplitMix(seed.wrapping_mul(GOLDEN) ^ line)
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    fn randint(&mut self, a: usize, b: usize) -> usize {
        a + self.below(b - a + 1)
    }
    fn sample<T: Copy>(&mut self, seq: &[T], k: usize) -> Vec<T> {
        let mut pool = seq.to_vec();
        for j in 0..k {
            let r = j + self.below(pool.len() - j);
            pool.swap(j, r);
        }
        pool.truncate(k);
        pool
    }
}

// ---------------------------------------------------------------- parse
pub type Toks = Vec<(String, u8)>;

pub fn parse_line(line: &str) -> Option<(&str, &str, Toks)> {
    let line = line.trim_end_matches(['\n', '\r']);
    let mut it = line.splitn(3, '\t');
    let (lang, cc, rest) = (it.next()?, it.next()?, it.next()?);
    let mut toks = Vec::with_capacity(16);
    for t in rest.split(' ') {
        if t.is_empty() {
            continue;
        }
        let i = t.rfind('/')?;
        if i == 0 {
            return None;
        }
        toks.push((t[..i].to_string(), label_id(&t[i + 1..])?));
    }
    Some((lang, cc, toks))
}

// ---------------------------------------------------------------- noise
const ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
fn adjacent(c: char) -> Vec<char> {
    let c = c.to_ascii_lowercase();
    let rows: Vec<Vec<char>> = ROWS.iter().map(|r| r.chars().collect()).collect();
    for (r, row) in rows.iter().enumerate() {
        if let Some(i) = row.iter().position(|&x| x == c) {
            let mut near = Vec::new();
            if i > 0 {
                near.push(row[i - 1]);
            }
            if i + 1 < row.len() {
                near.push(row[i + 1]);
            }
            for rr in [r as isize - 1, r as isize + 1] {
                if (0..3).contains(&rr) {
                    let other = &rows[rr as usize];
                    for j in [i as isize - 1, i as isize, i as isize + 1] {
                        if j >= 0 && (j as usize) < other.len() {
                            near.push(other[j as usize]);
                        }
                    }
                }
            }
            return near;
        }
    }
    vec![]
}

const ABBREV: &[(&str, &[&str])] = &[
    ("street", &["st", "st."]), ("avenue", &["ave", "av"]), ("road", &["rd"]), ("boulevard", &["blvd"]),
    ("drive", &["dr"]), ("lane", &["ln"]), ("court", &["ct"]), ("place", &["pl"]), ("square", &["sq"]),
    ("highway", &["hwy"]), ("parkway", &["pkwy"]), ("terrace", &["ter"]), ("circle", &["cir"]),
    ("north", &["n", "n."]), ("south", &["s", "s."]), ("east", &["e", "e."]), ("west", &["w", "w."]),
    ("apartment", &["apt", "apt."]), ("suite", &["ste"]), ("building", &["bldg"]), ("floor", &["fl"]),
    ("saint", &["st", "st."]), ("mount", &["mt"]), ("fort", &["ft"]), ("county", &["co"]),
    ("straße", &["str", "str."]), ("strasse", &["str", "str."]), ("platz", &["pl"]),
    ("avenida", &["av", "av."]), ("calle", &["c", "cl"]), ("carrera", &["cra", "kr"]), ("rua", &["r", "r."]),
    ("chemin", &["ch"]), ("route", &["rte"]), ("via", &["v"]), ("viale", &["v.le"]), ("piazza", &["p.za"]),
    ("ulica", &["ul", "ul."]), ("prospekt", &["pr"]), ("улица", &["ул"]), ("проспект", &["пр"]),
    ("jalan", &["jl", "jln"]),
];

#[inline]
fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
    )
}
#[inline]
fn is_nd(c: char) -> bool {
    get_general_category(c) == G::DecimalNumber
}
fn up(c: char) -> String {
    c.to_uppercase().collect()
}
fn low(c: char) -> String {
    c.to_lowercase().collect()
}
fn is_up(c: char) -> bool {
    let s = c.to_string();
    up(c) == s && low(c) != s
}
fn all_up(w: &str) -> bool {
    w.to_uppercase() == w && w.to_lowercase() != w
}
fn title(w: &str) -> String {
    let mut out = String::with_capacity(w.len());
    let mut prev = false;
    for c in w.chars() {
        if prev {
            out.push_str(&low(c));
        } else {
            out.push_str(&up(c));
        }
        prev = low(c) != up(c);
    }
    out
}

fn typo(w: &str, rng: &mut SplitMix) -> String {
    let ch: Vec<char> = w.chars().collect();
    let n = ch.len();
    if n < 4 || !ch.iter().any(|&c| is_letter(c)) {
        return w.to_string();
    }
    let i = 1 + rng.below(n - 2);
    let op = rng.below(4);
    let s = |a: &[char]| a.iter().collect::<String>();
    let swap = || format!("{}{}{}{}", s(&ch[..i]), ch[i + 1], ch[i], s(&ch[i + 2..]));
    match op {
        0 => swap(),
        1 => format!("{}{}", s(&ch[..i]), s(&ch[i + 1..])),
        2 => format!("{}{}{}", s(&ch[..i]), ch[i], s(&ch[i..])),
        _ => {
            let c = ch[i];
            if c.is_ascii_alphabetic() {
                let near = adjacent(c);
                let k = near[rng.below(near.len())];
                let k = if is_up(c) { k.to_ascii_uppercase() } else { k };
                format!("{}{}{}", s(&ch[..i]), k, s(&ch[i + 1..]))
            } else {
                swap()
            }
        }
    }
}

const OPS: [u8; 5] = [0, 1, 2, 3, 4]; // typo, case, seps, drop, abbrev
const COUNTRY: u8 = 18;
const STATE: u8 = 16;

fn typos(mut toks: Toks, rng: &mut SplitMix, k: usize) -> Toks {
    let idx: Vec<usize> =
        (0..toks.len()).filter(|&i| !is_sep(toks[i].1) && toks[i].0.chars().count() >= 4).collect();
    if idx.is_empty() {
        return toks;
    }
    for i in rng.sample(&idx, k.min(idx.len())) {
        toks[i].0 = typo(&toks[i].0, rng);
    }
    toks
}

pub fn noisy(mut toks: Toks, level: usize, rng: &mut SplitMix) -> Toks {
    if level == 0 {
        return toks;
    }
    let ops: Vec<u8> = if level == 1 {
        vec![OPS[rng.below(5)]]
    } else {
        let k = rng.randint(2, 4);
        rng.sample(&OPS, k)
    };
    for op in ops {
        match op {
            0 => {
                let k = if level == 1 { 1 } else { rng.randint(1, 3) };
                toks = typos(toks, rng, k);
            }
            1 => {
                let m = rng.below(3);
                for t in toks.iter_mut() {
                    if !is_sep(t.1) {
                        t.0 = match m {
                            0 => t.0.to_lowercase(),
                            1 => t.0.to_uppercase(),
                            _ => title(&t.0),
                        };
                    }
                }
            }
            2 => toks.retain(|t| !is_sep(t.1)),
            3 => {
                let set: &[u8] = match rng.below(3) {
                    0 => &[COUNTRY],
                    1 => &[STATE],
                    _ => &[COUNTRY, STATE],
                };
                let out: Toks = toks.iter().filter(|t| !set.contains(&t.1)).cloned().collect();
                if out.iter().any(|t| !is_sep(t.1)) {
                    toks = out;
                }
            }
            _ => {
                for t in toks.iter_mut() {
                    let lo = t.0.to_lowercase();
                    if let Some((_, ab)) = ABBREV.iter().find(|(k, _)| *k == lo) {
                        if !is_sep(t.1) && rng.unit() < 0.7 {
                            let mut a = ab[rng.below(ab.len())].to_string();
                            if all_up(&t.0) {
                                a = a.to_uppercase();
                            } else if t.0.chars().next().map(is_up).unwrap_or(false) {
                                let mut cs = a.chars();
                                let f = cs.next().unwrap();
                                a = format!("{}{}", up(f), cs.as_str());
                            }
                            t.0 = a;
                        }
                    }
                }
            }
        }
    }
    toks
}

pub fn pick_level(rng: &mut SplitMix, w: &[f64; 3]) -> usize {
    let u = rng.unit() * (w[0] + w[1] + w[2]);
    let mut acc = 0.0;
    for (i, x) in w.iter().enumerate() {
        acc += x;
        if u < acc {
            return i;
        }
    }
    2
}

// ---------------------------------------------------------------- render + project
#[inline]
fn nospace(c: char) -> bool {
    let o = c as u32;
    (0x3040..=0x30FF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0x4E00..=0x9FFF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x20000..=0x2FA1F).contains(&o)
        || (0x31F0..=0x31FF).contains(&o)
}
#[inline]
fn joinless(a: char, b: char) -> bool {
    (nospace(a) && (nospace(b) || is_nd(b))) || (is_nd(a) && nospace(b))
}

/// Render tokens as text; returns the text and (start, end, label) byte spans.
pub fn render(toks: &Toks) -> (String, Vec<(usize, usize, u8)>) {
    let mut out = String::with_capacity(64);
    let mut spans = Vec::with_capacity(toks.len());
    let mut pending: Option<&str> = None;
    let mut last = '\0';
    for (w, lab) in toks {
        if *lab == FSEP {
            if pending.is_none() {
                pending = Some(",");
            }
            continue;
        }
        if *lab == SEP {
            if pending.is_none() || pending == Some(",") {
                pending = Some(w.as_str());
            }
            continue;
        }
        let first = match w.chars().next() {
            Some(c) => c,
            None => continue, // empty token text cannot happen after parse; guard anyway
        };
        if !out.is_empty() {
            match pending {
                Some(",") => out.push_str(if joinless(last, first) { " " } else { ", " }),
                Some(p) => {
                    out.push(' ');
                    out.push_str(p);
                    out.push(' ');
                }
                None => {
                    if !joinless(last, first) {
                        out.push(' ');
                    }
                }
            }
        }
        let s = out.len();
        out.push_str(w);
        spans.push((s, out.len(), *lab));
        last = w.chars().last().unwrap();
        pending = None;
    }
    (out, spans)
}

pub enum Prepared {
    Ok(String, Vec<u8>),
    Unparseable,
    Inexact,
    Empty,
}

/// Word labels for `text` from the spans, or None when a word touches two labels.
pub fn project(text: &str, spans: &[(usize, usize, u8)]) -> Option<Vec<u8>> {
    let mut lab_at = vec![u8::MAX; text.len()];
    for &(s, e, l) in spans {
        lab_at[s..e].fill(l);
    }
    let mut out = Vec::new();
    for t in tokenize(text) {
        if t.kind != Kind::Word {
            continue;
        }
        let mut got = u8::MAX;
        for &l in &lab_at[t.start..t.end] {
            if l == u8::MAX {
                continue;
            }
            if got == u8::MAX {
                got = l;
            } else if got != l {
                return None;
            }
        }
        if got == u8::MAX {
            return None;
        }
        out.push(got);
    }
    Some(out)
}

/// One training line -> rendered text and word labels. `level` None = draw from `weights`.
pub fn prepare_line(line: &str, seed: u64, line_id: u64, weights: &[f64; 3], level: Option<usize>) -> Prepared {
    let Some((_, _, toks)) = parse_line(line) else { return Prepared::Unparseable };
    let mut rng = SplitMix::new(seed, line_id);
    let lvl = level.unwrap_or_else(|| pick_level(&mut rng, weights));
    let toks = noisy(toks, lvl, &mut rng);
    let (text, spans) = render(&toks);
    match project(&text, &spans) {
        None => Prepared::Inexact,
        Some(l) if l.is_empty() => Prepared::Empty,
        Some(l) => Prepared::Ok(text, l),
    }
}

/// Render already-noised tokens (text, label name) and project: for the evaluation-only
/// noise generator, which edits tokens itself and must not reuse the training noise.
pub fn render_labelled(toks: &[(String, String)]) -> Result<(String, Vec<u8>), &'static str> {
    let mut t: Toks = Vec::with_capacity(toks.len());
    for (w, l) in toks {
        if w.is_empty() {
            continue;
        }
        t.push((w.clone(), label_id(l).ok_or("unparseable")?));
    }
    let (text, spans) = render(&t);
    match project(&text, &spans) {
        None => Err("inexact"),
        Some(l) if l.is_empty() => Err("empty"),
        Some(l) => Ok((text, l)),
    }
}

// ---------------------------------------------------------------- held-out region
/// Python's str.casefold for the characters where it differs from lower-casing in
/// address text (full folding of ß, final sigma, ligatures, a few others).
fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            'ﬀ' => out.push_str("ff"),
            'ﬁ' => out.push_str("fi"),
            'ﬂ' => out.push_str("fl"),
            'ﬃ' => out.push_str("ffi"),
            'ﬄ' => out.push_str("ffl"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            'ŉ' => out.push_str("ʼn"),
            'ſ' => out.push('s'),
            'ϐ' => out.push('β'),
            'ϑ' => out.push('θ'),
            'ϕ' => out.push('φ'),
            'ϖ' => out.push('π'),
            'ϰ' => out.push('κ'),
            'ϱ' => out.push('ρ'),
            'ϵ' => out.push('ε'),
            'ẛ' => out.push('ṡ'),
            'µ' => out.push('μ'),
            'և' => out.push_str("եւ"),
            'ᾳ' | 'ᾼ' => out.push_str("αι"),
            'ῃ' | 'ῌ' => out.push_str("ηι"),
            'ῳ' | 'ῼ' => out.push_str("ωι"),
            'ͅ' | 'ι' => out.push('ι'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// The held-out split rule (repostal_training/data/build_splits.py): an address is held out when
/// xxh64(casefold(its word tokens joined by spaces), seed 7) % 100 < 5.
pub fn in_heldout_region(line: &str) -> bool {
    let Some(rest) = line.splitn(3, '\t').nth(2) else { return false };
    let mut words: Vec<&str> = Vec::with_capacity(16);
    // Python's bytes.split(): ASCII whitespace only
    for t in rest.split([' ', '\t', '\n', '\r', '\x0b', '\x0c']).filter(|t| !t.is_empty()) {
        let (w, lab) = match t.rfind('/') {
            Some(i) => (&t[..i], &t[i + 1..]),
            None => ("", t),
        };
        if lab != "FSEP" && lab != "SEP" {
            words.push(w);
        }
    }
    let addr = casefold(&words.join(" "));
    xxhash_rust::xxh64::xxh64(addr.as_bytes(), 7) % 100 < 5
}

// ---------------------------------------------------------------- relabel
/// country (lower case) -> label -> new label, or "DROP" to drop the line.
pub type Rules = std::collections::HashMap<String, std::collections::HashMap<String, String>>;
pub enum Relabel {
    Same,
    Changed(String),
    Drop,
}

/// Apply a per-country label convention map to one training line.
pub fn relabel_line(line: &str, rules: &Rules) -> Relabel {
    let line = line.trim_end_matches(['\n', '\r']);
    let mut it = line.splitn(3, '\t');
    let (Some(lang), Some(cc), Some(rest)) = (it.next(), it.next(), it.next()) else { return Relabel::Same };
    let Some(r) = rules.get(cc).or_else(|| rules.get("*")) else { return Relabel::Same };
    let mut out = String::with_capacity(line.len() + 16);
    out.push_str(lang);
    out.push('\t');
    out.push_str(cc);
    out.push('\t');
    let mut changed = false;
    for (k, t) in rest.split(' ').enumerate() {
        if k > 0 {
            out.push(' ');
        }
        match t.rfind('/').and_then(|i| r.get(&t[i + 1..]).map(|n| (i, n))) {
            Some((_, n)) if n == "DROP" => return Relabel::Drop,
            Some((i, n)) => {
                out.push_str(&t[..=i]);
                out.push_str(n);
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
