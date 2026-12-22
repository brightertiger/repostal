//! Label-preserving noise. The number and order of the random draws are part of the
//! training data's definition: changing either changes every noised line.
use super::line::{label_index, Tag, Toks};
use crate::rng::SplitMix;
use unicode_general_category::{get_general_category, GeneralCategory as G};

/// How much noise a line gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Level {
    /// None; draws nothing.
    Clean,
    /// One operation, at most one typo.
    Light,
    /// Two to four different operations, one to three typos.
    Heavy,
}

impl Level {
    /// The level number Python passes: 0, 1, and 2 or anything above it for `Heavy`.
    pub(super) fn from_number(n: usize) -> Level {
        match n {
            0 => Level::Clean,
            1 => Level::Light,
            _ => Level::Heavy,
        }
    }
}

/// Draw a level with the given weights (clean, light, heavy).
pub(super) fn pick_level(rng: &mut SplitMix, w: &[f64; 3]) -> Level {
    let u = rng.unit() * (w[0] + w[1] + w[2]);
    if u < w[0] {
        Level::Clean
    } else if u < w[0] + w[1] {
        Level::Light
    } else {
        Level::Heavy
    }
}

#[derive(Clone, Copy)]
enum NoiseOp {
    Typos,
    Case,
    DropSeps,
    DropRegion,
    Abbreviate,
}

impl NoiseOp {
    /// Operations are drawn by position, so the order matters.
    const ALL: [NoiseOp; 5] =
        [NoiseOp::Typos, NoiseOp::Case, NoiseOp::DropSeps, NoiseOp::DropRegion, NoiseOp::Abbreviate];
}

pub(super) fn noisy(mut toks: Toks, level: Level, rng: &mut SplitMix) -> Toks {
    let ops = match level {
        Level::Clean => return toks,
        Level::Light => vec![NoiseOp::ALL[rng.below(NoiseOp::ALL.len())]],
        Level::Heavy => {
            let k = rng.randint(2, 4);
            rng.sample(&NoiseOp::ALL, k)
        }
    };
    for op in ops {
        match op {
            NoiseOp::Typos => {
                let k = if level == Level::Light { 1 } else { rng.randint(1, 3) };
                typos(&mut toks, rng, k);
            }
            NoiseOp::Case => change_case(&mut toks, rng),
            NoiseOp::DropSeps => toks.retain(|(_, tag)| !tag.is_sep()),
            NoiseOp::DropRegion => drop_region(&mut toks, rng),
            NoiseOp::Abbreviate => abbreviate(&mut toks, rng),
        }
    }
    toks
}

// ---------------------------------------------------------------- operations
/// One typo in each of up to `k` words of four or more characters.
fn typos(toks: &mut Toks, rng: &mut SplitMix, k: usize) {
    let long: Vec<usize> =
        (0..toks.len()).filter(|&i| !toks[i].1.is_sep() && toks[i].0.chars().count() >= 4).collect();
    for i in rng.sample(&long, k.min(long.len())) {
        toks[i].0 = typo(&toks[i].0, rng);
    }
}

/// The whole address in lower, upper or title case.
fn change_case(toks: &mut Toks, rng: &mut SplitMix) {
    let recase: fn(&str) -> String = match rng.below(3) {
        0 => str::to_lowercase,
        1 => str::to_uppercase,
        _ => title,
    };
    for (w, _) in toks.iter_mut().filter(|(_, tag)| !tag.is_sep()) {
        *w = recase(w);
    }
}

/// Drop the country, the state or both, unless nothing else would be left.
fn drop_region(toks: &mut Toks, rng: &mut SplitMix) {
    const COUNTRY: Tag = Tag::Label(label_index("country"));
    const STATE: Tag = Tag::Label(label_index("state"));
    let dropped: &[Tag] = match rng.below(3) {
        0 => &[COUNTRY],
        1 => &[STATE],
        _ => &[COUNTRY, STATE],
    };
    if toks.iter().any(|(_, tag)| !tag.is_sep() && !dropped.contains(tag)) {
        toks.retain(|(_, tag)| !dropped.contains(tag));
    }
}

/// Abbreviate most of the words that have an abbreviation, keeping their case.
fn abbreviate(toks: &mut Toks, rng: &mut SplitMix) {
    for (w, _) in toks.iter_mut().filter(|(_, tag)| !tag.is_sep()) {
        let lower = w.to_lowercase();
        let Some((_, short)) = ABBREV.iter().find(|(long, _)| *long == lower) else { continue };
        if rng.unit() >= 0.7 {
            continue;
        }
        let short = short[rng.below(short.len())];
        *w = if all_up(w) {
            short.to_uppercase()
        } else if w.chars().next().is_some_and(is_up) {
            capitalise(short)
        } else {
            short.to_string()
        };
    }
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

/// Swap, drop, double or mistype one inner character.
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

const ROWS: [&[u8]; 3] = [b"qwertyuiop", b"asdfghjkl", b"zxcvbnm"];

/// The keys around `c` on a QWERTY keyboard (lower case): left, right, then the row above
/// and the row below. Empty when `c` is not an ASCII letter.
fn adjacent(c: char) -> Vec<char> {
    let c = c.to_ascii_lowercase();
    let find = |row: &[u8]| row.iter().position(|&k| char::from(k) == c);
    let Some((r, i)) = ROWS.iter().enumerate().find_map(|(r, row)| Some((r, find(row)?))) else {
        return vec![];
    };
    let key = |r: Option<usize>, i: Option<usize>| Some(char::from(*ROWS.get(r?)?.get(i?)?));
    let (above, row, below) = (r.checked_sub(1), Some(r), Some(r + 1));
    let (left, same, right) = (i.checked_sub(1), Some(i), Some(i + 1));
    [
        key(row, left),
        key(row, right),
        key(above, left),
        key(above, same),
        key(above, right),
        key(below, left),
        key(below, same),
        key(below, right),
    ]
    .into_iter()
    .flatten()
    .collect()
}

// ---------------------------------------------------------------- letters and case
#[inline]
fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter
    )
}

fn is_up(c: char) -> bool {
    c.to_uppercase().eq([c]) && !c.to_lowercase().eq([c])
}

fn all_up(w: &str) -> bool {
    w.to_uppercase() == w && w.to_lowercase() != w
}

fn capitalise(w: &str) -> String {
    let mut cs = w.chars();
    cs.next().into_iter().flat_map(char::to_uppercase).chain(cs).collect()
}

/// Upper case after an uncased character, lower case after a cased one.
fn title(w: &str) -> String {
    let mut out = String::with_capacity(w.len());
    let mut after_cased = false;
    for c in w.chars() {
        if after_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        after_cased = !c.to_lowercase().eq(c.to_uppercase());
    }
    out
}
