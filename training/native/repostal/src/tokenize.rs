//! The one tokeniser (word splitter) of training data and test sets. The inference
//! package (src/repostal) runs the same rules as two regexes; repostal_training/bundle.py
//! checks that they agree.
//!
//! Rules:
//! * whitespace separates tokens and is dropped;
//! * every punctuation or symbol character is its own `Punct` token;
//! * a word is a run of letters, marks and digits in one script; digits and marks
//!   (Common / Inherited script) join whatever run they are in, a letter of another
//!   script starts a new token;
//! * every Han ideograph is its own token.
//! Offsets are byte offsets into the input string.

use unicode_general_category::{get_general_category, GeneralCategory as G};

use unicode_script::{Script, UnicodeScript};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Word,
    Punct,
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Space,
    Punct,
    /// a letter or other word character with a definite script
    Letter(Script),
    /// digit, mark or other script-neutral word character
    Neutral,
    Ideograph,
}

#[inline]
fn classify(c: char) -> Class {
    if c.is_whitespace() {
        return Class::Space;
    }
    if c.is_ascii() {
        return if c.is_ascii_alphabetic() {
            Class::Letter(Script::Latin)
        } else if c.is_ascii_digit() {
            Class::Neutral
        } else {
            Class::Punct
        };
    }
    match get_general_category(c) {
        G::UppercaseLetter
        | G::LowercaseLetter
        | G::TitlecaseLetter
        | G::ModifierLetter
        | G::OtherLetter => {
            let s = c.script();
            match s {
                Script::Han => Class::Ideograph,
                Script::Common | Script::Inherited | Script::Unknown => Class::Neutral,
                _ => Class::Letter(s),
            }
        }
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => Class::Neutral,
        G::DecimalNumber | G::LetterNumber | G::OtherNumber => Class::Neutral,
        G::SpaceSeparator | G::LineSeparator | G::ParagraphSeparator => Class::Space,
        G::Control | G::Format => Class::Space,
        _ => Class::Punct,
    }
}

pub fn tokenize(text: &str) -> Vec<Token> {
    let mut out = Vec::with_capacity(16);
    // current word: start offset and script (None while only neutral chars seen)
    let mut cur: Option<(usize, Option<Script>)> = None;
    for (i, c) in text.char_indices() {
        let cls = classify(c);
        match cls {
            Class::Letter(s) => match cur {
                Some((st, None)) => cur = Some((st, Some(s))),
                Some((_, Some(cs))) if cs == s => {}
                Some((st, Some(_))) => {
                    out.push(Token { start: st, end: i, kind: Kind::Word });
                    cur = Some((i, Some(s)));
                }
                None => cur = Some((i, Some(s))),
            },
            Class::Neutral => {
                if cur.is_none() {
                    cur = Some((i, None));
                }
            }
            _ => {
                if let Some((st, _)) = cur.take() {
                    out.push(Token { start: st, end: i, kind: Kind::Word });
                }
                match cls {
                    Class::Punct => out.push(Token { start: i, end: i + c.len_utf8(), kind: Kind::Punct }),
                    Class::Ideograph => out.push(Token { start: i, end: i + c.len_utf8(), kind: Kind::Word }),
                    _ => {}
                }
            }
        }
    }
    if let Some((st, _)) = cur {
        out.push(Token { start: st, end: text.len(), kind: Kind::Word });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn words(s: &str) -> Vec<&str> {
        tokenize(s).iter().map(|t| &s[t.start..t.end]).collect()
    }
    #[test]
    fn splits() {
        assert_eq!(words("12 Main St., Springfield"), vec!["12", "Main", "St", ".", ",", "Springfield"]);
        assert_eq!(words("北京市朝阳区1号"), vec!["北", "京", "市", "朝", "阳", "区", "1", "号"]);
        assert_eq!(words("ул.Ленина12"), vec!["ул", ".", "Ленина12"]);
        assert_eq!(words("3-3-1 4F"), vec!["3", "-", "3", "-", "1", "4F"]);
        assert_eq!(words("東京都ひばりが丘"), vec!["東", "京", "都", "ひばりが", "丘"]);
    }
}
