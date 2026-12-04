//! Text clean-up and the line filter: look-alike script fixes, the Thai
//! spelling validity score, decimal-comma repair, and the reason a reading is
//! dropped.

use crate::thai::canonical;

const THAI_CONS: std::ops::RangeInclusive<char> = '\u{E01}'..='\u{E2E}';
const THAI_MARKS: &[char] = &[
    '\u{E31}', '\u{E34}', '\u{E35}', '\u{E36}', '\u{E37}', '\u{E38}', '\u{E39}', '\u{E3A}',
    '\u{E47}', '\u{E48}', '\u{E49}', '\u{E4A}', '\u{E4B}', '\u{E4C}', '\u{E4D}', '\u{E4E}',
];
const THAI_LEADING: &[char] = &['\u{E40}', '\u{E41}', '\u{E42}', '\u{E43}', '\u{E44}'];

fn is_thai(c: char) -> bool {
    ('\u{E00}'..='\u{E7F}').contains(&c)
}

fn is_cons(c: char) -> bool {
    THAI_CONS.contains(&c)
}

/// `fix_scripts`: a lone Latin W glued to Thai letters is a พ, and a Latin O or
/// Arabic 0 inside a run of Thai digits is a ๐.
pub fn fix_scripts(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch == 'W' || ch == 'w' {
            let prev_ok = i == 0 || !c[i - 1].is_ascii_alphabetic();
            let mut j = i + 1;
            if j < c.len() && c[j] == '.' {
                j += 1;
            }
            let next_thai = j < c.len()
                && (('\u{E01}'..='\u{E2E}').contains(&c[j])
                    || ('\u{E40}'..='\u{E44}').contains(&c[j]));
            if prev_ok && next_thai {
                out.push('พ');
                i += 1;
                continue;
            }
        }
        if ch == 'O' || ch == 'o' || ch == '0' {
            let prev_thai_digit = i > 0 && ('๐'..='๙').contains(&c[i - 1]);
            let next_thai_digit = i + 1 < c.len() && ('๐'..='๙').contains(&c[i + 1]);
            if prev_thai_digit || next_thai_digit {
                out.push('๐');
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Share of Thai characters that break Thai spelling: a mark with no consonant
/// under it, or a leading vowel not followed by a consonant.
pub fn invalid_share(text: &str) -> f32 {
    let c: Vec<char> = text.chars().collect();
    let (mut thai, mut bad) = (0usize, 0usize);
    for i in 0..c.len() {
        if !is_thai(c[i]) {
            continue;
        }
        thai += 1;
        let prev = if i > 0 { c[i - 1] } else { ' ' };
        if THAI_MARKS.contains(&c[i]) {
            let ok = is_cons(prev) || (THAI_MARKS.contains(&prev) && i >= 2 && is_cons(c[i - 2]));
            if !ok {
                bad += 1;
            }
        } else if THAI_LEADING.contains(&c[i]) {
            if !(i + 1 < c.len() && is_cons(c[i + 1])) {
                bad += 1;
            }
        }
    }
    if thai == 0 {
        0.0
    } else {
        bad as f32 / thai as f32
    }
}

/// `decimal_comma`: the last comma of an amount followed by exactly two digits
/// ("88,226,21", "280,00") is a decimal point.
pub fn decimal_comma(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(c.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == ','
            && i >= 1
            && c[i - 1].is_ascii_digit()
            && i + 2 < c.len()
            && c[i + 1].is_ascii_digit()
            && c[i + 2].is_ascii_digit()
            && !(i + 3 < c.len()
                && (c[i + 3].is_ascii_digit() || c[i + 3] == '.' || c[i + 3] == ','))
            && groups_ok(&c, i)
        {
            out.push('.');
            i += 1;
            continue;
        }
        out.push(c[i]);
        i += 1;
    }
    out.into_iter().collect()
}

/// Is the run of digits before the comma at `i` of the form `\d{1,3}(,\d{3})*`,
/// with nothing digit-like, dot or comma before it?
fn groups_ok(c: &[char], i: usize) -> bool {
    let mut k = i;
    loop {
        let mut n = 0;
        while k > 0 && c[k - 1].is_ascii_digit() {
            k -= 1;
            n += 1;
        }
        if n == 0 || n > 3 {
            return false;
        }
        if n == 3 && k > 0 && c[k - 1] == ',' {
            k -= 1;
            continue;
        }
        return k == 0 || !(c[k - 1].is_ascii_digit() || c[k - 1] == '.' || c[k - 1] == ',');
    }
}

pub struct RecCfg {
    pub drop_below: f32,
    pub min_chars: usize,
    pub min_chars_digits: Option<usize>,
    pub min_chars_digits_height: f32,
    pub min_chars_latin: bool,
    pub junk_below: f32,
    pub junk_invalid: f32,
}

/// Why the line filter drops a reading, or `None`. `hratio` is the box height
/// over the page's line height, for the digit exception.
pub fn drop_reason(text: &str, conf: f32, hratio: f32, cfg: &RecCfg) -> Option<&'static str> {
    if text.is_empty() {
        return Some("empty");
    }
    if conf < cfg.drop_below {
        return Some("low_confidence");
    }
    let bare: String = text.chars().filter(|c| *c != ' ').collect();
    let mut short = cfg.min_chars;
    if let Some(digits) = cfg.min_chars_digits {
        let digitish = |c: char| {
            c.is_ascii_digit()
                || ('\u{E50}'..='\u{E59}').contains(&c)
                || (cfg.min_chars_latin && c.is_ascii_alphabetic())
        };
        if !bare.is_empty()
            && bare.chars().all(digitish)
            && (cfg.min_chars_digits_height <= 0.0 || hratio >= cfg.min_chars_digits_height)
        {
            short = digits;
        }
    }
    if bare.chars().count() < short {
        return Some("too_short");
    }
    if conf < cfg.junk_below && invalid_share(text) > cfg.junk_invalid {
        return Some("invalid_thai");
    }
    None
}

/// `fix_scripts(canonical(text))`, the form the filter and the output use.
pub fn clean(text: &str) -> String {
    fix_scripts(&canonical(text))
}

/// `_digits`: the Arabic and Thai digits of a reading, in order.
pub fn digits(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_digit() || ('๐'..='๙').contains(c))
        .collect()
}

/// `_base`: a reading without its above/below marks (sara am as its aa) and
/// spaces — what a floating-mark re-read must leave unchanged.
pub fn base(text: &str) -> String {
    text.replace('ำ', "า")
        .chars()
        .filter(|c| {
            !(*c == '\u{E31}'
                || ('\u{E34}'..='\u{E3A}').contains(c)
                || ('\u{E47}'..='\u{E4E}').contains(c)
                || c.is_whitespace())
        })
        .collect()
}
