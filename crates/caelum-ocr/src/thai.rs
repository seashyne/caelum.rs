//! `thai_norm.canonical`: one canonical form for Thai text, so a reading can be
//! compared with a label (and with the Python runtime) without spelling noise.

use unicode_normalization::UnicodeNormalization;

const VOWEL_MARKS: &[char] = &['ั', 'ิ', 'ี', 'ึ', 'ื', 'ุ', 'ู', 'ฺ', '็'];
const TONE_MARKS: &[char] = &['่', '้', '๊', '๋', '์', '๎'];
const NIKHAHIT: char = 'ํ';

fn mark_class(c: char) -> Option<u8> {
    if VOWEL_MARKS.contains(&c) {
        Some(0)
    } else if TONE_MARKS.contains(&c) {
        Some(1)
    } else if c == NIKHAHIT {
        Some(2)
    } else {
        None
    }
}

fn translate(c: char) -> Option<char> {
    Some(match c {
        '\u{F700}' => '\u{E10}',
        '\u{F701}' => '\u{E34}',
        '\u{F702}' => '\u{E35}',
        '\u{F703}' => '\u{E36}',
        '\u{F704}' => '\u{E37}',
        '\u{F705}' | '\u{F70A}' | '\u{F713}' => '\u{E48}',
        '\u{F706}' | '\u{F70B}' | '\u{F714}' => '\u{E49}',
        '\u{F707}' | '\u{F70C}' | '\u{F715}' => '\u{E4A}',
        '\u{F708}' | '\u{F70D}' | '\u{F716}' => '\u{E4B}',
        '\u{F709}' | '\u{F70E}' | '\u{F717}' => '\u{E4C}',
        '\u{F70F}' => '\u{E0D}',
        '\u{F710}' => '\u{E31}',
        '\u{F711}' => '\u{E4D}',
        '\u{F712}' => '\u{E47}',
        '\u{F718}' => '\u{E38}',
        '\u{F719}' => '\u{E39}',
        '\u{F71A}' => '\u{E3A}',
        '\u{A0}' => ' ',
        // zero-width space / joiners, word joiner, soft hyphen, BOM
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{AD}' | '\u{FEFF}' => return None,
        _ => return Some(c),
    })
}

pub fn canonical(text: &str) -> String {
    let translated: String = text.chars().filter_map(translate).collect();
    let text: String = translated.nfc().collect();

    // Marks after a base in one order: vowel, then tone / thanthakhat, then
    // nikhahit; a doubled mark renders as one.
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if mark_class(chars[i]).is_some() {
            let start = i;
            while i < chars.len() && mark_class(chars[i]).is_some() {
                i += 1;
            }
            let mut run: Vec<char> = chars[start..i].to_vec();
            if run.len() >= 2 {
                run.sort_by_key(|c| mark_class(*c).unwrap_or(3)); // stable
                let mut prev: Option<char> = None;
                for c in run {
                    if prev != Some(c) {
                        out.push(c);
                        prev = Some(c);
                    }
                }
            } else {
                out.extend(run);
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }

    // Sara am composed: nikhahit (+ tone) + aa -> tone + am, in either order.
    let c: Vec<char> = out.chars().collect();
    let mut s = String::with_capacity(out.len());
    let mut i = 0;
    let tone = |ch: char| TONE_MARKS[..4].contains(&ch);
    while i < c.len() {
        if c[i] == NIKHAHIT && i + 1 < c.len() && c[i + 1] == 'า' {
            s.push('ำ');
            i += 2;
        } else if tone(c[i]) && i + 2 < c.len() && c[i + 1] == NIKHAHIT && c[i + 2] == 'า' {
            s.push(c[i]);
            s.push('ำ');
            i += 3;
        } else if c[i] == NIKHAHIT && i + 2 < c.len() && tone(c[i + 1]) && c[i + 2] == 'า' {
            s.push(c[i + 1]);
            s.push('ำ');
            i += 3;
        } else {
            s.push(c[i]);
            i += 1;
        }
    }
    let s = s.replace("เเ", "แ").replace("ำำ", "ำ");

    let s = s.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    for line in s.split('\n') {
        let mut l = String::new();
        let mut prev_space = false;
        for ch in line.chars() {
            let is_space = matches!(ch, ' ' | '\t' | '\u{c}' | '\u{b}');
            if is_space {
                if !prev_space {
                    l.push(' ');
                }
                prev_space = true;
            } else {
                l.push(ch);
                prev_space = false;
            }
        }
        lines.push(l.trim().to_string());
    }
    lines.join("\n").trim().to_string()
}
