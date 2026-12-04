//! Word boxes: the line cut into the tokens the recognizer spaced, each
//! token's box interpolated along the line quad (`_words`).

use serde::Serialize;

use crate::geom::{self, Quad};
use crate::rec::CharInfo;
use crate::text;

#[derive(Clone, Serialize)]
pub struct Word {
    pub text: String,
    pub confidence: f32,
    #[serde(rename = "box")]
    pub box_: Vec<[f32; 2]>,
}

fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

/// A Thai mark sits on its base character and is skipped when the glyph pitch
/// is measured (Python's `category == "Mn"`).
fn is_mark(c: char) -> bool {
    c == '\u{E31}' || ('\u{E34}'..='\u{E3A}').contains(&c) || ('\u{E47}'..='\u{E4E}').contains(&c)
}

fn lerp(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

/// Words of one line with their boxes, cut from the character positions the
/// recognizer reported (space-separated tokens; Thai runs without spaces stay
/// one token). Without positions the whole line is one word.
pub fn words(chars: &[CharInfo], box_: &Quad, line_text: &str, conf: f32) -> Vec<Word> {
    let whole = vec![Word {
        text: line_text.to_string(),
        confidence: round4(conf),
        box_: box_.to_vec(),
    }];
    if chars.is_empty() {
        return whole;
    }
    let mut tokens: Vec<Vec<&CharInfo>> = Vec::new();
    let mut gaps: Vec<f32> = Vec::new(); // centre of the space after each token
    let mut cur: Vec<&CharInfo> = Vec::new();
    for c in chars {
        let sep =
            c.ch.chars()
                .next()
                .map(|x| x.is_whitespace())
                .unwrap_or(true);
        if sep {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
                gaps.push((c.x0 + c.x1) / 2.0);
            } else if let Some(g) = gaps.last_mut() {
                *g = (*g + (c.x0 + c.x1) / 2.0) / 2.0; // a run of spaces: its middle
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let adv = advance(&tokens);
    let mut out = Vec::new();
    for (n, tok) in tokens.iter().enumerate() {
        let t = text::clean(&tok.iter().map(|c| c.ch.as_str()).collect::<String>());
        if t.is_empty() {
            continue;
        }
        let (first, last) = (tok[0].x0, tok[tok.len() - 1].x1);
        let x0 = if n > 0 {
            first.min((gaps[n - 1] + 0.2 * adv).max(first - 0.5 * adv))
        } else {
            (first - adv).max(0.0)
        };
        let x1 = if n < gaps.len() && n < tokens.len() - 1 {
            last.max((gaps[n] - 0.2 * adv).min(last + 0.5 * adv))
        } else {
            (last + 0.5 * adv).min(1.0)
        };
        let p = tok.iter().map(|c| c.p).sum::<f32>() / tok.len() as f32;
        out.push(Word {
            text: t,
            confidence: round4(p),
            box_: vec![
                lerp(box_[0], box_[1], x0),
                lerp(box_[0], box_[1], x1),
                lerp(box_[3], box_[2], x1),
                lerp(box_[3], box_[2], x0),
            ],
        });
    }
    if out.is_empty() {
        whole
    } else {
        out
    }
}

/// Median distance between consecutive spacing characters inside words, as a
/// share of the line width: the glyph pitch.
fn advance(tokens: &[Vec<&CharInfo>]) -> f32 {
    let mut steps: Vec<f32> = Vec::new();
    for tok in tokens {
        let xs: Vec<f32> = tok
            .iter()
            .filter(|c| !c.ch.is_empty() && !is_mark(c.ch.chars().next().unwrap()))
            .map(|c| c.x0)
            .collect();
        for w in xs.windows(2) {
            if w[1] > w[0] {
                steps.push(w[1] - w[0]);
            }
        }
    }
    if !steps.is_empty() {
        return geom::median(&mut steps);
    }
    let n: usize = tokens.iter().map(|t| t.len()).sum();
    if tokens.is_empty() {
        0.0
    } else {
        (tokens.last().unwrap().last().unwrap().x1 - tokens[0][0].x0) / n.max(1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ci(ch: &str, x0: f32, x1: f32, p: f32) -> CharInfo {
        CharInfo {
            ch: ch.into(),
            x0,
            x1,
            p,
        }
    }

    const BOX: Quad = [[0.0, 0.0], [100.0, 0.0], [100.0, 10.0], [0.0, 10.0]];

    #[test]
    fn no_positions_is_one_word() {
        let w = words(&[], &BOX, "ทั้งบรรทัด", 0.9);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].text, "ทั้งบรรทัด");
        assert_eq!(w[0].box_, BOX.to_vec());
        assert_eq!(w[0].confidence, 0.9);
    }

    #[test]
    fn spaces_split_words() {
        let chars = [
            ci("ก", 0.1, 0.2, 0.9),
            ci(" ", 0.2, 0.3, 0.5),
            ci("า", 0.3, 0.4, 0.8),
        ];
        let w = words(&chars, &BOX, "ก า", 0.9);
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "ก");
        assert_eq!(w[1].text, "า");
        assert!((w[0].confidence - 0.9).abs() < 1e-6);
        assert!((w[1].confidence - 0.8).abs() < 1e-6);
        assert!(w[0].box_[0][0] <= 10.0);
        assert!(w[1].box_[1][0] >= 40.0);
    }
}
