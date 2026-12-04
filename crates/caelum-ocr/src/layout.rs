//! Line geometry and reading order: the page's line height, its skew, and the
//! XY-cut that reads text columns one after the other (`_blocks`,
//! `_banded_columns`, `_prose`, `_list_pair`, `_numbered_across`).

use crate::geom::{self, Quad};

pub fn line_height(boxes: &[Quad]) -> f32 {
    let mut hs: Vec<f32> = boxes.iter().map(|b| geom::quad_h(b).max(1.0)).collect();
    if hs.is_empty() {
        return 1.0;
    }
    let lines: Vec<f32> = boxes
        .iter()
        .zip(hs.iter())
        .filter(|(b, h)| geom::quad_w(b) >= 2.0 * **h)
        .map(|(_, h)| *h)
        .collect();
    if lines.len() >= 3 {
        geom::median(&mut lines.clone())
    } else {
        geom::median(&mut hs)
    }
}

/// Median text-line angle in degrees, from boxes at least 3x wider than tall.
pub fn page_skew(boxes: &[Quad]) -> f32 {
    let mut angles: Vec<f32> = Vec::new();
    for b in boxes {
        let (dx, dy) = (b[1][0] - b[0][0], b[1][1] - b[0][1]);
        let h = geom::quad_h(b).max(1.0);
        if (dx * dx + dy * dy).sqrt() >= 3.0 * h {
            angles.push(dy.atan2(dx).to_degrees());
        }
    }
    if angles.is_empty() {
        0.0
    } else {
        geom::median(&mut angles)
    }
}

#[derive(Clone, Copy)]
pub struct ColsRules {
    pub list_rep: f32,
    pub list_facing: f32,
    pub list_max_w: f32,
    pub list_enum: f32,
}

impl Default for ColsRules {
    fn default() -> Self {
        Self { list_rep: 0.6, list_facing: 0.0, list_max_w: 10.0, list_enum: 0.0 }
    }
}

type Ext = (f32, f32, f32, f32); // xmin, xmax, ymin, ymax

/// Rows of box indices: blocks in reading order, each block's rows top to
/// bottom and each row left to right, in the deskewed frame.
pub fn reading_order(boxes: &[Quad], texts: Option<&[String]>, rules: &ColsRules) -> Vec<Vec<usize>> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let angle = -page_skew(boxes).to_radians();
    let (sin, cos) = angle.sin_cos();
    let rotate = |b: &Quad| -> Ext {
        let pts: Vec<[f32; 2]> = b
            .iter()
            .map(|p| [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos])
            .collect();
        (
            pts.iter().map(|p| p[0]).fold(f32::MAX, f32::min),
            pts.iter().map(|p| p[0]).fold(f32::MIN, f32::max),
            pts.iter().map(|p| p[1]).fold(f32::MAX, f32::min),
            pts.iter().map(|p| p[1]).fold(f32::MIN, f32::max),
        )
    };
    let ext: Vec<Ext> = boxes.iter().map(rotate).collect();
    let hmed = line_height(boxes);
    let idx: Vec<usize> = (0..boxes.len()).collect();
    let mut blks = blocks(&idx, &ext, hmed, texts, 0, rules);
    if angle != 0.0 {
        // The unrotated frame is used for the blocks when it finds more of them.
        let flat: Vec<Ext> = boxes
            .iter()
            .map(|b| {
                (
                    b.iter().map(|p| p[0]).fold(f32::MAX, f32::min),
                    b.iter().map(|p| p[0]).fold(f32::MIN, f32::max),
                    b.iter().map(|p| p[1]).fold(f32::MAX, f32::min),
                    b.iter().map(|p| p[1]).fold(f32::MIN, f32::max),
                )
            })
            .collect();
        let alt = blocks(&idx, &flat, hmed, texts, 0, rules);
        if alt.len() > blks.len() {
            blks = alt;
        }
    }
    let cy: Vec<f32> = ext.iter().map(|e| (e.2 + e.3) / 2.0).collect();
    let rx: Vec<f32> = ext.iter().map(|e| (e.0 + e.1) / 2.0).collect();
    let hs: Vec<f32> = boxes.iter().map(|b| geom::quad_h(b).max(1.0)).collect();
    let tol = 0.5 * hmed;
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for blk in &blks {
        let full: Vec<usize> = {
            let f: Vec<usize> = blk.iter().copied().filter(|&i| hs[i] >= 0.6 * hmed).collect();
            if f.is_empty() {
                blk.clone()
            } else {
                f
            }
        };
        let full_set: std::collections::HashSet<usize> = full.iter().copied().collect();
        let mut sorted_full = full.clone();
        sorted_full.sort_by(|&a, &b| cy[a].total_cmp(&cy[b]));
        let mut brows: Vec<Vec<usize>> = Vec::new();
        for i in sorted_full {
            if let Some(last) = brows.last() {
                let m = last.iter().map(|&j| cy[j]).sum::<f32>() / last.len() as f32;
                if (cy[i] - m).abs() <= tol {
                    brows.last_mut().unwrap().push(i);
                    continue;
                }
            }
            brows.push(vec![i]);
        }
        let mut centre: Vec<f32> =
            brows.iter().map(|r| r.iter().map(|&j| cy[j]).sum::<f32>() / r.len() as f32).collect();
        for &i in blk.iter().filter(|i| !full_set.contains(i)) {
            if centre.is_empty() {
                brows.push(vec![i]);
                centre.push(cy[i]);
                continue;
            }
            let (best, dist) = centre
                .iter()
                .enumerate()
                .map(|(k, c)| (k, (cy[i] - c).abs()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            if dist <= tol + 0.5 * hs[i] {
                brows[best].push(i);
            } else {
                brows.push(vec![i]);
                centre.push(cy[i]);
            }
        }
        let mut order: Vec<usize> = (0..brows.len()).collect();
        order.sort_by(|&a, &b| centre[a].total_cmp(&centre[b]));
        for r in order {
            let mut row = brows[r].clone();
            row.sort_by(|&a, &b| rx[a].total_cmp(&rx[b]));
            rows.push(row);
        }
    }
    rows
}

/// Empty bands between intervals, at least `min_gap` wide.
fn gaps(iv: &[(f32, f32)], min_gap: f32) -> Vec<(f32, f32)> {
    if iv.is_empty() {
        return Vec::new();
    }
    let mut iv = iv.to_vec();
    iv.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut reach = iv[0].1;
    for &(lo, hi) in &iv[1..] {
        if lo - reach >= min_gap {
            out.push((reach, lo));
        }
        reach = reach.max(hi);
    }
    out
}

/// Recursive XY-cut into reading-order blocks.
fn blocks(
    idx: &[usize],
    ext: &[Ext],
    hmed: f32,
    texts: Option<&[String]>,
    depth: usize,
    rules: &ColsRules,
) -> Vec<Vec<usize>> {
    if idx.len() < 6 || depth > 12 {
        return vec![idx.to_vec()];
    }
    let mut cuts: Vec<(f32, Vec<usize>, Vec<usize>)> = Vec::new();
    let xiv: Vec<(f32, f32)> = idx.iter().map(|&i| (ext[i].0, ext[i].1)).collect();
    for (g0, g1) in gaps(&xiv, 0.8 * hmed) {
        let left: Vec<usize> = idx.iter().copied().filter(|&i| ext[i].1 <= g0).collect();
        let right: Vec<usize> = idx.iter().copied().filter(|&i| ext[i].0 >= g1).collect();
        let lcol = next_to(&left, ext, hmed, true);
        let rcol = next_to(&right, ext, hmed, false);
        if prose(&lcol, ext, hmed, texts)
            && prose(&rcol, ext, hmed, texts)
            && !numbered_across(&lcol, &rcol, ext, hmed, texts)
            && !list_pair(&lcol, &rcol, ext, hmed, texts, rules)
        {
            cuts.push((g1 - g0, left, right));
        }
    }
    if !cuts.is_empty() {
        let best = cuts.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        let mut out = blocks(&best.1, ext, hmed, texts, depth + 1, rules);
        out.extend(blocks(&best.2, ext, hmed, texts, depth + 1, rules));
        return out;
    }
    let yiv: Vec<(f32, f32)> = idx.iter().map(|&i| (ext[i].2, ext[i].3)).collect();
    let hg = gaps(&yiv, 0.8 * hmed);
    if hg.is_empty() {
        return banded_columns(idx, ext, hmed, texts, depth, rules)
            .unwrap_or_else(|| vec![idx.to_vec()]);
    }
    let (g0, g1) = *hg.iter().max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0))).unwrap();
    let top: Vec<usize> = idx.iter().copied().filter(|&i| ext[i].3 <= g0).collect();
    let bottom: Vec<usize> = idx.iter().copied().filter(|&i| ext[i].2 >= g1).collect();
    let mut out = blocks(&top, ext, hmed, texts, depth + 1, rules);
    out.extend(blocks(&bottom, ext, hmed, texts, depth + 1, rules));
    out
}

/// The column of `side` that touches the gutter (a side can hold several).
fn next_to(side: &[usize], ext: &[Ext], hmed: f32, gutter_on_right: bool) -> Vec<usize> {
    if side.is_empty() {
        return Vec::new();
    }
    let xiv: Vec<(f32, f32)> = side.iter().map(|&i| (ext[i].0, ext[i].1)).collect();
    let g = gaps(&xiv, 0.8 * hmed);
    if g.is_empty() {
        return side.to_vec();
    }
    if gutter_on_right {
        side.iter().copied().filter(|&i| ext[i].0 >= g[g.len() - 1].1).collect()
    } else {
        side.iter().copied().filter(|&i| ext[i].1 <= g[0].0).collect()
    }
}

/// Prose columns that a few full-width lines cross: a title or heading over
/// both columns, a footer, a caption between two column sections.
fn banded_columns(
    idx: &[usize],
    ext: &[Ext],
    hmed: f32,
    texts: Option<&[String]>,
    depth: usize,
    rules: &ColsRules,
) -> Option<Vec<Vec<usize>>> {
    let x0 = idx.iter().map(|&i| ext[i].0).fold(f32::MAX, f32::min);
    let x1 = idx.iter().map(|&i| ext[i].1).fold(f32::MIN, f32::max);
    let wide: Vec<usize> =
        idx.iter().copied().filter(|&i| ext[i].1 - ext[i].0 >= 0.55 * (x1 - x0)).collect();
    if wide.len() as f32 > 0.15 * idx.len() as f32 {
        return None;
    }
    let wide_set: std::collections::HashSet<usize> = wide.iter().copied().collect();
    let rest: Vec<usize> = idx.iter().copied().filter(|i| !wide_set.contains(i)).collect();
    if rest.len() < 24 {
        return None;
    }
    let lo = (x0 + 0.15 * (x1 - x0)) as i32;
    let n = ((0.7 * (x1 - x0)) as i32 + 1).max(1) as usize;
    let mut cover = vec![0i32; n];
    for &i in &rest {
        let a = (ext[i].0 as i32 - lo).max(0);
        let b = ((ext[i].1.ceil() as i32) - lo).min(n as i32);
        if b > a {
            for c in cover.iter_mut().take(b as usize).skip(a as usize) {
                *c += 1;
            }
        }
    }
    let limit = ((0.03 * rest.len() as f32) as i32).max(1);
    let free: Vec<bool> = cover.iter().map(|&c| c <= limit).collect();
    let mut runs: Vec<(f32, f32)> = Vec::new();
    let mut start: Option<usize> = None;
    for x in 0..=n {
        let f = free.get(x).copied().unwrap_or(false);
        if f && start.is_none() {
            start = Some(x);
        } else if !f {
            if let Some(s) = start {
                if (x - s) as f32 >= 0.4 * hmed {
                    runs.push((lo as f32 + s as f32, lo as f32 + x as f32));
                }
                start = None;
            }
        }
    }
    let mut best: Option<(f32, f32, f32)> = None;
    for (k, &(g0, g1)) in runs.iter().enumerate() {
        let left: Vec<usize> = rest.iter().copied().filter(|&i| ext[i].1 <= g0).collect();
        let right: Vec<usize> = rest.iter().copied().filter(|&i| ext[i].0 >= g1).collect();
        let lcol: Vec<usize> = left
            .iter()
            .copied()
            .filter(|&i| k == 0 || ext[i].0 >= runs[k - 1].1)
            .collect();
        let rcol: Vec<usize> = right
            .iter()
            .copied()
            .filter(|&i| k == runs.len() - 1 || ext[i].1 <= runs[k + 1].0)
            .collect();
        if prose(&lcol, ext, hmed, texts)
            && prose(&rcol, ext, hmed, texts)
            && !numbered_across(&lcol, &rcol, ext, hmed, texts)
            && !list_pair(&lcol, &rcol, ext, hmed, texts, rules)
            && best.map_or(true, |b| g1 - g0 > b.0)
        {
            best = Some((g1 - g0, g0, g1));
        }
    }
    let (_, g0, g1) = best?;
    let mid: Vec<usize> = rest.iter().copied().filter(|&i| ext[i].0 < g0 && ext[i].1 > g1).collect();
    let mid_set: std::collections::HashSet<usize> = mid.iter().copied().collect();
    let mut seps: Vec<usize> = wide.clone();
    seps.extend(mid.iter().copied());
    seps.sort_by(|&a, &b| {
        ((ext[a].2 + ext[a].3) / 2.0).total_cmp(&((ext[b].2 + ext[b].3) / 2.0))
    });
    let cy = |i: usize| (ext[i].2 + ext[i].3) / 2.0;
    let cx = |i: usize| (ext[i].0 + ext[i].1) / 2.0;
    let gutter = (g0 + g1) / 2.0;
    let mut out: Vec<Vec<usize>> = Vec::new();
    for b in 0..=seps.len() {
        let lo = if b == 0 { f32::NEG_INFINITY } else { cy(seps[b - 1]) };
        let hi = if b < seps.len() { cy(seps[b]) } else { f32::INFINITY };
        let band: Vec<usize> = rest
            .iter()
            .copied()
            .filter(|&i| !mid_set.contains(&i) && cy(i) > lo && cy(i) <= hi)
            .collect();
        for side in [
            band.iter().copied().filter(|&i| cx(i) < gutter).collect::<Vec<usize>>(),
            band.iter().copied().filter(|&i| cx(i) >= gutter).collect::<Vec<usize>>(),
        ] {
            if !side.is_empty() {
                out.extend(blocks(&side, ext, hmed, texts, depth + 1, rules));
            }
        }
        if b < seps.len() {
            out.push(vec![seps[b]]);
        }
    }
    Some(out)
}

/// Most facing lines numbered n (left) and n+1 (right): a list that reads across.
fn numbered_across(
    lcol: &[usize],
    rcol: &[usize],
    ext: &[Ext],
    hmed: f32,
    texts: Option<&[String]>,
) -> bool {
    let Some(texts) = texts else { return false };
    let mut pairs = 0usize;
    for &i in lcol {
        let Some(a) = enumerate(texts.get(i).map(String::as_str).unwrap_or("")) else { continue };
        let cy = (ext[i].2 + ext[i].3) / 2.0;
        let facing = rcol.iter().any(|&j| {
            enumerate(texts.get(j).map(String::as_str).unwrap_or("")) == Some(a + 1)
                && ((ext[j].2 + ext[j].3) / 2.0 - cy).abs() <= 0.5 * hmed
        });
        if facing {
            pairs += 1;
        }
    }
    pairs as f32 >= 0.5 * lcol.len().min(rcol.len()) as f32
}

/// Two sides of a gap that are the columns of a list, read row by row.
fn list_pair(
    lcol: &[usize],
    rcol: &[usize],
    ext: &[Ext],
    hmed: f32,
    texts: Option<&[String]>,
    rules: &ColsRules,
) -> bool {
    if (rules.list_rep <= 0.0 && rules.list_facing <= 0.0 && rules.list_enum <= 0.0)
        || lcol.is_empty()
        || rcol.is_empty()
    {
        return false;
    }
    if rules.list_rep > 0.0 {
        if let Some(texts) = texts {
            let mean = (start_rep(lcol, texts) + start_rep(rcol, texts)) / 2.0;
            if mean >= rules.list_rep {
                return true;
            }
        }
    }
    let (small, other) = if lcol.len() <= rcol.len() { (lcol, rcol) } else { (rcol, lcol) };
    let cy: Vec<f32> = other.iter().map(|&j| (ext[j].2 + ext[j].3) / 2.0).collect();
    let face = small
        .iter()
        .map(|&i| {
            let c = (ext[i].2 + ext[i].3) / 2.0;
            if cy.iter().any(|&o| (c - o).abs() <= 0.5 * hmed) {
                1.0
            } else {
                0.0
            }
        })
        .sum::<f32>()
        / small.len() as f32;
    let med = |col: &[usize]| {
        let mut w: Vec<f32> = col.iter().map(|&i| ext[i].1 - ext[i].0).collect();
        geom::median(&mut w)
    };
    let wide = med(lcol).max(med(rcol)) / hmed;
    if rules.list_facing > 0.0 && face >= rules.list_facing && wide < rules.list_max_w {
        return true;
    }
    if rules.list_enum > 0.0 && texts.is_some() && face >= 0.6 {
        let texts = texts.unwrap();
        let numbered = lcol
            .iter()
            .filter(|&&i| enumerate(texts.get(i).map(String::as_str).unwrap_or("")).is_some())
            .count() as f32
            / lcol.len() as f32;
        return numbered >= rules.list_enum;
    }
    false
}

fn prose(col: &[usize], ext: &[Ext], hmed: f32, texts: Option<&[String]>) -> bool {
    if col.len() < 12 {
        return false;
    }
    let widths: Vec<f32> = col.iter().map(|&i| ext[i].1 - ext[i].0).collect();
    let span = col.iter().map(|&i| ext[i].1).fold(f32::MIN, f32::max)
        - col.iter().map(|&i| ext[i].0).fold(f32::MAX, f32::min);
    if geom::median(&mut widths.clone()) < 7.0 * hmed
        || (widths.iter().filter(|&&w| w >= 0.75 * span).count() as f32 / widths.len() as f32)
            < 0.35
    {
        return false;
    }
    if let Some(texts) = texts {
        let chars: Vec<char> = col
            .iter()
            .flat_map(|&i| {
                texts.get(i).map(|t| t.chars().collect::<Vec<char>>()).unwrap_or_default()
            })
            .filter(|c| !c.is_whitespace())
            .collect();
        if !chars.is_empty() {
            let digits = chars.iter().filter(|c| is_digit(**c)).count();
            if digits as f32 > 0.3 * chars.len() as f32 {
                return false;
            }
        }
        // prose never repeats a line; a list's value column does
        let uniq: std::collections::HashSet<&str> =
            col.iter().filter_map(|&i| texts.get(i)).map(|t| t.trim()).collect();
        if (uniq.len() as f32) < 0.8 * col.len() as f32 {
            return false;
        }
    }
    true
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || ('\u{E50}'..='\u{E59}').contains(&c)
}

/// `^\s*\(?([0-9๐-๙]{1,4})\s*[.)]` -> the number, Thai digits as Arabic.
fn enumerate(text: &str) -> Option<u32> {
    let c: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < c.len() && c[i].is_whitespace() {
        i += 1;
    }
    if i < c.len() && c[i] == '(' {
        i += 1;
    }
    let start = i;
    while i < c.len() && i - start < 4 && is_digit(c[i]) {
        i += 1;
    }
    if i == start {
        return None;
    }
    let digits: String = c[start..i]
        .iter()
        .map(|ch| {
            if ('\u{E50}'..='\u{E59}').contains(ch) {
                char::from_u32('0' as u32 + (*ch as u32 - 0xE50)).unwrap_or('0')
            } else {
                *ch
            }
        })
        .collect();
    while i < c.len() && c[i].is_whitespace() {
        i += 1;
    }
    if i < c.len() && (c[i] == '.' || c[i] == ')') {
        digits.parse().ok()
    } else {
        None
    }
}

/// Share of a side's lines whose first 3 characters (a digit run counted as
/// one) are one of its 2 most common starts.
fn start_rep(col: &[usize], texts: &[String]) -> f32 {
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut n = 0usize;
    for &i in col {
        let Some(t) = texts.get(i) else { continue };
        let t = t.trim();
        if t.is_empty() {
            continue;
        }
        let mut key = String::new();
        let mut in_digits = false;
        for ch in t.chars() {
            if is_digit(ch) {
                if !in_digits {
                    key.push('D');
                    in_digits = true;
                }
            } else {
                key.push(ch);
                in_digits = false;
            }
            if key.chars().count() >= 3 {
                break;
            }
        }
        let key: String = key.chars().take(3).collect();
        *counts.entry(key).or_insert(0) += 1;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    let mut v: Vec<usize> = counts.into_values().collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().take(2).sum::<usize>() as f32 / n as f32
}
