//! The page pipeline: detect, orient, split merged lines, read, filter, order,
//! join — the order `LineOCR.read` uses.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::det::{Det, DetCfg};
use crate::geom::{self, Img, Pt, Quad};
use crate::layout::{self, ColsRules};
use crate::nine::{self, Judge9};
use crate::rec::{self, CharInfo, Rec};
use crate::text::{self, RecCfg};
use crate::words::{self, Word};

#[derive(Clone, Serialize)]
pub struct Line {
    pub text: String,
    pub confidence: f32,
    pub row: usize,
    #[serde(rename = "box")]
    pub box_: Vec<[f32; 2]>,
    pub words: Vec<Word>,
}

#[derive(Serialize)]
pub struct Dropped {
    pub text: String,
    pub confidence: f32,
    pub row: usize,
    #[serde(rename = "box")]
    pub box_: Vec<[f32; 2]>,
    pub reason: &'static str,
}

#[derive(Serialize)]
pub struct Timing {
    pub det_ms: f32,
    pub rec_ms: f32,
    pub n_lines: usize,
}

#[derive(Serialize)]
pub struct Page {
    pub text: String,
    pub lines: Vec<Line>,
    pub dropped: Vec<Dropped>,
    pub text_angle: f32,
    pub rotation: i32,
    pub timing: Timing,
}

struct OriCfg {
    enabled: bool,
    sample: usize,
    flip_below: f32,
    flip_margin: f32,
    deskew_above: f32,
}

struct MarksCfg {
    enabled: bool,
    max_gap: f32,
    max_ext: f32,
    max_height: f32,
    margin: f32,
    page_share: f32,
    page_min: usize,
    keep_base: bool,
}

struct Cfg {
    det: DetCfg,
    rec: RecCfg,
    split_gap: f32,
    decimal_comma: bool,
    cols: ColsRules,
    ori: OriCfg,
    marks: MarksCfg,
    rec2_min_mixed: usize,
}

pub struct Engine {
    det: Det,
    rec: Rec,
    rec2: Option<Rec>,
    judge9: Option<Judge9>,
    cfg: Cfg,
}

const IDENTITY: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn json_f32(v: &serde_json::Value, path: &[&str]) -> Option<f32> {
    let mut cur = v;
    for k in path {
        cur = cur.get(k)?;
    }
    cur.as_f64().map(|x| x as f32)
}

fn json_usize(v: &serde_json::Value, path: &[&str]) -> Option<usize> {
    json_f32(v, path).map(|x| x as usize)
}

fn json_bool(v: &serde_json::Value, path: &[&str]) -> Option<bool> {
    let mut cur = v;
    for k in path {
        cur = cur.get(k)?;
    }
    cur.as_bool()
}

/// The `PostProcess` numbers of a PaddleX inference.yml (`det.yml`).
fn yaml_postprocess(path: &Path) -> std::collections::HashMap<String, f32> {
    let mut out = std::collections::HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return out;
    };
    let mut in_post = false;
    for raw in text.lines() {
        if raw.starts_with("PostProcess:") {
            in_post = true;
            continue;
        }
        if in_post && !raw.is_empty() && !raw.starts_with(' ') {
            break;
        }
        if !in_post {
            continue;
        }
        let line = raw.trim();
        if let Some((k, v)) = line.split_once(':') {
            if let Ok(f) = v.trim().parse::<f32>() {
                out.insert(k.trim().to_string(), f);
            }
        }
    }
    out
}

fn dist(a: Pt, b: Pt) -> f32 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

/// `_vertical`: +1 for a line at least `ratio` times taller than wide, -1 for
/// one that much wider than tall, 0 otherwise.
fn vertical(b: &Quad, ratio: f32) -> i32 {
    let (w, h) = (dist(b[0], b[1]), dist(b[0], b[3]));
    if h >= ratio * w.max(1.0) {
        1
    } else if w >= ratio * h.max(1.0) {
        -1
    } else {
        0
    }
}

/// `_fragments`: boxes that are pieces of a neighbouring line (a stacked mark
/// or a tail detected on its own): at most 3 characters, under 35 % of the
/// page's line height, and touching a full-height line above or below. Read
/// alone they come out as junk ("9/", "9]").
fn fragments(boxes: &[Quad], rec: &[(String, f32, Vec<CharInfo>)]) -> HashSet<usize> {
    let mut out = HashSet::new();
    if boxes.len() < 3 {
        return out;
    }
    let hs: Vec<f32> = boxes.iter().map(|b| dist(b[0], b[3])).collect();
    let hmed = layout::line_height(boxes);
    let bb: Vec<(f32, f32, f32, f32)> = boxes
        .iter()
        .map(|b| {
            let (mut x0, mut x1) = (f32::MAX, f32::MIN);
            let (mut y0, mut y1) = (f32::MAX, f32::MIN);
            for p in b {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            (x0, x1, y0, y1)
        })
        .collect();
    for (i, &(x0, x1, y0, y1)) in bb.iter().enumerate() {
        if hs[i] >= 0.35 * hmed || rec[i].0.chars().filter(|c| *c != ' ').count() > 3 {
            continue;
        }
        for (j, &(cx0, cx1, cy0, cy1)) in bb.iter().enumerate() {
            if j == i || hs[j] < 0.6 * hmed {
                continue;
            }
            if cx0 <= x1 && x0 <= cx1 && (y0 - cy1).abs().min((cy0 - y1).abs()) <= 0.5 * hmed {
                out.insert(i);
                break;
            }
        }
    }
    out
}

/// `_mixed`: Latin letters inside words that also hold Thai letters.
fn mixed(text: &str) -> usize {
    text.split_whitespace()
        .map(|tok| {
            if tok.chars().any(|c| ('\u{E01}'..='\u{E4E}').contains(&c)) {
                tok.chars().filter(|c| c.is_ascii_alphabetic()).count()
            } else {
                0
            }
        })
        .sum()
}

/// One kept line's own frame: origin, unit vectors along and across it.
struct MarkFrame {
    origin: Pt,
    u: Pt,
    v: Pt,
    w: f32,
    h: f32,
}

/// Box `j`'s extent in a line frame, along (`s`) and across (`t`) it.
fn mark_proj(boxes: &[Quad], fr: &MarkFrame, j: usize) -> (f32, f32, f32, f32) {
    let (mut s0, mut s1) = (f32::MAX, f32::MIN);
    let (mut t0, mut t1) = (f32::MAX, f32::MIN);
    for p in &boxes[j] {
        let q = [p[0] - fr.origin[0], p[1] - fr.origin[1]];
        let s = q[0] * fr.u[0] + q[1] * fr.u[1];
        let t = q[0] * fr.v[0] + q[1] * fr.v[1];
        s0 = s0.min(s);
        s1 = s1.max(s);
        t0 = t0.min(t);
        t1 = t1.max(t);
    }
    (s0, s1, t0, t1)
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self> {
        let user: serde_json::Value = match std::fs::read_to_string(dir.join("config.json")) {
            Ok(s) => serde_json::from_str(&s).unwrap_or(serde_json::Value::Null),
            Err(_) => serde_json::Value::Null,
        };
        let pp = yaml_postprocess(&dir.join("det.yml"));

        let det = DetCfg {
            limit: json_usize(&user, &["det", "limit"]).unwrap_or(1280),
            thresh: pp.get("thresh").copied().unwrap_or(0.3),
            box_thresh: pp.get("box_thresh").copied().unwrap_or(0.6),
            unclip: pp.get("unclip_ratio").copied().unwrap_or(1.5),
            min_size: json_f32(&user, &["det", "min_size"]).unwrap_or(3.0),
            max_candidates: json_usize(&user, &["det", "max_candidates"]).unwrap_or(3000),
        };
        let rec = RecCfg {
            drop_below: json_f32(&user, &["rec", "drop_below"]).unwrap_or(0.0),
            min_chars: json_usize(&user, &["rec", "min_chars"]).unwrap_or(1),
            min_chars_digits: json_usize(&user, &["rec", "min_chars_digits"]),
            min_chars_digits_height: json_f32(&user, &["rec", "min_chars_digits_height"])
                .unwrap_or(0.0),
            min_chars_latin: json_bool(&user, &["rec", "min_chars_latin"]).unwrap_or(false),
            junk_below: json_f32(&user, &["rec", "junk_below"]).unwrap_or(0.0),
            junk_invalid: json_f32(&user, &["rec", "junk_invalid"]).unwrap_or(1.0),
        };
        let cfg = Cfg {
            det,
            rec,
            split_gap: json_f32(&user, &["det", "split_gap"]).unwrap_or(1.2),
            decimal_comma: json_bool(&user, &["join", "decimal_comma"]).unwrap_or(false),
            cols: ColsRules {
                list_rep: json_f32(&user, &["cols", "list_rep"]).unwrap_or(0.6),
                list_facing: json_f32(&user, &["cols", "list_facing"]).unwrap_or(0.0),
                list_max_w: json_f32(&user, &["cols", "list_max_w"]).unwrap_or(10.0),
                list_enum: json_f32(&user, &["cols", "list_enum"]).unwrap_or(0.0),
            },
            ori: OriCfg {
                enabled: json_bool(&user, &["ori", "enabled"]).unwrap_or(true),
                sample: json_usize(&user, &["ori", "sample"]).unwrap_or(8),
                flip_below: json_f32(&user, &["ori", "flip_below"]).unwrap_or(0.8),
                flip_margin: json_f32(&user, &["ori", "flip_margin"]).unwrap_or(0.15),
                deskew_above: json_f32(&user, &["ori", "deskew_above"]).unwrap_or(2.5),
            },
            marks: MarksCfg {
                enabled: json_bool(&user, &["marks", "enabled"]).unwrap_or(true),
                max_gap: json_f32(&user, &["marks", "max_gap"]).unwrap_or(0.35),
                max_ext: json_f32(&user, &["marks", "max_ext"]).unwrap_or(0.9),
                max_height: json_f32(&user, &["marks", "max_height"]).unwrap_or(0.9),
                margin: json_f32(&user, &["marks", "margin"]).unwrap_or(0.0),
                page_share: json_f32(&user, &["marks", "page_share"]).unwrap_or(0.25),
                page_min: json_usize(&user, &["marks", "page_min"]).unwrap_or(3),
                keep_base: json_bool(&user, &["marks", "keep_base"]).unwrap_or(true),
            },
            rec2_min_mixed: json_usize(&user, &["rec2", "min_mixed"]).unwrap_or(1),
        };
        let mut rec_model = Rec::load(&dir.join("rec.onnx"), &dir.join("rec_dict.txt"))?;
        rec_model.color = match user
            .get("rec")
            .and_then(|r| r.get("color"))
            .and_then(|c| c.as_str())
        {
            Some(c) => c.to_string(),
            None => "flatten".into(),
        };
        rec_model.height = json_usize(&user, &["rec", "height"]).unwrap_or(48);
        rec_model.max_w = json_usize(&user, &["rec", "max_w"]).unwrap_or(3200);
        rec_model.batch = json_usize(&user, &["rec", "batch"]).unwrap_or(16);
        // rec2: a second recognizer for loopless Thai faces, same charset
        let rec2_file = user
            .get("rec2")
            .and_then(|r| r.get("file"))
            .and_then(|f| f.as_str())
            .unwrap_or("");
        let rec2 = if !rec2_file.is_empty() && dir.join(rec2_file).exists() {
            let mut m = Rec::load(&dir.join(rec2_file), &dir.join("rec_dict.txt"))?;
            m.color = rec_model.color.clone();
            m.height = rec_model.height;
            m.max_w = rec_model.max_w;
            m.batch = rec_model.batch;
            Some(m)
        } else {
            None
        };
        // judge9: old-style ๙ read as ๕, from a window around each ๕
        let judge9_file = user
            .get("judge9")
            .and_then(|j| j.get("file"))
            .and_then(|f| f.as_str())
            .unwrap_or("");
        let judge9 = if !judge9_file.is_empty() && dir.join(judge9_file).exists() {
            let threshold = json_f32(&user, &["judge9", "threshold"]).unwrap_or(0.95);
            Some(Judge9::load(&dir.join(judge9_file), threshold)?)
        } else {
            None
        };
        Ok(Self {
            det: Det::load(&dir.join("det.onnx"))?,
            rec: rec_model,
            rec2,
            judge9,
            cfg,
        })
    }

    pub fn read(&mut self, img: &Img) -> Result<Page> {
        let t0 = Instant::now();
        let mut work = img.clone();
        let mut tf = IDENTITY;
        let mut rotation = 0i32;
        let mut boxes = self.det.boxes(&work, &self.cfg.det)?;
        if boxes.is_empty() && work.h <= 200 && work.w * 2 >= 3 * work.h {
            // A small, line-shaped image: read the whole image as one line.
            let (w, h) = (work.w as f32 - 1.0, work.h as f32 - 1.0);
            boxes = vec![[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]];
        }
        let mut skew = 0.0f32;
        if self.cfg.ori.enabled {
            let k = self.sideways(&work, &boxes)?;
            if k != 0 {
                tf = geom::mat_mul(&geom::rot90_matrix(k, work.h, work.w), &tf);
                work = geom::rot90_k(&work, k);
                boxes = self.det.boxes(&work, &self.cfg.det)?;
                rotation = if k == -1 { 90 } else { 270 };
            }
            skew = layout::page_skew(&boxes);
            if skew.abs() >= self.cfg.ori.deskew_above {
                if let Some((straight, m)) = geom::deskew(&work, skew) {
                    tf = geom::mat_mul(&m, &tf);
                    work = straight;
                    boxes = self.det.boxes(&work, &self.cfg.det)?;
                }
            }
        }
        let det_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let t1 = Instant::now();
        let mut page = self.page(&work, boxes)?;
        if self.cfg.ori.enabled && rotation == 0 && self.upside_down(&work, &page)? {
            tf = geom::mat_mul(&geom::rot90_matrix(2, work.h, work.w), &tf);
            work = geom::flip180(&work);
            boxes = self.det.boxes(&work, &self.cfg.det)?;
            page = self.page(&work, boxes)?;
            rotation = 180;
        }
        let mut frag = fragments(&page.boxes, &page.rec);
        if self.cfg.marks.enabled {
            frag.extend(self.attach_marks(&work, &mut page, &frag)?);
        }
        let nine = if self.judge9.is_some() {
            self.nine_pass(&work, &page, &frag)?
        } else {
            HashMap::new()
        };
        let rec_ms = t1.elapsed().as_secs_f32() * 1000.0;

        let back = geom::invert(&tf).unwrap_or(IDENTITY);
        let hmed = layout::line_height(&page.boxes);
        let mut lines = Vec::new();
        let mut dropped = Vec::new();
        let mut rows_text = Vec::new();
        for (ri, row) in page.rows.iter().enumerate() {
            let mut parts = Vec::new();
            for &i in row {
                let (raw, conf, chars) = &page.rec[i];
                let mut t = text::clean(raw);
                if self.cfg.decimal_comma {
                    t = text::decimal_comma(&t);
                }
                if frag.contains(&i) {
                    continue;
                }
                let mapped: Vec<[f32; 2]> = page.boxes[i]
                    .iter()
                    .map(|&p| {
                        let q = geom::apply(&back, p);
                        [round1(q[0]), round1(q[1])]
                    })
                    .collect();
                let hratio = geom::quad_h(&page.boxes[i]) / hmed;
                if let Some(reason) = text::drop_reason(&t, *conf, hratio, &self.cfg.rec) {
                    dropped.push(Dropped {
                        text: t,
                        confidence: (conf * 10000.0).round() / 10000.0,
                        row: ri,
                        box_: mapped,
                        reason,
                    });
                    continue;
                }
                let mut line_chars: &[CharInfo] = chars;
                if let Some((raw9, chars9)) = nine.get(&i) {
                    let mut new = text::clean(raw9);
                    if self.cfg.decimal_comma {
                        new = text::decimal_comma(&new);
                    }
                    if nine::only_nines(&t, &new) {
                        t = new;
                        line_chars = chars9;
                    }
                }
                parts.push(t.clone());
                let mut ws = words::words(line_chars, &page.boxes[i], &t, *conf);
                for w in &mut ws {
                    w.box_ = w
                        .box_
                        .iter()
                        .map(|p| {
                            let q = geom::apply(&back, *p);
                            [round1(q[0]), round1(q[1])]
                        })
                        .collect();
                }
                lines.push(Line {
                    text: t,
                    confidence: (conf * 10000.0).round() / 10000.0,
                    row: ri,
                    box_: mapped,
                    words: ws,
                });
            }
            if !parts.is_empty() {
                rows_text.push(parts.join(" "));
            }
        }
        let straightened = if skew.abs() >= self.cfg.ori.deskew_above {
            skew
        } else {
            0.0
        };
        Ok(Page {
            text: rows_text.join("\n"),
            lines,
            dropped,
            text_angle: round2(page.angle + straightened),
            rotation,
            timing: Timing {
                det_ms,
                rec_ms,
                n_lines: page.rec.len(),
            },
        })
    }

    fn page(&self, img: &Img, boxes: Vec<Quad>) -> Result<PageInner> {
        let groups: Vec<Vec<Quad>> = boxes
            .iter()
            .map(|b| split_one(img, b, self.cfg.split_gap))
            .collect();
        let changed: Vec<bool> = boxes
            .iter()
            .zip(groups.iter())
            .map(|(b, g)| g.len() > 1 || g[0] != *b)
            .collect();
        let pieces: Vec<Quad> = groups.iter().flatten().copied().collect();
        let whole: Vec<Quad> = boxes
            .iter()
            .zip(changed.iter())
            .filter(|(_, c)| **c)
            .map(|(b, _)| *b)
            .collect();
        let mut all = pieces.clone();
        all.extend(whole);
        let res = self.read_boxes(img, &all)?;
        let mut final_boxes = Vec::new();
        let mut out = Vec::new();
        let (mut k, mut e) = (0usize, pieces.len());
        for idx in 0..boxes.len() {
            let b = boxes[idx];
            let g = &groups[idx];
            let ch = changed[idx];
            let r = &res[k..k + g.len()];
            k += g.len();
            if ch {
                let alt = &res[e];
                e += 1;
                let n_pieces: usize = r
                    .iter()
                    .map(|x| x.0.chars().filter(|c| *c != ' ').count())
                    .sum();
                let min_conf = r.iter().map(|x| x.1).fold(f32::MAX, f32::min);
                let alt_chars = alt.0.chars().filter(|c| *c != ' ').count();
                if min_conf < self.cfg.rec.drop_below || (n_pieces as f32) < 0.9 * alt_chars as f32
                {
                    final_boxes.push(b);
                    out.push(alt.clone());
                    continue;
                }
            }
            final_boxes.extend(g.iter().copied());
            out.extend(r.iter().cloned());
        }
        let angle = layout::page_skew(&final_boxes);
        let texts: Vec<String> = out.iter().map(|x| x.0.clone()).collect();
        let rows = layout::reading_order(&final_boxes, Some(&texts), &self.cfg.cols);
        Ok(PageInner {
            rows,
            angle,
            rec: out,
            boxes: final_boxes,
        })
    }

    /// `_attach_marks`: floating tone marks and upper vowels that the detector
    /// boxed apart from their line are put back into it and the line is read
    /// again. Only boxes the line filter would drop (or fragments of a
    /// neighbouring line) are candidates; a candidate
    /// just above or below a kept line it overlaps is absorbed into the nearest
    /// such line. When enough of a page's lines had marks attached, the
    /// typeface floats its marks, so every other line grows by the median reach
    /// too. A re-read is kept only if it changes no digit, and — unless the
    /// page floats its marks — no letter either.
    fn attach_marks(
        &self,
        img: &Img,
        page: &mut PageInner,
        frag: &HashSet<usize>,
    ) -> Result<HashSet<usize>> {
        let mc = &self.cfg.marks;
        let n = page.boxes.len();
        if n == 0 {
            return Ok(HashSet::new());
        }
        let hmed_all = layout::line_height(&page.boxes);
        let junk: Vec<bool> = (0..n)
            .map(|i| {
                if frag.contains(&i) {
                    return true;
                }
                let t = text::clean(&page.rec[i].0);
                let hratio = geom::quad_h(&page.boxes[i]) / hmed_all;
                text::drop_reason(&t, page.rec[i].1, hratio, &self.cfg.rec).is_some()
            })
            .collect();
        if !junk.iter().any(|j| *j) || junk.iter().all(|j| *j) {
            return Ok(HashSet::new());
        }
        let kept: Vec<Quad> = (0..n)
            .filter(|i| !junk[*i])
            .map(|i| page.boxes[i])
            .collect();
        let hmed = layout::line_height(&kept);

        let mut frames: Vec<(usize, MarkFrame)> = Vec::new();
        for a in 0..n {
            if junk[a] {
                continue;
            }
            let b = &page.boxes[a];
            let wa = dist(b[0], b[1]);
            let ha = dist(b[0], b[3]);
            if wa >= 1.0 && ha >= 0.5 * hmed {
                let u = [(b[1][0] - b[0][0]) / wa, (b[1][1] - b[0][1]) / wa];
                let v = [(b[3][0] - b[0][0]) / ha, (b[3][1] - b[0][1]) / ha];
                frames.push((
                    a,
                    MarkFrame {
                        origin: b[0],
                        u,
                        v,
                        w: wa,
                        h: ha,
                    },
                ));
            }
        }
        if frames.is_empty() {
            return Ok(HashSet::new());
        }
        let mut fh = vec![0.0f32; n];
        for (a, fr) in &frames {
            fh[*a] = fr.h;
        }

        let mut reach = vec![[0.0f32; 2]; n];
        let mut owner: Vec<Option<usize>> = vec![None; n];
        for j in 0..n {
            if !junk[j] {
                continue;
            }
            let mut best: Option<((f32, usize), usize, usize, f32)> = None;
            for (a, fr) in &frames {
                let (s0, s1, t0, t1) = mark_proj(&page.boxes, fr, j);
                if t1 - t0 > mc.max_height * fr.h || s1.min(fr.w) - s0.max(0.0) < 0.5 * (s1 - s0) {
                    continue;
                }
                let (gap, side, ext) = if t1 <= 0.5 * fr.h {
                    ((-t1).max(0.0), 0usize, -t0)
                } else if t0 >= 0.5 * fr.h {
                    ((t0 - fr.h).max(0.0), 1usize, t1 - fr.h)
                } else {
                    continue; // across the line's middle: part of the line, not a mark
                };
                if gap > mc.max_gap * fr.h || ext > mc.max_ext * fr.h {
                    continue;
                }
                let closer = match best {
                    None => true,
                    Some((key, _, _, _)) => gap < key.0 || (gap == key.0 && side < key.1),
                };
                if closer {
                    best = Some(((gap, side), *a, side, ext));
                }
            }
            if let Some((_, a, side, ext)) = best {
                owner[j] = Some(a);
                reach[a][side] = reach[a][side].max(ext);
            }
        }
        if owner.iter().all(|o| o.is_none()) {
            return Ok(HashSet::new());
        }

        let mut floating = false;
        for side in 0..2 {
            let lifted: Vec<usize> = frames
                .iter()
                .map(|(a, _)| *a)
                .filter(|&a| reach[a][side] > 0.0)
                .collect();
            let need = (mc.page_share * frames.len() as f32).max(mc.page_min as f32);
            if (lifted.len() as f32) < need {
                continue;
            }
            floating = true;
            let mut ratios: Vec<f32> = lifted.iter().map(|&a| reach[a][side] / fh[a]).collect();
            let typ = geom::median(&mut ratios);
            for (a, fr) in &frames {
                if reach[*a][side] > 0.0 {
                    continue;
                }
                let mut room = typ * fr.h;
                for (b, _) in &frames {
                    if b == a {
                        continue;
                    }
                    let (s0, s1, t0, t1) = mark_proj(&page.boxes, fr, *b);
                    if s1.min(fr.w) - s0.max(0.0) <= 0.0 {
                        continue;
                    }
                    if side == 0 && t1 <= 0.5 * fr.h {
                        room = room.min((-t1 * 0.9).max(0.0));
                    } else if side == 1 && t0 >= 0.5 * fr.h {
                        room = room.min(((t0 - fr.h) * 0.9).max(0.0));
                    }
                }
                reach[*a][side] = room;
            }
        }

        let mut grown: Vec<(usize, Quad)> = Vec::new();
        let (wm, hm) = (img.w as f32 - 1.0, img.h as f32 - 1.0);
        for (a, fr) in &frames {
            let (up, down) = (reach[*a][0], reach[*a][1]);
            if up <= 0.0 && down <= 0.0 {
                continue;
            }
            let mut b = page.boxes[*a];
            if up > 0.0 {
                let d = up + mc.margin * fr.h;
                for p in b[..2].iter_mut() {
                    p[0] -= fr.v[0] * d;
                    p[1] -= fr.v[1] * d;
                }
            }
            if down > 0.0 {
                let d = down + mc.margin * fr.h;
                for p in b[2..].iter_mut() {
                    p[0] += fr.v[0] * d;
                    p[1] += fr.v[1] * d;
                }
            }
            for p in b.iter_mut() {
                p[0] = p[0].clamp(0.0, wm);
                p[1] = p[1].clamp(0.0, hm);
            }
            grown.push((*a, b));
        }
        let new_boxes: Vec<Quad> = grown.iter().map(|(_, b)| *b).collect();
        let reads = if new_boxes.is_empty() {
            Vec::new()
        } else {
            self.read_boxes(img, &new_boxes)?
        };
        let mut done = HashSet::new();
        for ((a, b), r) in grown.iter().zip(reads.iter()) {
            let new = text::clean(&r.0);
            if text::drop_reason(&new, r.1, 0.0, &self.cfg.rec).is_some() {
                continue;
            }
            let old = text::clean(&page.rec[*a].0);
            if mc.keep_base {
                let changed = if floating {
                    text::digits(&new) != text::digits(&old)
                } else {
                    text::base(&new) != text::base(&old)
                };
                if changed {
                    continue;
                }
            }
            page.boxes[*a] = *b;
            page.rec[*a] = r.clone();
            done.insert(*a);
        }
        Ok(owner
            .iter()
            .enumerate()
            .filter_map(|(j, a)| a.filter(|a| done.contains(a)).map(|_| j))
            .collect())
    }

    /// `_nine_pass`: lines holding a ๕ that the judge takes for an old-style
    /// ๙, as {line: (raw text, characters) with those ๕ changed to ๙}. Only a
    /// ๕ can change, and only when the line's characters still spell its text.
    fn nine_pass(
        &self,
        img: &Img,
        page: &PageInner,
        skip: &HashSet<usize>,
    ) -> Result<HashMap<usize, (String, Vec<CharInfo>)>> {
        let Some(judge) = &self.judge9 else {
            return Ok(HashMap::new());
        };
        let mut at: Vec<(usize, usize)> = Vec::new();
        let mut wins: Vec<Vec<f32>> = Vec::new();
        for (i, (t, _, ch)) in page.rec.iter().enumerate() {
            if skip.contains(&i) || !t.contains('๕') || ch.is_empty() {
                continue;
            }
            if ch.iter().map(|c| c.ch.as_str()).collect::<String>() != *t {
                continue;
            }
            let line = rec::crop_line_raw(img, &page.boxes[i]);
            if line.h as f32 >= 1.5 * line.w.max(1) as f32 {
                continue; // a vertical run: read turned, its places are not these
            }
            for (k, c) in ch.iter().enumerate() {
                if c.ch == "๕" {
                    at.push((i, k));
                    wins.push(nine::window(&line, c.x0, c.x1));
                }
            }
        }
        let mut out: HashMap<usize, (String, Vec<CharInfo>)> = HashMap::new();
        for b in (0..at.len()).step_by(64) {
            let end = (b + 64).min(at.len());
            let probs = judge.run(&wins[b..end])?;
            for ((i, k), p) in at[b..end].iter().zip(probs) {
                if p >= judge.threshold {
                    let mut ch = match out.get(i) {
                        Some((_, c)) => c.clone(),
                        None => page.rec[*i].2.clone(),
                    };
                    ch[*k].ch = "๙".into();
                    let text: String = ch.iter().map(|c| c.ch.as_str()).collect();
                    out.insert(*i, (text, ch));
                }
            }
        }
        Ok(out)
    }

    /// Recognise every box. A box taller than wide is either a vertical run of
    /// text or one tall character under stacked marks, so it is read as cut and
    /// turned both ways, and the most confident reading kept. Lines whose
    /// reading mixes Latin into Thai words are read again by `rec2`.
    fn read_boxes(&self, img: &Img, boxes: &[Quad]) -> Result<Vec<(String, f32, Vec<CharInfo>)>> {
        let raw: Vec<Img> = boxes.iter().map(|b| rec::crop_line_raw(img, b)).collect();
        let tall: Vec<usize> = (0..raw.len())
            .filter(|&n| raw[n].h as f32 >= 1.5 * raw[n].w.max(1) as f32)
            .collect();
        let mut all = raw.clone();
        for &n in &tall {
            all.push(geom::rot90(&raw[n]));
        }
        for &n in &tall {
            all.push(geom::rot90_cw(&raw[n]));
        }
        let res = self.rec.recognize(&all)?;
        let mut out: Vec<(String, f32, Vec<CharInfo>)> = res[..raw.len()].to_vec();
        for (j, &n) in tall.iter().enumerate() {
            for alt in [&res[raw.len() + j], &res[raw.len() + tall.len() + j]] {
                if alt.1 > out[n].1 {
                    out[n] = (alt.0.clone(), alt.1, Vec::new());
                }
            }
        }
        if let Some(rec2) = &self.rec2 {
            let sus: Vec<usize> = (0..out.len())
                .filter(|&n| !out[n].2.is_empty() && mixed(&out[n].0) >= self.cfg.rec2_min_mixed)
                .collect();
            if !sus.is_empty() {
                let crops: Vec<Img> = sus.iter().map(|&n| raw[n].clone()).collect();
                let alts = rec2.recognize(&crops)?;
                for (k, &n) in sus.iter().enumerate() {
                    if mixed(&alts[k].0) < mixed(&out[n].0) {
                        out[n] = alts[k].clone();
                    }
                }
            }
        }
        Ok(out)
    }

    /// `_sideways`: the `rot90` k that turns a sideways page upright, 0 if it
    /// is not sideways. Most text lines run vertically; the direction is
    /// whichever way the longest vertical lines read with more confidence.
    fn sideways(&self, img: &Img, boxes: &[Quad]) -> Result<i32> {
        let votes: Vec<i32> = boxes.iter().map(|b| vertical(b, 2.0)).collect();
        let vert: Vec<&Quad> = boxes
            .iter()
            .zip(votes.iter())
            .filter(|(_, v)| **v == 1)
            .map(|(b, _)| b)
            .collect();
        if vert.len() < 3 || vert.len() <= votes.iter().filter(|v| **v == -1).count() {
            return Ok(0);
        }
        let mut vert = vert.clone();
        vert.sort_by(|a, b| dist(b[0], b[3]).total_cmp(&dist(a[0], a[3])));
        let sample = self.cfg.ori.sample.min(vert.len());
        let crops: Vec<Img> = vert[..sample]
            .iter()
            .map(|b| rec::crop_line_raw(img, b))
            .collect();
        let mut all = Vec::with_capacity(2 * sample);
        all.extend(crops.iter().map(geom::rot90));
        all.extend(crops.iter().map(geom::rot90_cw));
        let res = self.rec.recognize(&all)?;
        let ccw: f32 = res[..sample].iter().map(|r| r.1).sum();
        let cw: f32 = res[sample..].iter().map(|r| r.1).sum();
        Ok(if ccw > cw { 1 } else { -1 })
    }

    /// `_upside_down`: only for a page that reads badly, do its longest lines
    /// read better turned 180 degrees?
    fn upside_down(&self, img: &Img, page: &PageInner) -> Result<bool> {
        let confs: Vec<f32> = page
            .rec
            .iter()
            .filter(|(t, _, _)| t.chars().count() >= 2)
            .map(|(_, c, _)| *c)
            .collect();
        if confs.len() < 3 {
            return Ok(false);
        }
        let mut c = confs.clone();
        if geom::median(&mut c) >= self.cfg.ori.flip_below {
            return Ok(false);
        }
        let mut idx: Vec<usize> = (0..page.boxes.len())
            .filter(|&i| vertical(&page.boxes[i], 2.0) == -1)
            .collect();
        idx.sort_by(|&a, &b| {
            dist(page.boxes[b][0], page.boxes[b][1])
                .total_cmp(&dist(page.boxes[a][0], page.boxes[a][1]))
        });
        idx.truncate(self.cfg.ori.sample);
        if idx.len() < 3 {
            return Ok(false);
        }
        let up: f32 = idx.iter().map(|&i| page.rec[i].1).sum::<f32>() / idx.len() as f32;
        let crops: Vec<Img> = idx
            .iter()
            .map(|&i| geom::flip180(&rec::crop_line_raw(img, &page.boxes[i])))
            .collect();
        let res = self.rec.recognize(&crops)?;
        let flipped: f32 = res.iter().map(|r| r.1).sum::<f32>() / res.len() as f32;
        Ok(flipped > up + self.cfg.ori.flip_margin)
    }
}

struct PageInner {
    rows: Vec<Vec<usize>>,
    angle: f32,
    rec: Vec<(String, f32, Vec<CharInfo>)>,
    boxes: Vec<Quad>,
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// Cut one detected line where it has a blank stretch at least `ratio` line
/// heights wide, and trim such a stretch off either end.
fn split_one(img: &Img, b: &Quad, ratio: f32) -> Vec<Quad> {
    if ratio <= 0.0 {
        return vec![*b];
    }
    let crop = rec::crop_line_raw(img, b);
    let (h, w) = (crop.h, crop.w);
    if w < 4 * h || h < 4 {
        return vec![*b];
    }
    let g = geom::bgr_to_gray(&crop);
    let flat = geom::flatten(&g, w, h);
    let ink: Vec<bool> = (0..w)
        .map(|x| (0..h).any(|y| flat[y * w + x] < 128))
        .collect();
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    let mut blank = 0usize;
    for (x, &on) in ink.iter().enumerate() {
        if on {
            match start {
                None => start = Some(x),
                Some(s) => {
                    if blank as f32 >= ratio * h as f32 {
                        segs.push((s, x - blank));
                        start = Some(x);
                    }
                }
            }
            blank = 0;
        } else if start.is_some() {
            blank += 1;
        }
    }
    if let Some(s) = start {
        segs.push((s, w - blank));
    }
    if segs.is_empty()
        || (segs.len() == 1
            && (segs[0].0 as f32) < ratio * h as f32
            && ((w - segs[0].1) as f32) < ratio * h as f32)
    {
        return vec![*b];
    }
    let top = [b[1][0] - b[0][0], b[1][1] - b[0][1]];
    let bot = [b[2][0] - b[3][0], b[2][1] - b[3][1]];
    let pad = 0.15 * h as f32;
    segs.iter()
        .map(|&(x0, x1)| {
            let t0 = ((x0 as f32 - pad) / w as f32).max(0.0);
            let t1 = ((x1 as f32 + pad) / w as f32).min(1.0);
            [
                [b[0][0] + t0 * top[0], b[0][1] + t0 * top[1]],
                [b[0][0] + t1 * top[0], b[0][1] + t1 * top[1]],
                [b[3][0] + t1 * bot[0], b[3][1] + t1 * bot[1]],
                [b[3][0] + t0 * bot[0], b[3][1] + t0 * bot[1]],
            ]
        })
        .collect()
}

pub fn default_model_dir() -> PathBuf {
    if let Ok(d) = std::env::var("OCR_MODEL_DIR") {
        return PathBuf::from(d);
    }
    PathBuf::from("models/OpenThai2.2-OCR-Text-20261127")
}

pub fn load_image(path: &Path) -> Result<Img> {
    let dynimg =
        image::open(path).with_context(|| format!("cannot read image {}", path.display()))?;
    let rgb = dynimg.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let mut out = Img::new(w, h, 3);
    for (i, p) in rgb.pixels().enumerate() {
        out.data[i * 3] = p[2];
        out.data[i * 3 + 1] = p[1];
        out.data[i * 3 + 2] = p[0];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn rec(texts: &[&str]) -> Vec<(String, f32, Vec<CharInfo>)> {
        texts
            .iter()
            .map(|t| (t.to_string(), 0.9, Vec::new()))
            .collect()
    }

    #[test]
    fn too_few_boxes_are_never_fragments() {
        let boxes = [
            line(0.0, 0.0, 400.0, 100.0),
            line(100.0, 98.0, 120.0, 118.0),
        ];
        assert!(fragments(&boxes, &rec(&["ข้อความ", "ๅ"])).is_empty());
    }

    #[test]
    fn short_box_touching_a_line_is_a_fragment() {
        let boxes = [
            line(0.0, 0.0, 400.0, 100.0),
            line(0.0, 120.0, 400.0, 220.0),
            line(100.0, 98.0, 120.0, 118.0),
        ];
        let out = fragments(&boxes, &rec(&["ข้อความ", "อีกบรรทัด", "ๅ"]));
        assert_eq!(out, HashSet::from([2]));
    }

    #[test]
    fn four_characters_are_not_a_fragment() {
        let boxes = [
            line(0.0, 0.0, 400.0, 100.0),
            line(0.0, 120.0, 400.0, 220.0),
            line(100.0, 98.0, 160.0, 118.0),
        ];
        assert!(fragments(&boxes, &rec(&["ข้อความ", "อีกบรรทัด", "กขคง"])).is_empty());
    }

    #[test]
    fn a_tall_box_is_not_a_fragment() {
        let boxes = [
            line(0.0, 0.0, 400.0, 100.0),
            line(0.0, 120.0, 400.0, 220.0),
            line(100.0, 60.0, 120.0, 100.0),
        ];
        assert!(fragments(&boxes, &rec(&["ข้อความ", "อีกบรรทัด", "ๅ"])).is_empty());
    }

    #[test]
    fn a_short_box_away_from_every_line_is_not_a_fragment() {
        let boxes = [
            line(0.0, 0.0, 400.0, 100.0),
            line(0.0, 120.0, 400.0, 220.0),
            line(100.0, 300.0, 120.0, 320.0),
        ];
        assert!(fragments(&boxes, &rec(&["ข้อความ", "อีกบรรทัด", "ๅ"])).is_empty());
    }
}
