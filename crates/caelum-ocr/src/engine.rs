//! The page pipeline: detect, split merged lines, read, filter, order, join.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::det::{Det, DetCfg};
use crate::geom::{self, Img, Quad};
use crate::layout::{self, ColsRules};
use crate::rec::Rec;
use crate::text::{self, RecCfg};

#[derive(Clone, Serialize)]
pub struct Line {
    pub text: String,
    pub confidence: f32,
    pub row: usize,
    #[serde(rename = "box")]
    pub box_: Vec<[f32; 2]>,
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
    pub timing: Timing,
}

struct Cfg {
    det: DetCfg,
    rec: RecCfg,
    split_gap: f32,
    decimal_comma: bool,
    cols: ColsRules,
}

pub struct Engine {
    det: Det,
    rec: Rec,
    cfg: Cfg,
}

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
    let Ok(text) = std::fs::read_to_string(path) else { return out };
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
        };
        let mut rec_model = Rec::load(&dir.join("rec.onnx"), &dir.join("rec_dict.txt"))?;
        rec_model.color = match user.get("rec").and_then(|r| r.get("color")).and_then(|c| c.as_str())
        {
            Some(c) => c.to_string(),
            None => "flatten".into(),
        };
        rec_model.height = json_usize(&user, &["rec", "height"]).unwrap_or(48);
        rec_model.max_w = json_usize(&user, &["rec", "max_w"]).unwrap_or(3200);
        rec_model.batch = json_usize(&user, &["rec", "batch"]).unwrap_or(16);
        Ok(Self { det: Det::load(&dir.join("det.onnx"))?, rec: rec_model, cfg })
    }

    pub fn read(&mut self, img: &Img) -> Result<Page> {
        let t0 = Instant::now();
        let mut boxes = self.det.boxes(img, &self.cfg.det)?;
        if boxes.is_empty() && img.h <= 200 && img.w * 2 >= 3 * img.h {
            // A small, line-shaped image: read the whole image as one line.
            let (w, h) = (img.w as f32 - 1.0, img.h as f32 - 1.0);
            boxes = vec![[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]];
        }
        let det_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let t1 = Instant::now();
        let page = self.page(img, boxes)?;
        let rec_ms = t1.elapsed().as_secs_f32() * 1000.0;

        let hmed = layout::line_height(&page.boxes);
        let mut lines = Vec::new();
        let mut rows_text = Vec::new();
        for (ri, row) in page.rows.iter().enumerate() {
            let mut parts = Vec::new();
            for &i in row {
                let (raw, conf) = &page.rec[i];
                let mut t = text::clean(raw);
                if self.cfg.decimal_comma {
                    t = text::decimal_comma(&t);
                }
                let hratio = geom::quad_h(&page.boxes[i]) / hmed;
                if text::drop_reason(&t, *conf, hratio, &self.cfg.rec).is_some() {
                    continue;
                }
                parts.push(t.clone());
                lines.push(Line {
                    text: t,
                    confidence: (conf * 10000.0).round() / 10000.0,
                    row: ri,
                    box_: page.boxes[i].iter().map(|p| [round1(p[0]), round1(p[1])]).collect(),
                });
            }
            if !parts.is_empty() {
                rows_text.push(parts.join(" "));
            }
        }
        Ok(Page {
            text: rows_text.join("\n"),
            lines,
            timing: Timing { det_ms, rec_ms, n_lines: page.rec.len() },
        })
    }

    fn page(&mut self, img: &Img, boxes: Vec<Quad>) -> Result<PageInner> {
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
        let whole: Vec<Quad> =
            boxes.iter().zip(changed.iter()).filter(|(_, c)| **c).map(|(b, _)| *b).collect();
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
        let texts: Vec<String> = out.iter().map(|x| x.0.clone()).collect();
        let rows = layout::reading_order(&final_boxes, Some(&texts), &self.cfg.cols);
        Ok(PageInner {
            rows,
            rec: out.into_iter().map(|(t, c, _)| (t, c)).collect(),
            boxes: final_boxes,
        })
    }

    fn read_boxes(&self, img: &Img, boxes: &[Quad]) -> Result<Vec<(String, f32, Vec<crate::rec::CharInfo>)>> {
        let crops: Vec<Img> = boxes.iter().map(|b| self.rec.crop_line(img, b, 1)).collect();
        self.rec.recognize(&crops)
    }
}

struct PageInner {
    rows: Vec<Vec<usize>>,
    rec: Vec<(String, f32)>,
    boxes: Vec<Quad>,
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

/// Cut one detected line where it has a blank stretch at least `ratio` line
/// heights wide, and trim such a stretch off either end.
fn split_one(img: &Img, b: &Quad, ratio: f32) -> Vec<Quad> {
    if ratio <= 0.0 {
        return vec![*b];
    }
    let crop = crate::rec::crop_line_raw(img, b);
    let (h, w) = (crop.h, crop.w);
    if w < 4 * h || h < 4 {
        return vec![*b];
    }
    let g = geom::bgr_to_gray(&crop);
    let flat = geom::flatten(&g, w, h);
    let ink: Vec<bool> = (0..w).map(|x| (0..h).any(|y| flat[y * w + x] < 128)).collect();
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
    let dynimg = image::open(path).with_context(|| format!("cannot read image {}", path.display()))?;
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
