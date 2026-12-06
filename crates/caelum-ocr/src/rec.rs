//! CTC line recognizer: perspective crop, the grey `flatten`, width-batched
//! forward passes, and greedy CTC decoding with per-character positions.

use std::path::Path;

use anyhow::{Context, Result};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::plan::SimplePlan;

use crate::geom::{self, Img, Quad};

type Plan = std::sync::Arc<SimplePlan<TypedFact, Box<dyn TypedOp>>>;

/// One recognised character: its glyph, the share of the crop width the CTC
/// frames covered, and the frame probability. Word boxes are cut from these.
#[derive(Clone)]
#[allow(dead_code)]
pub struct CharInfo {
    pub ch: String,
    pub x0: f32,
    pub x1: f32,
    pub p: f32,
}

pub struct Rec {
    plan: Plan,
    pub chars: Vec<String>,
    pub height: usize,
    pub max_w: usize,
    pub batch: usize,
    pub color: String,
}

impl Rec {
    pub fn load(path: &Path, dict: &Path) -> Result<Self> {
        let plan = tract_onnx::onnx()
            .with_ignore_value_info(true)
            .model_for_path(path)
            .with_context(|| format!("loading {}", path.display()))?
            .into_optimized()?
            .into_runnable()?;
        let text =
            std::fs::read_to_string(dict).with_context(|| format!("reading {}", dict.display()))?;
        let mut chars = vec![String::new()];
        chars.extend(
            text.split('\n')
                .filter(|l| !l.is_empty())
                .map(|s| s.to_string()),
        );
        chars.push(" ".into());
        Ok(Self {
            plan,
            chars,
            height: 48,
            max_w: 3200,
            batch: 16,
            color: "flatten".into(),
        })
    }

    /// What a crop looks like before recognition (`prep_crop`, colour "flatten").
    fn prep(&self, crop: &Img) -> Img {
        if crop.c == 1 {
            return crop.clone();
        }
        let g = geom::bgr_to_gray(crop);
        let flat = geom::flatten(&g, crop.w, crop.h);
        let mut out = Img::new(crop.w, crop.h, 3);
        for i in 0..flat.len() {
            out.data[i * 3] = flat[i];
            out.data[i * 3 + 1] = flat[i];
            out.data[i * 3 + 2] = flat[i];
        }
        out
    }

    /// (text, confidence, characters) for every crop.
    pub fn recognize(&self, crops: &[Img]) -> Result<Vec<(String, f32, Vec<CharInfo>)>> {
        let h = self.height;
        let prepared: Vec<Img> = crops
            .iter()
            .map(|c| {
                if self.color == "flatten" {
                    // Cheaper at the recognizer's height: resize first, then flatten.
                    let nw = ((h as f32 * c.w as f32 / c.h.max(1) as f32).ceil() as usize).max(1);
                    let small = geom::resize_linear(c, nw, h);
                    self.prep(&small)
                } else {
                    self.prep(c)
                }
            })
            .collect();
        let ratios: Vec<f32> = prepared
            .iter()
            .map(|c| c.w as f32 / c.h.max(1) as f32)
            .collect();
        let mut order: Vec<usize> = (0..prepared.len()).collect();
        order.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
        let mut out = vec![(String::new(), 0.0f32, Vec::new()); prepared.len()];
        for chunk in order.chunks(self.batch.max(1)) {
            let w = self
                .max_w
                .min(
                    (h as f32 * chunk.iter().map(|&i| ratios[i]).fold(0.0, f32::max)).ceil()
                        as usize,
                )
                .max(16);
            let n = chunk.len();
            let mut batch = vec![0f32; n * 3 * h * w];
            let mut widths = Vec::with_capacity(n);
            for (k, &i) in chunk.iter().enumerate() {
                let rw = w.min(((h as f32 * ratios[i]).ceil() as usize).max(1));
                widths.push(rw);
                let im = geom::resize_linear(&prepared[i], rw, h);
                for y in 0..h {
                    for x in 0..rw {
                        let p = im.px(x, y);
                        for c in 0..3 {
                            batch[c * h * w + y * w + x + k * 3 * h * w] =
                                (p[c] as f32 / 255.0 - 0.5) / 0.5;
                        }
                    }
                }
            }
            let input = tract_ndarray::Array4::from_shape_vec((n, 3, h, w), batch)?;
            let probs = self.plan.run(tvec!(input.into_tensor().into()))?;
            let view = probs[0].to_plain_array_view::<f32>()?;
            let dims = view.shape().to_vec();
            let (t_len, classes) = (dims[1], dims[2]);
            for (k, &i) in chunk.iter().enumerate() {
                out[i] = self.ctc(&view, k, t_len, classes, w as f32 / t_len as f32, widths[k]);
            }
        }
        Ok(out)
    }

    fn ctc(
        &self,
        view: &tract_ndarray::ArrayViewD<f32>,
        n: usize,
        t_len: usize,
        classes: usize,
        stride: f32,
        width: usize,
    ) -> (String, f32, Vec<CharInfo>) {
        let mut chars = Vec::new();
        let mut probs = Vec::new();
        // The batch is padded to the widest crop in its chunk; those frames are
        // mid-grey, not the crop, so decoding them invents text for a model
        // that does not emit blanks there. Stop at the frame covering `width`.
        let limit = ((width as f32 / stride).ceil() as usize).min(t_len);
        let mut t = 0;
        while t < limit {
            let mut best = 0usize;
            let mut best_p = f32::MIN;
            for c in 0..classes {
                let v = view[[n, t, c]];
                if v > best_p {
                    best_p = v;
                    best = c;
                }
            }
            let mut end = t + 1;
            while end < limit {
                let mut b = 0usize;
                let mut bp = f32::MIN;
                for c in 0..classes {
                    let v = view[[n, end, c]];
                    if v > bp {
                        bp = v;
                        b = c;
                    }
                }
                if b != best {
                    break;
                }
                end += 1;
            }
            if best != 0 {
                let ch = self.chars.get(best).cloned().unwrap_or_default();
                chars.push(CharInfo {
                    ch,
                    x0: (t as f32 * stride / width as f32).min(1.0),
                    x1: (end as f32 * stride / width as f32).min(1.0),
                    p: best_p,
                });
                probs.push(best_p);
            }
            t = end;
        }
        let text: String = chars.iter().map(|c| c.ch.as_str()).collect();
        let conf = if probs.is_empty() {
            0.0
        } else {
            probs.iter().sum::<f32>() / probs.len() as f32
        };
        (text, conf, chars)
    }
}

/// Perspective-rectify one quad, without turning it (`crop_line(img, b, turn=0)`
/// in the Python runtime).
pub fn crop_line_raw(img: &Img, box_: &Quad) -> Img {
    let w = geom::quad_w(box_).max(1.0) as usize;
    let h = geom::quad_h(box_).max(1.0) as usize;
    let dst: Quad = [
        [0.0, 0.0],
        [w as f32, 0.0],
        [w as f32, h as f32],
        [0.0, h as f32],
    ];
    let Some(m) = geom::homography(box_, &dst) else {
        return Img::new(1, 1, 3);
    };
    let Some(inv) = geom::invert(&m) else {
        return Img::new(1, 1, 3);
    };
    geom::warp_perspective(img, &inv, w, h)
}
