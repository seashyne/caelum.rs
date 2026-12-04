//! DB text-line detector: preprocessing, the ONNX forward pass, and the
//! probability map -> boxes post-processing (threshold, connected components,
//! minimum-area rectangles, box score, unclip).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::plan::SimplePlan;

use crate::geom::{self, Img, Pt, Quad};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

type Plan = std::sync::Arc<SimplePlan<TypedFact, Box<dyn TypedOp>>>;

pub struct Det {
    path: String,
    plans: HashMap<(usize, usize), Plan>,
}

pub struct DetCfg {
    pub limit: usize,
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip: f32,
    pub min_size: f32,
    pub max_candidates: usize,
}

impl Det {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self { path: path.to_string_lossy().into_owned(), plans: HashMap::new() })
    }

    fn plan(&mut self, h: usize, w: usize) -> Result<&Plan> {
        if !self.plans.contains_key(&(h, w)) {
            let mut m = tract_onnx::onnx()
                .with_ignore_value_info(true)
                .model_for_path(&self.path)
                .with_context(|| format!("loading {}", self.path))?;
            // The detector's FPN needs concrete dimensions: its Resize and
            // Concat shapes cannot be proven for a symbolic H/W.
            m.set_input_fact(0, f32::fact([1, 3, h, w]).into())?;
            let plan = m.into_optimized()?.into_runnable()?;
            self.plans.insert((h, w), plan);
        }
        Ok(&self.plans[&(h, w)])
    }

    /// Probability map for one page at the detector's working size.
    pub fn forward(&mut self, img: &Img, cfg: &DetCfg) -> Result<(Vec<f32>, usize, usize, usize, usize, f32, f32)> {
        let (h0, w0) = (img.h, img.w);
        let pad = ((0.05 * h0.min(w0) as f32) as usize).max(8);
        let padded = geom::pad(img, pad, pad, pad, pad, [255, 255, 255]);
        let (h, w) = (padded.h, padded.w);
        let s = if cfg.limit > 0 { (cfg.limit as f32 / h.max(w) as f32).min(4.0) } else { 1.0 };
        let rh = ((h as f32 * s / 32.0).round() as usize * 32).max(32);
        let rw = ((w as f32 * s / 32.0).round() as usize * 32).max(32);
        let resized = geom::resize_linear(&padded, rw, rh);
        let mut x = vec![0f32; 3 * rh * rw];
        for y in 0..rh {
            for xx in 0..rw {
                let p = resized.px(xx, y);
                for c in 0..3 {
                    let v = p[c] as f32 / 255.0;
                    x[c * rh * rw + y * rw + xx] = (v - MEAN[c]) / STD[c];
                }
            }
        }
        let input = tract_ndarray::Array4::from_shape_vec((1, 3, rh, rw), x)?;
        let out = self.plan(rh, rw)?.run(tvec!(input.into_tensor().into()))?;
        let view = out[0].to_plain_array_view::<f32>()?;
        let shape = view.shape().to_vec();
        let (ph, pw) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let prob: Vec<f32> = view.iter().copied().collect();
        let sx = w as f32 / pw as f32;
        let sy = h as f32 / ph as f32;
        Ok((prob, pw, ph, pad, 0, sx, sy))
    }

    /// Probability map -> line boxes in the original image's coordinates.
    pub fn boxes(&mut self, img: &Img, cfg: &DetCfg) -> Result<Vec<Quad>> {
        let (prob, pw, ph, pad, _, sx, sy) = self.forward(img, cfg)?;
        let (w0, h0) = (img.w, img.h);
        let mut seen = vec![false; pw * ph];
        let mut boxes = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut pts: Vec<Pt> = Vec::new();
        for start in 0..pw * ph {
            if seen[start] || prob[start] <= cfg.thresh {
                continue;
            }
            pts.clear();
            stack.clear();
            stack.push(start);
            seen[start] = true;
            while let Some(i) = stack.pop() {
                let (x, y) = (i % pw, i / pw);
                pts.push([x as f32, y as f32]);
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx < 0 || ny < 0 || nx >= pw as isize || ny >= ph as isize {
                            continue;
                        }
                        let ni = ny as usize * pw + nx as usize;
                        if !seen[ni] && prob[ni] > cfg.thresh {
                            seen[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
            if boxes.len() >= cfg.max_candidates {
                break;
            }
            let Some((bx, w, h)) = geom::min_area_rect(&pts) else { continue };
            let side = w.min(h);
            if side < cfg.min_size {
                continue;
            }
            if box_score(&prob, pw, ph, &bx) < cfg.box_thresh {
                continue;
            }
            // Unclip: grow the rectangle by the DB offset distance. Offsetting
            // the outline and taking its minimum-area rectangle again returns
            // the rectangle grown by that distance, so the round joins (and a
            // polygon-offset dependency) are not needed.
            let per = geom::quad_perimeter(&bx);
            if per <= 0.0 {
                continue;
            }
            let d = geom::quad_area(&bx) * cfg.unclip / per;
            let grown = geom::grow_quad(&bx, d);
            let Some((bx, w, h)) = geom::min_area_rect(&grown) else { continue };
            if w.min(h) < cfg.min_size + 2.0 {
                continue;
            }
            let mut q: Quad = [[0.0; 2]; 4];
            for k in 0..4 {
                q[k][0] = (bx[k][0] * sx - pad as f32).clamp(0.0, w0 as f32 - 1.0);
                q[k][1] = (bx[k][1] * sy - pad as f32).clamp(0.0, h0 as f32 - 1.0);
            }
            let xr = q.iter().map(|p| p[0]).fold(f32::MIN, f32::max)
                - q.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
            let yr = q.iter().map(|p| p[1]).fold(f32::MIN, f32::max)
                - q.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            if xr >= 2.0 && yr >= 2.0 {
                boxes.push(q);
            }
        }
        Ok(boxes)
    }
}

/// Mean probability inside the box's polygon (OpenCV `fillPoly` + `mean`).
fn box_score(prob: &[f32], pw: usize, ph: usize, bx: &Quad) -> f32 {
    let xmin = bx.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
    let xmax = bx.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
    let ymin = bx.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let ymax = bx.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    let x0 = (xmin.floor() as isize).clamp(0, pw as isize - 1) as usize;
    let x1 = (xmax.ceil() as isize).clamp(0, pw as isize - 1) as usize;
    let y0 = (ymin.floor() as isize).clamp(0, ph as isize - 1) as usize;
    let y1 = (ymax.ceil() as isize).clamp(0, ph as isize - 1) as usize;
    let (mut sum, mut n) = (0.0f64, 0usize);
    for y in y0..=y1 {
        for x in x0..=x1 {
            if inside(bx, x as f32 + 0.5, y as f32 + 0.5) {
                sum += prob[y * pw + x] as f64;
                n += 1;
            }
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

fn inside(q: &Quad, x: f32, y: f32) -> bool {
    let mut c = false;
    for i in 0..4 {
        let j = (i + 3) % 4;
        let (xi, yi) = (q[i][0], q[i][1]);
        let (xj, yj) = (q[j][0], q[j][1]);
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            c = !c;
        }
    }
    c
}
