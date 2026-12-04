//! `judge9`: the small classifier that tells an old-style ๙, which the
//! recognizer reads as ๕, from a real ๕. It looks at one 48x80 grey window
//! around each ๕ and may only turn it into ๙.

use std::path::Path;

use anyhow::{Context, Result};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::plan::SimplePlan;

use crate::geom::{self, Img};

type Plan = std::sync::Arc<SimplePlan<TypedFact, Box<dyn TypedOp>>>;

pub struct Judge9 {
    plan: Plan,
    pub threshold: f32,
}

impl Judge9 {
    pub fn load(path: &Path, threshold: f32) -> Result<Self> {
        let plan = tract_onnx::onnx()
            .with_ignore_value_info(true)
            .model_for_path(path)
            .with_context(|| format!("loading {}", path.display()))?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { plan, threshold })
    }

    /// Probability that each 48x80 window (row major, normalized) holds an
    /// old-style ๙.
    pub fn run(&self, wins: &[Vec<f32>]) -> Result<Vec<f32>> {
        let mut batch = Vec::with_capacity(wins.len() * 48 * 80);
        for w in wins {
            batch.extend_from_slice(w);
        }
        let input = tract_ndarray::Array4::from_shape_vec((wins.len(), 1, 48, 80), batch)?;
        let out = self.plan.run(tvec!(input.into_tensor().into()))?;
        let view = out[0].to_plain_array_view::<f32>()?;
        Ok(view.iter().copied().collect())
    }
}

/// `_nine_window`: a 48x80 grey window of a line image centred on the
/// character read from `x0..x1` (shares of the line's width).
pub fn window(line: &Img, x0: f32, x1: f32) -> Vec<f32> {
    let g = if line.c == 1 {
        line.data.clone()
    } else {
        geom::bgr_to_gray(line)
    };
    let (w, h) = (line.w, line.h);
    let cx = (x0 + x1) / 2.0 * w as f32;
    let half = h as f32; // 2.0 * h / 2
    let a = (cx - half).round() as isize;
    let b = (cx + half).round() as isize;
    let left = (-a).max(0) as usize;
    let right = (b - w as isize).max(0) as usize;
    let xs = a.max(0) as usize;
    let xe = (b.min(w as isize)).max(0) as usize;
    let cw = xe.saturating_sub(xs).max(1);
    let mut padded = vec![0u8; (cw + left + right) * h];
    let tw = cw + left + right;
    for y in 0..h {
        for x in 0..tw {
            let sx = if x < left {
                0
            } else if x >= left + cw {
                cw - 1
            } else {
                x - left
            };
            padded[y * tw + x] = g[y * w + (xs + sx).min(w - 1)];
        }
    }
    let small = resize_grey(&padded, tw, h, 96, 48, h > 48);
    let mut out = Vec::with_capacity(48 * 80);
    for y in 0..48 {
        for x in 8..88 {
            out.push(small[y * 96 + x] as f32 / 127.5 - 1.0);
        }
    }
    out
}

/// `_only_nines`: the new reading differs from the old one only where a ๕
/// became a ๙.
pub fn only_nines(old: &str, new: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (old.chars().collect(), new.chars().collect());
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x == y || (*x, *y) == ('๕', '๙'))
}

/// `cv2.resize` on a grey image: INTER_AREA when shrinking, INTER_LINEAR
/// (half-pixel centres, replicate border) otherwise.
fn resize_grey(src: &[u8], sw: usize, sh: usize, nw: usize, nh: usize, area: bool) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh];
    if area && sw >= nw && sh >= nh {
        let (fx, fy) = (sw as f64 / nw as f64, sh as f64 / nh as f64);
        for y in 0..nh {
            let (y0, y1) = (y as f64 * fy, (y + 1) as f64 * fy);
            for x in 0..nw {
                let (x0, x1) = (x as f64 * fx, (x + 1) as f64 * fx);
                let (mut sum, mut wsum) = (0.0f64, 0.0f64);
                for sy in y0.floor() as usize..(y1.ceil() as usize).min(sh) {
                    let oy = y1.min((sy + 1) as f64) - y0.max(sy as f64);
                    if oy <= 0.0 {
                        continue;
                    }
                    for sx in x0.floor() as usize..(x1.ceil() as usize).min(sw) {
                        let ox = x1.min((sx + 1) as f64) - x0.max(sx as f64);
                        if ox <= 0.0 {
                            continue;
                        }
                        sum += src[sy * sw + sx] as f64 * ox * oy;
                        wsum += ox * oy;
                    }
                }
                out[y * nw + x] = (sum / wsum.max(1e-9)).round() as u8;
            }
        }
        return out;
    }
    let (sxr, syr) = (sw as f32 / nw as f32, sh as f32 / nh as f32);
    let at = |x: isize, y: isize| -> f32 {
        let x = x.clamp(0, sw as isize - 1) as usize;
        let y = y.clamp(0, sh as isize - 1) as usize;
        src[y * sw + x] as f32
    };
    for y in 0..nh {
        let sy = (y as f32 + 0.5) * syr - 0.5;
        let y0 = sy.floor() as isize;
        let fy = sy - y0 as f32;
        for x in 0..nw {
            let sx = (x as f32 + 0.5) * sxr - 0.5;
            let x0 = sx.floor() as isize;
            let fx = sx - x0 as f32;
            let v = (at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx) * (1.0 - fy)
                + (at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
            out[y * nw + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nines_allows_only_five_to_nine() {
        assert!(only_nines("ตอนที่ ๕๓", "ตอนที่ ๙๓"));
        assert!(only_nines("ตอนที่ ๕๓", "ตอนที่ ๕๓"));
        assert!(!only_nines("๕", "๙๓"));
        assert!(!only_nines("๕๓", "๙๔"));
    }

    #[test]
    fn window_is_48x80_normalized() {
        for h in [40usize, 60] {
            let mut line = Img::new(200, h, 1);
            for (i, v) in line.data.iter_mut().enumerate() {
                *v = (i % 251) as u8;
            }
            for (x0, x1) in [(0.0, 0.01), (0.45, 0.55), (0.99, 1.0)] {
                let w = window(&line, x0, x1);
                assert_eq!(w.len(), 48 * 80);
                assert!(w.iter().all(|v| (-1.0..=1.0).contains(v)));
            }
        }
    }
}
