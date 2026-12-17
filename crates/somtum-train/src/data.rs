//! Line images and transcripts, ported from `train/data.py`: the same
//! preprocessing `caelum-ocr` feeds the recognizer (height 48, flattened
//! background, three channels, /255 then -0.5/0.5), the same augmentation the
//! Python trainer applies, and blank margins inside the sample.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::imageops::FilterType;
use image::{GrayImage, ImageFormat, Luma};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;

pub const HEIGHT: usize = 48;

/// A batch is padded to one of these widths instead of its exact maximum, so
/// the kernels are compiled once per bucket rather than once per batch.
pub const WIDTH_BUCKETS: [usize; 12] = [
    256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560,
];

pub fn pad_width(w: usize) -> usize {
    WIDTH_BUCKETS
        .iter()
        .copied()
        .find(|&b| w <= b)
        .unwrap_or(WIDTH_BUCKETS[WIDTH_BUCKETS.len() - 1])
}

#[derive(Clone, Debug)]
pub struct Charset {
    pub chars: Vec<char>,
    index: HashMap<char, usize>,
    pub space: usize,
}

impl Charset {
    pub fn from_texts(texts: &[String]) -> Self {
        let mut set: Vec<char> = texts
            .iter()
            .flat_map(|t| t.chars())
            .filter(|c| *c != ' ')
            .collect();
        set.sort_unstable();
        set.dedup();
        Self::new(set)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading charset {}", path.display()))?;
        let chars: Vec<char> = text
            .lines()
            .filter(|l| !l.is_empty())
            .flat_map(|l| l.chars())
            .collect();
        Ok(Self::new(chars))
    }

    pub fn from_chars(chars: Vec<char>) -> Self {
        Self::new(chars)
    }

    fn new(chars: Vec<char>) -> Self {
        let index = chars.iter().enumerate().map(|(i, c)| (*c, i + 1)).collect();
        let space = chars.len() + 1;
        Self {
            chars,
            index,
            space,
        }
    }

    /// One character per line, the format train/data.py writes and `rec_dict.txt`
    /// expects.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut text: String = self.chars.iter().flat_map(|c| [*c, '\n']).collect();
        if text.is_empty() {
            text.push('\n');
        }
        std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Class 0 is the CTC blank, 1..=len the dictionary, `space` a space.
    pub fn classes(&self) -> usize {
        self.chars.len() + 2
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| {
                if c == ' ' {
                    Some(self.space)
                } else {
                    self.index.get(&c).copied()
                }
            })
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&i| {
                if i == self.space {
                    ' '
                } else if i >= 1 && i <= self.chars.len() {
                    self.chars[i - 1]
                } else {
                    '\0'
                }
            })
            .filter(|c| *c != '\0')
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Manifest {
    pub rows: Vec<(PathBuf, String)>,
}

impl Manifest {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading manifest {}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        let mut rows = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let (img, transcript) = match line.split_once('\t') {
                Some((a, b)) => (a, b),
                None => (line, ""),
            };
            rows.push((base.join(img), transcript.to_string()));
        }
        anyhow::ensure!(!rows.is_empty(), "empty manifest: {}", path.display());
        Ok(Self { rows })
    }
}

/// cv2.medianBlur on a single row (the background row is constant in y, so the
/// 2D filter is a 1D median along x), with BORDER_REPLICATE.
fn median_row(row: &[u8], win: usize) -> Vec<u8> {
    let w = row.len();
    let half = win / 2;
    let mut out = vec![0u8; w];
    let mut window = Vec::with_capacity(win);
    for x in 0..w {
        window.clear();
        for i in 0..win {
            let src = x as isize + i as isize - half as isize;
            let src = src.clamp(0, w as isize - 1) as usize;
            window.push(row[src]);
        }
        let mid = win / 2;
        window.select_nth_unstable(mid);
        out[x] = window[mid];
    }
    out
}

/// Dark text on white from any line crop (the runtime's `_flatten`).
pub fn flatten(g: &GrayImage) -> GrayImage {
    let (w, h) = g.dimensions();
    let (w, h) = (w as usize, h as usize);
    let k = (h / 6).max(2);
    let mut bg = vec![0u8; w];
    for x in 0..w {
        let mut col: Vec<u8> = Vec::with_capacity(2 * k);
        for y in 0..k {
            col.push(g.get_pixel(x as u32, y as u32).0[0]);
        }
        for y in (h - k)..h {
            col.push(g.get_pixel(x as u32, y as u32).0[0]);
        }
        col.sort_unstable();
        // np.median of an even count averages the two middle values, truncated.
        let mid = col.len() / 2;
        bg[x] = if col.len() % 2 == 0 {
            ((col[mid - 1] as u16 + col[mid] as u16) / 2) as u8
        } else {
            col[mid]
        };
    }
    let win = (h | 1).min(255).max(3);
    let bg = median_row(&bg, win);

    let mut d = vec![0u8; w * h];
    let mut hist = [0u64; 256];
    for y in 0..h {
        for x in 0..w {
            let v = g.get_pixel(x as u32, y as u32).0[0] as i32;
            let diff = (v - bg[x] as i32).unsigned_abs().min(255) as u8;
            d[y * w + x] = diff;
            hist[diff as usize] += 1;
        }
    }
    let mut acc = 0u64;
    let mut hi = 255.0f32;
    let total: u64 = hist.iter().sum();
    let target = 0.98 * total as f64;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc as f64 >= target {
            hi = i as f32;
            break;
        }
    }
    let hi = hi.max(24.0);
    let mut out = GrayImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let scaled = (d[y * w + x] as f32 * (255.0 / hi)).clamp(0.0, 255.0);
            out.put_pixel(x as u32, y as u32, Luma([(255.0 - scaled) as u8]));
        }
    }
    out
}

/// `cv2.resize` with INTER_LINEAR: half-pixel centres, replicate border (the
/// same mapping as caelum-ocr's `geom::resize_linear`).
fn resize_linear(img: &image::RgbImage, nw: u32, nh: u32) -> image::RgbImage {
    let (w, h) = img.dimensions();
    let mut out = image::RgbImage::new(nw, nh);
    if nw == 0 || nh == 0 {
        return out;
    }
    let at = |x: isize, y: isize, ch: usize| -> f32 {
        let x = x.clamp(0, w as isize - 1) as u32;
        let y = y.clamp(0, h as isize - 1) as u32;
        img.get_pixel(x, y).0[ch] as f32
    };
    let sx = w as f32 / nw as f32;
    let sy = h as f32 / nh as f32;
    for y in 0..nh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let y0 = fy.floor();
        let wy = fy - y0;
        for x in 0..nw {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let x0 = fx.floor();
            let wx = fx - x0;
            let mut px = [0u8; 3];
            for ch in 0..3 {
                let p00 = at(x0 as isize, y0 as isize, ch);
                let p10 = at(x0 as isize + 1, y0 as isize, ch);
                let p01 = at(x0 as isize, y0 as isize + 1, ch);
                let p11 = at(x0 as isize + 1, y0 as isize + 1, ch);
                let v =
                    (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy) + (p01 * (1.0 - wx) + p11 * wx) * wy;
                px[ch] = v.round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x, y, image::Rgb(px));
        }
    }
    out
}

/// OpenCV COLOR_BGR2GRAY fixed-point weights: (B*1868 + G*9617 + R*4899 + 8192) >> 14.
fn to_gray(rgb: &image::RgbImage) -> GrayImage {
    let (w, h) = rgb.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = rgb.get_pixel(x, y).0;
            let v = (p[2] as u32 * 1868 + p[1] as u32 * 9617 + p[0] as u32 * 4899 + 8192) >> 14;
            out.put_pixel(x, y, Luma([v.min(255) as u8]));
        }
    }
    out
}

/// Damage a crop the way the runtime's detector does: a slight rotation, a
/// downscale, a blur, uneven light, sensor noise and JPEG ringing. The model
/// has to survive that, so it sees it during training too. Works on the colour
/// crop, like data.py's `damage`.
fn damage(img: image::RgbImage, rng: &mut StdRng) -> image::RgbImage {
    use image::Rgb;
    use imageproc::geometric_transformations::{rotate_about_center, Interpolation};
    let mut img = img;
    if rng.random::<f32>() < 0.5 {
        let angle = rng.random_range(-1.5f32..1.5f32).to_radians();
        img = rotate_about_center(&img, angle, Interpolation::Bilinear, Rgb([255, 255, 255]));
    }
    if rng.random::<f32>() < 0.5 {
        let (w, h) = img.dimensions();
        let f = rng.random_range(0.55f32..0.9);
        let small = image::imageops::resize(
            &img,
            ((w as f32 * f) as u32).max(1),
            ((h as f32 * f) as u32).max(1),
            FilterType::Triangle,
        );
        img = resize_linear(&small, w, h);
    }
    if rng.random::<f32>() < 0.6 {
        let sigma = rng.random_range(0.4f32..1.1);
        img = imageproc::filter::gaussian_blur_f32(&img, sigma);
    }
    if rng.random::<f32>() < 0.5 {
        let (w, h) = img.dimensions();
        let amount = rng.random_range(-0.12f32..0.12);
        let mut out = image::RgbImage::new(w, h);
        for y in 0..h {
            let shade = 1.0 + (y as f32 / (h.max(2) - 1) as f32 * 2.0 - 1.0) * amount;
            for x in 0..w {
                let p = img.get_pixel(x, y).0;
                out.put_pixel(
                    x,
                    y,
                    Rgb([
                        (p[0] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (p[1] as f32 * shade).clamp(0.0, 255.0) as u8,
                        (p[2] as f32 * shade).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
        img = out;
    }
    if rng.random::<f32>() < 0.4 {
        let sigma = rng.random_range(2.0f32..8.0);
        let (w, h) = img.dimensions();
        let mut out = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(x, y).0;
                out.put_pixel(
                    x,
                    y,
                    Rgb([
                        (p[0] as f32 + rand_dist(rng, sigma)).clamp(0.0, 255.0) as u8,
                        (p[1] as f32 + rand_dist(rng, sigma)).clamp(0.0, 255.0) as u8,
                        (p[2] as f32 + rand_dist(rng, sigma)).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
        img = out;
    }
    if rng.random::<f32>() < 0.3 {
        use image::ImageEncoder;
        let quality = rng.random_range(45u8..85);
        let mut buf = std::io::Cursor::new(Vec::new());
        let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality);
        if enc
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgb8,
            )
            .is_ok()
        {
            if let Ok(decoded) =
                image::load_from_memory_with_format(buf.get_ref(), ImageFormat::Jpeg)
            {
                img = decoded.to_rgb8();
            }
        }
    }
    let alpha = rng.random_range(0.85f32..1.15);
    let beta = rng.random_range(-15.0f32..15.0);
    let (w, h) = img.dimensions();
    let mut out = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y).0;
            out.put_pixel(
                x,
                y,
                Rgb([
                    (p[0] as f32 * alpha + beta).clamp(0.0, 255.0) as u8,
                    (p[1] as f32 * alpha + beta).clamp(0.0, 255.0) as u8,
                    (p[2] as f32 * alpha + beta).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    out
}

/// Normal noise with the given sigma, Box-Muller.
fn rand_dist(rng: &mut impl Rng, sigma: f32) -> f32 {
    let u1: f32 = rng.random_range(f32::EPSILON..1.0);
    let u2: f32 = rng.random::<f32>();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
    z * sigma
}

/// Load and preprocess one line. Returns (channels * 48 * width, width).
/// Same order as data.py: damage the colour crop, resize to height 48, grey,
/// flatten, normalise.
pub fn prep(path: &Path, augment: bool, rng: &mut StdRng) -> Result<(Vec<f32>, usize)> {
    let img = image::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .to_rgb8();
    let img = if augment { damage(img, rng) } else { img };
    let (w, h) = img.dimensions();
    let nw = ((HEIGHT as f32 * w as f32) / h.max(1) as f32).ceil() as u32;
    let nw = nw.max(1);
    let small = resize_linear(&img, nw, HEIGHT as u32);
    let g = to_gray(&small);
    let (w, h) = g.dimensions();
    let flat = flatten(&g);
    let mut out = vec![0f32; 3 * h as usize * w as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = flat.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
            let v = (v - 0.5) / 0.5;
            for c in 0..3 {
                out[c * h as usize * w as usize + y * w as usize + x] = v;
            }
        }
    }
    Ok((out, w as usize))
}

/// Blank margin inside the sample, the way a detector crop has slack.
pub fn margin(x: &mut Vec<f32>, w: usize, rng: &mut StdRng) -> usize {
    if rng.random::<f32>() > 0.75 {
        return w;
    }
    let left = (rng.random_range(0.0f32..0.3) * w as f32) as usize;
    let right = (rng.random_range(0.0f32..0.3) * w as f32) as usize;
    if left + right < 8 {
        return w;
    }
    let nw = w + left + right;
    let fill = if rng.random::<f32>() < 0.6 { 1.0 } else { 0.0 };
    let mut out = vec![fill; 3 * HEIGHT * nw];
    for c in 0..3 {
        for y in 0..HEIGHT {
            let src = &x[c * HEIGHT * w + y * w..c * HEIGHT * w + (y + 1) * w];
            let dst =
                &mut out[c * HEIGHT * nw + y * nw + left..c * HEIGHT * nw + y * nw + left + w];
            dst.copy_from_slice(src);
        }
    }
    *x = out;
    nw
}

/// One padded batch, ready for the model.
pub struct Batch {
    pub x: Vec<f32>,
    pub width: usize,
    pub n: usize,
    /// Padded (n, max_len) class indices, CTC blank-free.
    pub targets: Vec<i64>,
    pub target_lengths: Vec<i64>,
    pub max_len: usize,
    /// Frames per sample, the runtime's `ctc(..., widths[k])`.
    pub input_lengths: Vec<i64>,
    pub texts: Vec<String>,
}

impl Batch {
    /// Drop samples whose transcript is longer than their frame count. CTC has
    /// no alignment for those; PyTorch's zero_infinity contributes nothing for
    /// them, and Burn's loss asserts instead, so they leave the batch.
    pub fn keep_ctc_viable(mut self) -> Self {
        let keep: Vec<usize> = (0..self.n)
            .filter(|&i| self.input_lengths[i] >= self.target_lengths[i])
            .collect();
        if keep.len() == self.n {
            return self;
        }
        let n = keep.len();
        let mut x = vec![0f32; n * 3 * HEIGHT * self.width];
        for (j, &i) in keep.iter().enumerate() {
            let src = &self.x[i * 3 * HEIGHT * self.width..(i + 1) * 3 * HEIGHT * self.width];
            let dst = &mut x[j * 3 * HEIGHT * self.width..(j + 1) * 3 * HEIGHT * self.width];
            dst.copy_from_slice(src);
        }
        let mut targets = vec![0i64; n * self.max_len];
        for (j, &i) in keep.iter().enumerate() {
            let src = &self.targets[i * self.max_len..(i + 1) * self.max_len];
            targets[j * self.max_len..(j + 1) * self.max_len].copy_from_slice(src);
        }
        self.x = x;
        self.targets = targets;
        self.input_lengths = keep.iter().map(|&i| self.input_lengths[i]).collect();
        self.target_lengths = keep.iter().map(|&i| self.target_lengths[i]).collect();
        self.texts = keep.iter().map(|&i| self.texts[i].clone()).collect();
        self.n = n;
        self
    }

    pub fn tensor_data(&self) -> burn::tensor::TensorData {
        burn::tensor::TensorData::new(self.x.clone(), [self.n, 3, HEIGHT, self.width])
    }

    pub fn targets_data(&self) -> burn::tensor::TensorData {
        burn::tensor::TensorData::new(self.targets.clone(), [self.n, self.max_len.max(1)])
    }
}

/// Load, preprocess and pad one batch. Images are independent, so they are
/// spread over the rayon pool; each sample's augmentation is seeded from the
/// batch seed and its position, which keeps a run reproducible.
pub fn load_batch(
    items: &[(PathBuf, String)],
    charset: &Charset,
    augment: bool,
    seed: u64,
    pad_to: Option<usize>,
) -> Result<Batch> {
    use rayon::prelude::*;

    let prepped: Vec<Result<(Vec<f32>, usize)>> = items
        .par_iter()
        .enumerate()
        .map(|(i, (path, _))| {
            let mut rng =
                StdRng::seed_from_u64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (mut x, w) = prep(path, augment, &mut rng)?;
            let w = if augment {
                margin(&mut x, w, &mut rng)
            } else {
                w
            };
            Ok((x, w))
        })
        .collect();

    let mut samples = Vec::with_capacity(prepped.len());
    for p in prepped {
        samples.push(p?);
    }

    let n = samples.len();
    let max_w = samples.iter().map(|(_, w)| *w).max().unwrap_or(1);
    let width = match pad_to {
        Some(p) => max_w.max(p),
        None => pad_width(max_w),
    };
    let mut x = vec![0f32; n * 3 * HEIGHT * width];
    let mut input_lengths = Vec::with_capacity(n);
    for (i, (img, w)) in samples.iter().enumerate() {
        for c in 0..3 {
            for y in 0..HEIGHT {
                let src = &img[c * HEIGHT * w + y * w..c * HEIGHT * w + (y + 1) * w];
                let dst = &mut x
                    [((i * 3 + c) * HEIGHT + y) * width..((i * 3 + c) * HEIGHT + y) * width + w];
                dst.copy_from_slice(src);
            }
        }
        input_lengths.push((*w / 8).max(1) as i64);
    }

    let encoded: Vec<Vec<i64>> = items
        .iter()
        .map(|(_, t)| charset.encode(t).into_iter().map(|v| v as i64).collect())
        .collect();
    let max_len = encoded.iter().map(|e| e.len()).max().unwrap_or(1).max(1);
    let mut targets = vec![0i64; n * max_len];
    let mut target_lengths = Vec::with_capacity(n);
    for (i, e) in encoded.iter().enumerate() {
        targets[i * max_len..i * max_len + e.len()].copy_from_slice(e);
        target_lengths.push(e.len() as i64);
    }

    Ok(Batch {
        x,
        width,
        n,
        targets,
        target_lengths,
        max_len,
        input_lengths,
        texts: items.iter().map(|(_, t)| t.clone()).collect(),
    })
}
