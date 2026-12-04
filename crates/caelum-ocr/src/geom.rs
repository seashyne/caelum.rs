//! Geometry and raster helpers the OpenThai runtime gets from OpenCV.
//!
//! Only what the pipeline uses: BGR images, bilinear resize, perspective crop
//! (bicubic, replicate border), 90-degree turns, grey conversion with OpenCV's
//! own fixed-point weights, the grey-level `flatten` used before recognition,
//! and a minimum-area rectangle over a point set (OpenCV's `minAreaRect`).

pub type Pt = [f32; 2];
/// Corners in `order_points` order: top-left, top-right, bottom-right, bottom-left.
pub type Quad = [Pt; 4];

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Self {
        Self {
            w,
            h,
            c,
            data: vec![0; w * h * c],
        }
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> &[u8] {
        let o = (y * self.w + x) * self.c;
        &self.data[o..o + self.c]
    }

    #[inline]
    pub fn px_mut(&mut self, x: usize, y: usize) -> &mut [u8] {
        let o = (y * self.w + x) * self.c;
        &mut self.data[o..o + self.c]
    }
}

pub fn bgr_to_gray(img: &Img) -> Vec<u8> {
    // OpenCV COLOR_BGR2GRAY: (B*1868 + G*9617 + R*4899 + 8192) >> 14
    let mut out = vec![0u8; img.w * img.h];
    for (i, o) in out.iter_mut().enumerate() {
        let p = &img.data[i * img.c..i * img.c + 3];
        *o = (((p[0] as u32 * 1868 + p[1] as u32 * 9617 + p[2] as u32 * 4899 + 8192) >> 14)
            .min(255)) as u8;
    }
    out
}

#[inline]
fn at(img: &Img, x: isize, y: isize, ch: usize) -> f32 {
    let x = x.clamp(0, img.w as isize - 1) as usize;
    let y = y.clamp(0, img.h as isize - 1) as usize;
    img.data[(y * img.w + x) * img.c + ch] as f32
}

/// `cv2.resize` with INTER_LINEAR: half-pixel centres, replicate border.
pub fn resize_linear(img: &Img, nw: usize, nh: usize) -> Img {
    let mut out = Img::new(nw, nh, img.c);
    if nw == 0 || nh == 0 {
        return out;
    }
    let sx = img.w as f32 / nw as f32;
    let sy = img.h as f32 / nh as f32;
    for y in 0..nh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let y0 = fy.floor();
        let wy = fy - y0;
        for x in 0..nw {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let x0 = fx.floor();
            let wx = fx - x0;
            for ch in 0..img.c {
                let p00 = at(img, x0 as isize, y0 as isize, ch);
                let p10 = at(img, x0 as isize + 1, y0 as isize, ch);
                let p01 = at(img, x0 as isize, y0 as isize + 1, ch);
                let p11 = at(img, x0 as isize + 1, y0 as isize + 1, ch);
                let v =
                    (p00 * (1.0 - wx) + p10 * wx) * (1.0 - wy) + (p01 * (1.0 - wx) + p11 * wx) * wy;
                out.px_mut(x, y)[ch] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[inline]
fn cubic(t: f32) -> f32 {
    // OpenCV's INTER_CUBIC kernel, a = -0.75
    const A: f32 = -0.75;
    let t = t.abs();
    if t <= 1.0 {
        (A + 2.0) * t * t * t - (A + 3.0) * t * t + 1.0
    } else if t < 2.0 {
        A * t * t * t - 5.0 * A * t * t + 8.0 * A * t - 4.0 * A
    } else {
        0.0
    }
}

/// `cv2.warpPerspective(..., INTER_CUBIC, BORDER_REPLICATE)` from `dst` -> `src`
/// given the destination-to-source matrix (row major 3x3).
pub fn warp_perspective(img: &Img, inv: &[f32; 9], nw: usize, nh: usize) -> Img {
    let mut out = Img::new(nw, nh, img.c);
    for y in 0..nh {
        let dy = y as f32 + 0.5;
        for x in 0..nw {
            let dx = x as f32 + 0.5;
            let w = inv[6] * dx + inv[7] * dy + inv[8];
            if w.abs() < 1e-12 {
                continue;
            }
            let sx = (inv[0] * dx + inv[1] * dy + inv[2]) / w - 0.5;
            let sy = (inv[3] * dx + inv[4] * dy + inv[5]) / w - 0.5;
            let x0 = sx.floor();
            let y0 = sy.floor();
            let fx = sx - x0;
            let fy = sy - y0;
            let wx: [f32; 4] = [cubic(1.0 + fx), cubic(fx), cubic(1.0 - fx), cubic(2.0 - fx)];
            let wy: [f32; 4] = [cubic(1.0 + fy), cubic(fy), cubic(1.0 - fy), cubic(2.0 - fy)];
            let x0 = x0 as isize;
            let y0 = y0 as isize;
            for ch in 0..img.c {
                let mut acc = 0.0;
                for (j, &vy) in wy.iter().enumerate() {
                    let mut row = 0.0;
                    for (i, &vx) in wx.iter().enumerate() {
                        row += at(img, x0 - 1 + i as isize, y0 - 1 + j as isize, ch) * vx;
                    }
                    acc += row * vy;
                }
                out.px_mut(x, y)[ch] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// 3x3 homography mapping the four `src` points onto the four `dst` points.
pub fn homography(src: &Quad, dst: &Quad) -> Option<[f32; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (src[i][0] as f64, src[i][1] as f64);
        let (u, v) = (dst[i][0] as f64, dst[i][1] as f64);
        let r = 2 * i;
        a[r] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[r + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    // Gaussian elimination with partial pivoting on the 8x9 augmented matrix.
    for col in 0..8 {
        let mut piv = col;
        for r in col + 1..8 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let d = a[col][col];
        for k in col..9 {
            a[col][k] /= d;
        }
        for r in 0..8 {
            if r != col && a[r][col] != 0.0 {
                let f = a[r][col];
                for k in col..9 {
                    a[r][k] -= f * a[col][k];
                }
            }
        }
    }
    Some([
        a[0][8] as f32,
        a[1][8] as f32,
        a[2][8] as f32,
        a[3][8] as f32,
        a[4][8] as f32,
        a[5][8] as f32,
        a[6][8] as f32,
        a[7][8] as f32,
        1.0,
    ])
}

pub fn invert(m: &[f32; 9]) -> Option<[f32; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det.abs() < 1e-12 {
        return None;
    }
    let id = 1.0 / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ])
}

/// Four points -> top-left, top-right, bottom-right, bottom-left.
pub fn order_points(pts: &[Pt]) -> Quad {
    let mut by_x = pts.to_vec();
    by_x.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (mut l, mut r) = (by_x[..2].to_vec(), by_x[2..].to_vec());
    l.sort_by(|a, b| a[1].total_cmp(&b[1]));
    r.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [l[0], r[0], r[1], l[1]]
}

fn convex_hull(pts: &[Pt]) -> Vec<Pt> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
    if p.len() < 3 {
        return p;
    }
    let cross = |o: Pt, a: Pt, b: Pt| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut lo: Vec<Pt> = Vec::new();
    for &pt in &p {
        while lo.len() >= 2 && cross(lo[lo.len() - 2], lo[lo.len() - 1], pt) <= 0.0 {
            lo.pop();
        }
        lo.push(pt);
    }
    let mut up: Vec<Pt> = Vec::new();
    for &pt in p.iter().rev() {
        while up.len() >= 2 && cross(up[up.len() - 2], up[up.len() - 1], pt) <= 0.0 {
            up.pop();
        }
        up.push(pt);
    }
    lo.pop();
    up.pop();
    lo.extend(up);
    lo
}

/// `cv2.minAreaRect` + `boxPoints`: the smallest-area rotated rectangle around
/// `pts`, corners in `order_points` order, plus its (width, height).
pub fn min_area_rect(pts: &[Pt]) -> Option<(Quad, f32, f32)> {
    let hull = convex_hull(pts);
    if hull.len() < 2 {
        return None;
    }
    if hull.len() == 2 {
        let (a, b) = (hull[0], hull[1]);
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        return Some(([a, a, b, b], d, 0.0));
    }
    let mut best: Option<(f32, Quad, f32, f32)> = None;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let (mut ux, mut uy) = (b[0] - a[0], b[1] - a[1]);
        let n = (ux * ux + uy * uy).sqrt();
        if n < 1e-9 {
            continue;
        }
        ux /= n;
        uy /= n;
        let (vx, vy) = (-uy, ux);
        let (mut umin, mut umax) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in &hull {
            let pu = p[0] * ux + p[1] * uy;
            let pv = p[0] * vx + p[1] * vy;
            umin = umin.min(pu);
            umax = umax.max(pu);
            vmin = vmin.min(pv);
            vmax = vmax.max(pv);
        }
        let (w, h) = (umax - umin, vmax - vmin);
        let area = w * h;
        if best.map_or(true, |(ba, ..)| area < ba) {
            let corner = |u: f32, v: f32| [u * ux + v * vx, u * uy + v * vy];
            let q = [
                corner(umin, vmin),
                corner(umax, vmin),
                corner(umax, vmax),
                corner(umin, vmax),
            ];
            best = Some((area, order_points(&q), w, h));
        }
    }
    best.map(|(_, q, w, h)| (q, w, h))
}

pub fn quad_area(q: &Quad) -> f32 {
    let mut a = 0.0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        a += q[i][0] * q[j][1] - q[j][0] * q[i][1];
    }
    (a / 2.0).abs()
}

pub fn quad_perimeter(q: &Quad) -> f32 {
    (0..4)
        .map(|i| {
            let j = (i + 1) % 4;
            ((q[j][0] - q[i][0]).powi(2) + (q[j][1] - q[i][1]).powi(2)).sqrt()
        })
        .sum()
}

/// Grow an ordered rectangle by `d` on every side. For a rectangle, offsetting
/// its outline with round joins and taking the minimum-area rectangle again
/// gives exactly this (the joins lie inside the grown corners).
pub fn grow_quad(q: &Quad, d: f32) -> Quad {
    let unit = |a: Pt, b: Pt| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let n = (dx * dx + dy * dy).sqrt().max(1e-6);
        [dx / n, dy / n]
    };
    let u = unit(q[0], q[1]);
    let v = unit(q[0], q[3]);
    [
        [q[0][0] - d * u[0] - d * v[0], q[0][1] - d * u[1] - d * v[1]],
        [q[1][0] + d * u[0] - d * v[0], q[1][1] + d * u[1] - d * v[1]],
        [q[2][0] + d * u[0] + d * v[0], q[2][1] + d * u[1] + d * v[1]],
        [q[3][0] - d * u[0] + d * v[0], q[3][1] - d * u[1] + d * v[1]],
    ]
}

pub fn quad_w(q: &Quad) -> f32 {
    let d = |a: Pt, b: Pt| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    d(q[0], q[1]).max(d(q[2], q[3]))
}

pub fn quad_h(q: &Quad) -> f32 {
    let d = |a: Pt, b: Pt| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    d(q[0], q[3]).max(d(q[1], q[2]))
}

/// Counter-clockwise 90-degree turn (`np.rot90(img, 1)`).
pub fn rot90(img: &Img) -> Img {
    let mut out = Img::new(img.h, img.w, img.c);
    for y in 0..img.h {
        for x in 0..img.w {
            let nx = y;
            let ny = img.w - 1 - x;
            let src = img.px(x, y).to_vec();
            out.px_mut(nx, ny).copy_from_slice(&src);
        }
    }
    out
}

/// `cv2.copyMakeBorder` with a constant colour.
pub fn pad(img: &Img, top: usize, bottom: usize, left: usize, right: usize, value: [u8; 3]) -> Img {
    let mut out = Img::new(img.w + left + right, img.h + top + bottom, img.c);
    for y in 0..out.h {
        for x in 0..out.w {
            let p = if x < left || x >= left + img.w || y < top || y >= top + img.h {
                value
            } else {
                let s = img.px(x - left, y - top);
                [s[0], s[1], s[2]]
            };
            out.px_mut(x, y).copy_from_slice(&p[..img.c]);
        }
    }
    out
}

/// Median of a slice of floats (median of an even count: mean of the two middle
/// values, as `np.median` does).
pub fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// The grey-level `_flatten`: subtract each column's own background (median of
/// the crop's top and bottom margin rows, smoothed along the line) and turn
/// the difference into dark text on white.
pub fn flatten(g: &[u8], w: usize, h: usize) -> Vec<u8> {
    let k = (h / 6).max(2).min(h);
    let mut bg = vec![0f32; w];
    let mut col = Vec::with_capacity(2 * k);
    for x in 0..w {
        col.clear();
        for y in 0..k {
            col.push(g[y * w + x] as f32);
        }
        for y in h - k..h {
            col.push(g[y * w + x] as f32);
        }
        bg[x] = median(&mut col);
    }
    // cv2.medianBlur on three identical rows == a 1-D median of width `win`.
    let win = (h | 1).min(255).max(3);
    let half = win / 2;
    let mut smooth = vec![0f32; w];
    let mut win_buf = Vec::with_capacity(win);
    for x in 0..w {
        win_buf.clear();
        for i in 0..win {
            let xi = (x as isize + i as isize - half as isize).clamp(0, w as isize - 1) as usize;
            win_buf.push(bg[xi]);
        }
        smooth[x] = median(&mut win_buf);
    }
    let mut d = vec![0u8; w * h];
    let mut hist = [0u64; 256];
    for y in 0..h {
        for x in 0..w {
            let v = (g[y * w + x] as f32 - smooth[x]).abs();
            let b = v.round().clamp(0.0, 255.0) as u8;
            d[y * w + x] = b;
            hist[b as usize] += 1;
        }
    }
    let total: u64 = hist.iter().sum();
    let target = 0.98 * total as f64;
    let mut acc = 0u64;
    let mut hi = 255usize;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc as f64 >= target {
            hi = i;
            break;
        }
    }
    let hi = (hi as f32).max(24.0);
    d.iter()
        .map(|&v| (255.0 - (v as f32 * (255.0 / hi)).min(255.0)).round() as u8)
        .collect()
}

/// `cv2.getRotationMatrix2D(center, angle, 1.0)`: the 2x3 affine, as 3x3.
pub fn rotation_matrix2d(cx: f32, cy: f32, angle_deg: f32) -> [f32; 9] {
    let a = angle_deg.to_radians();
    let (sin, cos) = a.sin_cos();
    [
        cos,
        sin,
        (1.0 - cos) * cx - sin * cy,
        -sin,
        cos,
        sin * cx + (1.0 - cos) * cy,
        0.0,
        0.0,
        1.0,
    ]
}

pub fn mat_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum();
        }
    }
    out
}

pub fn apply(m: &[f32; 9], p: Pt) -> Pt {
    let w = m[6] * p[0] + m[7] * p[1] + m[8];
    [
        (m[0] * p[0] + m[1] * p[1] + m[2]) / w,
        (m[3] * p[0] + m[4] * p[1] + m[5]) / w,
    ]
}

/// 3x3 map from an image of `shape` to `np.rot90(image, k)` coordinates.
pub fn rot90_matrix(k: i32, h: usize, w: usize) -> [f32; 9] {
    match k {
        1 => [0.0, 1.0, 0.0, -1.0, 0.0, w as f32 - 1.0, 0.0, 0.0, 1.0],
        -1 => [0.0, -1.0, h as f32 - 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        _ => [
            -1.0,
            0.0,
            w as f32 - 1.0,
            0.0,
            -1.0,
            h as f32 - 1.0,
            0.0,
            0.0,
            1.0,
        ],
    }
}

/// `np.rot90(img, -1)`: clockwise.
pub fn rot90_cw(img: &Img) -> Img {
    let mut out = Img::new(img.h, img.w, img.c);
    for y in 0..img.h {
        for x in 0..img.w {
            let nx = img.h - 1 - y;
            let ny = x;
            let src = img.px(x, y).to_vec();
            out.px_mut(nx, ny).copy_from_slice(&src);
        }
    }
    out
}

pub fn rot90_k(img: &Img, k: i32) -> Img {
    match k {
        1 => rot90(img),
        -1 => rot90_cw(img),
        _ => flip180(img),
    }
}

/// `img[::-1, ::-1]`: a 180-degree turn.
pub fn flip180(img: &Img) -> Img {
    let mut out = Img::new(img.w, img.h, img.c);
    for y in 0..img.h {
        for x in 0..img.w {
            let src = img.px(img.w - 1 - x, img.h - 1 - y).to_vec();
            out.px_mut(x, y).copy_from_slice(&src);
        }
    }
    out
}

/// `cv2.warpAffine(..., INTER_CUBIC, BORDER_CONSTANT, borderValue=fill)` given
/// the destination-to-source matrix.
pub fn warp_affine_cubic(img: &Img, inv: &[f32; 9], nw: usize, nh: usize, fill: [u8; 3]) -> Img {
    let mut out = Img::new(nw, nh, img.c);
    for y in 0..nh {
        let dy = y as f32 + 0.5;
        for x in 0..nw {
            let dx = x as f32 + 0.5;
            let sx = inv[0] * dx + inv[1] * dy + inv[2] - 0.5;
            let sy = inv[3] * dx + inv[4] * dy + inv[5] - 0.5;
            let (x0, y0) = (sx.floor() as isize, sy.floor() as isize);
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            let wx: [f32; 4] = [cubic(1.0 + fx), cubic(fx), cubic(1.0 - fx), cubic(2.0 - fx)];
            let wy: [f32; 4] = [cubic(1.0 + fy), cubic(fy), cubic(1.0 - fy), cubic(2.0 - fy)];
            for ch in 0..img.c {
                let mut acc = 0.0;
                for (j, &vy) in wy.iter().enumerate() {
                    let yy = y0 - 1 + j as isize;
                    let mut row = 0.0;
                    for (i, &vx) in wx.iter().enumerate() {
                        let xx = x0 - 1 + i as isize;
                        let v = if xx < 0 || yy < 0 || xx >= img.w as isize || yy >= img.h as isize
                        {
                            fill[ch.min(2)] as f32
                        } else {
                            img.data[(yy as usize * img.w + xx as usize) * img.c + ch] as f32
                        };
                        row += v * vx;
                    }
                    acc += row * vy;
                }
                out.px_mut(x, y)[ch] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// `_deskew`: rotate so lines leaning by `angle` degrees run level, canvas
/// grown to fit, new area filled with the page's own border colour.
pub fn deskew(img: &Img, angle: f32) -> Option<(Img, [f32; 9])> {
    let (w, h) = (img.w as f32, img.h as f32);
    let mut m = rotation_matrix2d(w / 2.0, h / 2.0, angle);
    let c = m[0].abs();
    let s = m[1].abs();
    let nw = (h * s + w * c).round() as usize;
    let nh = (h * c + w * s).round() as usize;
    m[2] += nw as f32 / 2.0 - w / 2.0;
    m[5] += nh as f32 / 2.0 - h / 2.0;
    // border colour: the median of the page's own edge pixels
    let mut edge: Vec<[f32; 3]> = Vec::new();
    for x in 0..img.w {
        for y in [0, img.h - 1] {
            let p = img.px(x, y);
            edge.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        }
    }
    for y in 0..img.h {
        for x in [0, img.w - 1] {
            let p = img.px(x, y);
            edge.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        }
    }
    let mut fill = [0u8; 3];
    for ch in 0..3 {
        let mut v: Vec<f32> = edge.iter().map(|p| p[ch]).collect();
        fill[ch] = median(&mut v) as u8;
    }
    let inv = invert(&m)?;
    Some((warp_affine_cubic(img, &inv, nw, nh, fill), m))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Img {
        let mut img = Img::new(w, h, 3);
        for y in 0..h {
            for x in 0..w {
                let p = img.px_mut(x, y);
                p[0] = x as u8;
                p[1] = y as u8;
                p[2] = 7;
            }
        }
        img
    }

    #[test]
    fn rot90_matrix_maps_pixels_like_rot90() {
        let (w, h) = (5usize, 3usize);
        let src = ramp(w, h);
        for k in [-1, 1, 2] {
            let out = rot90_k(&src, k);
            let m = rot90_matrix(k, h, w);
            for y in 0..h {
                for x in 0..w {
                    let d = apply(&m, [x as f32, y as f32]);
                    let (nx, ny) = (d[0].round() as usize, d[1].round() as usize);
                    assert_eq!(out.px(nx, ny), src.px(x, y), "k={k} at ({x},{y})");
                }
            }
        }
    }

    #[test]
    fn two_quarter_turns_are_a_half_turn() {
        let src = ramp(5, 3);
        let twice = rot90_k(&rot90_k(&src, 1), 1);
        let half = flip180(&src);
        assert_eq!((twice.w, twice.h), (half.w, half.h));
        assert_eq!(twice.data, half.data);
    }

    #[test]
    fn deskew_by_zero_keeps_the_page() {
        let src = ramp(6, 4);
        let (out, m) = deskew(&src, 0.0).expect("invertible");
        assert_eq!((out.w, out.h), (src.w, src.h));
        assert_eq!(m, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(out.data, src.data);
    }
}
