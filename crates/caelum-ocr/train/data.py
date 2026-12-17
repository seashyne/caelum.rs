"""Line images and their transcripts: the preprocessing `caelum-ocr` feeds the
recognizer (resize to height 48, `flatten`, three channels, /255 then
-0.5/0.5), plus the charset the model and `rec_dict.txt` share."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

HEIGHT = 48

# A batch is padded to one of these widths instead of its exact maximum. Every
# new tensor width makes oneDNN build and JIT a fresh set of primitives (~0.5 s
# on the Arc B580), and line widths vary enough that an exact-width batch would
# pay it almost every step; buckets are compiled once and then reused.
WIDTH_BUCKETS = (256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560)


def pad_width(w: int) -> int:
    for b in WIDTH_BUCKETS:
        if w <= b:
            return b
    return WIDTH_BUCKETS[-1]


def flatten(g: np.ndarray) -> np.ndarray:
    """Dark text on white from any line crop (the runtime's `_flatten`)."""
    h, w = g.shape
    k = max(2, h // 6)
    bg = np.median(np.concatenate([g[:k], g[-k:]], 0), axis=0).astype(np.uint8)
    win = max(3, min(h | 1, 255))
    bg = cv2.medianBlur(np.ascontiguousarray(np.repeat(bg[None, :], 3, 0)), win)[1]
    d = np.abs(g.astype(np.float32) - bg.astype(np.float32)[None, :])
    hist = np.cumsum(np.bincount(d.astype(np.uint8).ravel(), minlength=256))
    hi = max(float(np.searchsorted(hist, 0.98 * hist[-1])), 24.0)
    return (255 - np.clip(d * (255.0 / hi), 0, 255)).astype(np.uint8)


def damage(im: np.ndarray) -> np.ndarray:
    """Damage a crop the way the runtime's detector does: a perspective warp and
    two interpolations soften strokes, scans add noise and uneven light. The
    model has to survive that, so it sees it during training too."""
    h, w = im.shape[:2]
    if np.random.rand() < 0.5:  # slight rotation, as a skewed scan line
        ang = np.random.uniform(-1.5, 1.5)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        im = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    if np.random.rand() < 0.5:  # downscale/upscale, as a warp plus a resize
        f = np.random.uniform(0.55, 0.9)
        small = cv2.resize(im, (max(1, int(w * f)), max(1, int(h * f))),
                           interpolation=cv2.INTER_AREA)
        im = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.6:  # soften, the commonest killer of sharp-trained models
        k = np.random.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), np.random.uniform(0.4, 1.1))
    if np.random.rand() < 0.5:  # uneven light
        yy = np.linspace(-1, 1, h)[:, None, None]
        shade = 1.0 + yy * np.random.uniform(-0.12, 0.12)
        im = np.clip(im.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    if np.random.rand() < 0.4:  # sensor noise
        im = np.clip(im.astype(np.float32) + np.random.normal(0, np.random.uniform(2, 8), im.shape),
                     0, 255).astype(np.uint8)
    if np.random.rand() < 0.3:  # jpeg ringing
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.uniform(45, 85))])
        if ok:
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    alpha = np.random.uniform(0.85, 1.15)
    beta = np.random.uniform(-15, 15)
    return np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def margin(x: np.ndarray) -> np.ndarray:
    """Blank margin inside the sample, the way a detector crop has slack.

    Rendered lines were tight, so the model never met blank frames inside its
    own width and read them as text (tails like `เพ์่0ห็่้่` at inference).
    White 1.0 is a crop's own slack after `flatten`; 0.0 is the mid-grey a
    batch pads with, which the width rounding can still put inside the loss.
    """
    h, w = x.shape[1], x.shape[2]
    if np.random.rand() > 0.75:
        return x
    left = int(np.random.uniform(0, 0.3) * w)
    right = int(np.random.uniform(0, 0.3) * w)
    if left + right < 8:
        return x
    out = np.full((3, h, w + left + right), 1.0 if np.random.rand() < 0.6 else 0.0,
                  dtype=np.float32)
    out[:, :, left:left + w] = x
    return out


def prep(path: Path, augment: bool = False) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    if augment:
        im = damage(im)
    h, w = im.shape[:2]
    nw = max(1, int(math.ceil(HEIGHT * w / max(h, 1))))
    small = cv2.resize(im, (nw, HEIGHT), interpolation=cv2.INTER_LINEAR)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    flat = cv2.cvtColor(flatten(grey), cv2.COLOR_GRAY2BGR)
    x = flat.astype(np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)  # (3, 48, W)


class Charset:
    """Class 0 is the CTC blank, 1..D the dictionary characters, D+1 a space."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}
        self.space = len(chars) + 1

    @classmethod
    def from_texts(cls, texts: list[str]) -> "Charset":
        return cls(sorted({c for t in texts for c in t if c != " "}))

    @classmethod
    def load(cls, path: Path) -> "Charset":
        return cls([l for l in path.read_text(encoding="utf-8").splitlines() if l])

    @property
    def classes(self) -> int:
        return len(self.chars) + 2

    def encode(self, text: str) -> list[int]:
        out = []
        for c in text:
            if c == " ":
                out.append(self.space)
            elif c in self.index:
                out.append(self.index[c])
        return out

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == self.space:
                out.append(" ")
            elif 1 <= i <= len(self.chars):
                out.append(self.chars[i - 1])
        return "".join(out)

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.chars) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[tuple[Path, str]]:
    """TSV: image path (relative to the manifest) and its transcript."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        img, _, text = line.partition("\t")
        rows.append((path.parent / img, text))
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


class Lines(Dataset):
    def __init__(self, rows: list[tuple[Path, str]], charset: Charset, augment: bool = False):
        self.rows = rows
        self.charset = charset
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        path, text = self.rows[i]
        x = prep(path, self.augment)
        if self.augment:
            x = margin(x)
        return torch.from_numpy(x), self.charset.encode(text), text


def collate(batch, pad_to: int | None = None):
    xs, ys, texts = zip(*batch)
    w = max(x.shape[2] for x in xs)
    # pad_to gives every batch the same width. On the Arc B580 a new width
    # compiles a fresh set of oneDNN kernels while the previous ones run, and
    # that mix eventually wedges the GPU (UR_RESULT_ERROR_DEVICE_LOST); one
    # shape per run is stable. Without it, bucket to the next fixed width.
    w = max(pad_to, w) if pad_to else pad_width(w)
    out = torch.zeros(len(xs), 3, HEIGHT, w)
    for i, x in enumerate(xs):
        out[i, :, :, : x.shape[2]] = x
    widths = [x.shape[2] // 8 for x in xs]
    targets = torch.tensor([i for y in ys for i in y], dtype=torch.long)
    lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return out, targets, lengths, widths, texts
