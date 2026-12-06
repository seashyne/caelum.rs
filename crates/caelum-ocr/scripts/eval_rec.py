#!/usr/bin/env python3
"""Score a recognizer against the Python runtime on whole pages.

    python crates/caelum-ocr/scripts/eval_rec.py --model-dir /path/to/somtum page.png

The Python runtime in `--ref-dir` (OpenThai by default) supplies the reference
text; `caelum-ocr` with `--model-dir` is the hypothesis. Both are run over the
same page, so the report is agreement with the reference, not accuracy against
a corrected transcript. The recognizer-only row reads the reference's own line
crops with both models, which separates the recognizer from the detector and
the line filter.

Set OCR_MODEL_DIR or pass --ref-dir/--model-dir; run it with an interpreter
that has the model folder's dependencies (onnxruntime/openvino, opencv,
pyclipper), the same venv `parity.py` uses.
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = Path(
    os.environ.get(
        "OCR_MODEL_DIR",
        Path.home() / "Projects" / "ai model" / "models" / "OpenThai2.2-OCR-Text-20261127",
    )
)
BIN = REPO / "target" / "release" / "caelum-ocr"
HEIGHT = 48


def load_parity():
    """The CER helpers live in parity.py; import that file, not a copy."""
    spec = importlib.util.spec_from_file_location("parity", Path(__file__).with_name("parity.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flatten(g: np.ndarray) -> np.ndarray:
    """The runtime's `_flatten`: dark text on white, whatever the crop looks like."""
    h, w = g.shape
    k = max(2, h // 6)
    bg = np.median(np.concatenate([g[:k], g[-k:]], 0), axis=0).astype(np.uint8)
    win = max(3, min(h | 1, 255))
    bg = cv2.medianBlur(np.ascontiguousarray(np.repeat(bg[None, :], 3, 0)), win)[1]
    d = np.abs(g.astype(np.float32) - bg.astype(np.float32)[None, :])
    hist = np.cumsum(np.bincount(d.astype(np.uint8).ravel(), minlength=256))
    hi = max(float(np.searchsorted(hist, 0.98 * hist[-1])), 24.0)
    return (255 - np.clip(d * (255.0 / hi), 0, 255)).astype(np.uint8)


def prep(im: np.ndarray) -> np.ndarray:
    """One crop in the recognizer's input shape, the way data.py and rec.rs do it."""
    h, w = im.shape[:2]
    nw = max(1, int(math.ceil(HEIGHT * w / max(h, 1))))
    small = cv2.resize(im, (nw, HEIGHT), interpolation=cv2.INTER_LINEAR)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    flat = cv2.cvtColor(flatten(grey), cv2.COLOR_GRAY2BGR)
    x = flat.astype(np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]


class Rec:
    """A recognizer read straight from its ONNX file, no detector or filter."""

    def __init__(self, model_dir: Path):
        self.sess = ort.InferenceSession(str(model_dir / "rec.onnx"), providers=["CPUExecutionProvider"])
        text = (model_dir / "rec_dict.txt").read_text(encoding="utf-8")
        self.chars = [""] + [line for line in text.split("\n") if line] + [" "]

    def read(self, crop: np.ndarray) -> str:
        x = prep(crop)
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        ids = out.argmax(-1)
        # Only the frames the crop covers: the batch padding is not the line.
        keep = min(ids.shape[0], x.shape[3] // 8)
        chars = []
        prev = -1
        for i in ids[:keep]:
            i = int(i)
            if i != prev and i != 0:
                chars.append(self.chars[i] if i < len(self.chars) else "")
            prev = i
        return "".join(chars)


def rust_read(page: Path, model_dir: Path, binary: Path) -> dict:
    out = subprocess.run(
        [str(binary), "read", str(page), "--model-dir", str(model_dir), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def report(parity, name: str, ref: dict, hyp: dict) -> None:
    e = parity.cer(ref["text"], hyp["text"])
    ref_lines = [line["text"] for line in ref["lines"]]
    hyp_lines = [line["text"] for line in hyp["lines"]]
    pcer, pairs, py_only, rs_only = parity.paired_cer(ref_lines, hyp_lines)
    print(
        f"  {name:<18} CER {e:.4f}  paired {pcer:.4f} over {pairs}"
        f" (py-only {py_only}, rs-only {rs_only})  lines {len(ref_lines)}/{len(hyp_lines)}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="+", type=Path, help="page images to score")
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_MODEL, help="model folder the Python runtime reads")
    ap.add_argument("--model-dir", type=Path, help="model folder caelum-ocr reads (default: --ref-dir)")
    ap.add_argument("--binary", type=Path, default=BIN, help="caelum-ocr binary")
    args = ap.parse_args()
    if not args.binary.exists():
        print(f"build the port first: cargo build -p caelum-ocr --release (missing {args.binary})")
        return 2
    hyp_dir = args.model_dir or args.ref_dir

    sys.path.insert(0, str(args.ref_dir))
    from runtime.line_engine import LineOCR, crop_line  # noqa: E402
    from runtime.thai_norm import canonical  # noqa: E402

    parity = load_parity()
    ocr = LineOCR(str(args.ref_dir), threads=1)
    ref_rec, hyp_rec = Rec(args.ref_dir), Rec(hyp_dir)
    same = hyp_dir.resolve() == args.ref_dir.resolve()

    for page in args.images:
        img = cv2.imread(str(page))
        if img is None:
            print(f"\n== {page}: cannot read the image")
            continue
        ref = ocr.read(str(page))
        print(f"\n== {page.name}: ref {len(ref['lines'])} lines, {len(ref['text'])} chars")
        if not same:
            report(parity, "reference port", ref, rust_read(page, args.ref_dir, args.binary))
        report(parity, "hypothesis", ref, rust_read(page, hyp_dir, args.binary))

        edits_ref = edits_hyp = chars = 0
        for line in ref["lines"]:
            crop = crop_line(img, np.asarray(line["box"], np.float32), turn=0)
            truth = canonical(line["text"])
            chars += len(truth)
            edits_ref += parity.edit_distance(truth, canonical(ref_rec.read(crop)))
            edits_hyp += parity.edit_distance(truth, canonical(hyp_rec.read(crop)))
        if chars:
            print(f"  {'recognizer-only':<18} ref {edits_ref / chars:.4f}  hyp {edits_hyp / chars:.4f}  over {len(ref['lines'])} crops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
