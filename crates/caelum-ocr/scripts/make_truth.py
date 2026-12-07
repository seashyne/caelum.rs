#!/usr/bin/env python3
"""Build a corrected-transcript sheet for one page.

    python make_truth.py page.png --out truth/book.tsv --crops /tmp/truth \
        --somtum /path/to/somtum-model

The Python OpenThai runtime supplies the line boxes and a first text; the same
crops are read with a somtum model. Lines where the two agree are filled in;
lines where they differ are left empty, get a crop under `--crops`, and are
stacked into one montage for review. Fill the `corrected` column by hand
(status: `ok` when the reference was right, `fixed` when changed, `unsure`
when the image could not settle it), then score with `score_truth.py`.

Columns: index, box (JSON), ref, somtum, tesseract (optional), corrected,
status. Boxes are the reference detector's four points, in page pixels.

Run it with the model folder's venv (`~/Projects/ai model/.venv`): it needs
onnxruntime, opencv and the runtime package.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
COLUMNS = ("index", "box", "ref", "somtum", "tesseract", "corrected", "status")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def norm(text: str, canonical) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", "", canonical(text))


def montage(crops: list[tuple[int, Path]], out: Path) -> None:
    """Stack review crops with their index in a left gutter."""
    if not crops:
        return
    images = [(i, Image.open(p).convert("RGB")) for i, p in crops]
    width = max(im.width for _, im in images) + 56
    height = sum(im.height + 8 for _, im in images) + 8
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = 8
    for i, im in images:
        draw.text((8, y + im.height // 2 - 6), f"{i:03d}", fill=(0, 0, 0))
        sheet.paste(im, (48, y))
        y += im.height + 8
    sheet.save(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("page", type=Path, help="page image")
    ap.add_argument("--out", type=Path, required=True, help="truth TSV to write")
    ap.add_argument("--crops", type=Path, required=True, help="folder for review crops")
    ap.add_argument("--somtum", type=Path, required=True, help="model folder with rec.onnx")
    ap.add_argument("--ref-dir", type=Path, default=None, help="OpenThai model folder")
    ap.add_argument("--tesseract", action="store_true", help="add a Tesseract column")
    args = ap.parse_args()

    ev = load("eval_rec", HERE / "eval_rec.py")
    parity = ev.load_parity()
    ref_dir = args.ref_dir or ev.DEFAULT_MODEL
    sys.path.insert(0, str(ref_dir))
    from runtime.line_engine import LineOCR, crop_line
    from runtime.thai_norm import canonical

    img = cv2.imread(str(args.page))
    if img is None:
        raise SystemExit(f"cannot read {args.page}")
    page = LineOCR(str(ref_dir), threads=1).read(str(args.page))
    rec = ev.Rec(args.somtum)

    args.crops.mkdir(parents=True, exist_ok=True)
    stem = args.page.stem
    rows, review = [], []
    for i, line in enumerate(page["lines"]):
        box = np.asarray(line["box"], np.float32)
        crop = crop_line(img, box, turn=0)
        ref = line["text"]
        som = rec.read(crop)
        tess = ""
        if args.tesseract:
            path = args.crops / f"{stem}-{i:03d}.png"
            cv2.imwrite(str(path), crop)
            out = subprocess.run(
                ["tesseract", str(path), "stdout", "--psm", "7", "-l", "tha"],
                capture_output=True, text=True,
            )
            tess = out.stdout.strip()
        agree = norm(ref, canonical) == norm(som, canonical)
        if not agree:
            review.append(i)
            cv2.imwrite(str(args.crops / f"{stem}-{i:03d}.png"), crop)
        rows.append([
            str(i),
            json.dumps(np.round(box, 1).tolist()),
            ref.replace("\t", " "),
            som.replace("\t", " "),
            tess.replace("\t", " "),
            ref.replace("\t", " ") if agree else "",
            "agree" if agree else "review",
        ])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")

    if review:
        montage([(i, args.crops / f"{stem}-{i:03d}.png") for i in review],
                args.crops / f"{stem}-review.png")
    print(f"{args.out}: {len(rows)} lines, {len(rows) - len(review)} agree, "
          f"{len(review)} review")
    if review:
        print(f"crops: {args.crops / (stem + '-*.png')}")
        print(f"montage: {args.crops / (stem + '-review.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
