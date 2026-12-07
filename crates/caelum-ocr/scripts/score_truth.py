#!/usr/bin/env python3
"""Score recognizers against a corrected-transcript sheet.

    python score_truth.py truth/book.tsv page.png \
        --model-dir /path/to/somtum --model-dir /path/to/old/somtum

Reads the sheet `make_truth.py` produced, crops every line with the sheet's
own boxes, and reports CER and exact match against the `corrected` column.
`--model-dir` is repeatable; the reference recognizer is always scored first.
Rows with an empty `corrected` cell are skipped (the sheet is not finished).

CER is corpus-level after NFC + the runtime's `canonical` pass, whitespace
removed — the same normalisation the benchmark uses.
"""
import argparse
import importlib.util
import json
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def norm(text: str, canonical) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", "", canonical(text))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("truth", type=Path, help="TSV from make_truth.py")
    ap.add_argument("page", type=Path, help="the page image the sheet describes")
    ap.add_argument("--model-dir", type=Path, action="append", default=[],
                    help="somtum model folder to score (repeatable)")
    ap.add_argument("--ref-dir", type=Path, default=None, help="OpenThai model folder")
    args = ap.parse_args()

    ev = load("eval_rec", HERE / "eval_rec.py")
    parity = ev.load_parity()
    ref_dir = args.ref_dir or ev.DEFAULT_MODEL
    sys.path.insert(0, str(ref_dir))
    from runtime.line_engine import crop_line
    from runtime.thai_norm import canonical

    img = cv2.imread(str(args.page))
    if img is None:
        raise SystemExit(f"cannot read {args.page}")

    rows = []
    for line in args.truth.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 7 or not parts[5].strip():
            continue
        rows.append((int(parts[0]), np.asarray(json.loads(parts[1]), np.float32), parts[5]))
    if not rows:
        raise SystemExit("no corrected rows in the sheet")

    engines = [("openthai2.2", ev.Rec(ref_dir))]
    for d in args.model_dir:
        engines.append((d.name or str(d), ev.Rec(d)))

    results = {name: [0, 0, 0] for name, _ in engines}  # edits, chars, exact
    for i, box, truth in rows:
        crop = crop_line(img, box, turn=0)
        want = norm(truth, canonical)
        for name, rec in engines:
            got = norm(rec.read(crop), canonical)
            e = parity.edit_distance(want, got)
            bucket = results[name]
            bucket[0] += e
            bucket[1] += len(want)
            bucket[2] += 1 if e == 0 else 0

    print(f"{args.truth}: {len(rows)} corrected lines")
    print(f"{'engine':<16}{'CER':>8}{'exact':>8}")
    for name, _ in engines:
        e, chars, exact = results[name]
        print(f"{name:<16}{(e / chars if chars else 0):>8.4f}{exact / len(rows):>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
