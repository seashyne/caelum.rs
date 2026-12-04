#!/usr/bin/env python3
"""Parity harness: the Python runtime against the Rust port on the same image.

    python crates/caelum-ocr/scripts/parity.py IMAGE [IMAGE...]

Set OCR_MODEL_DIR when the model folder is not at the default path.

Prints, per image, the character error rate of `caelum-ocr` against the Python
runtime's text (Rust as the hypothesis), the line counts, and the first lines
that differ. Needs the model folder's own dependencies (openvino/onnxruntime,
opencv, pyclipper) — run it with the project venv.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = Path(
    os.environ.get(
        "OCR_MODEL_DIR",
        Path.home() / "Projects" / "ai model" / "models" / "OpenThai2.2-OCR-Text-20261127",
    )
)
BIN = REPO / "target" / "release" / "caelum-ocr"

sys.path.insert(0, str(MODEL))
from runtime.line_engine import LineOCR  # noqa: E402


def cer(ref: str, hyp: str) -> float:
    ref = ref.replace("\n", "")
    hyp = hyp.replace("\n", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def main() -> int:
    if not BIN.exists():
        print(f"build the port first: cargo build -p caelum-ocr --release (missing {BIN})")
        return 2
    ocr = LineOCR(str(MODEL), threads=1)
    worst = 0.0
    for arg in sys.argv[1:]:
        path = Path(arg)
        ref = ocr.read(str(path))
        out = subprocess.run(
            [str(BIN), "read", str(path), "--model-dir", str(MODEL), "--json"],
            capture_output=True, text=True, check=True,
        )
        hyp = json.loads(out.stdout)
        e = cer(ref["text"], hyp["text"])
        worst = max(worst, e)
        print(f"\n== {path.name}: CER {e:.4f}  py_lines={len(ref['lines'])} rs_lines={len(hyp['lines'])}")
        print(f"   py det/rec {ref['timing']['det_ms']} / {ref['timing']['rec_ms']} ms"
              f"   rs det/rec {hyp['timing']['det_ms']:.0f} / {hyp['timing']['rec_ms']:.0f} ms")
        py_lines = [l["text"] for l in ref["lines"]]
        rs_lines = [l["text"] for l in hyp["lines"]]
        shown = 0
        for i, (a, b) in enumerate(zip(py_lines, rs_lines)):
            if a != b:
                print(f"   [{i}] py: {a[:70]}")
                print(f"   [{i}] rs: {b[:70]}")
                shown += 1
                if shown >= 6:
                    break
        if len(py_lines) != len(rs_lines):
            print(f"   line count differs by {len(rs_lines) - len(py_lines)}")
    print(f"\nworst CER {worst:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
