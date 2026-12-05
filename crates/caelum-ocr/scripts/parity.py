#!/usr/bin/env python3
"""Parity harness: the Python runtime against the Rust port on the same image.

    python crates/caelum-ocr/scripts/parity.py IMAGE [IMAGE...]

Set OCR_MODEL_DIR when the model folder is not at the default path.

Prints, per image, the character error rate of `caelum-ocr` against the Python
runtime's text (Rust as the hypothesis), the same rate over paired lines (lines
without a counterpart are counted, not charged), the line counts, and the first
lines that differ. Needs the model folder's own dependencies (openvino/onnxruntime,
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


def edit_distance(ref: str, hyp: str) -> int:
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref = ref.replace("\n", "")
    hyp = hyp.replace("\n", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def paired_cer(py_lines: list[str], rs_lines: list[str]) -> tuple[float, int, int, int]:
    """CER over lines that have a counterpart, so a page read one line short
    does not count the missing line as deletions. Lines are paired by a
    banded alignment whose cost is the characters it would take to turn one
    line into the other, and a line with no counterpart is left unpaired.

    Returns (CER over the pairs, pairs, py-only lines, rs-only lines)."""
    n, m = len(py_lines), len(rs_lines)
    band = max(3, abs(n - m) + 2)
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(n + 1):
        for j in range(max(0, i - band), min(m, i + band) + 1):
            if i == 0 and j == 0:
                continue
            best = inf
            if i and j:
                best = dp[i - 1][j - 1] + edit_distance(py_lines[i - 1], rs_lines[j - 1])
            if i:
                best = min(best, dp[i - 1][j] + len(py_lines[i - 1]))
            if j:
                best = min(best, dp[i][j - 1] + len(rs_lines[j - 1]))
            dp[i][j] = best
    pairs = []
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + edit_distance(py_lines[i - 1], rs_lines[j - 1]):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + len(py_lines[i - 1]):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    edits = sum(edit_distance(py_lines[a], rs_lines[b]) for a, b in pairs)
    chars = sum(len(py_lines[a]) for a, _ in pairs)
    return (edits / chars if chars else 0.0), len(pairs), n - len(pairs), m - len(pairs)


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
        print(f"\n== {path.name}: CER {e:.6f}  py_lines={len(ref['lines'])} rs_lines={len(hyp['lines'])}")
        print(f"   py det/rec {ref['timing']['det_ms']} / {ref['timing']['rec_ms']} ms"
              f"   rs det/rec {hyp['timing']['det_ms']:.0f} / {hyp['timing']['rec_ms']:.0f} ms")
        py_lines = [l["text"] for l in ref["lines"]]
        rs_lines = [l["text"] for l in hyp["lines"]]
        pcer, npairs, py_only, rs_only = paired_cer(py_lines, rs_lines)
        print(f"   paired CER {pcer:.6f} over {npairs} lines"
              f" (py-only {py_only}, rs-only {rs_only})")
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
    print(f"\nworst CER {worst:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
