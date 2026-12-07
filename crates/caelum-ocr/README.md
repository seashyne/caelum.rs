# caelum-ocr

OpenThai2.2-OCR-Text in pure Rust. No Python, no OpenCV, no ONNX Runtime: the
detector and the CTC recognizer run on [`tract`](https://github.com/sonos/tract)
and the image work (resize, perspective crop, grey, `flatten`, minimum-area
rectangles) is implemented here.

It is a port of `runtime/line_engine.py` from the model folder, and the Python
runtime stays the reference: `scripts/parity.py` runs both on the same image and
reports the character error rate of the port against it.

## Build and run

The model folder is not in this repository (the weights are ~15 MB of ONNX and
live outside it). Point `--model-dir` or `OCR_MODEL_DIR` at it.

```bash
# from the workspace root
cargo build -p caelum-ocr --release

# text to stdout, timings to stderr
./target/release/caelum-ocr read page.png \
  --model-dir "$OCR_MODEL_DIR"

# the Python runtime's shape: text, lines (boxes, confidences, words), dropped lines, timings
./target/release/caelum-ocr read page.png --model-dir "$OCR_MODEL_DIR" --json
```

The default model folder is `models/OpenThai2.2-OCR-Text-20261127` relative to
the working directory.

## Parity with the Python runtime

```bash
python crates/caelum-ocr/scripts/parity.py page.png other.png
```

It runs the Python runtime from the model folder itself, so use an interpreter
that has that runtime's dependencies (openvino/onnxruntime, opencv, pyclipper).

| page | lines (py / rs) | CER (rs vs py) |
| :--- | :---: | :---: |
| printed book page, single column | 35 / 35 | **0.006280** |
| same page, turned 90° clockwise | 35 / 35 | **0.006280** |
| same page, turned 90° counter-clockwise | 35 / 35 | **0.006280** |
| same page, upside down | 35 / 35 | **0.006280** |
| same page, skewed 3° | 35 / 35 | **0.007756** |
| same page, skewed -4° | 35 / 35 | **0.009695** |
| same page, skewed 1° (below `deskew_above`) | 35 / 35 | **0.003382** |
| same page, boxed copy (right half) | 33 / 32 | 0.019559 |
| two-column page (two copies side by side) | 70 / 70 | **0.007504** |
| figure: page and its boxed copy | 66 / 66 | 0.029272 |
| exam sheet, dense Thai | 81 / 81 | 0.038520 |
| handwritten note (out of model scope) | 11 / 12 | 0.264529 |

On the two-column page both runtimes read the left column to its end (35 lines)
before the right one, so the XY-cut agrees, not just the text.

The differences are two-sided: the port reads `80%TBSA` where Python reads
`809%TBSA`, and `http://` where Python reads `http:/`. Boxes are a pixel or two
apart because connected components stand in for OpenCV's contours, and that is
enough to change a close call on a dense page. The right-half row's 0.019559 is
39 edits over the 1,994-character reference, and the port returns 32 lines to
Python's 33.

### CER with lines paired

The same runs, pairing each Python line with the port's line that needs the
fewest character edits and leaving a line without a counterpart out, so a page
read one line short is not charged for the missing line itself. `py-only` /
`rs-only` count the lines left out; their characters are not in the paired
denominator.

| page | pairs | py-only / rs-only | paired CER |
| :--- | :---: | :---: | :---: |
| printed book page, single column | 35 | 0 / 0 | **0.006283** |
| same page, turned 90° clockwise | 35 | 0 / 0 | **0.006283** |
| same page, turned 90° counter-clockwise | 35 | 0 / 0 | **0.006283** |
| same page, upside down | 35 | 0 / 0 | **0.006283** |
| same page, skewed 3° | 35 | 0 / 0 | **0.007759** |
| same page, skewed -4° | 35 | 0 / 0 | **0.009699** |
| same page, skewed 1° (below `deskew_above`) | 35 | 0 / 0 | **0.003383** |
| same page, boxed copy (right half) | 32 | 1 / 0 | 0.017588 |
| two-column page (two copies side by side) | 70 | 0 / 0 | **0.007508** |
| figure: page and its boxed copy | 65 | 1 / 1 | 0.022636 |
| exam sheet, dense Thai | 80 | 1 / 1 | 0.027077 |
| handwritten note (out of model scope) | 10 | 1 / 2 | 0.146288 |

### Combined figures (stress test)

The model card's three-panel figures (input page, layout with boxes, rendered
markdown) repeat the same text two or three times and add captions, so they
test duplicated content rather than document accuracy. Both runtimes read the
panels in the same order; the paired CER is over the lines that correspond.

| figure | lines (py / rs) | pairs | py-only / rs-only | plain CER | paired CER |
| :--- | :---: | :---: | :---: | :---: | :---: |
| parsing_book_08b | 100 / 101 | 98 | 2 / 3 | 0.052258 | 0.027920 |
| parsing_exam_08b | 99 / 99 | 98 | 1 / 1 | 0.032520 | 0.033622 |
| handwritten_08b | 21 / 22 | 21 | 0 / 1 | 0.108747 | 0.071174 |

The exam figure is the one case where pairing raises the rate (0.033622
against 0.032520): the concatenated text lets a line boundary absorb a few
edits, while pairing keeps every edit inside its line.

### Scoring a different recognizer

`scripts/eval_rec.py` answers "what does a retrained `rec.onnx` read on real
pages?" without touching the reference. It runs the Python runtime in
`--ref-dir` for the reference text and `caelum-ocr` with `--model-dir` for the
hypothesis, then reads the reference's own line crops with both recognizers
directly, so the recognizer's own error is separate from the detector and the
line filter:

```bash
python crates/caelum-ocr/scripts/eval_rec.py --model-dir ../somtum page.png
```

The numbers are agreement with the reference model, not accuracy against a
corrected transcript; quote them as such. For the two test pages there is now
a corrected transcript — `scripts/truth/book.tsv` and `exam.tsv`, 78 lines
verified by hand — and `scripts/score_truth.py` scores any recognizer against
it on the reference's own boxes. See `scripts/truth/README.md`.


## Speed (CPU, single thread, this machine)

| page | Python (OpenVINO bf16) | caelum-ocr (tract f32) |
| :--- | :---: | :---: |
| book page, 1006x1400, 35 lines | 251 + 676 ms | 492 + 1651 ms |

The port is ~2x slower: tract has no bf16/AMX kernels, and OpenVINO compiles a
plan per shape. The detector's plan is cached per input size; the recognizer's
plan is built once and accepts any batch width.

## What is ported

- Detector: white 5% border, long side to `limit` (1280), 32-aligned resize,
  `/255` + mean/std in BGR, DB probability map, threshold from `det.yml`,
  connected components -> minimum-area rectangles, box score, unclip.
- Unclip without `pyclipper`: offsetting a rectangle's outline with round joins
  and taking its minimum-area rectangle again returns the rectangle grown by the
  offset distance, so the port grows the rectangle by
  `area * unclip / perimeter` per side.
- Line splitting (`split_gap`), the width-batched recognizer, `flatten` at the
  recognizer's height, greedy CTC with per-character positions.
- The line filter (`drop_below`, `min_chars`, the digit and Latin exceptions,
  `invalid_share`), `fix_scripts`, `decimal_comma`, `canonical` (NFC, mark
  order, sara am, legacy PUA glyphs).
- Orientation: `_sideways` turns a page lying on its side upright by whichever
  direction the longest lines read with more confidence; `_upside_down` tries
  180° only on a page whose median line confidence is below `flip_below`;
  `_deskew` rotates by the median line angle when it is at least
  `deskew_above`, grows the canvas to fit and fills the new area with the
  page's own border colour. Boxes are mapped back through every transform, and
  `text_angle` / `rotation` report what was done.
- `rec2` (loopless Thai faces): lines whose reading mixes Latin letters into
  Thai words are read again by the second recognizer and kept if they mix less.
- Floating-mark attachment (`_attach_marks`): a dropped box just above or below
  a kept line it overlaps is absorbed into that line, the line's box grows to
  reach the marks and is read again. When enough lines had marks attached the
  typeface floats its marks, so every other line grows by the median reach too.
  A re-read is kept only if it changes no digit and, unless the page floats its
  marks, no letter either; absorbed boxes are skipped like fragments.
- `judge9` (old-style ๙ read as ๕): for each ๕ in a line that still spells its
  own characters, a 48x80 grey window centred on the character is classified by
  `judge9.onnx`; at or above `threshold` the character becomes ๙. Only a ๕ can
  change, and the line's text is replaced only if nothing else did.
- Word boxes (`_words`, `_advance`): each line is cut into the tokens the
  recognizer spaced, with each token's box interpolated along the line quad and
  mapped back to the original image; a line without character positions is one
  word.
- `_fragments`: a box of at most 3 characters, under 35 % of the page's line
  height, touching a full-height line above or below is a piece of that line
  (a stacked mark or a tail detected on its own) and is skipped everywhere,
  so it never reaches the text or the dropped list.
- `dropped` reasons: every line the filter throws away is reported with its
  text, confidence, row, box and reason (`empty`, `low_confidence`,
  `too_short`, `invalid_thai`), so a caller can tell a page the model reads
  badly from one with a stamp or a signature. Fragments are skipped before the
  filter, so they appear in neither list.
- Reading order: the XY-cut column pass (`_blocks`, `_banded_columns`,
  `_next_to`), the prose test, the list guard (`_list_pair`, `_start_rep`), the
  numbered-across test, and rows by vertical overlap in the deskewed frame. The
  unrotated frame is tried as an alternative when it finds more blocks, as in
  Python. The tests use the raw readings, so recognition happens before the
  order is decided.

## Your own recognizer (somtum)

`train/` builds a replacement for `rec.onnx` from image + transcript pairs, so
the detector stays and the recognizer learns your domain. `train/somtum_colab.ipynb`
is the whole loop in Colab; `train/README.md` has the manual steps.
`somtum/MODEL_CARD.md` is the model card for a release, and
`somtum/package.sh` assembles the recognizer, charset, card, licence and
checksums into a versioned tarball.

The exported model keeps the runtime contract: input `(N, 3, 48, W)`, output
`(N, T, C)` probabilities, class 0 blank, space last, charset in `rec_dict.txt`.
A 40-line synthetic smoke run reaches CER 0.011 through the full pipeline
(training eval 0.0217); see `train/README.md` for why `--aug` is not optional.

## Not ported yet

These are the Python runtime's remaining quality stages; without them the port
can differ on pages that need them:

- dewarp, `paragraphs`, `thai_no_space`.

## CI

`caelum-ocr` is excluded from the workspace's aarch64 cross-check:
tract-linalg's ARM64 assembly needs an aarch64 cross toolchain in the image.
Everything else (`cargo test --workspace`, `cargo build --release`) covers it.

## Notes on tract

- `det.onnx` cannot be optimized with symbolic dimensions (its FPN `Resize` /
  `Concat` shapes are not provable), and its `value_info` entries block a
  concrete input fact. The detector is therefore loaded with
  `with_ignore_value_info(true)` and a fixed `[1, 3, H, W]` fact, one plan per
  page size (~80 ms to build, cached).
- `rec.onnx` and `judge9.onnx` run with symbolic dimensions, so one plan serves
  every batch and width.
