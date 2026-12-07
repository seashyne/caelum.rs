# somtum v1.0.0 — release report

Date: 2026-12-06 · Model: `somtum-1.0.0` (15.2 MB `rec.onnx`, 166-character
charset, 168 classes) · Licence: Apache-2.0

## Summary

somtum v1.0.0 is the first release of the from-scratch line recognizer for
`caelum-ocr`. It reads printed Thai well (validation CER 0.0127) and real
printed pages at 0.028–0.076 CER against the OpenThai2.2 reference. English
and digits inside Thai lines are its weak spot, and the numbers are agreement
with the reference, not accuracy against corrected transcripts — the release
is usable, not equivalent to the reference model.

The evaluation also found a real defect in the port: `ctc()` decoded the
mid-grey batch padding, which cost the model 0.42/0.50 CER and dropped most
lines before the fix. It is fixed in `affef21`; the OpenThai parity table is
unchanged.

## What is in the package

| file | what |
| :--- | :--- |
| `rec.onnx` | the recognizer, `(N,3,48,W)` -> `(N,T,C)` probabilities |
| `rec_dict.txt` | 166 characters, one per line (blank at 0, space last) |
| `config.json` | `rec.height` 48, `rec.color` "flatten" |
| `MODEL_CARD.md`, `README.md`, `NOTICE`, `LICENSE` | card, install guide, attribution |
| `SHA256SUMS` | checksums of the files above |

Training artefacts (`best.pt`, `last.pt`, `args.json`) were not downloaded from
the Colab VM and no longer exist locally, so this release cannot be resumed
from a checkpoint; a v2 run starts from the data.

## How it was measured

- **Reference:** the Python OpenThai2.2-OCR-Text runtime in the model folder.
  There is no corrected transcript for the test pages, so CER is measured
  against the reference's text — a relative figure, not accuracy.
- **Hypothesis:** `caelum-ocr` with somtum as `rec.onnx` (whole pipeline), and
  the somtum ONNX read directly on the reference's own line crops
  (recognizer-only, no detector or line filter).
- **Pages:** the Typhoon OCR example set, left half of `parsing_book_08b.jpg`
  (35 lines, 2,103 characters) and `parsing_exam_08b.jpg` (43 lines, 1,725
  characters). Handwriting is out of scope and reported only for scale.
- **Harness:** `crates/caelum-ocr/scripts/eval_rec.py`, which reuses the CER
  helpers in `parity.py`.

```bash
python crates/caelum-ocr/scripts/eval_rec.py \
  --model-dir crates/caelum-ocr/train/runs/somtum-60k-v2 \
  book.png exam.png
```

## Results

| measurement | before `affef21` | after `affef21` |
| :--- | :---: | :---: |
| book page, whole pipeline | 0.4179 (15/35 lines) | **0.0758** (34/35) |
| book page, paired CER | 0.1111 | **0.0549** |
| exam page, whole pipeline | 0.5015 (14/43 lines) | **0.0284** (43/43) |
| exam page, paired CER | 0.1651 | **0.0291** |

Recognizer-only on the reference's crops: book 0.0469, exam 0.0327 (OpenThai
on the same crops 0.0048). Validation split: 0.0127 over 1,200 held-out
rendered lines, no augmentation, best epoch 6.

## Comparison with other engines

Same 58 images from `openthaigpt/thai-ocr-evaluation` (CC BY-SA 4.0), the
printed subsets: 22 `document`, 12 `document_enth` (Thai + Latin/digits) and
24 `real_document` snippets, each with a human transcript. CER is corpus-level
after NFC and the runtime's `canonical` pass, whitespace removed; exact match
is the share of snippets with no edit at all.

| engine | CER | exact | document | document_enth | real_document |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenThai2.2-OCR-Text (2.02M, the reference) | **0.0749** | 69.0 % | 0.0678 | 0.1242 | 0.0564 |
| somtum 1.0.0 | 0.2360 | 36.2 % | 0.1409 | 0.4902 | 0.2218 |
| Tesseract 5, `tessdata_best` tha | 0.3058 | 31.0 % | 0.1816 | 0.5425 | 0.3421 |

somtum is 3.1x the reference's CER overall and 1.3x better than Tesseract. The
gap to the reference is 2.1x on plain Thai documents and 1.5x on photographed
documents, but 3.9x on `document_enth`: mixed Thai/Latin/digit lines are the
weak spot the limitations section already names. Typhoon OCR V2 0.8B was not
run here (it needs vLLM on a GPU); on ThaiOCRBench full pages its card reports
86.1 % character accuracy against 83.8 % for OpenThai2.2, a different page-level
task and not comparable to the snippet CER above.

Method: every engine runs its shipping configuration on the same files.
somtum inherits the host model folder's line filter (`drop_below` 0.8), so the
row is the product's behaviour, not the bare recognizer. Disabling the filter
gives 0.2487 CER with no empty outputs instead of 10 — the filter improves the
score, it does not hide errors.

## The padding defect

`Rec::ctc` decoded every frame the ONNX graph returned. A batch is padded to
the widest crop in its chunk with mid-grey, and those frames are not part of
the crop. OpenThai2.2 emits blanks there, so the port matched the Python
reference and the defect stayed invisible. somtum does not: it reads the
padding, producing tails like `เพ์่0ห็่้่`, which pushed confidence below
`drop_below` and made the line filter discard 20–29 lines per page.

`affef21` stops the decode at the frame covering the crop's own width
(`ceil(width / stride)`). OpenThai parity is unchanged (book 0.006280, exam
0.004725, handwritten 0.290581) because the padding never carries a non-blank
frame for that model; `train.py`'s validation already decoded this way, which
is why the 0.0127 validation figure never exposed the problem.

**Consequence for other runtimes:** the Python reference runtime still decodes
the padding. somtum dropped into that runtime will show garbage at line ends;
use `caelum-ocr` at `affef21` or later, or a runtime that limits the decode.

## Known issues

- Latin words and numbers inside Thai lines: `emergency` can pick up a Thai
  mark, `13` can read as `ป0`. Latin-only lines are fine.
- Trailing combining marks on crops with slack at the end of the line.
- Handwriting: 0.5391 CER on the example note page (out of scope).
- One exam line is still dropped on the book page (`invalid_thai`, a Thai mark
  inside an English word).

## What v2 needs

1. **Margins inside the loss width.** Pad rendered crops with white or
   mid-grey margins before training so the model learns to emit blanks there,
   instead of only meeting margins at inference.
2. **English and number text in the corpus.** The current corpus is Thai
   Wikipedia; mixed Thai/Latin lines and digit-heavy lines are rare.
3. **Longer run.** Validation was still falling at epoch 6 and the checkpoint
   was not kept; a 20+ epoch run with `last.pt` downloaded.
4. **Corrected transcripts** for the evaluation pages, so the card can quote
   accuracy instead of agreement with the reference.
