# Corrected transcripts for the two test pages

Line-by-line transcripts of the book and exam pages that `MODEL_CARD.md` and
`REPORT.md` evaluate on, corrected by hand. They turn the evaluation from
"agreement with the reference" into accuracy against a fixed answer.

| sheet | lines | as read by the reference | corrected |
| :--- | :---: | :---: | :---: |
| `book.tsv` | 35 | 21 | 14 |
| `exam.tsv` | 43 | 35 | 8 |

## Columns

| column | meaning |
| :--- | :--- |
| `index` | line number in the reference detector's reading order |
| `box` | four points, JSON, page pixels — the reference detector's box |
| `ref` | OpenThai2.2 Python runtime text for the crop |
| `somtum` | somtum 1.1.0 text for the same crop |
| `tesseract` | Tesseract text, if the sheet was built with `--tesseract` (empty here, see below) |
| `corrected` | the verified transcript |
| `status` | `agree` (auto-filled), `ok` (reviewed, reference was right), `fixed` (changed) |

Every box is the reference's, so all engines are scored on identical crops:
these sheets measure recognition, not detection.

## Source and licence

The pages are the left halves of `parsing_book_08b.jpg` and
`parsing_exam_08b.jpg` from the Typhoon OCR example assets, which ship with
the Typhoon OCR 2 0.8B model (Apache-2.0). The originals are 2012×1400 and
2010×1400; the pages are the `(0, 0, width // 2, height)` crops, 1006×1400
and 1005×1400. The images are not committed — they are large and already sit
in the model folder — so a re-score needs them produced the same way:

```python
from PIL import Image
im = Image.open("parsing_book_08b.jpg")
im.crop((0, 0, im.width // 2, im.height)).save("book.png")
```

Both pages are printed Thai with Latin words, numbers and URLs; neither is
handwriting, which stays out of scope.

## How the sheets were built

`make_truth.py` reads the page with the reference runtime (line boxes and
text), reads the same crops with a somtum model, and fills `corrected` where
the two agree after normalisation. Lines that differ get a crop under
`--crops` and are stacked into one montage; each was then inspected and
typed out by hand.

The corrections are the errors the reference and somtum shared or swapped:
spaced digits (`1 27` → `127`, `809%TBSA` → `80%TBSA`), a formula line rebuilt
as `= (25x50)+(40x80)=4450 Kcal/day`, bullet glyphs read as text and dropped
(book line 13, exam lines 12/14/16/20), reversed brackets (`(1]` → `[1]` on
book lines 20, 22, 24, 27, 29, 31), URL punctuation and case
(`http:/www.rost.or.th.` → `http://www.rost.or.th.`,
`www.Ccne.or.th/...doC` → `www.ccne.or.th/...doc`), citation punctuation
(`2562,72(2):129` → `2562;72(2):129.`), and Thai spelling and vowel marks
(`ทีกำหนด` → `ที่กำหนด`, `ข้อสรูป` → `ข้อสรุป`).

## Caveats

- Only lines where the two engines disagree were reviewed; the 52 agreeing
  lines were taken as correct without a separate visual pass. A shared error
  would survive in the sheet, so CER against it is a slight understatement for
  every engine.
- The `tesseract` column is empty: the sheets were built without a
  `--tessdata-dir`, so Tesseract found no Thai model and returned nothing for
  every crop. Rebuild with `--tesseract` and the tessdata folder to fill it.
- 78 lines is a small set. Differences below roughly 0.005 CER are noise.
- The corrected text is one reading of each line; where the image was
  ambiguous the reference's reading was kept rather than guessed at.

## Re-scoring

Run it with the model folder's venv (onnxruntime, opencv), the same one
`parity.py` uses:

```bash
python crates/caelum-ocr/scripts/score_truth.py \
  crates/caelum-ocr/scripts/truth/book.tsv book.png \
  --model-dir /path/to/somtum --model-dir /path/to/older/somtum
```

`--model-dir` is repeatable and the reference recognizer is always scored
first. CER is corpus-level after NFC and the runtime's `canonical` pass with
whitespace removed, the same normalisation the benchmark uses.

## Results

| engine | book CER | book exact | exam CER | exam exact |
| :--- | :---: | :---: | :---: | :---: |
| OpenThai2.2 (reference) | **0.0169** | 0.571 | **0.0062** | 0.814 |
| somtum 1.1.0 | 0.0317 | 0.486 | 0.0137 | 0.651 |
| somtum 1.0.0 | 0.0486 | 0.343 | 0.0218 | 0.419 |

These are the first accuracy figures the project has. The reference is still
about 1.9× and 2.2× better than somtum 1.1.0, but it is not perfect itself:
against the corrected text it scores 0.0169 and 0.0062, where the
recognizer-only parity row in `MODEL_CARD.md` (0.0048) measured agreement
between two engines, not accuracy. 1.1.0 improves on 1.0.0 by about 35 % CER
on both pages, the same direction as the agreement-based tables.

The pipeline rows in `MODEL_CARD.md` and `REPORT.md` (0.0295 and 0.0224) stay
as released. They are agreement with the reference, so they are not
comparable line for line with this sheet; they remain the number for the
whole `caelum-ocr` path, detector and line filter included.
