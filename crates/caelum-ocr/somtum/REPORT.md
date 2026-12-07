# somtum v1.1.1 — release report

Date: 2026-12-07 · Model: `somtum-1.1.1` (the v1.1.0 weights, unchanged:
15 MB `rec.onnx`, sha256 `d001f316…`, 167-character charset, 169 classes) ·
Licence: Apache-2.0

## Summary

somtum v1.1.0 retrained the recognizer with the two data changes the v1.0.0
report called for: blank margins inside the loss width, and Latin words and
digits in the corpus. On the 58-snippet benchmark the CER falls from 0.2360 to
0.1916 (−19 %) and exact matches rise from 36.2 % to 46.6 %; on the two
printed test pages it falls from 0.0758/0.0284 to 0.0295/0.0224, and both
pages now keep every line (35/35 and 43/43). The gap to OpenThai2.2 narrows
from 3.1x to 2.6x.

v1.1.1 is a documentation release: the same `rec.onnx`, with the first
accuracy figures. A hand-corrected transcript of both pages (78 lines, 22
fixed) now exists, and against it somtum reads the book page at 0.0317 CER
(48.6 % exact) and the exam at 0.0137 (65.1 %); the reference scores 0.0169
and 0.0062 on the same crops. The earlier page figures stay as they were
measured — they answer a different question.

## What changed

1. **Margins inside the loss width.** v1.0.0 only ever saw tight crops, so it
   read a crop's own slack as text — tails like `เพ์่0ห็่้่` that pushed
   confidence below `drop_below` and dropped 20–29 lines per page. `data.py`
   now pads 75 % of training samples with 0–30 % blank margin per side, white
   (a crop's slack after `flatten`) or mid-grey (the batch padding), inside the
   sample's own width, so CTC forces blanks there.
2. **Latin and digits in the corpus.** Thai Wikipedia is almost all Thai.
   `make_data.py --mix 0.15` splices a Latin word or number into 15 % of lines
   at a word space, and `--latin 0.03` replaces 3 % with Latin/number-only
   text. In the 60k manifest 33.3 % of lines carry Latin letters or digits
   (natural numbers included) and 3.0 % are Latin-only.
3. **Longer run.** 20 epochs, batch 32, lr 1e-3 cosine, one T4. Validation was
   still falling at the last epoch (0.012231 at epoch 20), and `best.pt` /
   `last.pt` were downloaded this time, so the run can be resumed.
4. **Corrected transcripts (v1.1.1).** `scripts/truth/book.tsv` and
   `exam.tsv`, built with `make_truth.py` and scored with `score_truth.py`.
   The weights did not change; the card and this report now quote accuracy
   next to agreement.

## What is in the package

| file | what |
| :--- | :--- |
| `rec.onnx` | the recognizer, `(N,3,48,W)` -> `(N,T,C)` probabilities |
| `rec_dict.txt` | 167 characters, one per line (blank at 0, space last) |
| `config.json` | `rec.height` 48, `rec.color` "flatten" |
| `MODEL_CARD.md`, `README.md`, `NOTICE`, `LICENSE` | card, install guide, attribution |
| `SHA256SUMS` | checksums of the files above |

Training artefacts (`best.pt`, `last.pt`, `args.json`, `metrics.json`) are in
`../train/runs/somtum-1.1.0/` (gitignored) and can resume the run.

## How it was measured

- **Reference:** the Python OpenThai2.2-OCR-Text runtime in the model folder.
  On the two pages CER is reported twice: against the reference's text
  (agreement) and against a hand-corrected transcript (accuracy), with the
  same boxes and crops in both.
- **Hypothesis:** `caelum-ocr` with somtum as `rec.onnx` (whole pipeline), and
  the somtum ONNX read directly on the reference's own line crops
  (recognizer-only, no detector or line filter).
- **Corrected transcript:** `crates/caelum-ocr/scripts/truth/{book,exam}.tsv`
  — 78 lines, 22 of them corrected by hand from the reference and somtum
  readings plus the crop image; see `scripts/truth/README.md` for provenance
  (the pages are the left halves of the Typhoon OCR example images,
  Apache-2.0) and `score_truth.py` for the scoring.
- **Pages:** the Typhoon OCR example set, left half of `parsing_book_08b.jpg`
  (35 lines, 2,103 characters) and `parsing_exam_08b.jpg` (43 lines, 1,725
  characters). Handwriting is out of scope and reported only for scale.
- **Harness:** `crates/caelum-ocr/scripts/eval_rec.py`, which reuses the CER
  helpers in `parity.py`; `scripts/score_truth.py` for the corrected sheet.
- **Benchmark:** the 58 printed snippets from `openthaigpt/thai-ocr-evaluation`
  (CC BY-SA 4.0; 22 `document`, 12 `document_enth`, 24 `real_document`), each
  with a human transcript. CER is corpus-level after NFC and the runtime's
  `canonical` pass, whitespace removed; exact match is the share of snippets
  with no edit. The benchmark folder is the package's shape — the host model
  folder's config (`drop_below` 0.8) but no `rec2`, which is how the v1.0.0
  numbers were measured. With `rec2` present, 1.1.1 scores 0.1878.

```bash
python crates/caelum-ocr/scripts/eval_rec.py \
  --model-dir crates/caelum-ocr/train/runs/somtum-1.1.0 \
  book.png exam.png
```

## Results

| measurement | v1.0.0 | v1.1.0 |
| :--- | :---: | :---: |
| book page, whole pipeline | 0.0758 (34/35 lines) | **0.0295** (35/35) |
| book page, paired CER | 0.0549 | **0.0295** |
| exam page, whole pipeline | 0.0284 (43/43) | **0.0224** (43/43) |
| exam page, paired CER | 0.0291 | **0.0232** |
| book page, recognizer only | 0.0469 | **0.0304** |
| exam page, recognizer only | 0.0327 | **0.0232** |
| validation split | 0.0127 | 0.0122 |

The validation figures are not comparable: v1.0.0 validated on Thai-only
lines, v1.1.0 on the mixed distribution it now trains on. The 0.0048 row
quoted in earlier releases is the port against the reference on the same
crops — agreement between two engines, not accuracy.

## Accuracy against the corrected transcript

The table above measures agreement with the reference. Against the corrected
transcript, with the reference detector's own boxes so every engine reads the
same crops:

| engine | book CER | book exact | exam CER | exam exact |
| :--- | :---: | :---: | :---: | :---: |
| OpenThai2.2-OCR-Text (the reference) | **0.0169** | 57.1 % | **0.0062** | 81.4 % |
| somtum 1.1.1 | 0.0317 | 48.6 % | 0.0137 | 65.1 % |
| somtum 1.0.0 | 0.0486 | 34.3 % | 0.0218 | 41.9 % |

Three things follow. The reference is 1.9x and 2.2x better on these pages —
a narrower gap than the 2.6x of the 58-snippet benchmark, because both pages
are clean printed text. The reference is not perfect: 0.0169 and 0.0062 is
its own error against truth, so earlier "OpenThai 0.0048" rows overstated it
by measuring agreement instead. And 1.1.1 improves on 1.0.0 by about 35 %
CER on both pages, the same direction and a similar size to the agreement
tables.

The 22 fixes are mostly spacing, punctuation and Thai spelling: spaced digits
(`1 27` → `127`, `809%TBSA` → `80%TBSA`), reversed brackets (`(1]` → `[1]`),
URL punctuation and case, and vowel marks (`ทีกำหนด` → `ที่กำหนด`,
`ข้อสรุป`). A bullet glyph read as text and a formula line rebuilt by hand
account for the rest. Every fixed line is one where the two engines disagreed;
the 52 lines where they agreed were taken as correct without a separate
visual pass, so a shared error would survive and both CERs above would be a
slight understatement.

## Comparison with other engines

Same 58 images and method as the v1.0.0 report.

| engine | CER | exact | document | document_enth | real_document |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenThai2.2-OCR-Text (2.02M, the reference) | **0.0749** | 69.0 % | 0.0678 | 0.1242 | 0.0564 |
| somtum 1.1.1 | 0.1916 | 46.6 % | 0.1003 | 0.3987 | 0.1992 |
| somtum 1.0.0 | 0.2360 | 36.2 % | 0.1409 | 0.4902 | 0.2218 |
| Tesseract 5, `tessdata_best` tha | 0.3058 | 31.0 % | 0.1816 | 0.5425 | 0.3421 |

somtum 1.1.1 is 2.6x the reference's CER overall and 1.6x better than
Tesseract. The gap is 1.5x on plain Thai documents, 3.2x on lines mixing Thai
with Latin or digits, and 3.5x on photographed documents. Every category
improved over v1.0.0: −29 % on documents, −19 % on mixed lines, −10 % on
photographed pages. Typhoon OCR V2 0.8B was not run (it needs vLLM on a GPU);
its ThaiOCRBench full-page accuracy is a different task and not comparable to
the snippet CER above.

**Line filter.** somtum inherits the host folder's `drop_below` 0.8. With the
filter, 1.1.1 scores 0.1916; without it, 0.1967 (v1.0.0: 0.2360 / 0.2487). The
filter helps the total and photographed pages (0.1992 against 0.2820 without)
but costs `document_enth` (0.3987 against 0.2745 without): mixed lines fall
below 0.8 confidence and are dropped, so the filtered row understates the
recognizer on that category.

## The padding defect

`Rec::ctc` decoded every frame the ONNX graph returned. A batch is padded to
the widest crop in its chunk with mid-grey, and those frames are not part of
the crop. OpenThai2.2 emits blanks there, so the port matched the Python
reference and the defect stayed invisible. v1.0.0 did not: it read the
padding, producing tails like `เพ์่0ห็่้่`, which pushed confidence below
`drop_below` and made the line filter discard 20–29 lines per page.

`affef21` stops the decode at the frame covering the crop's own width
(`ceil(width / stride)`). OpenThai parity is unchanged (book 0.006280, exam
0.004725, handwritten 0.290581) because the padding never carries a non-blank
frame for that model; `train.py`'s validation already decoded this way, which
is why the 0.0127 validation figure never exposed the problem.

v1.1.1 trains with blank margins, so the model itself is less prone to
reading slack, but the runtime must still stop at the crop's frames: batch
padding is not part of a crop, and the Python reference runtime still decodes
it.

## Known issues

- `document_enth` is still 3.2x the reference (0.3987 filtered, 0.2745
  unfiltered). Latin words can still pick up a Thai mark and numbers can still
  be misread.
- Trailing combining marks on crops with slack: the margins target this and
  no line in the corrected sheet needed that kind of fix, but two pages are
  not enough to call it solved.
- Handwriting: 0.6112 CER on the example note page (out of scope; v1.0.0
  scored 0.5391 and read fewer characters).
- The corrected transcript covers two clean printed pages. It is enough to
  separate accuracy from agreement, not enough to characterise a domain; the
  58-snippet benchmark remains the wider accuracy measure.

## What's next

1. **A domain mix** — forms, receipts, tables — where the current Wikipedia
   corpus has no layout bias.
2. **More data and a longer run**: validation was still falling at epoch 20.
3. **Revisit `drop_below`** for mixed-language documents, where the 0.8 filter
   costs lines.
4. **More corrected pages**, so the truth set covers photographed and
   mixed-language documents too.
