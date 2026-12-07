---
license: apache-2.0
language:
- th
- en
tags:
- ocr
- thai
- onnx
- text-recognition
pipeline_tag: image-to-text
---

# somtum

**A line recognizer for printed Thai and English, trained from scratch for
[`caelum-ocr`](../README.md).** It replaces the `rec.onnx` half of
OpenThai2.2-OCR-Text: the detector still finds the lines, somtum reads them.

Built by **SEASHYNE** — [github.com/seashyne](https://github.com/seashyne) ·
[caelum.rs](https://github.com/seashyne/caelum.rs)

> **Status: v1.0.0 (2026-12-06).** First release. It reads printed Thai well
> and English/digits less well; the numbers below are agreement with the
> OpenThai2.2 reference, not accuracy against corrected transcripts. Treat it
> as a working recognizer, not as a replacement that matches the reference.

## What it is

- A compact CRNN (~3 M parameters): four convolution blocks, three dilated 1-D
  convolutions, a CTC head. No LSTM, because `tract` cannot resolve the batch
  size Torch bakes into an LSTM subgraph.
- Input `(N, 3, 48, W)` RGB, prepared the way the runtime prepares a line crop
  (`flatten` to grey text on white, resize to height 48, mean/std).
- Output `(N, T, C)` **probabilities**; class 0 is the CTC blank, space is the
  last class. The charset is `rec_dict.txt`, one character per line.
- Recognises one line at a time. It does not detect lines, order them, or
  produce tables/Markdown.

## Training

| item | value |
| :--- | :--- |
| data | line crops + transcripts rendered from Thai Wikipedia (`pythainlp/thai-wiki-dataset-v3`), 23 Google Fonts Thai faces, filtered to the Thai block plus printable ASCII |
| training lines | 58,800 |
| validation lines | 1,200 (5 %, held out) |
| charset size | 168 classes (166 characters + CTC blank + space) |
| augmentation | rotation ±1.5°, downscale 0.55–0.9×, Gaussian blur, uneven shading, sensor noise, jpeg ringing, brightness/contrast jitter (`--aug`) |
| optimizer / schedule | AdamW, lr 3e-4, weight decay 1e-4, cosine annealing over the run |
| hardware | one NVIDIA L4 (Colab) |
| epochs | 6 (best at epoch 6, still improving) |

`--aug` is not optional: the runtime warps and resamples every line, and a
model trained on untouched crops degrades badly through the pipeline (a
40-line synthetic smoke run went from 0.2214 to 0.0110 CER with it). See
`../train/README.md`.

## Evaluation

Character error rate (CER, lower is better). The pipeline rows run the whole
`caelum-ocr` path, detector included, on whole pages; the recognizer-only rows
feed both models the reference's own line crops. Pages are from the Typhoon OCR
example set (a printed book page and a dense exam sheet).

| evaluation | CER | notes |
| :--- | :---: | :--- |
| validation split | **0.0127** | 1,200 held-out lines, no augmentation |
| printed book page, whole pipeline | 0.0758 | 35 lines, 2,103 reference characters, 34/35 lines kept |
| dense exam sheet, whole pipeline | 0.0284 | 43 lines, 1,725 reference characters, 43/43 lines kept |
| printed book page, recognizer only | 0.0469 | same crops the reference reads |
| dense exam sheet, recognizer only | 0.0327 | same crops the reference reads |
| OpenThai2.2 on those crops | 0.0048 | the reference, for scale |

**What these numbers are.** There is no corrected transcript for those pages,
so the reference text is the Python OpenThai2.2 runtime's own output: the
table measures agreement with the reference, not accuracy against truth. The
reference is not perfect either, so these are relative figures. They do not
replace scoring against corrected transcripts, which the next release should
add. Handwriting is out of scope: 0.5391 on the example note page.

### Against other engines

The same 58 printed snippets from `openthaigpt/thai-ocr-evaluation` (CC BY-SA
4.0; 22 document, 12 Thai + Latin/digits, 24 photographed), each with a human
transcript. CER after NFC + `canonical`, whitespace removed.

| engine | CER | exact match |
| :--- | :---: | :---: |
| OpenThai2.2-OCR-Text (the reference) | **0.0749** | 69.0 % |
| somtum 1.0.0 | 0.2360 | 36.2 % |
| Tesseract 5, `tessdata_best` tha | 0.3058 | 31.0 % |

somtum reads plain Thai documents 2.1x worse than the reference and 1.3x
better than Tesseract; the gap is largest on lines mixing Thai with Latin or
digits. Full method and per-category numbers: `REPORT.md`.

## Intended use

- Printed Thai and English documents: books, forms, reports, exam sheets.
- As the recognizer in `caelum-ocr`, or any runtime that honours the same
  `(N, 3, 48, W)` -> `(N, T, C)` contract **and stops decoding at the crop's
  own frames**.

## Limitations

- **Printed text only.** Handwriting, scene text and stylised display faces are
  out of scope.
- **Latin and digits inside Thai lines are the weak spot.** A Latin word can
  pick up a Thai mark (`emergency` -> `emergūency`) and a number can be
  misread (`13` -> `ป0`); lines that are Latin only read well.
- **Line level.** The caller must crop lines; the detector is not included.
- **No tables or Markdown.** This is the text recognizer, not the Markdown
  model.
- **Batch padding.** The model emits text over the mid-grey padding a runtime
  adds when batching crops of different widths. A runtime must decode only the
  frames the crop covers (`caelum-ocr` does since commit `affef21`); the
  original Python runtime decodes the padding and will show garbage at line
  ends with this model.
- Thai mark order, sara am and legacy glyphs are normalised by the runtime's
  `canonical` pass, not by the model.
- Quality on a domain depends on that domain being in the training data;
  receipts, old letterpress books and legal forms each need their own lines.

## How to use

Drop the two files into an existing OpenThai2.2-OCR-Text model folder and run
`caelum-ocr` as usual:

```bash
cp rec.onnx      "$OCR_MODEL_DIR/rec.onnx"
cp rec_dict.txt  "$OCR_MODEL_DIR/rec_dict.txt"
./target/release/caelum-ocr read page.png --model-dir "$OCR_MODEL_DIR"
```

Keep `rec.height` at 48 and `rec.color` at `flatten` in the folder's
`config.json` (the shipped `config.json` in this package does that). The
detector (`det.onnx`, `det.yml`) and the rest of the runtime stay as they are;
this package does not include them.

## License and attribution

Apache-2.0. The character list is derived from `th_PP-OCRv5_mobile_rec`
(PaddlePaddle Authors, Apache-2.0); see `NOTICE`. When used with
OpenThai2.2-OCR-Text, that model's NOTICE also applies to its files.

## Citation

```bibtex
@software{somtum,
  title  = {somtum: a Thai/English line recognizer for caelum-ocr},
  author = {SEASHYNE},
  year   = {2026},
  url    = {https://github.com/seashyne/caelum.rs}
}
```
