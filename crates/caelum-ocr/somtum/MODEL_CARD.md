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

> **Status: no release checkpoint yet.** The training code is in `../train/`;
> this card is the template the release run fills in. Every `—` below is a
> number the release must measure, not an estimate.

## What it is

- A compact CRNN: four convolution blocks, three dilated 1-D convolutions, a
  CTC head. No LSTM, because `tract` cannot resolve the batch size Torch bakes
  into an LSTM subgraph.
- Input `(N, 3, 48, W)` RGB, prepared the way the runtime prepares a line crop
  (`flatten` to grey text on white, resize to height 48, mean/std).
- Output `(N, T, C)` **probabilities**; class 0 is the CTC blank, space is the
  last class. The charset is `rec_dict.txt`, one character per line.
- Recognises one line at a time. It does not detect lines, order them, or
  produce tables/Markdown.

## Training

| item | value |
| :--- | :--- |
| data | line crops + transcripts, TSV manifest |
| training lines | — |
| validation lines | — |
| charset size | — |
| augmentation | rotation, downscale/upscale, Gaussian blur, uneven shading, sensor noise, jpeg ringing (`--aug`) |
| optimizer / schedule | — |
| hardware | — |
| epochs | — |

`--aug` is not optional: the runtime warps and resamples every line, and a
model trained on untouched crops degrades badly through the pipeline (a
40-line synthetic smoke run went from 0.2214 to 0.0110 CER with it). See
`../train/README.md`.

## Evaluation

Character error rate (CER, lower is better) against corrected transcripts.
The pipeline column runs the whole `caelum-ocr` path, detector included, on
whole pages; the validation column reads held-out line crops directly.

| evaluation | CER | notes |
| :--- | :---: | :--- |
| validation split | — | held-out lines, no augmentation |
| printed book page, whole pipeline | — | 35 lines, 1,994 reference characters |
| dense exam sheet, whole pipeline | — | 81 lines |
| two-column page, whole pipeline | — | 70 lines |

Do not quote the smoke-test numbers (0.0217 validation, 0.0110 pipeline on 40
synthetic lines) as release metrics: 40 lines cannot support a claim.

## Intended use

- Printed Thai and English documents: books, forms, reports, exam sheets.
- As the recognizer in `caelum-ocr`, or any runtime that honours the same
  `(N, 3, 48, W)` -> `(N, T, C)` contract.

## Limitations

- **Printed text only.** Handwriting, scene text and stylised display faces are
  out of scope (the base model reads handwriting at ~0.26 CER).
- **Line level.** The caller must crop lines; the detector is not included.
- **No tables or Markdown.** This is the text recognizer, not the Markdown
  model.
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
