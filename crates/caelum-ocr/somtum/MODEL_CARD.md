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

> **Status: v1.1.1 (2026-12-07).** Second release; the weights are the v1.1.0
> ones, unchanged (`rec.onnx` sha256 `d001f316…`). Trained with blank margins
> inside the loss width and a corpus that carries Latin words and digits, it
> cuts the benchmark CER by 19 % against v1.0.0 and keeps every line of the two
> test pages. This release adds the first accuracy figures: against a
> hand-corrected transcript of those pages somtum reads at 0.0317 and 0.0137
> CER, where the reference scores 0.0169 and 0.0062.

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
| data | line crops + transcripts rendered from Thai Wikipedia (`pythainlp/thai-wiki-dataset-v3`), 23 Google Fonts Thai faces, filtered to the Thai block plus printable ASCII; 15 % of lines carry a spliced Latin word or number, 3 % are Latin/number-only |
| training lines | 58,800 |
| validation lines | 1,200 (2 %, held out; same mix as training) |
| charset size | 169 classes (167 characters + CTC blank + space) |
| augmentation | rotation ±1.5°, downscale 0.55–0.9×, Gaussian blur, uneven shading, sensor noise, jpeg ringing, brightness/contrast jitter (`--aug`), plus white or mid-grey margins up to 30 % per side inside the loss width |
| optimizer / schedule | AdamW, lr 1e-3, weight decay 1e-4, cosine annealing over the run |
| hardware | one NVIDIA T4 (Colab) |
| epochs | 20 (best at epoch 20, still improving) |

`--aug` is not optional: the runtime warps and resamples every line, and a
model trained on untouched crops degrades badly through the pipeline (a
40-line synthetic smoke run went from 0.2214 to 0.0110 CER with it). The
margins were the v1.1.0 change: v1.0.0 only ever saw tight crops and read a
crop's own slack as text. See `../train/README.md`.

## Evaluation

Character error rate (CER, lower is better), after NFC and the runtime's
`canonical` pass, whitespace removed. Pages are from the Typhoon OCR example
set: a printed book page (35 lines, 2,103 characters) and a dense exam sheet
(43 lines, 1,725 characters).

### Against a corrected transcript

Both pages have a hand-corrected transcript (`crates/caelum-ocr/scripts/truth/`
in the repository: 78 lines, 22 of them fixed). Every engine reads the
reference detector's own boxes, so this is accuracy, not agreement.

| engine | book CER | book exact | exam CER | exam exact |
| :--- | :---: | :---: | :---: | :---: |
| OpenThai2.2-OCR-Text (the reference) | **0.0169** | 57.1 % | **0.0062** | 81.4 % |
| somtum 1.1.1 | 0.0317 | 48.6 % | 0.0137 | 65.1 % |
| somtum 1.0.0 | 0.0486 | 34.3 % | 0.0218 | 41.9 % |

The reference is 1.9× and 2.2× better, and it is not perfect itself: against
the corrected text it scores 0.0169 and 0.0062. The 0.0048 in the table below
is a different thing — agreement between two engines, not accuracy.

### Whole pipeline, agreement with the reference

The pipeline rows run the whole `caelum-ocr` path, detector included, on whole
pages; the recognizer-only rows feed both models the reference's own line
crops. These rows measure agreement with the reference's text.

| evaluation | CER | notes |
| :--- | :---: | :--- |
| validation split | **0.0122** | 1,200 held-out lines, no augmentation |
| printed book page, whole pipeline | 0.0295 | 35/35 lines kept |
| dense exam sheet, whole pipeline | 0.0224 | 43/43 lines kept |
| printed book page, recognizer only | 0.0304 | same crops the reference reads |
| dense exam sheet, recognizer only | 0.0232 | same crops the reference reads |
| OpenThai2.2 against the port on those crops | 0.0048 | two engines on the same crops, for scale |

Handwriting is out of scope: 0.6112 CER on the example note page.

### Against other engines

The same 58 printed snippets from `openthaigpt/thai-ocr-evaluation` (CC BY-SA
4.0; 22 document, 12 Thai + Latin/digits, 24 photographed), each with a human
transcript — accuracy, like the table above. CER after NFC + `canonical`,
whitespace removed.

| engine | CER | exact match |
| :--- | :---: | :---: |
| OpenThai2.2-OCR-Text (the reference) | **0.0749** | 69.0 % |
| somtum 1.1.1 | 0.1916 | 46.6 % |
| somtum 1.0.0 | 0.2360 | 36.2 % |
| Tesseract 5, `tessdata_best` tha | 0.3058 | 31.0 % |

somtum 1.1.1 is 2.6× the reference's CER (1.5× on plain Thai documents, 3.2×
on lines mixing Thai with Latin or digits) and 1.6× better than Tesseract;
it cut the error by 19 % against v1.0.0, and the mixed-language category
by 19 % too. With the host folder's second recognizer (`rec2`) present it
scores 0.1878 (1.0.0: 0.2462). Full method and per-category numbers:
`REPORT.md`.

## Intended use

- Printed Thai and English documents: books, forms, reports, exam sheets.
- As the recognizer in `caelum-ocr`, or any runtime that honours the same
  `(N, 3, 48, W)` -> `(N, T, C)` contract **and stops decoding at the crop's
  own frames**.

## Limitations

- **Printed text only.** Handwriting, scene text and stylised display faces are
  out of scope.
- **Latin and digits inside Thai lines are still the weak spot**, though 1.1.1
  cut that category by 19 % (0.3987 CER against 0.4902 for v1.0.0). A Latin
  word can still pick up a Thai mark and a number can still be misread; lines
  that are Latin only read well.
- **Line level.** The caller must crop lines; the detector is not included.
- **No tables or Markdown.** This is the text recognizer, not the Markdown
  model.
- **Batch padding.** 1.1.1 is trained with blank margins, but a runtime should
  still decode only the frames the crop covers (`caelum-ocr` does since commit
  `affef21`); the Python reference runtime decodes the batch padding and can
  append characters at line ends.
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
