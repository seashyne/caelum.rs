# Train your own line recognizer

This folder trains the recognizer half of `caelum-ocr` on your own image +
transcript pairs. The detector stays as it is: the trained model replaces
`rec.onnx` and the runtime reads it through the same interface (input
`(N, 3, 48, W)`, output `(N, T, C)` probabilities, CTC blank at 0, space last).

## Data

A manifest is TSV, one line per image:

```
lines/0001.jpg	ข้อความในบรรทัดนี้
lines/0002.jpg	อีกบรรทัดหนึ่ง
```

Paths are relative to the manifest. Images are line crops (not whole pages);
if you only have page scans, run them through `caelum-ocr` first and correct the
lines, or cut them with the detector's boxes. 20k+ lines is a reasonable start
for training from scratch; a few thousand lines is better used to fine-tune an
existing recognizer instead.

### Building data for free

`make_data.py` builds a training set with no dataset to download: it pulls
random articles from Thai Wikipedia through the public API, cuts them into
line-sized chunks at word spaces, and renders each with a Google Fonts Thai
face.

```bash
python make_data.py --count 60000 --out data/wiki --workers 8
# -> data/wiki/train.tsv, val.tsv, lines/*.png, SOURCES.txt
```

Text comes from the `pythainlp/thai-wiki-dataset-v3` parquet shards: one
download (~140 MB, cached in `~/.cache/somtum-corpus`) and no rate limit.
`--api` reads the live API instead, which is fine for a few thousand lines but
Wikimedia starts answering 429 to a Colab VM's shared IP. `--dump-text
corpus.txt` writes the sentences and stops before rendering, so the same text
can be reused or uploaded to a VM with `colab upload`.

| what | where it comes from | licence |
| --- | --- | --- |
| text | Thai Wikipedia, `th.wikipedia.org` API | CC BY-SA 4.0 |
| fonts | `google/fonts`, 18 text + 5 display Thai families | SIL OFL 1.1 |
| images | rendered here, Pillow + raqm | yours |

Pillow renders through raqm (HarfBuzz), so tone marks and vowels land where
the font puts them; `make_data.py` refuses to run without it. The images stay
clean — `train.py --aug` adds the scan damage. `SOURCES.txt` records the text
and font provenance for the model card. Use `--text corpus.txt` to render your
own text instead of Wikipedia, and `--val` to change the validation share.

Thai Wikipedia is almost all Thai, so the corpus needs help for forms and
labels: `--mix 0.15` splices a Latin word or number into 15 % of lines at a
word space, and `--latin 0.03` replaces 3 % with Latin/number-only text. The
v1.1.0 run used both. `train.py --aug` also pads 75 % of training samples with
white or mid-grey margins inside the loss width (`data.py margin()`), so the
model learns that a crop's own slack is blank instead of reading it as text.

Real Thai line datasets that are free to download: `mekpro/ocr_th` (Apache-2.0,
page level), `DuckerMaster/Thai-Synth-Receipts` (MIT, word boxes you can group
into lines) and `iapp/thai_handwriting_dataset` (Apache-2.0 as published, but it
repackages NECTEC BEST2019, which is non-commercial — check before shipping).
The NECTEC printed-OCR set (81k images) needs registration and is CC BY-SA-NC.

## Train (Colab / Kaggle)

`somtum_colab.ipynb` is the whole loop — clone, data, train on Drive with
resume, export and verify the ONNX, download the run — ready to open in Colab.
To run it by hand instead:

```bash
pip install -r requirements.txt
python train.py --train data/train.tsv --val data/val.tsv --out runs/thai --epochs 40 --aug
```

### From the terminal with `colab run`

`colab_run.py` is the same loop as one script, for the Colab CLI
(`uv tool install google-colab-cli`). It clones the repo on the VM, so it
works from any directory:

```bash
# smoke run: 400 toy lines from a 30-word vocabulary, 5 epochs
colab run --gpu T4 --keep --timeout 0 --session somtum colab_run.py --synthetic 400 --epochs 5

# real run: 60k lines from Wikipedia with Latin/digit mixing, built on the VM
colab run --gpu L4 --keep --timeout 0 --session somtum colab_run.py \
    --corpus 60000 --mix 0.15 --latin 0.03 --epochs 20 --batch 32

# or bring your own: a zip with train.tsv, val.tsv and the crops
colab run --gpu L4 --keep --timeout 0 --session somtum colab_run.py --data-url https://.../lines.zip

colab download -s somtum /content/runs/somtum/rec.onnx ./rec.onnx
colab stop -s somtum
```

`--timeout 0` disables the 30 s silence limit, which an epoch on a slow VM can
exceed. Without `--keep` the VM is released when the script ends and the run
goes with it. The session name is whatever you passed to `--session`; the script
prints the `colab download` lines when it finishes. The VM clones the
repository, so push changes before running.

L4 and G4 answer `HTTP 503` at allocation whenever the pool is empty; T4 almost
never does. `colab_retry.sh` wraps `colab run` and retries only that failure,
so a run that dies mid-training is never restarted behind your back:

```bash
./colab_retry.sh --attempts 8 --delay 60 --gpu L4 --keep --timeout 0 --session somtum \
    colab_run.py --corpus 60000 --max-len 48 --epochs 6 --batch 64
```

Without `--val`, 5 % of the training set is held out. `--aug` damages every
crop before preprocessing: small rotation, downscale/upscale, Gaussian blur,
uneven shading, sensor noise and jpeg ringing. It matters more than the epoch
count — the runtime warps and resamples every line, so a model trained on
untouched crops sees strokes it never learned:

| run | augmentation | val CER | CER through `caelum-ocr` |
| --- | --- | --- | --- |
| 40 synthetic lines, 80 epochs | none | 0.0435 | **0.2214** |
| 40 synthetic lines, 120 epochs | `--aug` | 0.0217 | **0.0110** |

The run writes `best.pt`, `last.pt`, `dict.txt` (the charset, one character per
line), `args.json` and `metrics.json` (best/last validation CER, best epoch,
line counts, classes) every epoch.

`last.pt` also holds the optimizer, scheduler and epoch, so a Colab disconnect
does not lose the run:

```bash
python train.py --train data/train.tsv --val data/val.tsv --out runs/thai \
  --epochs 80 --aug --resume runs/thai/last.pt --dict runs/thai/dict.txt
```

`--epochs` is the total, not the number of new epochs. Resume only with the
same data and charset: `dict.txt` comes from the transcripts, and a transcript
with a character the charset does not know is silently dropped.

## Export and use

```bash
python export_onnx.py --ckpt runs/thai/best.pt --out runs/thai/rec.onnx
```

Then in the model folder:

```bash
cp runs/thai/rec.onnx      <model>/rec.onnx
cp runs/thai/dict.txt      <model>/rec_dict.txt
```

Keep `rec.height` 48 and `rec.color` "flatten" in `config.json`. `rec2` and
`judge9` are separate models; set `rec2.file` to "" unless you retrain it too.

Run the parity harness or a held-out CER check against the OpenThai model
before trusting it:

```bash
python crates/caelum-ocr/scripts/parity.py page.png
```

`scripts/eval_rec.py` compares a retrained `rec.onnx` with the OpenThai one on
the same pages, whole pipeline and recognizer-only:

```bash
python crates/caelum-ocr/scripts/eval_rec.py --model-dir runs/thai page.png
```

## What the model is

`model.py` is a compact CRNN (~3 M parameters): four convolution blocks that
bring 48 px down to 3 and the width down by 8, three dilated 1-D convolutions
over the width, and a linear CTC head. The sequence part is convolutional
rather than an LSTM because the ONNX exporters bake a constant batch size into
a Torch LSTM subgraph and tract cannot resolve it; dilated convolutions keep
batch and width truly dynamic.

`data.py` reproduces the runtime's preprocessing exactly (resize to height 48,
`flatten`, three channels, `/255` then `-0.5/0.5`), so a model trained here sees
what `caelum-ocr` will feed it. Training keeps the usual `(T, N, C)` CTC layout;
`export_onnx.py` transposes to `(N, T, C)` and applies softmax, because `rec.rs`
reads the values as probabilities (confidence, `dropped` thresholds).
