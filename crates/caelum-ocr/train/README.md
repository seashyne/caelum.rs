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
# smoke run: 400 synthetic lines, 5 epochs
colab run --gpu T4 --keep --timeout 0 --session somtum colab_run.py --synthetic 400 --epochs 5

# real run: a zip with train.tsv, val.tsv and the crops
colab run --gpu T4 --keep --timeout 0 --session somtum colab_run.py --data-url https://.../lines.zip

colab download -s somtum /content/runs/somtum/rec.onnx ./rec.onnx
colab stop -s somtum
```

`--timeout 0` disables the 30 s silence limit, which an epoch on a slow VM can
exceed. Without `--keep` the VM is released when the script ends and the run
goes with it. The session name is whatever you passed to `--session`; the script
prints the `colab download` lines when it finishes. The VM clones the
repository, so push changes before running.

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
