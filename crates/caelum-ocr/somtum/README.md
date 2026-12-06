# somtum — release package

Built by **SEASHYNE** — [github.com/seashyne](https://github.com/seashyne) ·
[caelum.rs](https://github.com/seashyne/caelum.rs).

This folder builds the distributable form of the somtum recognizer. Nothing
here is model weight; `package.sh` copies a trained `rec.onnx` and its charset
into a versioned folder with the card, licence, notice and checksums.

## Layout

```
somtum/
├── MODEL_CARD.md    model card, filled in for the release
├── README.md        this file, shipped inside the package
├── REPORT.md        release report: measurements, known issues
├── NOTICE           attribution for the charset and the detector
├── config.json      runtime settings the recognizer needs
└── package.sh       assembles dist/somtum-<version>/
```

## Build a package

Export the checkpoint first (see `../train/README.md`), then:

```bash
./package.sh \
  --onnx ../train/runs/thai/rec.onnx \
  --dict ../train/runs/thai/dict.txt \
  --version 1.0.0
```

The script writes:

```
dist/somtum-1.0.0/
├── rec.onnx         the recognizer (renamed from the export)
├── rec_dict.txt     its charset, one character per line
├── config.json      rec.height 48, rec.color "flatten"
├── MODEL_CARD.md
├── README.md
├── REPORT.md
├── NOTICE
├── LICENSE          Apache-2.0
└── SHA256SUMS
dist/somtum-1.0.0.tar.gz
```

It refuses to run without both files and a `major.minor.patch` version, and it
checks that the charset is non-empty and has no duplicate characters.

## Install

The package is the recognizer half only. Put the two files into an existing
OpenThai2.2-OCR-Text model folder:

```bash
tar xzf somtum-1.0.0.tar.gz
cp somtum-1.0.0/rec.onnx      "$OCR_MODEL_DIR/rec.onnx"
cp somtum-1.0.0/rec_dict.txt  "$OCR_MODEL_DIR/rec_dict.txt"
```

Keep `rec.height` at 48 and `rec.color` at `flatten` in `$OCR_MODEL_DIR/config.json`;
the `config.json` here is the block to merge. `det.onnx`, `det.yml` and the
runtime are not part of this package.

## Verify

```bash
cd somtum-1.0.0 && sha256sum -c SHA256SUMS
```

## Publish

The package is Apache-2.0. v1.0.0 is published at
[huggingface.co/seashyne/somtum](https://huggingface.co/seashyne/somtum). For a
new version, upload the contents of `dist/somtum-<version>/` (not the tarball)
with `MODEL_CARD.md` at the root as `README.md`, `NOTICE` and `LICENSE`
alongside, and the card's relative links rewritten to GitHub URLs. Do not
publish a checkpoint whose card still has `—` in the evaluation table.
