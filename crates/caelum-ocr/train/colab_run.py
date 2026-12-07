"""Train somtum on a fresh Colab VM from the command line.

    colab run --gpu T4 --keep --timeout 0 --session somtum colab_run.py --corpus 60000

The script clones the repository, prepares data (Wikipedia lines through
`make_data.py`, the toy `--synthetic` set, or a zip behind `--data-url`),
trains, exports `rec.onnx` and checks it. `--keep` leaves the VM up so the run
can be downloaded; otherwise the VM is released and the files go with it.
`--timeout 0` lifts the 30 s silence limit that a slow epoch can trip.

    colab download -s somtum /content/runs/somtum/rec.onnx      ./rec.onnx
    colab download -s somtum /content/runs/somtum/dict.txt      ./dict.txt
    colab download -s somtum /content/runs/somtum/metrics.json  ./metrics.json
    colab stop -s somtum

A smoke run: `--synthetic 400 --epochs 5`. A real run wants 20k+ lines; put
them in a zip with `train.tsv`, `val.tsv` and the crops, and pass its URL.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/seashyne/caelum.rs.git"
FONTS = {
    "Sarabun.ttf": "https://github.com/google/fonts/raw/main/ofl/sarabun/Sarabun-Regular.ttf",
    "Sarabun-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/sarabun/Sarabun-Bold.ttf",
}
WORDS = (
    "เลือด การพยาบาล รักษา หัวใจ ทางเดินหายใจ โรงพยาบาล ระบบ ผู้ป่วย "
    "อาการ ฉุกเฉิน ความดัน น้ำตาล เบาหวาน ยา ตรวจ ผล โรค ตับ ไต ปอด "
    "แพทย์ พยาบาล คนไข้ ห้อง ตรวจ เตียง วัด ชีพจร อุณหภูมิ"
).split()


def run(cmd: list[str], cwd: Path | None = None) -> None:
    """Run a command and echo its output.

    The Colab kernel does not capture what a child process writes to fd 1, so
    the child's stdout is piped back and re-printed here; PYTHONUNBUFFERED
    keeps a long epoch from sitting in an 8 KiB pipe buffer.
    """
    print("+", " ".join(str(c) for c in cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    code = proc.wait()
    if code:
        raise SystemExit(f"failed ({code}): {' '.join(str(c) for c in cmd)}")


def need(module: str, package: str | None = None) -> None:
    try:
        __import__(module)
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", package or module])


def fetch(url: str, path: Path) -> None:
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, path)


def render(text: str, path: Path, font_path: Path, size: int, pad: int) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), size)
    l, t, r, b = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    im = Image.new("RGB", (r - l + 2 * pad, b - t + 2 * pad), "white")
    ImageDraw.Draw(im).text(
        (pad - l, pad - t), text, font=font, fill=(0, 0, 0)
    )
    im.save(path)


def split_val(train: Path, val: Path) -> None:
    rows = train.read_text(encoding="utf-8").splitlines()
    random.Random(0).shuffle(rows)
    cut = max(1, len(rows) // 20)
    val.write_text("\n".join(rows[:cut]) + "\n", encoding="utf-8")
    train.write_text("\n".join(rows[cut:]) + "\n", encoding="utf-8")
    print(f"split 5 %: {len(rows) - cut} train / {cut} val", flush=True)


def prepare(args, data: Path, train_dir: Path) -> tuple[Path, Path]:
    if args.corpus:
        run([sys.executable, "make_data.py", "--count", str(args.corpus),
             "--max-len", str(args.max_len), "--mix", str(args.mix),
             "--latin", str(args.latin),
             "--out", str(data), "--workers", str(os.cpu_count() or 1)],
            cwd=train_dir)
        return data / "train.tsv", data / "val.tsv"

    data.mkdir(parents=True, exist_ok=True)
    if args.data_url:
        archive = Path("/content/data.zip")
        fetch(args.data_url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(data)
        train = next(data.rglob("train.tsv"), None)
        if train is None:
            raise SystemExit("the zip has no train.tsv")
        val = train.parent / "val.tsv"
        if not val.exists():
            split_val(train, val)
        return train, val

    for name, url in FONTS.items():
        path = Path("/content") / name
        if not path.exists():
            fetch(url, path)
    lines = data / "lines"
    lines.mkdir(exist_ok=True)
    rng = random.Random(0)
    rows = []
    for i in range(args.synthetic):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 5)))
        path = lines / f"{i:05d}.png"
        render(
            text,
            path,
            Path("/content") / rng.choice(list(FONTS)),
            rng.randint(28, 44),
            rng.randint(2, 6),
        )
        rows.append(f"lines/{path.name}\t{text}")
    rng.shuffle(rows)
    cut = int(len(rows) * 0.97)
    train, val = data / "train.tsv", data / "val.tsv"
    train.write_text("\n".join(rows[:cut]) + "\n", encoding="utf-8")
    val.write_text("\n".join(rows[cut:]) + "\n", encoding="utf-8")
    print(f"synthetic: {cut} train / {len(rows) - cut} val", flush=True)
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO, help="repository to clone on the VM")
    ap.add_argument("--ref", default="main", help="branch or tag to clone")
    ap.add_argument("--synthetic", type=int, default=4000,
                    help="toy lines from a 30-word vocabulary, when neither "
                         "--corpus nor --data-url is given")
    ap.add_argument("--corpus", type=int, default=0,
                    help="build N real Thai lines from Wikipedia (make_data.py)")
    ap.add_argument("--max-len", type=int, default=64,
                    help="longest rendered line for --corpus, characters")
    ap.add_argument("--mix", type=float, default=0.0,
                    help="share of --corpus lines with a Latin word or number spliced in")
    ap.add_argument("--latin", type=float, default=0.0,
                    help="share of --corpus lines replaced with pure Latin/number text")
    ap.add_argument("--data-url", default="",
                    help="zip with train.tsv, val.tsv and the line crops")
    ap.add_argument("--out", type=Path, default=Path("/content/runs/somtum"),
                    help="run folder on the VM")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--version", default="0.1.0", help="label for RESULTS.txt")
    args = ap.parse_args()

    for module, package in [
        ("torch", "torch"), ("torchvision", "torchvision"),
        ("cv2", "opencv-python-headless"), ("PIL", "pillow"),
        ("numpy", "numpy"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"),
        ("pyarrow", "pyarrow"),
    ]:
        need(module, package)

    import torch

    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)

    repo = Path("/content/caelum.rs")
    if repo.exists():
        run(["git", "-C", str(repo), "pull", "-q", "--ff-only"])
    else:
        run(["git", "clone", "-q", "--depth", "1", "--branch", args.ref,
             args.repo, str(repo)])
    train_dir = repo / "crates/caelum-ocr/train"

    train_tsv, val_tsv = prepare(args, Path("/content/data"), train_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    print("run dir:", args.out, flush=True)

    run(
        [sys.executable, "train.py",
         "--train", str(train_tsv), "--val", str(val_tsv), "--out", str(args.out),
         "--epochs", str(args.epochs), "--batch", str(args.batch),
         "--lr", str(args.lr), "--hidden", str(args.hidden),
         "--workers", "2", "--aug"],
        cwd=train_dir,
    )
    run([sys.executable, "export_onnx.py", "--ckpt", str(args.out / "best.pt"),
         "--out", str(args.out / "rec.onnx")], cwd=train_dir)

    import numpy as np
    import onnxruntime as ort

    chars = [l for l in (args.out / "dict.txt").read_text(encoding="utf-8").splitlines() if l]
    sess = ort.InferenceSession(str(args.out / "rec.onnx"), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"x": np.zeros((2, 3, 48, 640), np.float32)})[0]
    assert y.shape[0] == 2 and y.shape[2] == len(chars) + 2, (y.shape, len(chars))
    assert np.allclose(y.sum(-1), 1.0, atol=1e-4), "output is not probabilities"
    print("onnx ok:", y.shape, "| classes", y.shape[2], flush=True)

    metrics = json.loads((args.out / "metrics.json").read_text())
    (args.out / "RESULTS.txt").write_text(
        f"version {args.version}\n"
        f"metrics {json.dumps(metrics)}\n"
        f"lines train {metrics['train_lines']} / val {metrics['val_lines']}\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print("\nresults:", args.out, flush=True)
    print("download (only if the session was kept):", flush=True)
    for name in ("rec.onnx", "dict.txt", "metrics.json", "RESULTS.txt",
                 "best.pt", "last.pt"):
        print(f"  colab download -s <session> {args.out / name} ./{name}", flush=True)
    print("  colab stop -s <session>", flush=True)
    print("without --keep the VM is released and these files are gone.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
