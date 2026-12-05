"""Build a Thai line-image training set from free text.

    python make_data.py --count 100000 --out data/wiki

Text comes from Thai Wikipedia (CC BY-SA 4.0) through the public API, so there
is no dump to download and no dataset library to install. Each article is cut
into line-sized chunks at word spaces, normalised to NFC, and rendered with a
Google Fonts Thai face (SIL OFL 1.1) at a random size. `train.py --aug` adds
the scan damage; the images here stay clean.

    python make_data.py --count 20000 --text corpus.txt --out data/mine

`--text` skips the API and reads one document per line. `SOURCES.txt` in the
output records where the text and fonts came from, for the model card.
"""

import argparse
import concurrent.futures as futures
import json
import os
import random
import re
import unicodedata
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

API = "https://th.wikipedia.org/w/api.php"
UA = "somtum-ocr/0.1 (training data; +https://github.com/seashyne/caelum.rs)"
FONT_BASE = "https://github.com/google/fonts/raw/main/"

# Text faces first: they are what a document looks like. The display faces are
# sampled a fifth of the time so the model still sees signage and headings.
TEXT_FONTS = [
    "ofl/sarabun/Sarabun-Regular.ttf",
    "ofl/sarabun/Sarabun-Bold.ttf",
    "ofl/kanit/Kanit-Regular.ttf",
    "ofl/prompt/Prompt-Regular.ttf",
    "ofl/mitr/Mitr-Regular.ttf",
    "ofl/mali/Mali-Regular.ttf",
    "ofl/pridi/Pridi-Regular.ttf",
    "ofl/maitree/Maitree-Regular.ttf",
    "ofl/niramit/Niramit-Regular.ttf",
    "ofl/athiti/Athiti-Regular.ttf",
    "ofl/k2d/K2D-Regular.ttf",
    "ofl/chakrapetch/ChakraPetch-Regular.ttf",
    "ofl/ibmplexsansthai/IBMPlexSansThai-Regular.ttf",
    "ofl/itim/Itim-Regular.ttf",
    "ofl/krub/Krub-Regular.ttf",
    "ofl/trirong/Trirong-Regular.ttf",
    "ofl/koho/KoHo-Regular.ttf",
    "ofl/thasadith/Thasadith-Regular.ttf",
]
DISPLAY_FONTS = [
    "ofl/charm/Charm-Regular.ttf",
    "ofl/chonburi/Chonburi-Regular.ttf",
    "ofl/pattaya/Pattaya-Regular.ttf",
    "ofl/srisakdi/Srisakdi-Regular.ttf",
    "ofl/sriracha/Sriracha-Regular.ttf",
]
BAD = re.compile(r"[\[\]{}|<>«»]|==|\bhttps?:|\.{3,}")


def fetch(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
        f.write(r.read())


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fonts(where: Path, names: list[str]) -> list[Path]:
    out = []
    for name in names:
        path = where / Path(name).name
        if not path.exists():
            fetch(FONT_BASE + name, path)
        out.append(path)
    return out


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip()


def thai_ratio(text: str) -> float:
    body = [c for c in text if not c.isspace()]
    if not body:
        return 0.0
    return sum("\u0e00" <= c <= "\u0e7f" for c in body) / len(body)


def chunks(article: str, rng: random.Random, lo: int, hi: int):
    """Cut an article into line-sized pieces at word spaces."""
    for para in article.split("\n"):
        para = clean(para)
        if len(para) < lo or BAD.search(para):
            continue
        line: list[str] = []
        target = rng.randint(lo, hi)
        for word in para.split(" "):
            if len(word) > hi:
                continue
            line.append(word)
            text = " ".join(line)
            if len(text) >= target:
                if thai_ratio(text) >= 0.7:
                    yield text
                line = []
                target = rng.randint(lo, hi)
        tail = " ".join(line)
        if lo <= len(tail) <= hi and thai_ratio(tail) >= 0.7:
            yield tail


def fetch_batch() -> list[str]:
    page = api({
        "action": "query", "format": "json", "generator": "random",
        "grnnamespace": "0", "grnlimit": "20", "prop": "extracts",
        "explaintext": "1", "exlimit": "max",
    })
    return [p.get("extract", "") for p in page.get("query", {}).get("pages", {}).values()]


def from_wiki(count: int, rng: random.Random, lo: int, hi: int,
              workers: int) -> list[str]:
    """Random articles in parallel; each request is ~20 articles, ~20 lines."""
    lines: list[str] = []
    seen: set[str] = set()
    batches = 0
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch_batch) for _ in range(workers)}
        while pending and len(lines) < count:
            done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for fut in done:
                batches += 1
                try:
                    articles = fut.result()
                except Exception as e:
                    print(f"  batch failed: {e}", flush=True)
                    articles = []
                for article in articles:
                    for text in chunks(article, random.Random(rng.randrange(1 << 30)), lo, hi):
                        if text not in seen:
                            seen.add(text)
                            lines.append(text)
                if len(lines) < count:
                    pending.add(pool.submit(fetch_batch))
            if batches % 20 == 0:
                print(f"  {batches} batches, {len(lines)} lines", flush=True)
    if len(lines) < count:
        print(f"  warning: Wikipedia yielded {len(lines)} of {count} lines", flush=True)
    return lines[:count]


def from_file(path: Path, count: int, rng: random.Random, lo: int, hi: int) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for article in path.read_text(encoding="utf-8").splitlines():
        for text in chunks(article, rng, lo, hi):
            if text not in seen:
                seen.add(text)
                lines.append(text)
    if not lines:
        raise SystemExit(f"no usable lines in {path}")
    if len(lines) < count:
        print(f"  warning: {path} yielded {len(lines)} of {count} lines", flush=True)
    rng.shuffle(lines)
    return lines[:count]


@lru_cache(maxsize=512)
def load_font(path: str, size: int):
    from PIL import ImageFont

    return ImageFont.truetype(path, size)


def save_line(job) -> str:
    """Render one line and return its manifest row. Runs in a worker process."""
    from PIL import Image, ImageDraw

    folder, index, text, font_path, size, pad, jitter = job
    font = load_font(font_path, size)
    l, t, r, b = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    im = Image.new("RGB", (r - l + 2 * pad + jitter, b - t + 2 * pad), "white")
    ImageDraw.Draw(im).text(
        (pad - l, pad - t + jitter // 2), text, font=font, fill=(0, 0, 0)
    )
    im.save(Path(folder) / f"{index:06d}.png")
    return f"lines/{index:06d}.png\t{text}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=100000, help="lines to generate")
    ap.add_argument("--out", type=Path, default=Path("data/wiki"), help="output folder")
    ap.add_argument("--text", type=Path, help="read text from this file instead of Wikipedia")
    ap.add_argument("--min-len", type=int, default=12, help="shortest line, characters")
    ap.add_argument("--max-len", type=int, default=64, help="longest line, characters")
    ap.add_argument("--val", type=float, default=0.02, help="validation share")
    ap.add_argument("--size", type=int, default=36, help="median render size in px")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="renderer processes")
    ap.add_argument("--wiki-workers", type=int, default=6,
                    help="parallel Wikipedia requests")
    ap.add_argument("--font-dir", type=Path, default=Path("~/.cache/somtum-fonts"))
    args = ap.parse_args()

    from PIL import features

    if not features.check("raqm"):
        raise SystemExit("Pillow has no raqm: Thai marks would render in the wrong place")

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    lines_dir = args.out / "lines"
    lines_dir.mkdir(exist_ok=True)

    font_dir = args.font_dir.expanduser()
    font_dir.mkdir(parents=True, exist_ok=True)
    text_fonts = fonts(font_dir, TEXT_FONTS)
    display_fonts = fonts(font_dir, DISPLAY_FONTS)
    print(f"{len(text_fonts)} text fonts, {len(display_fonts)} display fonts", flush=True)

    print(f"collecting {args.count} lines", flush=True)
    if args.text:
        lines = from_file(args.text, args.count, rng, args.min_len, args.max_len)
        source = f"local text: {args.text}"
    else:
        lines = from_wiki(args.count, rng, args.min_len, args.max_len, args.wiki_workers)
        source = "Thai Wikipedia, https://th.wikipedia.org (CC BY-SA 4.0)"
    print(f"{len(lines)} unique lines", flush=True)

    jobs = []
    for i, text in enumerate(lines):
        pool = display_fonts if rng.random() < 0.2 else text_fonts
        jobs.append((
            str(lines_dir), i, text, str(rng.choice(pool)),
            max(16, int(rng.gauss(args.size, 6))),
            rng.randint(4, 10), rng.randint(0, 4),
        ))

    rows: list[str] = []
    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, row in enumerate(pool.map(save_line, jobs, chunksize=64), 1):
            rows.append(row)
            if n % 10000 == 0:
                print(f"  rendered {n}/{len(jobs)}", flush=True)

    cut = max(1, int(len(rows) * args.val))
    (args.out / "train.tsv").write_text("\n".join(rows[cut:]) + "\n", encoding="utf-8")
    (args.out / "val.tsv").write_text("\n".join(rows[:cut]) + "\n", encoding="utf-8")
    (args.out / "SOURCES.txt").write_text(
        f"text: {source}\n"
        f"fonts: Google Fonts Thai families, SIL OFL 1.1\n"
        f"       {FONT_BASE}\n"
        f"lines: {len(rows)} (train {len(rows) - cut}, val {cut})\n"
        f"render: Pillow + raqm, size ~{args.size} px, NFC, clean (augment in train.py)\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}/train.tsv ({len(rows) - cut}) and val.tsv ({cut})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
