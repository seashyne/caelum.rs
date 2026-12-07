"""Build a Thai line-image training set from free text.

    python make_data.py --count 100000 --out data/wiki

Text comes from Thai Wikipedia (CC BY-SA 4.0) through the public API, so there
is no dump to download and no dataset library to install. Each article is cut
into line-sized chunks at word spaces, normalised to NFC, and rendered with a
Google Fonts Thai face (SIL OFL 1.1) at a random size. `train.py --aug` adds
the scan damage; the images here stay clean.

    python make_data.py --count 20000 --text corpus.txt --out data/mine

`--text` skips the API and reads one document per line. `--mix` splices a
Latin word or number into a share of lines and `--latin` replaces a share with
pure Latin text, so forms and labels are trained alongside Thai prose.
`SOURCES.txt` in the output records where the text and fonts came from, for the
model card.
"""

import argparse
import concurrent.futures as futures
import json
import os
import random
import re
import shutil
import time
import unicodedata
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

API = "https://th.wikipedia.org/w/api.php"
SHARDS = ("https://huggingface.co/api/datasets/pythainlp/thai-wiki-dataset-v3"
          "/parquet/default/train/{}.parquet")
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


def fetch(url: str, path: Path, tries: int = 4) -> None:
    """Download with retries; Hugging Face answers 502 often enough to matter."""
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            part.replace(path)
            return
        except Exception as e:
            print(f"  download attempt {attempt}/{tries} failed: {e}", flush=True)
            part.unlink(missing_ok=True)
            if attempt == tries:
                raise SystemExit(f"could not download {url}: {e}")
            time.sleep(2 ** attempt)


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


EDGE = "()[]{}«»,;:ๆฯ.\"'"

# Thai block plus printable ASCII. Thai Wikipedia articles carry Chinese,
# Japanese, Lao, Arabic and Cyrillic fragments; keeping them turns the output
# layer into 600+ classes that a document recognizer never needs.
ALLOWED = {chr(c) for c in range(0x0E01, 0x0E5C)} | {chr(c) for c in range(0x20, 0x7F)}

# Thai Wikipedia is 95 % Thai; forms, labels and medical notes are not. These
# words are spliced into a share of lines (--mix) so Latin glyphs and digit
# runs are trained, and stand alone for --latin lines.
LATIN = """Emergency Total Date Time Name Address Telephone Email Patient
Doctor Nurse Hospital Department Room Bed Blood Pressure Heart Rate
Temperature Weight Height Allergy Medicine Dose Tablet Capsule Injection
Laboratory Result Report Normal Abnormal Positive Negative High Low Sugar
Oxygen Saturation Diagnosis Treatment Surgery Test Sample Urine Stool Chest
Abdomen Pain Fever Cough Headache Dizziness Nausea Vomiting Diarrhea Infection
Virus Bacteria Antibiotic Vitamin Calcium Protein Sodium Potassium Glucose
Cholesterol Creatinine Hemoglobin Platelet White Red Cell Count Level Range
Before After Morning Evening Night Daily Once Twice Times Week Month Year
January February March April May June July August September October November
December Monday Tuesday Wednesday Thursday Friday Saturday Sunday
Code Version Model Type Size Price Amount Discount VAT Tax Invoice Receipt
Number Page Chapter Figure Table Note Warning Caution Important Please Read
Carefully Keep Away Children Store Dry Place Cool Shake Well Use Expiry Lot
Batch Serial Manufacturer Company Limited Thailand Bangkok Phuket Khon Kaen
Facebook Google Line YouTube Apple Windows Android PDF Excel Word kg cm mm km
ml mg Baht THB USD EUR""".split()

NUMBERS = ["13", "7", "2569", "2568", "1,250", "3.5", "85%", "10:30",
           "02-123-4567", "A-1024", "No. 5", "ID 12345", "0.5", "100",
           "24/7", "1/2", "B+", "O-", "5 mg", "500 mg"]


def usable(text: str, lo: int, hi: int) -> bool:
    return (lo <= len(text) <= hi and thai_ratio(text) >= 0.7
            and text[0] not in EDGE and text[-1] not in EDGE
            and all(c in ALLOWED for c in text))


def usable_mixed(text: str, lo: int, hi: int) -> bool:
    """A Thai line carrying Latin letters or digits, as forms and labels do."""
    if not (lo <= len(text) <= hi) or text[0] in EDGE or text[-1] in EDGE:
        return False
    if not all(c in ALLOWED for c in text):
        return False
    has_thai = any("\u0e00" <= c <= "\u0e7f" for c in text)
    has_latin = any(c.isascii() and (c.isalpha() or c.isdigit()) for c in text)
    return has_thai and has_latin


def mix_line(text: str, rng: random.Random, lo: int, hi: int) -> str | None:
    """Splice a Latin word or a number into a Thai line at a word space."""
    words = text.split(" ")
    for _ in range(4):
        if rng.random() < 0.4:
            piece = rng.choice(NUMBERS)
        elif rng.random() < 0.2:
            piece = f"{rng.choice(LATIN)} {rng.choice(NUMBERS)}"
        else:
            piece = rng.choice(LATIN)
        pos = rng.randrange(len(words) + 1)
        out = " ".join(words[:pos] + [piece] + words[pos:])
        if lo <= len(out) <= hi and usable_mixed(out, lo, hi):
            return out
    return None


def latin_line(rng: random.Random, lo: int, hi: int) -> str | None:
    """A pure Latin/number line: a label, a form header, a code."""
    for _ in range(4):
        words = [rng.choice(LATIN) for _ in range(rng.randint(2, 5))]
        if rng.random() < 0.5:
            words.insert(rng.randrange(len(words) + 1), rng.choice(NUMBERS))
        out = " ".join(words)
        if lo <= len(out) <= hi and out[0] not in EDGE and out[-1] not in EDGE:
            return out
    return None


def mix_corpus(lines: list[str], share: float, latin_share: float,
               rng: random.Random, lo: int, hi: int) -> list[str]:
    if share > 0:
        n = int(len(lines) * share)
        for i in rng.sample(range(len(lines)), min(n, len(lines))):
            out = mix_line(lines[i], rng, lo, hi)
            if out:
                lines[i] = out
    if latin_share > 0:
        n = int(len(lines) * latin_share)
        for i in rng.sample(range(len(lines)), min(n, len(lines))):
            out = latin_line(rng, lo, hi)
            if out:
                lines[i] = out
    print(f"  mixed: {int(len(lines) * share)} spliced, "
          f"{int(len(lines) * latin_share)} latin", flush=True)
    return lines


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)  # asides split badly
    text = text.replace("\u200b", "").replace("\ufeff", "")
    # " ๆ" is a token of its own on Wikipedia; keep it glued to its word so a
    # line break cannot leave ๆ alone at the start of a line.
    text = text.replace(" ๆ", "ๆ").replace(" ฯ", "ฯ")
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
                if usable(text, lo, hi):
                    yield text
                line = []
                target = rng.randint(lo, hi)
        tail = " ".join(line)
        if usable(tail, lo, hi):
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
    """Random articles in parallel; each request is ~20 articles, ~20 lines.

    Wikimedia answers 429 once the IP asks too often, and a Colab VM shares
    its IP with everyone else on it, so back off hard and give up rather than
    spinning: `--parquet` needs one request for the same text.
    """
    lines: list[str] = []
    seen: set[str] = set()
    batches = 0
    fails = 0
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch_batch) for _ in range(workers)}
        while pending and len(lines) < count:
            done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for fut in done:
                batches += 1
                try:
                    articles = fut.result()
                    fails = 0
                except Exception as e:
                    fails += 1
                    if fails == 1 or fails % 5 == 0:
                        print(f"  {fails} requests failed in a row: {e}", flush=True)
                    if fails >= 12:
                        raise SystemExit(
                            "Wikipedia is refusing this IP (429); drop --api to read "
                            "the parquet shard, or pass --text"
                        )
                    time.sleep(min(60, 2 ** min(fails, 5)))
                    articles = []
                for article in articles:
                    for text in chunks(article, random.Random(rng.randrange(1 << 30)), lo, hi):
                        if text not in seen:
                            seen.add(text)
                            lines.append(text)
                if len(lines) < count and fails == 0:
                    pending.add(pool.submit(fetch_batch))
            if batches % 20 == 0:
                print(f"  {batches} batches, {len(lines)} lines", flush=True)
    if len(lines) < count:
        print(f"  warning: Wikipedia yielded {len(lines)} of {count} lines", flush=True)
    return lines[:count]


def from_parquet(count: int, rng: random.Random, lo: int, hi: int,
                 cache: Path) -> list[str]:
    """Read the Thai Wikipedia parquet shards: one download, no rate limit."""
    import pyarrow.parquet as pq

    lines: list[str] = []
    seen: set[str] = set()
    for shard in range(3):
        path = cache / f"thai-wiki-{shard}.parquet"
        if not path.exists():
            print(f"  downloading shard {shard}", flush=True)
            fetch(SHARDS.format(shard), path)
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=500, columns=["text"]):
            column = batch.column(batch.schema.get_field_index("text"))
            for article in column.to_pylist():
                for text in chunks(article, random.Random(rng.randrange(1 << 30)), lo, hi):
                    if text not in seen:
                        seen.add(text)
                        lines.append(text)
                if len(lines) >= count:
                    break
            print(f"  shard {shard}: {len(lines)} lines", flush=True)
            if len(lines) >= count:
                break
        if len(lines) >= count:
            break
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
    ap.add_argument("--api", action="store_true",
                    help="fetch articles from the Wikipedia API instead of the parquet shard")
    ap.add_argument("--dump-text", type=Path,
                    help="write the collected lines here and stop before rendering")
    ap.add_argument("--min-len", type=int, default=12, help="shortest line, characters")
    ap.add_argument("--max-len", type=int, default=64, help="longest line, characters")
    ap.add_argument("--val", type=float, default=0.02, help="validation share")
    ap.add_argument("--mix", type=float, default=0.0,
                    help="share of lines that get a Latin word or number spliced in")
    ap.add_argument("--latin", type=float, default=0.0,
                    help="share of lines replaced with pure Latin/number text")
    ap.add_argument("--size", type=int, default=36, help="median render size in px")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="renderer processes")
    ap.add_argument("--wiki-workers", type=int, default=2,
                    help="parallel Wikipedia API requests (--api only)")
    ap.add_argument("--font-dir", type=Path, default=Path("~/.cache/somtum-fonts"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("~/.cache/somtum-corpus"))
    args = ap.parse_args()

    from PIL import features

    if not features.check("raqm"):
        raise SystemExit("Pillow has no raqm: Thai marks would render in the wrong place")

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    lines_dir = args.out / "lines"
    lines_dir.mkdir(exist_ok=True)

    print(f"collecting {args.count} lines", flush=True)
    if args.text:
        lines = from_file(args.text, args.count, rng, args.min_len, args.max_len)
        source = f"local text: {args.text}"
    elif args.api:
        lines = from_wiki(args.count, rng, args.min_len, args.max_len, args.wiki_workers)
        source = "Thai Wikipedia API, https://th.wikipedia.org (CC BY-SA 4.0)"
    else:
        corpus = args.corpus_dir.expanduser()
        corpus.mkdir(parents=True, exist_ok=True)
        lines = from_parquet(args.count, rng, args.min_len, args.max_len, corpus)
        source = "Thai Wikipedia, pythainlp/thai-wiki-dataset-v3 (CC BY-SA 3.0)"
    print(f"{len(lines)} unique lines", flush=True)
    if args.mix or args.latin:
        lines = mix_corpus(lines, args.mix, args.latin, rng, args.min_len, args.max_len)

    if args.dump_text:
        args.dump_text.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {args.dump_text} ({len(lines)} lines)", flush=True)
        return 0

    font_dir = args.font_dir.expanduser()
    font_dir.mkdir(parents=True, exist_ok=True)
    text_fonts = fonts(font_dir, TEXT_FONTS)
    display_fonts = fonts(font_dir, DISPLAY_FONTS)
    print(f"{len(text_fonts)} text fonts, {len(display_fonts)} display fonts", flush=True)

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
