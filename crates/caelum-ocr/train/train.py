"""Train a line recognizer from image + transcript pairs.

    python train.py --train train.tsv --val val.tsv --out runs/thai

The manifest is TSV: image path (relative to the manifest) and the line's
transcript, one pair per line. The output folder gets `best.pt`, `last.pt`,
`dict.txt` and `args.json`; `export_onnx.py` turns a checkpoint into the
`rec.onnx` that `caelum-ocr` loads.
"""

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import Charset, Lines, collate, read_manifest
from model import CRNN


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def greedy(logits: torch.Tensor, charset: Charset, widths=None) -> list[str]:
    """Decode each sample only up to its own width.

    A batch is padded to its widest member, and the model happily emits
    characters over that padding: decoding the whole sequence scored 0.115
    where the sample's own frames score 0.030. The runtime decodes to the
    line's width for the same reason (rec.rs `ctc(..., widths[k])`).
    """
    ids = logits.argmax(2)  # (T, N)
    out = []
    for n in range(ids.shape[1]):
        end = ids.shape[0] if widths is None else min(ids.shape[0], max(1, int(widths[n])))
        seq, prev = [], 0
        for t in range(end):
            i = int(ids[t, n])
            if i != 0 and i != prev:
                seq.append(i)
            prev = i
        out.append(charset.decode(seq))
    return out


def evaluate(model, loader, charset, device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, _, _, widths, texts in loader:
            logits = model(x.to(device))
            for ref, hyp in zip(texts, greedy(logits, charset, widths)):
                total += cer(ref, hyp)
                n += 1
    return total / max(n, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--dict", type=Path, help="reuse a charset instead of building one")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pad-to", type=int, help="pad every batch to this width (one XPU kernel shape)")
    ap.add_argument("--aug", action="store_true", help="brightness/contrast jitter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path, help="continue from a run's last.pt")
    ap.add_argument("--reset-best", action="store_true",
                    help="ignore the checkpoint's best CER (a different val set)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        device = "xpu"  # Intel Arc / Battlemage through the XPU build
    else:
        device = "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = read_manifest(args.train)
    if args.val:
        val_rows = read_manifest(args.val)
    else:
        random.shuffle(train_rows)
        cut = max(1, len(train_rows) // 20)
        val_rows, train_rows = train_rows[:cut], train_rows[cut:]

    charset = (
        Charset.load(args.dict)
        if args.dict
        else Charset.from_texts([t for _, t in train_rows + val_rows])
    )
    charset.save(args.out / "dict.txt")
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))

    train_ds = Lines(train_rows, charset, augment=args.aug)
    val_ds = Lines(val_rows, charset)
    collate_fn = partial(collate, pad_to=args.pad_to)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn,
        num_workers=args.workers, drop_last=len(train_ds) > args.batch,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn,
        num_workers=args.workers,
    )

    model = CRNN(charset.classes, args.hidden).to(device)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f"{len(train_ds)} train / {len(val_ds)} val, {charset.classes} classes, {device}")

    start_epoch, best, best_epoch = 1, math.inf, None
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        if ck.get("epochs") != args.epochs:
            # A longer budget starts a new cosine cycle; the stored lr is the old
            # cycle's last value (0 for a run that finished), so take --lr again.
            for group in opt.param_groups:
                group["lr"] = args.lr
        if "sched" in ck and ck.get("epochs") == args.epochs:
            sched.load_state_dict(ck["sched"])
        else:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs, last_epoch=start_epoch - 1
            )
        best = float(ck.get("best", math.inf))
        best_epoch = ck.get("best_epoch")
        if args.reset_best:
            best, best_epoch = math.inf, None
        print(f"resumed {args.resume} at epoch {start_epoch}, best {best:.4f}, lr {opt.param_groups[0]['lr']:.2e}")

    metrics = {
        "best_val_cer": best if best < math.inf else None,
        "best_epoch": best_epoch,
        "last_val_cer": None,
        "epochs": args.epochs,
        "train_lines": len(train_ds),
        "val_lines": len(val_ds),
        "classes": charset.classes,
    }

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, targets, lengths, widths, _ in train_loader:
            x, targets = x.to(device), targets.to(device)
            logits = model(x)
            logp = logits.log_softmax(2)
            input_lengths = torch.tensor([max(1, w) for w in widths], dtype=torch.long)
            loss = ctc(logp, targets, input_lengths, lengths)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
            n += 1
        sched.step()
        val_cer = evaluate(model, val_loader, charset, device)
        print(f"epoch {epoch:3d}  loss {total / max(n, 1):.4f}  val CER {val_cer:.4f}")
        metrics["last_val_cer"] = round(val_cer, 6)
        if val_cer < best:
            best = val_cer
            best_epoch = epoch
            metrics["best_val_cer"] = round(val_cer, 6)
            metrics["best_epoch"] = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "charset": charset.chars,
                    "hidden": args.hidden,
                    "epoch": epoch,
                    "val_cer": val_cer,
                },
                args.out / "best.pt",
            )
            print(f"  best -> {args.out / 'best.pt'} ({best:.4f})")
        torch.save(
            {
                "model": model.state_dict(),
                "charset": charset.chars,
                "hidden": args.hidden,
                "epoch": epoch,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epochs": args.epochs,
                "best": best,
                "best_epoch": best_epoch,
            },
            args.out / "last.pt",
        )
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"best val CER {best:.4f} at epoch {metrics['best_epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
