"""Turn a trained checkpoint into the `rec.onnx` that `caelum-ocr` loads.

    python export_onnx.py --ckpt runs/thai/best.pt --out rec.onnx

The model keeps the runtime's interface: input (N, 3, 48, W) with dynamic batch
and width, output (N, T, C) probabilities with class 0 as the CTC blank. Training uses the
usual (T, N, C) CTC layout, so the exporter wraps the model with a transpose.
Copy the exported file and the run's `dict.txt` into the model folder (as
`rec.onnx` and `rec_dict.txt`); `config.json` must keep `rec.height` 48 and
`rec.color` "flatten".
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from model import CRNN


class ToRuntime(nn.Module):
    """(T, N, C) logits from the trainer -> (N, T, C) probabilities, the layout
    and scale `caelum-ocr`'s rec.rs reads (`CharInfo.p` is a confidence)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.soft = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.soft(self.model(x).permute(1, 0, 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=320)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    charset = ckpt["charset"]
    model = CRNN(len(charset) + 2, ckpt["hidden"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    export = ToRuntime(model).eval()

    dummy = torch.zeros(1, 3, 48, args.width)
    torch.onnx.export(
        export,
        dummy,
        args.out,
        input_names=["x"],
        output_names=["p"],
        opset_version=17,
        external_data=False,
        dynamo=False,
        dynamic_axes={"x": {0: "n", 3: "w"}, "p": {0: "n", 1: "t"}},
    )

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"x": np.zeros((2, 3, 48, 640), np.float32)})[0]
    print(f"wrote {args.out}: input {sess.get_inputs()[0].shape}, output {y.shape}")
    print(f"classes {y.shape[2]} (dict {len(charset)} + blank + space)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
