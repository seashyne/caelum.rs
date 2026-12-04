import torch
import torch.nn as nn


class CRNN(nn.Module):
    """Line recognizer: a small CNN (height 48 -> 3, width /8), three dilated
    1D convolutions over the width, and a CTC head. Training uses the usual
    (T, N, C) logits; `export_onnx.py` transposes to (N, T, C) and applies
    softmax for `caelum-ocr`'s `rec.onnx`.

    The sequence part is convolutional rather than an LSTM so the exported
    ONNX keeps a truly dynamic batch and width (tract cannot resolve the
    constant batch size a Torch LSTM bakes into its subgraph)."""

    def __init__(self, classes: int, hidden: int = 256):
        super().__init__()
        mid = hidden * 2

        def block(i: int, o: int, pool: bool = True):
            layers = [
                nn.Conv2d(i, o, 3, 1, 1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2, 2))
            return layers

        self.cnn = nn.Sequential(
            *block(3, 64),
            *block(64, 128),
            *block(128, 256),
            *block(256, 256, pool=False),
            nn.MaxPool2d((2, 1)),  # height only
        )
        self.seq = nn.Sequential(
            nn.Conv1d(256 * 3, mid, 3, padding=1, dilation=1),
            nn.BatchNorm1d(mid),
            nn.ReLU(True),
            nn.Conv1d(mid, mid, 3, padding=2, dilation=2),
            nn.BatchNorm1d(mid),
            nn.ReLU(True),
            nn.Conv1d(mid, mid, 3, padding=4, dilation=4),
            nn.BatchNorm1d(mid),
            nn.ReLU(True),
        )
        self.fc = nn.Linear(mid, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x)  # (N, 256, 3, W/8)
        n, c, h, w = f.shape
        f = self.seq(f.reshape(n, c * h, w))
        f = self.fc(f.permute(0, 2, 1))
        return f.permute(1, 0, 2)  # (T, N, C)
