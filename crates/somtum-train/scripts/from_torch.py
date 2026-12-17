"""Dump a torch somtum checkpoint's weights as safetensors keyed by somtum-train's
parameter paths (conv1.weight, bn1.gamma, ..., fc.weight [in, out], fc.bias)."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

# torch name -> burn path
CNN = [("cnn.0.weight", "conv1.weight"), ("cnn.4.weight", "conv2.weight"),
       ("cnn.8.weight", "conv3.weight"), ("cnn.12.weight", "conv4.weight")]
BN = {0: "bn1", 1: "bn2", 2: "bn3", 3: "bn4"}
SEQ = [("seq.0", "seq1", "sbn1"), ("seq.3", "seq2", "sbn2"), ("seq.6", "seq3", "sbn3")]


def convert(sd: dict) -> dict:
    out = {}
    for src, dst in CNN:
        out[dst] = sd[src].contiguous()
    for i, (layer, dst) in enumerate(zip([1, 5, 9, 13], BN.values())):
        out[f"{dst}.gamma"] = sd[f"cnn.{layer}.weight"].contiguous()
        out[f"{dst}.beta"] = sd[f"cnn.{layer}.bias"].contiguous()
        out[f"{dst}.running_mean"] = sd[f"cnn.{layer}.running_mean"].contiguous()
        out[f"{dst}.running_var"] = sd[f"cnn.{layer}.running_var"].contiguous()
    for i, (src, dst, bn) in enumerate(SEQ):
        out[f"{dst}.weight"] = sd[f"{src}.weight"].contiguous()
        out[f"{dst}.bias"] = sd[f"{src}.bias"].contiguous()
        out[f"{bn}.gamma"] = sd[f"seq.{i * 3 + 1}.weight"].contiguous()
        out[f"{bn}.beta"] = sd[f"seq.{i * 3 + 1}.bias"].contiguous()
        out[f"{bn}.running_mean"] = sd[f"seq.{i * 3 + 1}.running_mean"].contiguous()
        out[f"{bn}.running_var"] = sd[f"seq.{i * 3 + 1}.running_var"].contiguous()
    # Burn's Linear is [d_input, d_output]; torch stores [d_output, d_input].
    out["fc.weight"] = sd["fc.weight"].t().contiguous()
    out["fc.bias"] = sd["fc.bias"].contiguous()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    tensors = {k: v.float() for k, v in convert(ck["model"]).items()}
    save_file(tensors, str(a.out))
    print(f"wrote {a.out}: {len(tensors)} tensors, hidden {ck.get('hidden')}, classes {len(ck['charset']) + 2}")


if __name__ == "__main__":
    main()
