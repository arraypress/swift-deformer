# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Meta's DeFormer checkpoints, rewritten as the safetensors this library reads.

    uv run Tools/convert_weights.py <folder of Meta's .pt files> <output folder>

Format and precision only: float32 to float16, and convolution kernels moved
to MLX's channels-last order. Names and values are otherwise untouched. Each
source must match Meta's published hash, and every tensor written is read back
and compared. The .pt files: huggingface.co/facebook/DeFormer
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

MODELS = {
    "stems-deformer-small": ("deformer_s.pt", "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"),
    "stems-deformer-medium": ("deformer_m.pt", "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"),
    "stems-deformer-paper": ("deformer_paper.pt", "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81"),
    "stems-deformer-paper-tuned": ("deformer_paper_adv.pt", "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98"),
}


def converted(name: str, tensor: torch.Tensor) -> np.ndarray:
    if name.endswith(".weight") and tensor.ndim >= 3:
        # Transposed convolutions are stored input-first.
        tensor = tensor.permute(1, 2, 3, 0) if name.startswith("upsamplers.") else tensor.movedim(1, -1)
    return np.ascontiguousarray(tensor.half().numpy())


def main(source: Path, output: Path) -> None:
    for model, (file, expected) in MODELS.items():
        if not (source / file).exists():
            print(f"{file}: not there, skipped")
            continue
        with open(source / file, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            sys.exit(f"{file} is damaged: sha256 {digest}")
        checkpoint = torch.load(source / file, map_location="cpu", weights_only=True, mmap=True)
        state, config = checkpoint["model"], checkpoint["config"]
        (output / model).mkdir(parents=True, exist_ok=True)
        target = output / model / "model.safetensors"
        save_file({k: converted(k, v) for k, v in state.items()}, target, metadata={"source": file, "sha256": digest})
        (output / model / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        written = load_file(target)
        assert written.keys() == state.keys()
        for name, tensor in state.items():
            assert np.isfinite(written[name]).all(), name
            assert np.array_equal(written[name], converted(name, tensor)), name
        print(f"{model}: {len(written)} tensors, {target.stat().st_size / 1e6:.0f} MB, "
              f"{sum(t.numel() for t in state.values()) / 1e6:.1f}M parameters")
        print("  ", {k: v for k, v in config.items() if k != "sources"})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
