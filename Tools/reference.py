"""What Meta's own code makes of a clip, for ParityTests.

    python Tools/reference.py <clone of facebookresearch/DeFormer> <folder of .pt files> <48 kHz stereo clip> <output folder>

On the CPU in 32-bit floats. Writes raw float32: the clip, one four-second
window of it, and what each model answers; the small model also does the whole clip.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1])
from deformer import DeFormer, Separator, load_model, read_audio  # noqa: E402


def one_stem_at_a_time(self, x, levels, rows_per_item, summed_readout=False):
    """DeFormer._decode with the stems in turn rather than as one batch: the same layers, a twelfth of the memory."""
    made = []
    for slot in range(rows_per_item):
        h = x[slot:slot + 1]
        for fusion, upsample, (skip, sizes, sizes_in) in zip(self.fusions, self.upsamplers, reversed(levels)):
            step = upsample.slots[slot] if hasattr(upsample, "slots") else upsample
            h = step(fusion(h, skip), sizes, sizes_in)
        made.append(h)
    return torch.cat(made)


DeFormer._decode = one_stem_at_a_time

FILES = {"small": "deformer_s.pt", "medium": "deformer_m.pt", "paper": "deformer_paper.pt", "paper-tuned": "deformer_paper_adv.pt"}
source, clip, output = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
wanted = sys.argv[5:] or list(FILES)
output.mkdir(parents=True, exist_ok=True)


def save(name: str, tensor: torch.Tensor) -> None:
    tensor.detach().float().contiguous().numpy().tofile(output / f"{name}.f32")


song, rate = read_audio(clip)
assert rate == 48_000 and song.shape[0] == 2, (rate, song.shape)
save("song", song)
window = song[:, 48_000:48_000 + 176_400]
save("window", window)
with torch.no_grad():
    for name in wanted:
        model = load_model(source / FILES[name])
        save(f"{name}-window", model(window[None])[0])
        if name == "small":
            made = Separator(model).separate(song, rate)
            save("small-song", torch.stack(list(made.values())))
        print(name, "done", flush=True)
