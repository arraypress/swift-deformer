# swift-deformer

Takes a song apart into **twelve families of instrument** on Apple silicon: drums, bass, vocals, piano,
acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, sound effects and strings.

> **Non-commercial use only.** This is a native MLX port of Meta's
> [DeFormer](https://github.com/facebookresearch/DeFormer). Meta's code and weights are both CC BY-NC 4.0, and so is this package.

```swift
import DeFormer

let separator = try DeFormerSeparator(.small, folder: weights)
let song = try await separator.separate(contentsOf: url)
song["strings"]      // [left, right]
```

Mono or stereo, any rate; stems come back in stereo, at the song's rate and exactly its length.

## Models

| Model | Meta's name | Parameters | Weights |
|---|---|---|---|
| `.small` | DeFormer-S | 46.0M | 92 MB |
| `.medium` | DeFormer-M | 152.5M | 305 MB |
| `.paper` | DeFormer (paper) | 155.8M | 312 MB |
| `.paperTuned` | DeFormer + adversarial fine-tuning (paper) | 155.8M | 312 MB |

`.medium` scores best in Meta's own tests. Every model is heavy: all twelve stems attend to one another in every layer.
Pitched percussion and sound effects are weak in all four, by Meta's scores as well.

## Options

`DeFormerOptions` has what Meta's `Separator` has, and precision:

- `stems`: only these. They are separated together, but only these are decoded.
- `overlap`: how much of each four-second window the next one shares, from 0 up to 1. The default is Meta's 0.5; 0 is half the work.
- `precision`: `.half` (16-bit, the default) or `.full` (32-bit arithmetic, twice the memory). The weights are 16-bit in both.

Meta's `batch_size` is left out: windows are worked in slices to keep memory low, and a batch would gain nothing.

## Checked against Meta's code

One four-second window of a dance track, against Meta's code on the CPU in 32-bit floats. The figure is how far below each stem the
difference is, over the stems that can be heard in it (drums, bass, vocals and keys; wind in the paper models too):

| Model | `.half` | Peak memory | `.full` | Peak memory |
|---|---|---|---|---|
| `.small` | 51–63 dB | 2.9 GB | 62–75 dB | 5.9 GB |
| `.medium` | 52–62 dB | 3.4 GB | 64–74 dB | 6.8 GB |
| `.paper` | 51–63 dB | 3.0 GB | 66–78 dB | 6.0 GB |
| `.paperTuned` | 51–62 dB | 3.0 GB | 64–75 dB | 6.0 GB |

In the other stems, nearly silent in that clip, the difference is at least 60 dB below the song. A whole nine-second clip at 48 kHz was
compared for `.small` only. Reproduce with `Tools/reference.py` and `ParityTests`.

## Weights

`Tools/convert_weights.py` rewrites Meta's checkpoints ([facebook/DeFormer](https://huggingface.co/facebook/DeFormer)) as 16-bit
safetensors, checks their hashes, and reads every tensor back. They are ready to download at
[arraypress/stems-deformer](https://huggingface.co/arraypress/stems-deformer):

```sh
hf download arraypress/stems-deformer --include "stems-deformer-small/*" --local-dir models
```

## Licence

[CC BY-NC 4.0](LICENSE). DeFormer is by Or Tal and Yossi Adi (Meta):
[paper](https://arxiv.org/abs/2612.27220), [code](https://github.com/facebookresearch/DeFormer). The network was rewritten in Swift for MLX;
the weights are Meta's, in 16-bit floats and MLX's memory order. Not affiliated with or endorsed by Meta.
