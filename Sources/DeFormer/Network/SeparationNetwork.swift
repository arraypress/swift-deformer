//
//  SeparationNetwork.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

import MLX

/// The whole network: down to a small picture of the song, twelve copies of it told apart, and each one back up.
struct SeparationNetwork {

    private let down: [BandDown]
    private let split: SlotSplitter
    private let fusions: [Fusion]
    private let up: [BandUp]
    /// The last step up, one for each stem.
    private let readouts: [BandUp]
    private let type: DType

    init(_ scope: WeightScope, shape: NetworkShape, type: DType) throws {
        let widths = shape.widths, levels = shape.levels, stems = DeFormerModel.stems.count, frames = SpectrumTransform.frames
        let bins = (0..<levels).reduce(SpectrumTransform.bins) { bins, _ in
            zip(Band.all, Band.sizes(bins)).reduce(0) { $0 + $1.0.reduced($1.1) }
        }
        down = try (0..<levels).map { try BandDown(scope["encoder"][$0], widths[$0], widths[$0 + 1]) }
        split = try SlotSplitter(scope["bottleneck"], shape: shape, bins: bins, type: type)
        fusions = try (0..<levels).map { try Fusion(scope["fusions"][$0], widths[levels - $0], frames: frames, type: type) }
        up = try (0..<levels - 1).map { try BandUp(scope["upsamplers"][$0], widths[levels - $0], widths[levels - $0 - 1]) }
        readouts = try (0..<stems).map { try BandUp(scope["upsamplers"][levels - 1]["slots"][$0], widths[1], widths[0]) }
        self.type = type
    }

    /// Four seconds of stereo, `[2, samples]`, to the stems at `wanted`, each `[2, samples]`.
    func callAsFunction(_ audio: MLXArray, wanted: [Int]) -> [MLXArray] {
        var x = SpectrumTransform.forward(audio).asType(type)
        var levels: [(bands: MLXArray, bins: Int)] = []
        for step in down {
            let bins = x.dim(0), (merged, bands) = step(x)
            levels.append((bands, bins))
            x = merged
        }
        let slots = split(x)
        // Each stem goes up on its own: the way up is the same for all, and this keeps memory down.
        return wanted.map { stem in
            var x = slots[stem]
            for (index, level) in levels.reversed().enumerated() {
                x = (index < up.count ? up[index] : readouts[stem])(fusions[index](x, level.bands), bins: level.bins)
            }
            let sound = SpectrumTransform.inverse(x)
            eval(sound)
            return sound
        }
    }
}

/// Gives every stem its own copy of the picture, and lets the copies settle who has what.
struct SlotSplitter {

    private let expand: Dense
    private let embed: MLXArray
    private let layers: [(time: StreamAttention, frequency: StreamAttention, after: FeedForward)]
    private let contract: Dense
    private let scale: MLXArray
    private let shift: MLXArray
    private let slots = DeFormerModel.stems.count

    init(_ scope: WeightScope, shape: NetworkShape, bins: Int, type: DType) throws {
        let slots = DeFormerModel.stems.count, width = shape.slotWidth, outer = shape.widths[shape.levels]
        expand = try Dense(scope["expand"], outer, slots * width)
        embed = try scope.tensor("embed", slots, 1, 1, width)
        scale = try scope.tensor("affine_scale", slots, 1, 1, outer)
        shift = try scope.tensor("affine_shift", slots, 1, 1, outer)
        contract = try Dense(scope["contract"], width, outer)
        layers = try (0..<shape.layers).map { index in
            let block = scope["blocks"][index]
            return (try StreamAttention(block["time_attn"], width, streams: slots, length: SpectrumTransform.frames, type: type),
                    try StreamAttention(block["freq_attn"], width, streams: slots, length: bins, type: type),
                    try FeedForward(block["mlp"], width))
        }
    }

    /// `[bins, frames, width]` to `[slots, bins, frames, width]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (bins, frames) = (x.dim(0), x.dim(1))
        var h = expand(x).reshaped(bins, frames, slots, -1).transposed(2, 0, 1, 3) + embed
        for layer in layers {
            h = Self.inSlices(h.transposed(1, 0, 2, 3).reshaped(bins, slots * frames, -1), layer.time.callAsFunction)
                .reshaped(bins, slots, frames, -1).transposed(1, 0, 2, 3)
            h = Self.inSlices(h.transposed(2, 0, 1, 3).reshaped(frames, slots * bins, -1), layer.frequency.callAsFunction)
                .reshaped(frames, slots, bins, -1).transposed(1, 2, 0, 3)
            h = Self.inSlices(h, size: 1, layer.after.callAsFunction)
        }
        return contract(h) * scale + shift
    }

    /// Runs `body` over a few rows at a time: rows do not affect each other, and memory stays low.
    private static func inSlices(_ x: MLXArray, size: Int = 32, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let parts = stride(from: 0, to: x.dim(0), by: size).map { start -> MLXArray in
            let part = body(x[start..<min(start + size, x.dim(0))])
            eval(part)
            return part
        }
        return concatenated(parts, axis: 0)
    }
}

/// Joins a stem on its way up with what the song looked like at that level.
struct Fusion {

    private let attention: StreamAttention
    private let after: FeedForward
    private let project: Dense

    init(_ scope: WeightScope, _ width: Int, frames: Int, type: DType) throws {
        attention = try StreamAttention(scope["attn"], width, streams: 2, length: frames, type: type)
        after = try FeedForward(scope["mlp"], width)
        project = try Dense(scope["proj"], 2 * width, width)
    }

    /// Both `[bins, frames, width]`.
    func callAsFunction(_ x: MLXArray, _ song: MLXArray) -> MLXArray {
        let frames = x.dim(1), h = after(attention(concatenated([x, song], axis: 1)))
        return project(concatenated([h[0..., 0..<frames], h[0..., frames...]], axis: -1))
    }
}
