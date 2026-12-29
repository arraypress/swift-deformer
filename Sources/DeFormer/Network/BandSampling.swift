//
//  BandSampling.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

import MLX

/// One step down: each band loses detail at its own rate, is refined over time, and the bands are merged.
struct BandDown {

    private let bands: [(band: Band, weight: MLXArray, bias: MLXArray, layers: [GatedLayer])]
    private let merge: (weight: MLXArray, bias: MLXArray)

    init(_ scope: WeightScope, _ input: Int, _ output: Int) throws {
        bands = try Band.all.enumerated().map { index, band in
            let convolution = scope["band_convs"][index], mixer = scope["band_mixers"][index]["layers"]
            return (band, try convolution.tensor("weight", output, band.kernel, 1, input), try convolution.tensor("bias", output),
                    try (0..<band.depth).map { try GatedLayer(mixer[$0], output) })
        }
        merge = (try scope["merge"].tensor("weight", output, 3, 3, output), try scope["merge"].tensor("bias", output))
    }

    /// `[bins, frames, input]` to `[fewer bins, frames, output]`, and the same before merging, for the way back up.
    func callAsFunction(_ x: MLXArray) -> (merged: MLXArray, bands: MLXArray) {
        var from = 0
        let parts = zip(bands, Band.sizes(x.dim(0))).map { step, size in
            let (below, above) = step.band.padding(size)
            let band = padded(x[from..<from + size], widths: [[below, above], 0, 0]).expandedDimensions(axis: 0)
            from += size
            let rows = (conv2d(band, step.weight, stride: [step.band.stride, 1]) + step.bias)[0]
            return gelu(step.layers.reduce(rows) { $0 + $1($0) })
        }
        let whole = concatenated(parts, axis: 0)
        return ((conv2d(whole.expandedDimensions(axis: 0), merge.weight, padding: 1) + merge.bias)[0], whole)
    }
}

/// One step up: each band regains its detail.
struct BandUp {

    private let bands: [(band: Band, weight: MLXArray, bias: MLXArray)]

    init(_ scope: WeightScope, _ input: Int, _ output: Int) throws {
        bands = try Band.all.enumerated().map { index, band in
            let convolution = scope["band_convs"][index]
            return (band, try convolution.tensor("weight", output, band.kernel, 1, input), try convolution.tensor("bias", output))
        }
    }

    /// `[fewer bins, frames, input]` to `[bins, frames, output]`.
    func callAsFunction(_ x: MLXArray, bins: Int) -> MLXArray {
        var from = 0
        return concatenated(zip(bands, Band.sizes(bins)).map { step, target in
            let size = step.band.reduced(target)
            let band = x[from..<from + size].expandedDimensions(axis: 0)
            from += size
            let up = (convTransposed2d(band, step.weight, stride: [step.band.stride, 1]) + step.bias)[0]
            let start = (up.dim(0) - target) / 2
            return up[start..<start + target]
        }, axis: 0)
    }
}

/// Refines each row of `[rows, frames, width]` over time, through a gate.
struct GatedLayer {

    private let normIn: LayerScale
    private let expand: FrameConvolution
    private let depthwise: FrameConvolution
    private let normHidden: LayerScale
    private let project: FrameConvolution

    init(_ scope: WeightScope, _ width: Int) throws {
        let hidden = width / 4
        normIn = try LayerScale(scope["norm_in"], width)
        expand = try FrameConvolution(scope["expand"], width, 2 * hidden, kernel: 3)
        depthwise = try FrameConvolution(scope["depthwise"], hidden, hidden, kernel: 3, groups: hidden)
        normHidden = try LayerScale(scope["norm_hidden"], hidden)
        project = try FrameConvolution(scope["project"], hidden, width, kernel: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let halves = expand(normIn.overRows(x)).split(parts: 2, axis: -1)
        let h = normHidden.overRows(depthwise(halves[0] * sigmoid(halves[1])))
        return project(h * sigmoid(h))
    }
}
