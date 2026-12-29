//
//  Layers.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  The small layers the network is built from, made straight from the weights.
//

import MLX

/// `x · W + b`
struct Dense {
    let weight: MLXArray
    let bias: MLXArray

    init(_ scope: WeightScope, _ input: Int, _ output: Int) throws {
        weight = try scope.tensor("weight", output, input).T
        bias = try scope.tensor("bias", output)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { addMM(bias, x, weight) }
}

/// Layer normalisation with a learned scale and offset.
struct LayerScale {
    let weight: MLXArray
    let bias: MLXArray

    init(_ scope: WeightScope, _ width: Int) throws {
        weight = try scope.tensor("weight", width)
        bias = try scope.tensor("bias", width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { layerNorm(x, weight: weight, bias: bias, eps: 1e-5) }

    /// Over the whole of each row of `[rows, frames, width]` at once, then scaled by channel.
    func overRows(_ x: MLXArray) -> MLXArray {
        layerNorm(x.reshaped(x.dim(0), -1), eps: 1e-5).reshaped(x.shape) * weight + bias
    }
}

/// A convolution over frames, `[rows, frames, width]`.
struct FrameConvolution {
    let weight: MLXArray
    let bias: MLXArray
    let groups: Int

    init(_ scope: WeightScope, _ input: Int, _ output: Int, kernel: Int, groups: Int = 1) throws {
        weight = try scope.tensor("weight", output, kernel, input / groups)
        bias = try scope.tensor("bias", output)
        self.groups = groups
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv1d(x, weight, padding: weight.dim(1) / 2, groups: groups) + bias
    }
}

/// Normalise, widen, bend, narrow, and add what came in.
struct FeedForward {
    let norm: LayerScale
    let widen: Dense
    let narrow: Dense

    init(_ scope: WeightScope, _ width: Int) throws {
        norm = try LayerScale(scope["norm"], width)
        widen = try Dense(scope["mlp"][0], width, 4 * width)
        narrow = try Dense(scope["mlp"][2], 4 * width, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { x + narrow(gelu(widen(norm(x)))) }
}

/// The exact GELU, as one GPU operation.
let gelu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    x * (1 + erf(x * Float(0.5).squareRoot())) / 2
}
