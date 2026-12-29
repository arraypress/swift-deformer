//
//  StreamAttention.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// Attention over several streams laid end to end. What tells them apart is where each moment
/// sits: half of a head turns with its place in the whole line, half with its place in its stream.
struct StreamAttention {

    private let norm: LayerScale
    private let queryKeyValue: Dense
    private let out: Dense
    private let queryScale: MLXArray
    private let keyScale: MLXArray
    private let heads: Int
    private let cosine: MLXArray
    private let sine: MLXArray

    init(_ scope: WeightScope, _ width: Int, streams: Int, length: Int, type: DType) throws {
        let heads = Self.heads(width), size = width / heads
        norm = try LayerScale(scope["norm"], width)
        queryKeyValue = try Dense(scope["attn"]["qkv"], width, 3 * width)
        out = try Dense(scope["attn"]["out"], width, width)
        queryScale = try scope["attn"]["q_norm"].tensor("scale", size)
        keyScale = try scope["attn"]["k_norm"].tensor("scale", size)
        let angles = Self.angles(streams: streams, length: length, size: size)
        cosine = MLXArray(angles.map { Float(cos($0)) }, [streams * length, size / 2]).asType(type)
        sine = MLXArray(angles.map { Float(sin($0)) }, [streams * length, size / 2]).asType(type)
        self.heads = heads
    }

    /// `[rows, streams · length, width]`
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (rows, length) = (x.dim(0), x.dim(1))
        let parts = queryKeyValue(norm(x)).reshaped(rows, length, 3, heads, -1).transposed(2, 0, 3, 1, 4)
        let found = MLXFast.scaledDotProductAttention(
            queries: turned(rmsNorm(parts[0], weight: queryScale, eps: 1e-6)),
            keys: turned(rmsNorm(parts[1], weight: keyScale, eps: 1e-6)), values: parts[2], scale: scale, mask: .none)
        return x + out(found.transposed(0, 2, 1, 3).reshaped(rows, length, -1))
    }

    private var scale: Float { 1 / Float(queryScale.dim(0)).squareRoot() }

    /// Turns each pair of neighbouring numbers by its angle.
    private func turned(_ x: MLXArray) -> MLXArray {
        let pairs = x.reshaped(x.shape.dropLast() + [-1, 2])
        return stacked(rotate([pairs[.ellipsis, 0], pairs[.ellipsis, 1], cosine, sine]), axis: -1).reshaped(x.shape)
    }

    /// The number of heads whose size is a multiple of four and nearest 64; the most, if two are as near.
    static func heads(_ width: Int) -> Int {
        (1...width).filter { width % $0 == 0 && width / $0 % 4 == 0 }
            .min { (abs(width / $0 - 64), -$0) < (abs(width / $1 - 64), -$1) } ?? 1
    }

    /// `[position][pair]`, laid flat.
    static func angles(streams: Int, length: Int, size: Int) -> [Double] {
        let speeds = (0..<size / 4).map { 1 / pow(10_000, Double(2 * $0) / Double(size / 2)) }
        return (0..<streams * length).flatMap { place in
            speeds.map { Double(place) * $0 } + speeds.map { Double(place % length) * $0 }
        }
    }
}

/// Turns the points (x, y) by the angles with this cosine and sine, as one GPU operation.
private let rotate: @Sendable ([MLXArray]) -> [MLXArray] = compile { parts in
    let (x, y, cosine, sine) = (parts[0], parts[1], parts[2], parts[3])
    return [x * cosine - y * sine, y * cosine + x * sine]
}
