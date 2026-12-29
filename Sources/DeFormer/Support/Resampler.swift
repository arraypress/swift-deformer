//
//  Resampler.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  Windowed-sinc resampling with torchaudio's default arithmetic.
//

import Foundation
import MLX

struct Resampler {

    private static let zeros = 6.0, rolloff = 0.99

    private let from: Int
    private let to: Int
    private let half: Int
    private let kernel: MLXArray

    init(from source: Int, to target: Int) {
        let divisor = Self.commonDivisor(source, target)
        let (from, to) = (source / divisor, target / divisor)
        let base = Double(min(from, to)) * Self.rolloff
        let half = Int((Self.zeros * Double(from) / base).rounded(.up))
        let taps = (0..<to).flatMap { phase in
            (-half..<half + from).map { i -> Float in
                let t = min(Self.zeros, max(-Self.zeros, (Double(i) / Double(from) - Double(phase) / Double(to)) * base))
                let sinc = t == 0 ? 1 : sin(t * .pi) / (t * .pi)
                return Float(sinc * pow(cos(t * .pi / Self.zeros / 2), 2) * base / Double(from))
            }
        }
        (self.from, self.to, self.half) = (from, to, half)
        kernel = MLXArray(taps, [to, 2 * half + from, 1])
    }

    /// `[channels, samples]` at the new rate.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let wide = padded(x.expandedDimensions(axis: -1), widths: [0, [half, half + from], 0])
        return conv1d(wide, kernel, stride: from).reshaped(x.dim(0), -1)[0..., 0..<((to * x.dim(1) + from - 1) / from)]
    }

    private static func commonDivisor(_ a: Int, _ b: Int) -> Int { b == 0 ? a : commonDivisor(b, a % b) }
}
