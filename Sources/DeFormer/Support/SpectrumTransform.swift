//
//  SpectrumTransform.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  The spectrogram the network works on, and the way back: PyTorch's centred,
//  normalised transform with a flat window.
//

import MLX

enum SpectrumTransform {

    static let sampleRate = 44_100
    static let size = 4096
    static let hop = 1024
    static let bins = size / 2 + 1

    /// Silence after a window of the song, which settles how many frames there are.
    static let tail: Int = {
        let pad = hop - WindowPlan.length % hop
        return (WindowPlan.length + pad) / hop % 2 == 0 ? pad + hop : pad
    }()
    static let frames = (WindowPlan.length + tail) / hop + 1

    /// `[2, samples]` to `[bins, frames, 4]`: left's real and imaginary parts, then right's.
    static func forward(_ audio: MLXArray) -> MLXArray {
        let x = mirrored(padded(audio, widths: [0, [0, tail]]), by: size / 2)
        let index = MLXArray(0..<Int32(frames)).expandedDimensions(axis: 1) * Int32(hop) + MLXArray(0..<Int32(size))
        let spectrum = rfft(x.take(index, axis: 1)) / Float(size).squareRoot()
        return stacked([spectrum[0].realPart(), spectrum[0].imaginaryPart(),
                        spectrum[1].realPart(), spectrum[1].imaginaryPart()], axis: -1).transposed(1, 0, 2)
    }

    /// `[bins, frames, 4]` back to `[2, samples]`.
    static func inverse(_ x: MLXArray) -> MLXArray {
        let parts = x.asType(.float32).transposed(2, 1, 0)
        // The first and last bins of a real signal have no imaginary part.
        var real = [Float](repeating: 1, count: bins)
        (real[0], real[bins - 1]) = (0, 0)
        let mask = MLXArray(real)
        let spectrum = stacked([parts[0] + (parts[1] * mask).asImaginary(), parts[2] + (parts[3] * mask).asImaginary()])
        let sum = overlapped(irfft(spectrum, n: size) * Float(size).squareRoot())
        let weight = overlapped(MLXArray.ones([1, frames, size]))
        let kept = size / 2..<size / 2 + WindowPlan.length
        return sum[0..., kept] / weight[0..., kept]
    }

    /// `[n, samples]` with `count` more each side, mirrored about the ends.
    private static func mirrored(_ x: MLXArray, by count: Int) -> MLXArray {
        let last = x.dim(1) - 1
        let index = Array((1...count).reversed()) + Array(0...last) + (1...count).map { last - $0 }
        return x.take(MLXArray(index.map(Int32.init)), axis: 1)
    }

    /// Adds frames up where they overlap, a hop-long piece at a time.
    private static func overlapped(_ x: MLXArray) -> MLXArray {
        let (n, count, pieces) = (x.dim(0), x.dim(1), size / hop)
        let cut = x.reshaped(n, count, pieces, hop)
        var sum = MLXArray.zeros([n, count + pieces - 1, hop])
        for piece in 0..<pieces {
            sum = sum + padded(cut[0..., 0..., piece], widths: [0, [piece, pieces - 1 - piece], 0])
        }
        return sum.reshaped(n, -1)
    }
}
