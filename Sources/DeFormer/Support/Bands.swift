//
//  Bands.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  How a spectrum is cut into low, middle and high bands, each with its own
//  share of the detail (SCNet's sparse sampling).
//

struct Band: Equatable {
    let stride: Int
    let kernel: Int
    /// Gated layers that refine it.
    let depth: Int

    static let all = [Band(stride: 1, kernel: 3, depth: 3), Band(stride: 4, kernel: 4, depth: 2), Band(stride: 16, kernel: 16, depth: 1)]

    /// How many of `bins` fall in each band.
    static func sizes(_ bins: Int) -> [Int] {
        let low = Int((Double(bins) * 0.175).rounded(.up)), middle = Int((Double(bins) * (0.175 + 0.392)).rounded(.up))
        return [low, middle - low, bins - middle]
    }

    /// Silence added below and above `bins` before the convolution.
    func padding(_ bins: Int) -> (Int, Int) {
        let total = stride == 1 ? kernel - 1 : (stride - bins % stride) % stride
        return (total / 2, total - total / 2)
    }

    /// The bins that are left after it.
    func reduced(_ bins: Int) -> Int {
        let (below, above) = padding(bins)
        return (bins + below + above - kernel) / stride + 1
    }
}
