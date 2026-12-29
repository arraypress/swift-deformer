//
//  DeFormerSeparator.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  Meta's DeFormer on the GPU: a native port of
//  github.com/facebookresearch/DeFormer (CC BY-NC 4.0; see LICENSE).
//

import Foundation
import MLX

/// Takes songs apart into twelve families of instrument.
///
/// ```swift
/// let separator = try DeFormerSeparator(.medium, folder: weights)
/// let song = try await separator.separate([left, right], sampleRate: 44_100)
/// song["strings"]      // [left, right]
/// ```
///
/// Songs may be mono or stereo, at any rate; stems come back in stereo, at
/// the song's rate and exactly its length.
public actor DeFormerSeparator {

    public nonisolated let model: DeFormerModel
    /// The stems it makes, in the model's order.
    public nonisolated let stems: [String]
    public nonisolated let overlap: Double

    private let network: SeparationNetwork
    private let wanted: [Int]

    /// - Parameters:
    ///   - model: Which model.
    ///   - folder: Where its files are (``DeFormerModel/fileNames``).
    ///   - options: What to make and how.
    /// - Throws: ``DeFormerError``.
    public init(_ model: DeFormerModel, folder: URL, options: DeFormerOptions = DeFormerOptions()) throws {
        let known = DeFormerModel.stems, asked = options.stems ?? known
        if let unknown = asked.first(where: { !known.contains($0) }) { throw DeFormerError.unknownStem(unknown, known: known) }
        guard !asked.isEmpty else { throw DeFormerError.badOption("no stems were asked for") }
        guard options.overlap >= 0, options.overlap < 1 else { throw DeFormerError.badOption("overlap is from 0 up to, not including, 1") }
        self.model = model
        wanted = known.indices.filter { asked.contains(known[$0]) }
        stems = wanted.map { known[$0] }
        overlap = options.overlap
        let type: DType = options.precision == .full ? .float32 : .float16
        network = try SeparationNetwork(WeightScope(contentsOf: folder.appendingPathComponent("model.safetensors"), type: type),
                                        shape: model.shape, type: type)
    }

    /// Takes the song in an audio file apart: ``separate(_:sampleRate:progress:)``.
    public func separate(contentsOf url: URL, progress: (@Sendable (Double) -> Void)? = nil) async throws -> DeFormerStems {
        let (channels, sampleRate) = try AudioFileReader.read(url)
        return try await separate(channels, sampleRate: sampleRate, progress: progress)
    }

    /// Takes a song apart.
    ///
    /// - Parameters:
    ///   - channels: One or two channels of equal length.
    ///   - progress: Called with how much is done, 0 to 1.
    /// - Throws: ``DeFormerError/badAudio``, or `CancellationError`.
    public func separate(_ channels: [[Float]], sampleRate: Double,
                         progress: (@Sendable (Double) -> Void)? = nil) async throws -> DeFormerStems {
        guard (1...2).contains(channels.count), let count = channels.first?.count, count > 0,
              channels.allSatisfy({ $0.count == count }), sampleRate >= 1 else { throw DeFormerError.badAudio }
        // Freed buffers are handed back rather than hoarded.
        let cacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 1 << 30
        defer {
            Memory.cacheLimit = cacheLimit
            Memory.clearCache()
        }
        let rate = Int(sampleRate.rounded())
        let song = Self.resampled(channels.count == 2 ? channels : [channels[0], channels[0]], from: rate, to: SpectrumTransform.sampleRate)
        let found = try separateAtModelRate(song, progress: progress).map { stem in
            Self.resampled(stem, from: SpectrumTransform.sampleRate, to: rate).map {
                Array($0.prefix(count)) + [Float](repeating: 0, count: max(0, count - $0.count))
            }
        }
        return DeFormerStems(stems: zip(stems, found).map { .init(name: $0, channels: $1) }, sampleRate: sampleRate)
    }

    private static func resampled(_ channels: [[Float]], from source: Int, to target: Int) -> [[Float]] {
        guard source != target else { return channels }
        let resampler = Resampler(from: source, to: target)
        return channels.map { resampler(MLXArray($0, [1, $0.count])).asArray(Float.self) }
    }

    /// Every wanted stem, in order, each `[side][sample]`.
    private func separateAtModelRate(_ song: [[Float]], progress: (@Sendable (Double) -> Void)?) throws -> [[[Float]]] {
        let samples = song[0].count, length = WindowPlan.length, weights = WindowPlan.weights
        let long = song.map { $0 + [Float](repeating: 0, count: max(0, length - samples)) }, end = long[0].count
        let starts = WindowPlan.starts(end, overlap: overlap)
        var sums = wanted.map { _ in [[Float]](repeating: [Float](repeating: 0, count: end), count: 2) }
        var total = [Float](repeating: 0, count: end)
        for (index, start) in starts.enumerated() {
            try Task.checkCancellation()
            for (stem, sides) in window(long.map { Array($0[start..<start + length]) }).enumerated() {
                for side in 0..<2 {
                    for i in 0..<length { sums[stem][side][start + i] += sides[side][i] * weights[i] }
                }
            }
            for i in 0..<length { total[start + i] += weights[i] }
            progress?(Double(index + 1) / Double(starts.count))
        }
        return sums.map { sides in sides.map { side in (0..<samples).map { side[$0] / total[$0] } } }
    }

    /// One window of exactly four seconds: every wanted stem, each `[side][sample]`.
    func window(_ sides: [[Float]]) -> [[[Float]]] {
        network(MLXArray(sides[0] + sides[1], [2, WindowPlan.length]), wanted: wanted).map { stem in
            (0..<2).map { stem[$0].asArray(Float.self) }
        }
    }
}
