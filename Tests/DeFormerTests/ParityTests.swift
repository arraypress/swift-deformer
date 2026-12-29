//
//  ParityTests.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  The port against Meta's own code. Needs the weights and the output of
//  Tools/reference.py:
//
//      DEFORMER_WEIGHTS=<folder of stems-deformer-*> DEFORMER_REFERENCE=<folder> swift test -c release -Xswiftc -enable-testing --filter ParityTests
//

import Foundation
import MLX
import Testing
@testable import DeFormer

private let environment = ProcessInfo.processInfo.environment
private let weights = environment["DEFORMER_WEIGHTS"].map { URL(fileURLWithPath: $0) }
private let reference = environment["DEFORMER_REFERENCE"].map { URL(fileURLWithPath: $0) }

private func has(_ file: String) -> Bool {
    weights != nil && reference.map { FileManager.default.fileExists(atPath: $0.appendingPathComponent(file).path) } == true
}

private func floats(_ file: String) throws -> [Float] {
    try Data(contentsOf: #require(reference).appendingPathComponent(file)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

private func halves(_ x: [Float]) -> [[Float]] { [Array(x[..<(x.count / 2)]), Array(x[(x.count / 2)...])] }

/// How far `x` is from `truth`, in decibels below it.
private func decibels(_ x: [Float], from truth: ArraySlice<Float>) -> Double {
    let signal = truth.reduce(0.0) { $0 + Double($1) * Double($1) }
    let error = zip(x, truth).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
    return 10 * log10(signal / max(error, 1e-30))
}

/// How loud `x` is.
private func level(_ x: ArraySlice<Float>) -> Double {
    10 * log10(x.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(x.count) + 1e-30)
}

private func check(_ made: [[[Float]]], against truth: [Float], of song: [Float], _ label: String) {
    #expect(made.count == DeFormerModel.stems.count)
    let size = song.count
    #expect(truth.count == made.count * size)
    for (index, name) in DeFormerModel.stems.enumerated() {
        let wanted = truth[index * size..<(index + 1) * size]
        let difference = decibels(made[index].flatMap { $0 }, from: wanted), below = level(wanted) - level(song[...])
        print("\(label) \(name): \(String(format: "%.1f dB from Meta's, %.0f dB from the song's level", difference, below))")
        // A stem the song does not have is nearly silent; it is held to the error, not to itself.
        #expect(difference > 40 || difference - below > 60)
    }
}

@Suite(.serialized) struct ParityTests {

    /// One four-second window.
    @Test(arguments: DeFormerModel.allCases, DeFormerPrecision.allCases)
    func windowMatchesMeta(model: DeFormerModel, precision: DeFormerPrecision) async throws {
        guard has("\(model.rawValue)-window.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(model.folderName)
        let separator = try DeFormerSeparator(model, folder: folder, options: DeFormerOptions(precision: precision))
        let window = try floats("window.f32")
        GPU.resetPeakMemory()
        let made = await separator.window(halves(window))
        check(made, against: try floats("\(model.rawValue)-window.f32"), of: window, "\(model.rawValue) \(precision.rawValue)")
        print("\(model.rawValue) \(precision.rawValue): peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB")
        Memory.clearCache()
    }

    /// A whole clip at another rate: resampling, windows and their weights.
    @Test func songMatchesMeta() async throws {
        guard has("small-song.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(DeFormerModel.small.folderName), song = try floats("song.f32")
        let made = try await DeFormerSeparator(.small, folder: folder).separate(halves(song), sampleRate: 48_000)
        #expect(made.stems.map(\.name) == DeFormerModel.stems)
        check(made.stems.map(\.channels), against: try floats("small-song.f32"), of: song, "whole clip")
    }

    /// Asking for some of the stems gives the same as asking for them all.
    @Test func fewerStemsAreTheSameStems() async throws {
        guard has("window.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(DeFormerModel.small.folderName), window = halves(try floats("window.f32"))
        let all = try await DeFormerSeparator(.small, folder: folder).window(window)
        let some = try DeFormerSeparator(.small, folder: folder, options: DeFormerOptions(stems: ["strings", "bass"]))
        #expect(some.stems == ["bass", "strings"])
        let made = await some.window(window)
        #expect(made == [all[1], all[11]])
    }
}
