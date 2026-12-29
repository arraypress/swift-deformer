//
//  PartsTests.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  Everything that can be checked without the weights.
//

import Foundation
import MLX
import Testing
@testable import DeFormer

@Suite struct PartsTests {

    @Test func bandsCoverTheSpectrum() {
        #expect(Band.sizes(2049) == [359, 803, 887])
        #expect(zip(Band.all, Band.sizes(2049)).map { $0.reduced($1) } == [359, 201, 56])
        #expect(Band.sizes(616).reduce(0, +) == 616)
    }

    @Test func headsAreNearestSixtyFour() {
        #expect([240, 256, 480, 512, 768, 896, 960].map(StreamAttention.heads) == [4, 4, 8, 8, 12, 14, 15])
    }

    @Test func windowsReachTheEnd() {
        let length = WindowPlan.length
        #expect(WindowPlan.starts(length, overlap: 0.5) == [0])
        #expect(WindowPlan.starts(2 * length, overlap: 0) == [0, length])
        #expect(WindowPlan.starts(2 * length + 7, overlap: 0.5) == [0, length / 2, length, length + 7])
        for overlap in [0, 0.25, 0.5, 0.75, 0.9] {
            #expect(WindowPlan.starts(1_000_003, overlap: overlap).last == 1_000_003 - length)
        }
    }

    @Test func spectrogramComesBack() {
        #expect(SpectrumTransform.frames == 174)
        let sound = (0..<2 * WindowPlan.length).map { sin(Float($0) * 0.03) + 0.3 * cos(Float($0) * 0.41) }
        let back = SpectrumTransform.inverse(SpectrumTransform.forward(MLXArray(sound, [2, WindowPlan.length])))
        #expect(back.shape == [2, WindowPlan.length])
        #expect(abs(back - MLXArray(sound, [2, WindowPlan.length])).max().item(Float.self) < 1e-4)
    }

    @Test func badChoicesAreRefused() {
        let nowhere = URL(fileURLWithPath: "/nowhere")
        #expect(throws: DeFormerError.unknownStem("banjo", known: DeFormerModel.stems)) {
            try DeFormerSeparator(.small, folder: nowhere, options: DeFormerOptions(stems: ["banjo"]))
        }
        #expect(throws: DeFormerError.self) { try DeFormerSeparator(.small, folder: nowhere, options: DeFormerOptions(overlap: 1)) }
        #expect(throws: DeFormerError.fileMissing("/nowhere/model.safetensors")) { try DeFormerSeparator(.small, folder: nowhere) }
    }
}
