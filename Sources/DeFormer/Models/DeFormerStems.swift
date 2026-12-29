//
//  DeFormerStems.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

/// A song taken apart.
public struct DeFormerStems: Sendable {

    public struct Stem: Sendable {
        public let name: String
        /// Left and right.
        public let channels: [[Float]]
    }

    /// The stems, in the model's order.
    public let stems: [Stem]
    public let sampleRate: Double

    public subscript(_ name: String) -> [[Float]]? { stems.first { $0.name == name }?.channels }
}
