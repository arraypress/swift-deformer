//
//  DeFormerOptions.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

/// Everything about a run that can be chosen; the defaults are Meta's.
public struct DeFormerOptions: Sendable, Equatable {
    /// Only these stems. The twelve are separated together, but only these are decoded, which saves work and memory.
    public var stems: [String]?
    /// How much of each four-second window the next one shares, from 0 up to but not including 1.
    public var overlap: Double
    public var precision: DeFormerPrecision

    public init(stems: [String]? = nil, overlap: Double = 0.5, precision: DeFormerPrecision = .half) {
        self.stems = stems
        self.overlap = overlap
        self.precision = precision
    }
}
