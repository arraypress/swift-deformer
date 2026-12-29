//
//  DeFormerPrecision.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

/// The numbers the network calculates in.
public enum DeFormerPrecision: String, CaseIterable, Sendable {
    /// 16-bit floats.
    case half
    /// 32-bit floats: twice the memory.
    case full
}
