//
//  WindowPlan.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  How a song is cut into four-second windows and put back together.
//

import Foundation

enum WindowPlan {

    /// Four seconds: the only length the network takes.
    static let length = 176_400

    /// Where the windows over `samples` start; the last one ends with the song.
    static func starts(_ samples: Int, overlap: Double) -> [Int] {
        let hop = max(1, Int((Double(length) * (1 - overlap)).rounded(.toNearestOrEven)))
        var starts = Array(stride(from: 0, through: max(samples - length, 0), by: hop))
        if let last = starts.last, last + length < samples { starts.append(samples - length) }
        return starts
    }

    /// A window's weight at each of its samples: a Hann curve that never quite reaches nothing.
    static let weights: [Float] = (0..<length).map {
        max(0.01, Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(length))))
    }
}
