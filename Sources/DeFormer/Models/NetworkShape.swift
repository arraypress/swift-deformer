//
//  NetworkShape.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

/// What differs between the checkpoints.
struct NetworkShape: Equatable {
    /// Channels of the spectrogram, then the width after each halving of detail.
    let widths: [Int]
    /// The width each stem has while the stems are being told apart.
    let slotWidth: Int
    /// How many layers do that.
    let layers: Int

    var levels: Int { widths.count - 1 }
}
