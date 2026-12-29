//
//  DeFormerModel+Facts.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//
//  What the checkpoints' own configurations say of them.
//

extension DeFormerModel {

    /// The stems every model makes, in order.
    public static let stems = ["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
                               "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"]

    /// The folder its weights come in.
    public var folderName: String { "stems-deformer-\(rawValue)" }

    /// The files that folder holds.
    public var fileNames: [String] { ["model.safetensors"] }

    var shape: NetworkShape {
        switch self {
        case .small: NetworkShape(widths: [4, 256, 512], slotWidth: 512, layers: 6)
        case .medium: NetworkShape(widths: [4, 256, 768], slotWidth: 768, layers: 12)
        case .paper, .paperTuned: NetworkShape(widths: [4, 240, 480, 960], slotWidth: 896, layers: 6)
        }
    }
}
