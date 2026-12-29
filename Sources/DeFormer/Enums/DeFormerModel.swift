//
//  DeFormerModel.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

/// Meta's four DeFormer checkpoints.
public enum DeFormerModel: String, CaseIterable, Sendable {
    /// DeFormer-S: 46M parameters.
    case small
    /// DeFormer-M: 152.5M parameters, the best of the four in Meta's own scores.
    case medium
    /// The model of the paper: 155.8M parameters.
    case paper
    /// The paper's model after adversarial fine-tuning.
    case paperTuned = "paper-tuned"
}
