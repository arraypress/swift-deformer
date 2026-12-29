//
//  AudioFileReader.swift
//  DeFormer
//
//  Created by David Sherlock on 2026.
//

import AVFoundation

/// Reads anything AVFoundation decodes.
enum AudioFileReader {

    /// The first two channels (or the only one), and the rate.
    static func read(_ url: URL) throws -> (channels: [[Float]], sampleRate: Double) {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard file.length > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw DeFormerError.badAudio
        }
        try file.read(into: buffer)
        guard let data = buffer.floatChannelData, buffer.frameLength > 0 else { throw DeFormerError.badAudio }
        let channels = (0..<min(2, Int(format.channelCount))).map {
            Array(UnsafeBufferPointer(start: data[$0], count: Int(buffer.frameLength)))
        }
        return (channels, format.sampleRate)
    }
}
