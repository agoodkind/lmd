//
//  SpeakerModels.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import CoreML
import Foundation
import LMDServeSupport

private let log = AppLogger.logger(category: "SpeakerModels")
private let signposter = AppLogger.signposter()

struct SpeakerModels {
  private typealias Failure = MediaRecognition.Failure

  private static let directory = URL.applicationSupportDirectory
    .appending(path: "io.goodkind.lmd/diarization")
  private static let classes = 7
  private static let samples = SpeakerTimeline.windowSamples
  private static let rows = SpeakerTimeline.channels
  private let segmentation: MLModel
  private let embedding: MLModel

  init() throws {
    let interval = signposter.beginInterval("SpeakerModels", id: signposter.makeSignpostID())
    defer { signposter.endInterval("SpeakerModels", interval) }
    segmentation = try Self.load("pyannote_segmentation.mlmodelc")
    embedding = try Self.load("wespeaker_v2.mlmodelc")
    log.info("speakers.models_loaded")
  }

  private static func load(_ filename: String) throws -> MLModel {
    let url = directory.appending(path: filename)
    do {
      return try MLModel(contentsOf: url)
    } catch {
      throw Failure.unavailable("Install the FluidInference Core ML model at \(url.path).")
    }
  }

  func analyze(_ url: URL) throws -> SpeakerTimeline {
    let interval = signposter.beginInterval("Diarization", id: signposter.makeSignpostID())
    defer { signposter.endInterval("Diarization", interval) }
    let file = try AVAudioFile(forReading: url)
    guard
      let format = AVAudioFormat(
        standardFormatWithSampleRate: Double(SpeakerTimeline.sampleRate), channels: 1),
      let converter = AVAudioConverter(from: file.processingFormat, to: format)
    else { throw Failure.invalid("Cannot convert the recording to mono audio at 16 kHz.") }
    var timeline = SpeakerTimeline()
    var previous = [Float]()
    while true {
      try Task.checkCancellation()
      let capacity = AVAudioFrameCount(Self.samples - previous.count)
      guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
        throw Failure.invalid("Cannot allocate a speaker analysis window.")
      }
      let finished = try Self.convert(file, with: converter, into: output)
      let valid = Int(output.frameLength)
      if valid == 0, finished { break }
      guard let channel = output.floatChannelData?.pointee else {
        throw Failure.invalid("Cannot decode a speaker analysis window.")
      }
      var window = previous
      window.append(contentsOf: UnsafeBufferPointer(start: channel, count: valid))
      let count = window.count
      window.append(contentsOf: repeatElement(0, count: Self.samples - count))
      try autoreleasepool {
        try append(window, valid: count, overlapping: !previous.isEmpty, to: &timeline)
      }
      if finished { break }
      previous = Array(window.suffix(SpeakerTimeline.overlapSamples))
    }
    return timeline
  }

  static func convert(
    _ file: AVAudioFile, with converter: AVAudioConverter, into output: AVAudioPCMBuffer
  ) throws -> Bool {
    var failure: NSError?
    var readFailed = false
    let status = converter.convert(to: output, error: &failure) { packets, state in
      guard file.framePosition < file.length else {
        state.pointee = .endOfStream
        return nil
      }
      guard let source = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: packets)
      else {
        readFailed = true
        state.pointee = .endOfStream
        return nil
      }
      do {
        try file.read(into: source, frameCount: packets)
      } catch {
        log.error("speakers.read_failed")
        readFailed = true
      }
      guard !readFailed, source.frameLength > 0 else {
        state.pointee = .endOfStream
        return nil
      }
      state.pointee = .haveData
      return source
    }
    guard !readFailed, failure == nil, status == .haveData || status == .endOfStream else {
      throw Failure.invalid("Cannot read the audio samples for speaker analysis.")
    }
    return status == .endOfStream || output.frameLength < output.frameCapacity
  }

  private func append(
    _ samples: [Float], valid: Int, overlapping: Bool, to timeline: inout SpeakerTimeline
  ) throws {
    let audio = MLMultiArray(MLShapedArray(scalars: samples, shape: [1, 1, Self.samples]))
    let scores = try predict(
      segmentation,
      inputs: ["audio": audio],
      output: "segments",
      shape: [1, SpeakerTimeline.frames, Self.classes]
    )
    let masks = try SpeakerTimeline.masks(scores: scores, validSamples: valid)
    let waveform = MLShapedArray(
      scalars: Array(Array(repeating: samples, count: Self.rows).joined()),
      shape: [Self.rows, Self.samples]
    )
    let mask = MLShapedArray(scalars: masks, shape: [Self.rows, SpeakerTimeline.frames])
    let vectors = try predict(
      embedding,
      inputs: ["waveform": MLMultiArray(waveform), "mask": MLMultiArray(mask)],
      output: "embedding",
      shape: [Self.rows, SpeakerTimeline.dimensions]
    )
    try timeline.append(masks: masks, embeddings: vectors, overlapping: overlapping)
  }

  private func predict(
    _ model: MLModel, inputs: [String: MLMultiArray], output: String, shape: [Int]
  ) throws -> [Float] {
    let result: any MLFeatureProvider
    do {
      let features = try MLDictionaryFeatureProvider(dictionary: inputs)
      result = try model.prediction(from: features)
    } catch {
      throw Failure.unavailable("Check the local Core ML speaker model for \(output).")
    }
    guard let array = result.featureValue(for: output)?.multiArrayValue,
      array.shape.map(\.intValue) == shape, array.dataType == .float32
    else { throw Failure.unavailable("Unexpected Core ML tensor for \(output).") }
    return (0..<array.count).map { array[$0].floatValue }
  }
}
