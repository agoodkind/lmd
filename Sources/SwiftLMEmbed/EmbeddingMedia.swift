//
//  EmbeddingMedia.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AVFoundation
import AppLogger
import CoreImage
import Foundation
import ImageIO
import MLXLMCommon
import MLXVLM
import SwiftLMBackend
import SwiftLMHostProtocol
import SwiftLMMetrics

private let log = AppLogger.logger(category: "EmbeddingMedia")

public enum EmbeddingMediaError: Error, Equatable, CustomStringConvertible {
  case admissionMissing
  case audio
  case image
  case imageTooLarge(maximumPixels: Int)
  case invalidItem
  case unsupported

  public var description: String {
    switch self {
    case .admissionMissing: "Load ColQwen2.5 through a broker that reserves its workspace."
    case .audio: "Provide a decodable recording of up to 30 seconds."
    case .image: "Provide a complete inline image."
    case .imageTooLarge(let maximumPixels):
      "Provide an image with at most \(maximumPixels) source pixels."
    case .invalidItem: "Check the embedding text and media markers."
    case .unsupported: "This embedding checkpoint does not support the requested media."
    }
  }
}

// MARK: - EmbeddingMedia

enum EmbeddingMedia {
  typealias Item = OpenAIEmbeddingRequest.Item

  static func text(_ texts: [String], model: any CountedMultimodalEmbedding) async throws
    -> EmbeddingForwardResult
  {
    let batch = try await evaluate(texts.map { EmbeddingInput(text: $0) }, model: model)
    return result(batch.vectors, tokens: batch.tokenCounts.reduce(0, +))
  }

  static func forward(_ items: [Item], model: any CountedMultimodalEmbedding) async throws
    -> EmbeddingForwardResult
  {
    let supported = await model.supportedModalities
    for item in items {
      guard item.image == nil || supported.contains(.image),
        item.audio == nil || supported.contains(.audio)
      else { throw EmbeddingMediaError.unsupported }
    }
    // Decode one item at a time to bound live image and waveform storage.
    var vectors: [[Float]] = []
    var tokens = 0
    for (index, item) in items.enumerated() {
      try Task.checkCancellation()
      let input = try await prepare(item, imageFirst: model is Qwen3VLEmbedding)
      do {
        let batch = try await evaluate([input], model: model)
        vectors.append(contentsOf: batch.vectors)
        tokens += batch.tokenCounts.reduce(0, +)
      } catch let error as EmbeddingInputTooLong {
        throw EmbeddingInputTooLong(index: index, tokenCount: error.tokenCount, limit: error.limit)
      }
    }
    return result(vectors, tokens: tokens)
  }

  private static func result(_ rows: [[Float]], tokens: Int) -> EmbeddingForwardResult {
    SwiftLMMetrics.observeValue("lmd_embed_batch_tokens_real", Double(tokens))
    return EmbeddingForwardResult(rows: rows, realTokens: tokens)
  }

  private static func evaluate(
    _ inputs: sending [EmbeddingInput], model: any CountedMultimodalEmbedding
  ) async throws -> EmbeddingBatch {
    do {
      return try await model.embedWithUsage(inputs)
    } catch let error as EmbeddingContextExceeded {
      throw EmbeddingInputTooLong(index: error.index, tokenCount: error.count, limit: error.limit)
    } catch EmbeddingGemma2Embedding.Error.emptyInput,
      EmbeddingGemma2Embedding.Error.placeholderInText, Qwen3VLEmbedding.Error.emptyInput
    {
      throw EmbeddingMediaError.invalidItem
    } catch EmbeddingGemma2Embedding.Error.unsupportedMedia,
      Qwen3VLEmbedding.Error.unsupportedMedia,
      Siglip2ImageEmbedding.Error.unsupportedInput
    {
      throw EmbeddingMediaError.unsupported
    } catch EmbeddingGemma2Embedding.Error.invalidMedia, VLMError.imageProcessingFailure {
      throw EmbeddingMediaError.image
    }
  }

  private static func prepare(_ item: Item, imageFirst: Bool) async throws -> sending EmbeddingInput
  {
    var parts = [EmbeddingInput.Part]()
    if let image = item.image { parts.append(.image(try decodeImage(image))) }
    if let text = item.text {
      parts.insert(.text(text), at: imageFirst ? parts.count : 0)
    }
    if let audio = item.audio, let format = item.audioFormat {
      parts.append(.audio(try await decodeAudio(audio, format: format)))
    }
    return EmbeddingInput(parts)
  }

  static func decodeImage(_ data: Data, maximumSourcePixels: Int? = nil) throws -> UserInput.Image {
    let maximumDimension = 4_096
    let options =
      [
        kCGImageSourceCreateThumbnailFromImageAlways: true as CFBoolean,
        kCGImageSourceCreateThumbnailWithTransform: true as CFBoolean,
        kCGImageSourceThumbnailMaxPixelSize: maximumDimension as CFNumber,
      ] as CFDictionary
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
      CGImageSourceGetStatus(source) == .statusComplete
    else { throw EmbeddingMediaError.image }
    if let maximumSourcePixels {
      guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as NSDictionary?,
        let width = properties[kCGImagePropertyPixelWidth] as? Int, width > 0,
        let height = properties[kCGImagePropertyPixelHeight] as? Int, height > 0
      else { throw EmbeddingMediaError.image }
      guard width <= maximumSourcePixels / height else {
        throw EmbeddingMediaError.imageTooLarge(maximumPixels: maximumSourcePixels)
      }
    }
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options) else {
      throw EmbeddingMediaError.image
    }
    return .ciImage(CIImage(cgImage: image))
  }

  private static func decodeAudio(_ data: Data, format: String) async throws -> UserInput.Audio {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      .appendingPathExtension(format)
    try data.write(to: url, options: .withoutOverwriting)
    defer {
      do { try FileManager.default.removeItem(at: url) } catch {
        log.error(
          "embedding.audio_cleanup_failed error=\(error.localizedDescription, privacy: .private)")
      }
    }
    let maximumSeconds = 30.0
    let sampleRate = 16_000.0
    do {
      let file = try AVAudioFile(forReading: url)
      let duration = Double(file.length) / file.processingFormat.sampleRate
      guard duration > 0, duration <= maximumSeconds else { throw EmbeddingMediaError.audio }
      var options = UserInput.AudioProcessing()
      options.sampleRate = sampleRate
      let samples = try await UserInput.Audio.url(url).asMLXArray(processing: options)
      return .array(samples)
    } catch {
      try Task.checkCancellation()
      throw EmbeddingMediaError.audio
    }
  }
}
