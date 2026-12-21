//
//  DeepseekV41VisionAdmission.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//
//  SPDX-License-Identifier: MIT
//

import Foundation
import MLXLMCommon
import MLXVLM

/// Vision tensor and geometry requirements for checking local checkpoint headers.
public struct DeepseekV41VisionAdmission: Sendable {
  public let imageTokenID: Int
  public let visionWidth: Int
  public let attentionHeads: Int
  public let intermediateWidth: Int
  public let patchWidth: Int
  public let mergeWidth: Int
  public let spatialMerge: Int
  public let textWidth: Int
  public let textVocabulary: Int
  public let maximumImageTokens: Int
  public let tensorShapes: [String: [Int]]

  public static var imageMarker: String { DeepseekV41VisionCheckpoint.imageMarker }

  public init(configuration data: Data) throws {
    let config = try JSONDecoder().decode(DeepseekV41VisionCheckpoint.self, from: data)
    let geometry = config.geometry
    imageTokenID = config.imageToken
    visionWidth = geometry.width
    attentionHeads = geometry.heads
    intermediateWidth = geometry.intermediate
    patchWidth = geometry.patchWidth
    mergeWidth = geometry.mergeWidth
    spatialMerge = geometry.merge
    textWidth = geometry.languageWidth
    textVocabulary = config.language.text.vocabulary
    maximumImageTokens = config.preprocessor.maximumImageTokens

    var shapes: [String: [Int]] = [:]
    func linear(_ name: String, output: Int, input: Int, bias: Bool = true) {
      shapes[name + ".weight"] = [output, input]
      if bias { shapes[name + ".bias"] = [output] }
    }
    let width = geometry.width
    let queryKeyValueCount = 3
    let gatedProjections = 2
    linear("vision.patch_embed.proj", output: width, input: geometry.patchWidth)
    shapes["vision.norm.weight"] = [width]
    for index in 0..<geometry.depth {
      let prefix = "vision.blocks.\(index)."
      shapes[prefix + "norm1.weight"] = [width]
      shapes[prefix + "norm2.weight"] = [width]
      linear(prefix + "attn.wqkv", output: queryKeyValueCount * width, input: width)
      linear(prefix + "attn.wo", output: width, input: width)
      linear(
        prefix + "mlp.w1",
        output: gatedProjections * geometry.intermediate,
        input: width,
        bias: false)
      linear(prefix + "mlp.w2", output: width, input: geometry.intermediate, bias: false)
    }
    linear("aligner.w1", output: textWidth, input: geometry.mergeWidth)
    linear("aligner.w2", output: textWidth, input: textWidth)
    for key in ["image_start", "image_newline", "image_end"] { shapes[key] = [textWidth] }
    tensorShapes = shapes
  }

  public static func visualTensorName(_ key: String) -> String? {
    let name = key.hasPrefix("media.") ? String(key.dropFirst("media.".count)) : key
    if name.hasPrefix("vision.") {
      return name.replacingOccurrences(of: ".ffn.", with: ".mlp.")
    }
    if name.hasPrefix("aligner.") || ["image_start", "image_newline", "image_end"].contains(name) {
      return name
    }
    return nil
  }

  /// Inspect checkpoint headers without materializing tensors. The weight loader validates
  /// all language tensors when it starts the model.
  public func hasLocalVisionWeights(in directory: URL) throws -> Bool {
    var remaining = tensorShapes
    var hasEmbedding = false
    var hasHead = false
    for file in try safetensorWeightURLs(in: directory) {
      try Task.checkCancellation()
      let header = try Self.header(in: file)
      for (name, field) in header.fields {
        if name == "embed.weight" || name == "language_model.embed.weight" {
          hasEmbedding = hasEmbedding || field.validRange(in: header.payload)
        }
        if name == "head.weight" || name == "language_model.head.weight" {
          hasHead = hasHead || field.validRange(in: header.payload)
        }
        guard let key = Self.visualTensorName(name) else { continue }
        guard let shape = remaining.removeValue(forKey: key), field.shape == shape,
          field.validRange(in: header.payload), field.byteCountMatches(shape: shape)
        else { return false }
      }
    }
    return remaining.isEmpty && hasEmbedding && hasHead
  }

  private struct HeaderEntry: Decodable {
    let dtype: String?
    let shape: [Int]?
    let offsets: [UInt64]?

    enum CodingKeys: String, CodingKey {
      case dtype, shape
      case offsets = "data_offsets"
    }

    init(from decoder: any Decoder) throws {
      // The writer emits null when the checkpoint lacks optional metadata.
      if decoder.codingPath.last?.stringValue == "__metadata__" {
        dtype = nil
        shape = nil
        offsets = nil
        return
      }
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      dtype = try fields.decodeIfPresent(String.self, forKey: .dtype)
      shape = try fields.decodeIfPresent([Int].self, forKey: .shape)
      offsets = try fields.decodeIfPresent([UInt64].self, forKey: .offsets)
    }

    func validRange(in payload: UInt64) -> Bool {
      let endpoints = 2
      guard let offsets, offsets.count == endpoints else { return false }
      return offsets[0] < offsets[1] && offsets[1] <= payload
    }

    func byteCountMatches(shape: [Int]) -> Bool {
      let elementWidth: UInt64
      switch dtype {
      case "F32": elementWidth = UInt64(MemoryLayout<Float>.size)
      case "F16", "BF16": elementWidth = UInt64(MemoryLayout<Float16>.size)
      default: return false
      }
      var bytes = elementWidth
      for dimension in shape {
        let (size, overflow) = bytes.multipliedReportingOverflow(by: UInt64(dimension))
        guard !overflow else { return false }
        bytes = size
      }
      guard let offsets else { return false }
      return offsets[1] - offsets[0] == bytes
    }
  }

  private static func header(in file: URL) throws -> (
    fields: [String: HeaderEntry], payload: UInt64
  ) {
    let handle = try FileHandle(forReadingFrom: file)
    let result = Result { try readHeader(from: handle, file: file) }
    try handle.close()
    return try result.get()
  }

  private static func readHeader(from handle: FileHandle, file: URL) throws -> (
    fields: [String: HeaderEntry], payload: UInt64
  ) {
    let prefix = 8
    let maximumHeader = 100_000_000
    guard let bytes = try handle.read(upToCount: prefix), bytes.count == prefix else {
      throw VLMError.processing("Missing safetensors header length in \(file.lastPathComponent).")
    }
    let length = bytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian
    let end = try handle.seekToEnd()
    guard length <= maximumHeader, end >= UInt64(prefix) + length else {
      throw VLMError.processing("Invalid safetensors header in \(file.lastPathComponent).")
    }
    try handle.seek(toOffset: UInt64(prefix))
    guard let data = try handle.read(upToCount: Int(length)), data.count == Int(length) else {
      throw VLMError.processing("Truncated safetensors header in \(file.lastPathComponent).")
    }
    return (
      try JSONDecoder().decode([String: HeaderEntry].self, from: data),
      end - UInt64(prefix) - length
    )
  }
}
