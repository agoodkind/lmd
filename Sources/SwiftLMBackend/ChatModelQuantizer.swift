//
//  ChatModelQuantizer.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "ChatModelQuantizer")

// MARK: - ChatModelQuantizer

public struct ChatModelQuantizer: Sendable {
  struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  private static let lowBitLimit = 6
  private static let affineBits = 1...lowBitLimit
  private static let largeAffineGroup = 128
  private static let affineGroups = [mxGroup, affineGroup, largeAffineGroup]
  private static let affineGroup = 64
  private static let mxGroup = 32
  private static let nvGroup = 16
  private static let fourBits = 4
  private static let eightBits = 8
  private let options: ModelConversionOptions

  public init(mode: String, bits: Int? = nil, groupSize: Int? = nil) throws {
    guard let format = QuantizationMode(rawValue: mode) else {
      throw Invalid("Choose affine, mxfp4, mxfp8 or nvfp4.")
    }
    let width = bits ?? (format == .mxfp8 ? Self.eightBits : Self.fourBits)
    let group: Int
    switch format {
    case .affine:
      group = groupSize ?? Self.affineGroup
      guard Self.affineBits.contains(width) || width == Self.eightBits,
        Self.affineGroups.contains(group)
      else {
        throw Invalid("Use affine groups of 32, 64 or 128 weights and 1, 2, 3, 4, 5, 6 or 8 bits.")
      }
    case .mxfp4, .mxfp8, .nvfp4:
      let requiredGroup = format == .nvfp4 ? Self.nvGroup : Self.mxGroup
      let requiredBits = format == .mxfp8 ? Self.eightBits : Self.fourBits
      group = groupSize ?? requiredGroup
      guard group == requiredGroup, width == requiredBits else {
        throw Invalid("\(mode) requires \(requiredBits) bits and groups of \(requiredGroup).")
      }
    @unknown default:
      throw Invalid("Unsupported MLX quantization mode.")
    }
    options = ModelConversionOptions(bits: width, groupSize: group, mode: format) { _, module in
      // MLX checks linear and embedding widths but delegates other layers directly to quantizeSingle.
      let weight = module.parameters().flattened().first { $0.0 == "weight" }?.1
      guard let weight, weight.ndim > 1, weight.dim(-1).isMultiple(of: group) else {
        return .skip
      }
      return .quantize()
    }
  }

  /// Validate the configuration and tensor headers before the text loader drops auxiliary weights.
  public struct Source: Sendable {
    let directory: URL

    private static let auxiliary: Set<Substring> = [
      "audio", "audio_tower", "vision_tower", "visual", "vision_model", "multi_modal_projector",
      "vision_encoder", "audio_encoder", "embed_audio", "embed_vision", "vision_embedder",
      "mtp", "mtp_layers", "nextn", "lora_a", "lora_b", "lora_A", "lora_B",
    ]

    public init(directory: URL, configuration: Data, tensorTypes: [String: DType]) throws {
      let fields = try JSONDecoder.json5().decode([String: JSONValue].self, from: configuration)
      try ChatModelQuantizer.validateComponents(fields)
      if case .object(let text) = fields["text_config"] {
        try ChatModelQuantizer.validateComponents(text)
      }
      guard !tensorTypes.isEmpty else { throw Invalid("Choose a model with safetensors weights.") }
      for (name, type) in tensorTypes {
        guard Self.auxiliary.isDisjoint(with: name.split(separator: ".")) else {
          throw Invalid("Choose a text checkpoint without auxiliary weights such as \(name).")
        }
        if name.hasSuffix(".weight"), ![DType.float16, .bfloat16, .float32].contains(type) {
          throw Invalid("Use floating-point weights for \(name).")
        }
        // DeepSeek V3 can store prediction layers after the decoder without an MTP prefix.
        if case .int(let count) = fields["num_hidden_layers"],
          name.hasPrefix("model.layers."),
          let index = name.dropFirst("model.layers.".count).split(separator: ".").first,
          let layer = Int(index), layer >= count
        {
          throw Invalid("The checkpoint includes a layer outside the decoder in \(name).")
        }
      }
      self.directory = directory
    }
  }

  private static func validateComponents(_ fields: [String: JSONValue]) throws {
    let unsupported = [
      "vision_config", "audio_config", "mtp_config", "quantization", "quantization_config",
    ]
    for key in unsupported {
      if let value = fields[key], value != .null {
        throw Invalid("Use an unquantized text checkpoint without \(key).")
      }
    }
    for key in ["mtp_num_hidden_layers", "num_nextn_predict_layers"] {
      if let value = fields[key], value != .null, value != .int(0) {
        throw Invalid("Conversion cannot preserve the prediction layers in \(key).")
      }
    }
  }

  /// The caller owns the staging directory until a fresh model can use the saved weights.
  public func convert(from source: Source, to staging: URL) async throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("QuantizeChatModel")
    defer { signposter.endInterval("QuantizeChatModel", interval) }
    try Task.checkCancellation()
    log.info("quantization.started source=\(source.directory.path, privacy: .public)")
    await LMDModelTypes.register()
    let converted = try await LLMModelFactory.shared.convert(
      from: source.directory, to: staging, options: options)
    try Task.checkCancellation()
    let context = try await LLMModelFactory.shared.load(
      from: staging, using: KimiK2TokenizerLoader(VideoTokenizerLoader(), log: log))
    let parameters = context.model.parameters().flattened()
    guard parameters.contains(where: { $0.0.hasSuffix(".scales") }) else {
      throw Invalid("MLX did not quantize any layers. Choose a compatible group size.")
    }
    let logits = context.model(MLXArray([Int32(0)], [1, 1]), cache: nil)
    try checkedEval(logits)
    guard logits.size > 0, isFinite(logits).all().item(Bool.self) else {
      throw Invalid("The converted checkpoint did not produce finite logits.")
    }
    log.notice("quantization.verified shards=\(converted.weightsURLs.count, privacy: .public)")
  }
}
