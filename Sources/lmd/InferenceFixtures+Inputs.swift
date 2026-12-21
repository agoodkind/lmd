//
//  InferenceFixtures+Inputs.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceFixtureInputs")

extension InferenceFixtures {
  private static let longContext = 16_384

  static func configureDrafts(_ catalog: URL, suites: Set<String>) throws {
    if suites.contains("draft") {
      for name in ["packed-target", "native-draft"] {
        let folder = catalog.appending(path: "fixture/\(name)")
        let config = folder.appending(path: "config.json")
        var fields = try read(config)
        guard fields["model_type"] == .string("qwen2"),
          case .int(let layers) = fields["num_hidden_layers"], layers > 0
        else { throw InferenceFailure("Expected a Qwen2 checkpoint with decoder layers.") }
        let header = try tensors(Data(contentsOf: folder.appending(path: "model.safetensors")))
        let width = 64
        let headWidth = 32
        for layer in 0..<layers {
          for (key, size) in ["q": width, "k": headWidth, "v": headWidth] {
            let projection = "model.layers.\(layer).self_attn.\(key)_proj.weight"
            guard case .object(let tensor) = header[projection],
              tensor["shape"] == .array([.int(size), .int(width)])
            else { throw InferenceFailure("Unexpected shape for \(projection).") }
          }
        }
        fields["num_attention_heads"] = .int(width / headWidth)
        fields["num_key_value_heads"] = .int(1)
        fields["head_dim"] = .int(headWidth)
        fields["max_position_embeddings"] = .int(longContext)
        try JSONEncoder().encode(fields).write(to: config, options: .atomic)
      }
    }
    if suites.contains("mtp") {
      for name in ["mtp-turbo", "mtp-turbo-experts"] {
        let config = catalog.appending(path: "fixture/\(name)/config.json")
        var fields = try read(config)
        guard case .object(var text) = fields["text_config"] else {
          throw InferenceFailure("Missing text_config in \(config.path).")
        }
        text["max_position_embeddings"] = .int(longContext)
        fields["text_config"] = .object(text)
        try JSONEncoder().encode(fields).write(to: config, options: .atomic)
      }
    }
    log.debug("fixtures.drafts_configured")
  }

  private static func read(_ url: URL) throws -> [String: JSONValue] {
    try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
  }

  private static func headerSize(_ data: Data) throws -> Int {
    let width = MemoryLayout<UInt64>.size
    guard data.count > width else { throw InferenceFailure("Missing safetensors header.") }
    let length = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard let size = Int(exactly: UInt64(littleEndian: length)), size <= data.count - width else {
      throw InferenceFailure("Invalid safetensors header length.")
    }
    return size
  }

  private static func tensors(_ data: Data) throws -> [String: JSONValue] {
    let header = try data.dropFirst(MemoryLayout<UInt64>.size).prefix(headerSize(data))
    return try JSONDecoder().decode([String: JSONValue].self, from: header)
  }

  // The reduced OCR2 position grid contains zeros, so changing its axis order preserves every value.
  static func normalizeOCR(_ url: URL) throws {
    log.debug("fixtures.checking_grid path=\(url.path, privacy: .public)")
    let data = try Data(contentsOf: url)
    var header = try tensors(data)
    let key = "model.sam_model.pos_embed"
    let side = 64
    let channels = 8
    let offsetCount = 2
    let length = side * side * channels * MemoryLayout<Float>.size
    guard case .object(var tensor) = header[key], tensor["dtype"] == .string("F32"),
      case .array(let bounds) = tensor["data_offsets"], bounds.count == offsetCount,
      case .int(let first) = bounds[0], case .int(let last) = bounds[1],
      first >= 0, last >= first, last - first == length
    else { throw InferenceFailure("Invalid OCR2 position tensor.") }
    let payload = try data.dropFirst(MemoryLayout<UInt64>.size + headerSize(data))
    guard last <= payload.count, payload.dropFirst(first).prefix(length).allSatisfy({ $0 == 0 })
    else {
      throw InferenceFailure("Expected a complete zero-filled OCR2 position grid.")
    }
    let expected = JSONValue.array([.int(1), .int(side), .int(side), .int(channels)])
    if tensor["shape"] == expected { return }
    guard tensor["shape"] == .array([.int(1), .int(channels), .int(side), .int(side)]) else {
      throw InferenceFailure("Unexpected OCR2 position grid dimensions.")
    }
    tensor["shape"] = expected
    header[key] = .object(tensor)
    var encoded = try JSONEncoder().encode(header)
    let space: UInt8 = 32
    while !encoded.count.isMultiple(of: MemoryLayout<UInt64>.size) { encoded.append(space) }
    var size = UInt64(encoded.count).littleEndian
    var result = withUnsafeBytes(of: &size) { Data($0) }
    result.append(encoded)
    result.append(payload)
    try result.write(to: url, options: .atomic)
  }

  static func normalizeDraft(_ directory: URL) throws {
    log.debug("fixtures.checking_draft path=\(directory.path, privacy: .public)")
    let config = directory.appending(path: "qwen36-moe-dflash2/config.json")
    var fields = try read(config)
    let expectedFiles = 2
    let paths = try FileManager.default.subpathsOfDirectory(atPath: directory.path)
    let files = paths.filter { $0.hasSuffix(".safetensors") }.map { directory.appending(path: $0) }
    guard files.count == expectedFiles else {
      throw InferenceFailure("Expected two Qwen3.6 tensor files.")
    }
    let original = try files.map { try Data(contentsOf: $0) }
    if fields["rms_norm_eps"] == nil {
      let epsilon = 1e-6
      fields["rms_norm_eps"] = .double(epsilon)
      try JSONEncoder().encode(fields).write(to: config, options: .atomic)
    }
    for (file, bytes) in zip(files, original) where try Data(contentsOf: file) != bytes {
      throw InferenceFailure("Qwen3.6 normalization changed \(file.path).")
    }
  }
}

// MARK: - InferenceFixtures.ExportPlan

extension InferenceFixtures.ExportPlan {
  func normalize() async throws {
    log.debug("fixtures.normalizing path=\(fixtures.path, privacy: .public)")
    var checks = InferenceChecks()
    if suites.contains("draft") {
      try await checks.attempt("draft-epsilon") {
        try InferenceFixtures.normalizeDraft(fixtures.appending(path: "qwen36"))
      }
    }
    if suites.contains("media") {
      try await checks.attempt("ocr-position-grid") {
        try InferenceFixtures.normalizeOCR(fixtures.appending(path: "ocr2/model/model.safetensors"))
      }
    }
    if !suites.isDisjoint(with: ["lifecycle", "media"]) {
      for name in ["video/video", "long-video/long", "long-video/control"] {
        try await checks.attempt(name) {
          try normalizeClip(name)
        }
      }
    }
    try checks.requireSuccess()
  }

  private func normalizeClip(_ name: String) throws {
    let request = fixtures.appending(path: "\(name)-request.json")
    let clip = name.hasPrefix("video/") ? "video/red.mp4" : "long-video/four-colors-120s.mp4"
    let data = try String(contentsOf: request, encoding: .utf8)
    let media = fixtures.appending(path: clip)
    guard FileManager.default.isReadableFile(atPath: media.path), data.contains("{CLIP_URL}")
    else {
      throw InferenceFailure("Check the clip and URL placeholder for \(name).")
    }
    log.debug("fixtures.resolving_clip path=\(media.path, privacy: .public)")
    try data.replacingOccurrences(of: "{CLIP_URL}", with: media.absoluteString)
      .write(to: request, atomically: true, encoding: .utf8)
  }
}
