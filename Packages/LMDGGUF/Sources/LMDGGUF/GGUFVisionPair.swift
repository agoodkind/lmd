//
//  GGUFVisionPair.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFVisionPair: Sendable {
  public let family: String
  public let sections: [Int]?
  public let imageToken: Int
  public let videoToken: Int
  public let visionStart: Int
  public let visionEnd: Int

  public init(
    archive: GGUFArchive,
    vocabulary: GGUFVocabulary,
    layers: Int,
    headSize: Int,
    deepstackCount: Int
  ) throws {
    let control = 3
    let userDefined = 4
    let markerTypes = [control, userDefined]
    func token(_ name: String) throws -> Int {
      guard let index = vocabulary.tokens.firstIndex(of: name),
        markerTypes.contains(vocabulary.types[index]), index != vocabulary.eos
      else { throw GGUFError("The GGUF tokenizer needs a special token for \(name).") }
      return index
    }
    switch archive.metadata["general.architecture"] {
    case .text("qwen3vl"): family = "qwen3_vl"
    case .text("qwen4exp"): family = "qwen4_moe"
    case .text("qwen35"): family = "qwen3_5"
    case .text("qwen35moe"): family = "qwen3_5_moe"
    default: throw GGUFError("Unsupported GGUF vision architecture.")
    }
    if family == "qwen3_vl" {
      guard archive.integer("qwen3vl.n_deepstack_layers") == deepstackCount,
        deepstackCount <= layers
      else { throw GGUFError("Qwen3-VL text and projector DeepStack counts do not match.") }
      sections = try Self.rotarySections(archive, headSize: headSize)
    } else {
      guard deepstackCount == 0 else {
        throw GGUFError("DeepStack requires a Qwen3-VL text checkpoint.")
      }
      sections = nil
    }
    imageToken = try token("<|image_pad|>")
    videoToken = try token("<|video_pad|>")
    visionStart = try token("<|vision_start|>")
    visionEnd = try token("<|vision_end|>")
  }

  private static func rotarySections(_ archive: GGUFArchive, headSize: Int) throws -> [Int] {
    let pair = 2
    let widthAxis = 2
    let axes = 3
    let half = headSize / pair
    guard case .integers(let values) = archive.metadata["qwen3vl.rope.dimension_sections"],
      values.count == axes + 1, values.last == 0,
      values.prefix(axes).allSatisfy({ (1...half).contains($0) }),
      values.reduce(0, +) == half,
      values[1] <= (half + 1) / axes, values[widthAxis] <= half / axes
    else { throw GGUFError("Invalid Qwen3-VL rotary sections or missing EOS tokens.") }
    return Array(values.prefix(axes))
  }

  /// Prism places the model name before the mmproj component. Its projector can serve
  /// quantizations of that model, but cannot serve a different model in the same folder.
  public static func isProjector(_ path: String, for model: String? = nil) -> Bool {
    let name = (path as NSString).lastPathComponent.lowercased()
    guard name.hasSuffix(".gguf"),
      let marker = name.range(of: #"(^|-)mmproj[._-]"#, options: .regularExpression)
    else { return false }
    guard let model else { return true }
    let target = (model as NSString).lastPathComponent.lowercased()
    if name.hasPrefix("mmproj-lmd-") { return name == "mmproj-lmd-" + target }
    if marker.lowerBound == name.startIndex { return true }
    let prefix = String(name[..<marker.lowerBound])
    return target == prefix + ".gguf" || target.hasPrefix(prefix + "-")
  }

  public static func projectorURL(for url: URL, architecture: String) throws -> URL? {
    guard ["qwen3vl", "qwen4exp", "qwen35", "qwen35moe"].contains(architecture) else { return nil }
    let directory = url.deletingLastPathComponent()
    let manager = FileManager.default
    let selected = directory.appendingPathComponent("mmproj-lmd-" + url.lastPathComponent)
    if manager.fileExists(atPath: selected.path) { return selected }
    let specific = directory.appendingPathComponent("mmproj-" + url.lastPathComponent)
    if manager.fileExists(atPath: specific.path) { return specific }
    let files = try manager.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
    let candidates = files.filter { file in
      let name = file.lastPathComponent.lowercased()
      guard isProjector(name, for: url.lastPathComponent),
        !name.hasPrefix("mmproj-lmd-")
      else { return false }
      // A projector explicitly paired with another text file is private to that variant.
      if name.hasPrefix("mmproj-") {
        let target = String(file.lastPathComponent.dropFirst("mmproj-".count))
        if manager.fileExists(atPath: directory.appendingPathComponent(target).path) {
          return false
        }
      }
      return true
    }
    guard candidates.count <= 1 else {
      throw GGUFError(
        "Multiple projectors found. Name the matching file \(specific.lastPathComponent).")
    }
    return candidates.first
  }
}
