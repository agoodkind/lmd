//
//  LocalLoRAAdapter+Validation.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon

extension LocalLoRAAdapter {
  private static let matrixDimensions = 2
  private static let rangeEndpoints = 2
  private static let minimumBits = 2
  private static let maximumPackedBits = 6

  struct Tensor: Decodable {
    let shape: [Int]
    let dtype: String
    let dataOffsets: [Int]

    enum CodingKeys: String, CodingKey {
      case shape, dtype
      case dataOffsets = "data_offsets"
    }

    func size() throws -> Int {
      guard shape.count == LocalLoRAAdapter.matrixDimensions,
        shape.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        ["BF16", "F16", "F32"].contains(dtype)
      else { throw Failure("LoRA requires two-dimensional floating point tensors.") }
      let (bytes, overflow) = (shape[0] * shape[1]).multipliedReportingOverflow(
        by: dtype == "F32" ? MemoryLayout<Float>.size : MemoryLayout<Float16>.size)
      guard !overflow else { throw Failure("LoRA tensor size overflow.") }
      return bytes
    }
  }

  private struct Header: Decodable {
    let entries: [String: Tensor]

    private struct Key: CodingKey {
      let stringValue: String
      var intValue: Int? { nil }

      init(stringValue: String) { self.stringValue = stringValue }
      init?(intValue _: Int) { nil }
    }

    init(from decoder: Decoder) throws {
      let container: KeyedDecodingContainer<Key>
      do {
        container = try decoder.container(keyedBy: Key.self)
      } catch {
        throw Failure("Invalid LoRA safetensors header.")
      }
      var values: [String: Tensor] = [:]
      for key in container.allKeys where key.stringValue != "__metadata__" {
        values[key.stringValue] = try container.decode(Tensor.self, forKey: key)
      }
      entries = values
    }
  }

  private static let headerBytes = MemoryLayout<UInt64>.size
  private static let maximumHeader = 100_000_000

  private static func tensorHeaders(_ data: Data) throws -> (
    entries: [String: Tensor], payload: Int
  ) {
    guard data.count >= headerBytes else { throw Failure("Missing LoRA safetensors header.") }
    let count = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian
    guard count > 0, count < maximumHeader, count <= data.count - headerBytes
    else { throw Failure("Invalid LoRA safetensors header.") }
    let end = headerBytes + Int(count)
    let header = try JSONDecoder().decode(Header.self, from: data[headerBytes..<end])
    return (header.entries, data.count - end)
  }

  static func header(_ data: Data) throws -> [String: Tensor] {
    let (tensors, end) = try tensorHeaders(data)
    var offset = 0
    for entry in tensors.values.sorted(by: { left, right in
      left.dataOffsets.lexicographicallyPrecedes(right.dataOffsets)
    }) {
      let bytes = try entry.size()
      guard bytes <= end - offset, entry.dataOffsets == [offset, offset + bytes] else {
        throw Failure("Check LoRA tensor offsets and shapes.")
      }
      offset += bytes
    }
    guard offset == end else { throw Failure("Unexpected trailing LoRA tensor bytes.") }
    return tensors
  }

  private static func normalizedKeys(
    _ tensors: [String: Tensor], settings: Settings, sides: [String]
  ) throws -> [String: String] {
    var keys = [String: String]()
    for original in tensors.keys.sorted() {
      let key =
        settings.peft
        ? original.replacingOccurrences(of: ".default.weight", with: ".weight") : original
      guard sides.contains(where: key.hasSuffix), keys.updateValue(original, forKey: key) == nil
      else { throw Failure("Unexpected or duplicate LoRA tensor \(original).") }
    }
    return keys
  }

  private static func target(_ path: String, settings: Settings) throws -> String? {
    var match: String?
    func matches(_ suffix: String) -> Bool {
      path == suffix || path.hasSuffix("." + suffix)
    }
    if let include = settings.targetModules {
      let selected = include.filter(matches)
      guard selected.count == 1, let selector = selected.first else {
        throw Failure("Expected one PEFT target selector for \(path).")
      }
      match = selector
    }
    if settings.excludeModules?.contains(where: matches) == true {
      throw Failure("The PEFT configuration excludes \(path).")
    }
    return match
  }

  private static func pair(
    path: String,
    sides: [String],
    keys: [String: String],
    tensors: [String: Tensor],
    settings: Settings
  ) throws -> Pair {
    let parts = path.components(separatedBy: ".")
    let layerPrefixCount = 2
    guard let index = parts.firstIndex(of: "layers"), parts.count > index + layerPrefixCount,
      parts[..<index].allSatisfy({ ["base_model", "model", "language_model"].contains($0) }),
      let layer = Int(parts[index + 1]), layer >= 0,
      let leftKey = keys[path + sides[0]], let rightKey = keys[path + sides[1]],
      let left = tensors[leftKey], let right = tensors[rightKey]
    else { throw Failure("Expected a decoder layer and a complete A/B pair for \(path).") }
    let name = parts[(index + layerPrefixCount)...].joined(separator: ".")
    if let allowed = settings.loraParameters?.keys,
      !allowed.contains(where: { name == $0 || name.hasSuffix("." + $0) })
    {
      throw Failure("The LoRA configuration excludes \(path).")
    }
    guard !name.isEmpty, !parts.contains("experts"), !parts.contains("switch_mlp"),
      !parts.contains("shared_expert"),
      !["gate", "router", "shared_expert_gate"].contains(parts.last)
    else { throw Failure("Unsupported or duplicate LoRA projection \(path).") }
    let axis = settings.peft ? 1 : 0
    let rank = left.shape[1 - axis]
    guard rank == right.shape[axis] else { throw Failure("LoRA rank mismatch at \(path).") }
    let scale = try settings.scale(
      for: path,
      rank: rank)
    return Pair(
      layer: layer,
      name: name,
      a: leftKey,
      b: rightKey,
      input: left.shape[axis],
      output: right.shape[1 - axis],
      rank: rank,
      scale: scale)
  }

  static func validatedPairs(_ tensors: [String: Tensor], settings: Settings) throws -> [Pair] {
    let sides =
      settings.peft
      ? [".lora_A.weight", ".lora_B.weight"] : [".lora_a", ".lora_b"]
    let keys = try normalizedKeys(tensors, settings: settings, sides: sides)
    var result = [Pair]()
    var seen = Set<String>()
    var matched = Set<String>()
    for key in keys.keys.sorted() where key.hasSuffix(sides[0]) {
      let path = String(key.dropLast(sides[0].count))
      if let selector = try target(path, settings: settings) { matched.insert(selector) }
      let projection = try pair(
        path: path, sides: sides, keys: keys, tensors: tensors, settings: settings)
      guard seen.insert("\(projection.layer).\(projection.name)").inserted else {
        throw Failure("Unsupported or duplicate LoRA projection \(path).")
      }
      result.append(projection)
    }
    guard result.count * sides.count == tensors.count else {
      throw Failure("Missing a LoRA A or B matrix.")
    }
    if let include = settings.targetModules, matched != Set(include) {
      throw Failure("Supply LoRA weights for every explicit PEFT target.")
    }
    return result
  }

  /// Check the checkpoint layout before admitting the model. Read only the safetensors headers.
  public func validateTarget(directory: URL) throws {
    guard sourceURL == self.directory else {
      throw Failure("Use a GGUF LoRA file with a dense Qwen2 GGUF checkpoint.")
    }
    let config = try JSONDecoder.json5().decode(
      BaseConfiguration.self,
      from: Data(contentsOf: directory.appendingPathComponent("config.json")))
    let urls = try safetensorWeightURLs(in: directory)
    var entries = [String: Tensor]()
    for url in urls {
      try Task.checkCancellation()
      let data = try Data(contentsOf: url, options: .alwaysMapped)
      let (header, payload) = try Self.tensorHeaders(data)
      for (key, tensor) in header where key.contains("layers.") {
        let span = tensor.dataOffsets
        guard span.count == Self.rangeEndpoints, span[0] >= 0, span[0] < span[1], span[1] <= payload
        else {
          throw Failure("Invalid byte range for target tensor \(key).")
        }
        guard entries.updateValue(tensor, forKey: key) == nil else {
          throw Failure("Duplicate target tensor \(key).")
        }
      }
    }
    try validateProjections { layer, name in
      let suffix = "layers.\(layer).\(name)"
      let paths = [
        "", "model.", "language_model.", "language_model.model.", "model.language_model.",
      ]
      .map { $0 + suffix }.filter { entries[$0 + ".weight"] != nil }
      guard paths.count == 1, let path = paths.first, let weight = entries[path + ".weight"],
        weight.shape.count == Self.matrixDimensions,
        weight.shape.allSatisfy({ $0 > 0 && $0 <= Int32.max })
      else { return nil }
      if ["F16", "BF16", "F32"].contains(weight.dtype) {
        return weight.shape
      }
      guard weight.dtype == "U32", let scales = entries[path + ".scales"],
        let format = config.perLayerQuantization?.quantization(layer: path),
        (Self.minimumBits...Self.maximumPackedBits).contains(format.bits)
          || format.bits == UInt8.bitWidth, format.groupSize > 0
      else { return nil }
      let packed = weight.shape[1] * UInt32.bitWidth
      let width = packed / format.bits
      guard packed.isMultiple(of: format.bits), width.isMultiple(of: format.groupSize),
        scales.shape == [weight.shape[0], width / format.groupSize]
      else { return nil }
      return [weight.shape[0], width]
    }
  }

  func validateProjections(_ shape: (Int, String) throws -> [Int]?) throws {
    for pair in pairs {
      guard try shape(pair.layer, pair.name) == [pair.output, pair.input] else {
        throw Failure("Incompatible LoRA projection at layer \(pair.layer) \(pair.name).")
      }
    }
  }

}
