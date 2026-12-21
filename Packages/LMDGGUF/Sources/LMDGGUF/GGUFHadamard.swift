//
//  GGUFHadamard.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// PrismML-Eng/llama.cpp, load_hparams_hadamard. Sign vectors are shared by input width.
public struct GGUFHadamard: Sendable {
  public static let block = 1_024
  public let signs: [Int: [Float]]

  public init?(archive: GGUFArchive) throws {
    let fieldCount = 10
    let fields = archive.metadata.filter { $0.key.contains("hadamard") }
    if fields.isEmpty {
      guard !archive.tensors.values.contains(where: { $0.storage == .pq2Zero }) else {
        throw GGUFError("Missing Prism rotation metadata for PQ2_0.")
      }
      return nil
    }
    guard case .text("qwen35") = archive.metadata["general.architecture"],
      fields.count == fieldCount, archive.integer("prism.hadamard.version") == 1,
      archive.integer("prism.hadamard.block_size") == Self.block,
      case .text("normalized-sylvester-walsh-hadamard") = fields["prism.hadamard.transform"],
      case .text("input-last-dimension") = fields["prism.hadamard.axis"],
      case .text("explicit") = fields["prism.hadamard.sign_mode"],
      archive.integer("prism.hadamard.gdn_v_grouped") == 1,
      case .integers(let widths) = fields["prism.hadamard.sign_widths"],
      case .integers(let values) = fields["prism.hadamard.sign_values"],
      case .strings(let names) = fields["prism.hadamard.weight_names"],
      case .strings(["token_embd.weight"]) = fields["prism.hadamard.inverse_weight_names"],
      archive.tensors["token_embd.weight"]?.storage == .pq2Zero,
      archive.tensors["output.weight"] != nil
    else { throw GGUFError("Unsupported Prism Hadamard layout for Qwen3.5.") }

    signs = try Self.signVectors(widths: widths, values: values)
    try validate(names, in: archive)
  }

  private static func signVectors(widths: [Int], values: [Int]) throws -> [Int: [Float]] {
    var result: [Int: [Float]] = [:]
    var start = 0
    for width in widths {
      guard width > 0, width.isMultiple(of: Self.block), width <= values.count - start,
        result[width] == nil
      else { throw GGUFError("Invalid Prism sign width \(width).") }
      result[width] = values[start..<start + width].map(Float.init)
      start += width
    }
    guard start == values.count, values.allSatisfy({ $0 == 1 || $0 == -1 }) else {
      throw GGUFError("Expected one Prism sign of +1 or -1 per input.")
    }

    return result
  }

  private func validate(_ names: [String], in archive: GGUFArchive) throws {
    let rank = 2
    var projections = Set(names)
    guard projections.count == names.count, projections.insert("token_embd.weight").inserted
    else { throw GGUFError("Duplicate Prism weight.") }
    for (name, tensor) in archive.tensors where tensor.shape.count == rank {
      if name.hasSuffix(".ssm_conv1d.weight") {
        guard [.f32, .bf16, .f16].contains(tensor.storage) else {
          throw GGUFError("Expected floating point weights for \(name).")
        }
        continue
      }
      if [".ssm_alpha.weight", ".ssm_beta.weight", ".ssm_beta_alpha.weight"]
        .contains(where: { name.hasSuffix($0) }), [.bf16, .f32].contains(tensor.storage)
      {
        continue
      }
      guard projections.remove(name) != nil, signs[tensor.shape[1]] != nil,
        tensor.storage.affineBits != nil
      else { throw GGUFError("Missing or incompatible Prism rotation for \(name).") }
    }
    if let extra = projections.min() {
      throw GGUFError("Unexpected Prism rotation for \(extra).")
    }
  }

}
