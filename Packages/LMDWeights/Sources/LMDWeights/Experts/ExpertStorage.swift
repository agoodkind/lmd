//
//  ExpertStorage.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import LMDGGUF

public struct ExpertStorage: Sendable {
  public let residentSizes: [Int64]
  public let requiresFloat32: Bool

  public init(
    headers: [String: ExpertTensor.Header],
    streamed: (String) -> Bool,
    determinesPrecision: (String) -> Bool = { _ in true }
  ) {
    var sizes = [Int64]()
    var types = Set<String>()
    for (name, header) in headers {
      if !streamed(name) {
        sizes.append(header.dataOffsets[1] - header.dataOffsets[0])
      }
      if determinesPrecision(name) { types.insert(header.dtype) }
    }
    residentSizes = sizes
    requiresFloat32 = types.contains("F32") || (types.contains("F16") && types.contains("BF16"))
  }

  public static func miMo(
    headers: [String: ExpertTensor.Header],
    streamed: Bool,
    validate: ([String: MiMoTensor]) throws -> Void
  ) throws -> Self {
    let tensors = try headers.mapValues { header in
      MiMoTensor(shape: header.shape, dtype: try header.storageType())
    }
    try validate(tensors)
    return Self(headers: headers) { streamed && $0.contains(".mlp.switch_mlp.") }
  }

  static func deepSeekV4(headers: [String: ExpertTensor.Header]) throws -> Self {
    guard
      !headers.keys.contains(where: { name in
        name.contains(".hc_attn.") || name.contains(".hc_ffn.")
      })
    else {
      throw ExpertCheckpointError.invalid(
        "Use converted DeepSeek V4 hyper-connection tensor names.")
    }
    return Self(
      headers: headers,
      streamed: { $0.contains(".ffn.switch_mlp.") },
      determinesPrecision: { name in
        !name.contains(".ffn.switch_mlp.") && !name.contains(".attn_hc.")
          && !name.contains(".ffn_hc.") && !name.contains(".hc_head.")
      })
  }
}
