//
//  TurboQuantKVCache+Snapshot.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import LMDWeights
import MLX

extension TurboQuantKVCache {
  // Older snapshots use the number 8 for affine keys.
  static let mseKeyTag = "mse8"

  var usesEightBitMSE: Bool {
    keyBits == UInt8.bitWidth && !affineKeyMode
  }

  var serializedKeyPrecision: String {
    usesEightBitMSE ? Self.mseKeyTag : String(keyBits)
  }

  static func supports(width: Int) -> Bool {
    TurboQuantSnapshot.supports(width: width)
  }

  func matches(_ requested: TurboQuantKVCacheConfiguration) -> Bool {
    keyBits == requested.keyPrecision.bitWidth && valueBits == requested.valuePrecision.bitWidth
      && affineKeyMode == (requested.keyPrecision == .affineEightBit)
  }

  func validatedSnapshot(state: [MLXArray], metadata: [String]) throws -> TurboQuantSnapshot {
    guard (0...UInt8.bitWidth).contains(keyBits), (1...UInt8.bitWidth).contains(valueBits)
    else { throw KVCacheError(message: "Invalid TurboQuantKVCache metaState") }
    do {
      return try TurboQuantSnapshot(
        state: state,
        metadata: metadata,
        keyBits: keyBits,
        valueBits: valueBits,
        affine: affineKeyMode
      ) { width in
        resolvedKVQuantizationGroupSize(
          requested: keyGroupSize,
          keyHeadDim: width,
          valueHeadDim: width
        )
      }
    } catch {
      throw KVCacheError(message: error.message)
    }
  }
}
