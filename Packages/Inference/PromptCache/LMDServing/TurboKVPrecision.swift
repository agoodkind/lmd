//
//  TurboKVPrecision.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import MLXLMCommon

/// Fractional widths use the lower precision for keys and the higher precision for values.
public enum TurboKVPrecision: Double, CaseIterable, ExpressibleByArgument, Sendable {
  case eight = 8
  case four = 4
  case six = 6
  case three = 3
  case threeAndHalf = 3.5
  case two = 2
  case twoAndHalf = 2.5

  public static let allCases: [Self] = [
    .two, .twoAndHalf, .three, .threeAndHalf, .four, .six, .eight,
  ]

  public static let compressionStart = 8_192

  public init?(argument: String) {
    guard let width = Double(argument) else { return nil }
    self.init(rawValue: width)
  }

  public init?(layer: TurboQuantKVCache) {
    guard !layer.affineKeyMode,
      let match = Self.allCases.first(where: { precision in
        precision.keyBits == layer.keyBits && precision.valueBits == layer.valueBits
      }), layer.bits == match.valueBits
    else { return nil }
    self = match
  }

  public var keyBits: Int { Int(rawValue.rounded(.down)) }
  public var valueBits: Int { Int(rawValue.rounded(.up)) }

  public var identifier: String {
    keyBits == valueBits ? "turbo\(keyBits):v1" : "turbo\(keyBits)v\(valueBits):v1"
  }

  public func scope(_ base: PromptCacheScope) -> PromptCacheScope {
    PromptCacheScope(
      digest: "\(identifier):\(Self.compressionStart):" + (base.digest ?? ""),
      generation: base.generation)
  }

  public func configuration(compressionStart: Int = Self.compressionStart) throws
    -> KVCacheConfiguration
  {
    let key: TurboQuantKVCacheConfiguration.KeyPrecision
    let value: TurboQuantKVCacheConfiguration.ValuePrecision
    switch self {
    case .two: (key, value) = (.twoBit, .twoBit)
    case .twoAndHalf: (key, value) = (.twoBit, .threeBit)
    case .three: (key, value) = (.threeBit, .threeBit)
    case .threeAndHalf: (key, value) = (.threeBit, .fourBit)
    case .four: (key, value) = (.fourBit, .fourBit)
    case .six: (key, value) = (.sixBit, .sixBit)
    case .eight: (key, value) = (.eightBit, .eightBit)
    }
    let selected = try TurboQuantKVCacheConfiguration(
      keyPrecision: key,
      valuePrecision: value,
      compressionStart: compressionStart)
    return KVCacheConfiguration(strategy: .turboQuant(selected), compatibility: .allowPartial)
  }
}
