//
//  BytePairAlphabet.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

public enum BytePairAlphabet {
  // GPT-2 assigns code points above Latin-1 to nonprinting bytes.
  private static let alphabet: [UInt16] = {
    let ascii = 33...126
    let latinBeforeHyphen = 161...172
    let latinAfterHyphen = 174...255
    var next = UInt16(UInt8.max) + 1
    return (Int(UInt8.min)...Int(UInt8.max)).map { byte in
      switch byte {
      case ascii, latinBeforeHyphen, latinAfterHyphen: return UInt16(byte)
      default:
        defer { next += 1 }
        return next
      }
    }
  }()

  static func coversAllBytes(_ vocabulary: Set<String>) -> Bool {
    alphabet.allSatisfy { vocabulary.contains(String(decoding: [$0], as: UTF16.self)) }
  }

  public static func piece(_ bytes: some Sequence<UInt8>) -> String {
    String(decoding: bytes.map { alphabet[Int($0)] }, as: UTF16.self)
  }
}
