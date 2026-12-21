//
//  GGUFHeaderTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import Nimble
import XCTest

final class GGUFHeaderTests: XCTestCase {
  private func header(_ bytes: Data) throws -> GGUFHeader {
    try GGUFHeader(
      data: bytes, source: URL(fileURLWithPath: "weights.gguf"), index: 0, first: [:])
  }

  private func weights(offset: UInt64) -> Data {
    var data = Data()
    func append<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    append(UInt32(0x4655_4747))
    append(UInt32(3))
    append(UInt64(2))
    append(UInt64(0))
    for (name, start) in [("first", UInt64(0)), ("second", offset)] {
      append(UInt64(name.utf8.count))
      data.append(contentsOf: name.utf8)
      append(UInt32(1))
      append(UInt64(2))
      append(GGUFStorage.f32.rawValue)
      append(start)
    }
    while !data.count.isMultiple(of: 32) { data.append(0) }
    data.append(Data(count: 32))
    append(Float(1).bitPattern)
    append(Float(2).bitPattern)
    return data
  }

  func testTensorOffsetsUseTheAlignedPayloadAndRejectOverlapOrTruncation() throws {
    let data = weights(offset: 32)
    let parsed = try header(data)
    let second = try XCTUnwrap(parsed.tensors.first { $0.name == "second" })
    expect(data[second.range]) == data.suffix(8)
    expect(try self.header(self.weights(offset: 0))).to(throwError())
    expect(try self.header(data.dropLast())).to(throwError())
  }

  func testTokenizerMatchesEmbeddingRowsAndKeepsSpecialTokens() throws {
    let settings: [String: GGUFHeader.Value] = [
      "general.architecture": .text("qwen2"),
      "tokenizer.ggml.model": .text("gpt2"),
      "tokenizer.ggml.pre": .text("qwen2"),
      "tokenizer.ggml.tokens": .strings(["a", "b", "ab", "<end>"]),
      "tokenizer.ggml.token_type": .integers([1, 1, 1, 3]),
      "tokenizer.ggml.merges": .strings(["a b"]),
      "tokenizer.chat_template": .text("{{ messages }}"),
      "tokenizer.ggml.eos_token_id": .integer(3),
    ]
    expect(try GGUFVocabulary(metadata: settings, embeddingCount: 3)).to(throwError())
    let vocabulary = try GGUFVocabulary(metadata: settings, embeddingCount: 4)
    expect(vocabulary.markers) == ["<end>"]
    let files = try vocabulary.files()
    struct Config: Decodable {
      let eosToken: String
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(Config.self, from: files.configuration)
    expect(config.eosToken) == "<end>"
  }
}
