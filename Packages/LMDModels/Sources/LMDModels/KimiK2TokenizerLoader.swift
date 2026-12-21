//
//  KimiK2TokenizerLoader.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon
import OSLog

public struct KimiK2TokenizerLoader: TokenizerLoader {
  private let loader: any TokenizerLoader

  private let log: Logger

  public init(_ loader: any TokenizerLoader, log: Logger) {
    self.log = log
    self.loader = loader
  }

  public func load(from directory: URL) async throws -> any Tokenizer {
    let files = FileManager.default
    let configuration = directory.appendingPathComponent("config.json")
    guard !files.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path),
      files.fileExists(atPath: configuration.path)
    else { return try await loader.load(from: directory) }
    let data = try Data(contentsOf: configuration)
    let model = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
    guard model.modelType == KimiK2.modelType else {
      return try await loader.load(from: directory)
    }
    return try await KimiK2.loadTokenizer(
      from: directory, configuration: data, using: loader, log: log)
  }
}

// MARK: - KimiK2

enum KimiK2 {
  static let modelType = "kimi_k2"
  private static let reservedCount = 256

  private struct Vocabulary: Decodable {
    let vocabSize: Int

    enum CodingKeys: String, CodingKey { case vocabSize = "vocab_size" }
  }

  private struct Layout: Decodable {
    let architectures: [String]
    let quantizationConfig: Quantization?

    struct Quantization: Decodable {
      let quantMethod: String?
    }
  }

  static func create(_ data: Data) throws -> any LanguageModel {
    let decoder = JSONDecoder.json5()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let layout = try decoder.decode(Layout.self, from: data)
    guard layout.architectures == ["DeepseekV3ForCausalLM"],
      layout.quantizationConfig?.quantMethod != "fp8"
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use a DeepSeek V3 Kimi K2 text checkpoint in MLX format.")
    }
    let config = try JSONDecoder.json5().decode(DeepseekV3Configuration.self, from: data)
    return DeepseekV3Model(config)
  }

  static func loadTokenizer(
    from directory: URL, configuration: Data, using loader: any TokenizerLoader, log: Logger
  ) async throws -> any Tokenizer {
    let files = FileManager.default
    let config = try Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json"))
    var fields = try JSONDecoder().decode([String: JSONValue].self, from: config)
    guard fields["tokenizer_class"] == .string("TikTokenTokenizer"),
      case .object(let added) = fields["added_tokens_decoder"]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply the Kimi K2 TikTokenTokenizer configuration and added token IDs.")
    }
    let source = directory.appendingPathComponent("tiktoken.model")
    let ranks = try readRanks(source)
    let size = try JSONDecoder.json5().decode(Vocabulary.self, from: configuration).vocabSize
    guard ranks.count + reservedCount == size else {
      throw ModelFactoryError.invalidConfiguration(
        "Kimi K2 needs 256 reserved IDs after the byte ranks within vocab_size.")
    }
    let tokenizer = try vocabulary(ranks, added: added)
    fields["tokenizer_class"] = .string("GPT2Tokenizer")
    if fields["chat_template"] == nil {
      fields["chat_template"] = .string(
        try String(
          contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8
        ))
    }
    let scratch = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try files.createDirectory(at: scratch, withIntermediateDirectories: false)
    log.debug("kimi.converting count=\(ranks.count, privacy: .public)")
    defer {
      do {
        try files.removeItem(at: scratch)
      } catch {
        log.error("kimi.cleanup_failed error=\(String(describing: error), privacy: .private)")
      }
    }
    try JSONEncoder().encode(tokenizer).write(
      to: scratch.appendingPathComponent("tokenizer.json"))
    try JSONEncoder().encode(fields).write(
      to: scratch.appendingPathComponent("tokenizer_config.json"))
    return try await loader.load(from: scratch)
  }

  private static func readRanks(_ url: URL) throws -> [Data: Int] {
    let fieldCount = 2
    var ranks = [Data: Int]()
    let contents = try String(contentsOf: url, encoding: .utf8)
    for line in contents.split(whereSeparator: \.isNewline) {
      let pair = line.split(whereSeparator: \.isWhitespace)
      guard pair.count == fieldCount, let bytes = Data(base64Encoded: String(pair[0])),
        !bytes.isEmpty, let rank = Int(pair[1]), rank >= 0, String(rank) == pair[1],
        ranks.updateValue(rank, forKey: bytes) == nil
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Invalid Kimi K2 byte rank in \(url.path).")
      }
    }
    guard Set(ranks.values) == Set(0..<ranks.count),
      (UInt8.min...UInt8.max).allSatisfy({ ranks[Data([$0])] != nil })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Supply a complete Kimi K2 byte vocabulary with consecutive ranks.")
    }
    return ranks
  }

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

  private static func vocabulary(_ ranks: [Data: Int], added: [String: JSONValue]) throws
    -> [String: JSONValue]
  {
    let ordered = ranks.sorted { $0.value < $1.value }
    let pieces = ordered.map { entry in
      String(decoding: entry.key.map { alphabet[Int($0)] }, as: UTF16.self)
    }
    var vocab = [String: Int]()
    var merges = [[String]]()
    for (bytes, rank) in ordered {
      vocab[pieces[rank]] = rank
      guard bytes.count > 1 else { continue }
      let previousCount = merges.count
      // TikToken ranks the joined bytes. Every valid split shares that priority.
      for split in 1..<bytes.count {
        guard let left = ranks[bytes.prefix(split)],
          let right = ranks[bytes.dropFirst(split)],
          left < rank, right < rank
        else { continue }
        merges.append([pieces[left], pieces[right]])
      }
      guard merges.count > previousCount else {
        throw ModelFactoryError.invalidConfiguration(
          "Kimi K2 rank \(rank) cannot merge two lower-ranked tokens.")
      }
    }
    let tokens = try reservedTokens(start: ranks.count, added: added, vocab: &vocab)
    let split = JSONValue.object([
      "type": .string("Split"), "pattern": .object(["Regex": .string(pattern)]),
      "behavior": .string("Isolated"), "invert": .bool(false),
    ])
    let byteLevel = JSONValue.object([
      "type": .string("ByteLevel"), "add_prefix_space": .bool(false),
      "use_regex": .bool(false), "trim_offsets": .bool(false),
    ])
    return [
      "version": .string("1.0"), "added_tokens": .array(tokens),
      "pre_tokenizer": .object([
        "type": .string("Sequence"), "pretokenizers": .array([split, byteLevel]),
      ]),
      "decoder": byteLevel,
      "model": .object([
        "type": .string("BPE"), "vocab": .object(vocab.mapValues(JSONValue.int)),
        "merges": .array(merges.map { .array($0.map(JSONValue.string)) }),
        "byte_fallback": .bool(false),
      ]),
    ]
  }

  private static func reservedTokens(
    start: Int, added: [String: JSONValue], vocab: inout [String: Int]
  ) throws -> [JSONValue] {
    let reserved = start..<(start + reservedCount)
    for key in added.keys {
      guard let id = Int(key), String(id) == key, reserved.contains(id) else {
        throw ModelFactoryError.invalidConfiguration(
          "Invalid Kimi K2 added token ID \(key).")
      }
    }
    // Moonshot reserves every ID even when the decoder lists only named markers.
    return try reserved.map { id in
      let entry =
        added[String(id)]
        ?? .object([
          "content": .string("<|reserved_token_\(id)|>"), "normalized": .bool(false),
          "special": .bool(true), "single_word": .bool(false),
          "lstrip": .bool(false), "rstrip": .bool(false),
        ])
      guard case .object(var token) = entry, case .string(let piece) = token["content"],
        token["id"] == nil || token["id"] == .int(id),
        !piece.isEmpty, vocab.updateValue(id, forKey: piece) == nil
      else {
        throw ModelFactoryError.invalidConfiguration("Invalid Kimi K2 added token \(id).")
      }
      token["id"] = .int(id)
      return .object(token)
    }
  }

  // Kimi separates Han runs, case transitions, and groups of up to three digits.
  private static let pattern: String = {
    let upper = #"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"#
    let lower = #"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"#
    let prefix = #"[^\r\n\p{L}\p{N}]?"#
    let suffix = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#
    return [
      #"\p{Han}+"#, prefix + upper + "*" + lower + "+" + suffix,
      prefix + upper + "+" + lower + "*" + suffix,
      #"\p{N}{1,3}"#, #" ?[^\s\p{L}\p{N}]+[\r\n]*"#, #"\s*[\r\n]+"#,
      #"\s+(?!\S)"#, #"\s+"#,
    ].joined(separator: "|")
  }()
}
