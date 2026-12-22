//
//  GGUFVocabulary.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFVocabulary: Sendable {
  public let tokens: [String]
  public let types: [Int]
  private let merges: [String]
  public let eos: Int
  private let template: String
  private let llama: Bool
  public let bos: Int?
  public let addBOS: Bool
  public let usesQwen4: Bool
  public let expression: String

  public init(archive: GGUFArchive) throws {
    try self.init(
      metadata: archive.metadata, embeddingCount: archive.tensors["token_embd.weight"]?.shape.first)
  }

  public init(metadata values: [String: GGUFHeader.Value], embeddingCount: Int?) throws {
    func integer(_ key: String) -> Int? { GGUFHeader.integer(key, in: values) }
    guard case .text(let architecture) = values["general.architecture"],
      case .text("gpt2") = values["tokenizer.ggml.model"],
      case .text(let pre) = values["tokenizer.ggml.pre"],
      case .strings(let tokens) = values["tokenizer.ggml.tokens"],
      case .integers(let types) = values["tokenizer.ggml.token_type"],
      case .strings(let merges) = values["tokenizer.ggml.merges"], !merges.isEmpty,
      case .text(let template) = values["tokenizer.chat_template"], !template.isEmpty,
      let endID = integer("tokenizer.ggml.eos_token_id"), tokens.indices.contains(endID),
      embeddingCount == tokens.count,
      tokens.count == types.count
    else { throw GGUFError("Expected an embedded byte-pair tokenizer and chat template.") }
    llama = architecture == "llama"
    // Llama probes the system-message template at load time. Its byte-pair encoder
    // requires a token for every byte even when the checkpoint has a tiny vocabulary.
    if llama || ["qwen4exp", "qwen35", "qwen35moe"].contains(architecture) {
      let vocab = Set(tokens)
      guard BytePairAlphabet.coversAllBytes(vocab) else {
        throw GGUFError("The \(architecture) byte vocabulary is incomplete.")
      }
    }
    let supported: [String]
    switch architecture {
    case "llama": supported = ["llama-bpe", "llama3", "llama-v3"]
    case "qwen4exp": supported = ["qwen4", "qwen35"]
    case "qwen35", "qwen35moe": supported = ["qwen35"]
    default: supported = ["qwen2", "deepseek-r1-qwen"]
    }
    guard supported.contains(pre) else {
      throw GGUFError("Unsupported tokenizer for \(architecture): \(pre).")
    }
    bos = integer("tokenizer.ggml.bos_token_id")
    if let bos, !tokens.indices.contains(bos) { throw GGUFError("Invalid BOS token.") }
    addBOS = integer("tokenizer.ggml.add_bos_token").map { $0 != 0 } ?? llama
    guard !addBOS || bos != nil else { throw GGUFError("Missing BOS token.") }
    guard integer("tokenizer.ggml.add_eos_token") != 1 else {
      throw GGUFError("Automatic EOS insertion is not supported for chat.")
    }
    usesQwen4 = pre == "qwen4"
    expression = Self.pattern(llama: llama, pre: pre)
    self.tokens = tokens
    self.types = types
    self.merges = merges
    eos = endID
    self.template = template
  }

  private static let controlToken = 3
  private static let userToken = 4

  private func isMarker(_ index: Int) -> Bool {
    types[index] == Self.controlToken || types[index] == Self.userToken || index == eos
      || index == bos
  }

  public var markers: [String] {
    tokens.indices.filter(isMarker).map { tokens[$0] }
  }

  private static func pattern(llama: Bool, pre: String) -> String {
    let qwenPattern =
      #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    if llama {
      return qwenPattern.replacingOccurrences(of: #"\p{N}|"#, with: #"\p{N}{1,3}|"#)
    }
    if pre == "qwen4" || pre == "qwen35" {
      return #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"#
        + #" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    }
    return qwenPattern
  }

  public func files() throws -> (tokenizer: Data, configuration: Data) {
    typealias Fields = [String: any Sendable]
    var vocab: [String: Int] = [:]
    var added: [[String: any Sendable]] = []
    for (index, token) in tokens.enumerated() {
      guard vocab.updateValue(index, forKey: token) == nil else {
        throw GGUFError("Duplicate vocabulary entry at \(index).")
      }
      if isMarker(index) {
        added.append([
          "id": index, "content": token,
          "special": types[index] == Self.controlToken || index == eos || index == bos,
          "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
        ])
      }
    }
    let split: [String: any Sendable] = [
      "type": "Split", "pattern": ["Regex": expression],
      "behavior": "Isolated", "invert": false,
    ]
    let byteLevel: [String: any Sendable] = [
      "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
      "use_regex": false,
    ]
    var tokenizer: [String: any Sendable] = [
      "version": "1.0", "added_tokens": added,
      "pre_tokenizer": ["type": "Sequence", "pretokenizers": [split, byteLevel]] as Fields,
      "decoder": byteLevel,
      "model": ["type": "BPE", "vocab": vocab, "merges": merges, "byte_fallback": false] as Fields,
    ]
    if !llama { tokenizer["normalizer"] = ["type": "NFC"] }
    if addBOS, let bos {
      let single: [[String: any Sendable]] = [
        ["SpecialToken": ["id": tokens[bos], "type_id": 0] as Fields],
        ["Sequence": ["id": "A", "type_id": 0] as Fields],
      ]
      let pair: [[String: any Sendable]] =
        single + [
          ["SpecialToken": ["id": tokens[bos], "type_id": 1] as Fields],
          ["Sequence": ["id": "B", "type_id": 1] as Fields],
        ]
      let special: Fields = ["id": tokens[bos], "ids": [bos], "tokens": [tokens[bos]]]
      let post: Fields = [
        "type": "TemplateProcessing", "single": single, "pair": pair,
        "special_tokens": [tokens[bos]: special],
      ]
      tokenizer["post_processor"] = post
    }
    var config: [String: any Sendable] = [
      "tokenizer_class": llama ? "LlamaTokenizer" : "Qwen2Tokenizer",
      "eos_token": tokens[eos],
      "chat_template": template, "add_bos_token": addBOS, "add_eos_token": false,
    ]
    if let bos { config["bos_token"] = tokens[bos] }
    return (
      try JSONSerialization.data(withJSONObject: tokenizer),
      try JSONSerialization.data(withJSONObject: config)
    )
  }
}
