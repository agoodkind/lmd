//
//  OCRFixture.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

enum OCRFixture {
  private struct AddedToken: Encodable {
    let content: String
    let id: Int
    let special = true
    let normalized = false
    let singleWord = false
    let lstrip = false
    let rstrip = false
  }

  private struct Vocabulary: Encodable {
    let version = "1.0"
    let addedTokens: [AddedToken]
    let decoder = ["type": "Fuse"]
    let model: Model
  }

  private struct Model: Encodable {
    let type = "BPE"
    let unkToken = "<unk>"
    let vocab: [String: Int]
    let merges: [String] = []
    let fuseUnk = false
    let byteFallback = false
  }

  private struct Part: Encodable {
    let type: String
    let text: String?
    let imageUrl: [String: String]?
  }

  private struct Message: Encodable {
    let role = "user"
    let content: [Part]
  }

  private struct Request: Encodable {
    let model: String
    let maxTokens: Int
    let temperature = 0
    let messages: [Message]
    let processorKwargs: [String: Bool]?
    let stream = false
  }

  private static func save(_ value: some Encodable, to destination: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    encoder.keyEncodingStrategy = .convertToSnakeCase
    try encoder.encode(value).write(to: destination, options: .withoutOverwriting)
  }

  static func tokenizer(
    special: [String: Int],
    vocabulary: [String: Int],
    directory: URL
  ) throws {
    let added = special.sorted { $0.value < $1.value }.map { entry in
      AddedToken(content: entry.key, id: entry.value)
    }
    let settings = Vocabulary(addedTokens: added, model: Model(vocab: vocabulary))
    try save(settings, to: directory.appending(component: "tokenizer.json"))
  }

  static func request(
    model: String,
    png: Data,
    imageFirst: Bool,
    crops: Bool,
    to destination: URL
  ) throws {
    let image = Part(
      type: "image_url",
      text: nil,
      imageUrl: ["url": "data:image/png;base64," + png.base64EncodedString()])
    let text = Part(type: "text", text: "Read.", imageUrl: nil)
    let message = Message(content: imageFirst ? [image, text] : [text, image])
    let globalTokens = 2
    let unlimitedTokens = 3
    let request = Request(
      model: model,
      maxTokens: imageFirst ? globalTokens : unlimitedTokens,
      messages: [message],
      processorKwargs: crops ? ["crop_to_patches": true] : nil)
    try save(request, to: destination)
  }
}
