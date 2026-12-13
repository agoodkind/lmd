//
//  ResponseReasoning.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ResponseReasoning")

struct ResponseReasoning: Sendable {
  typealias KeySource = @Sendable () throws -> SymmetricKey

  enum Purpose: String {
    case messages
    case responses
  }

  private struct Contents: Codable {
    let id: String
    let text: String
  }

  private let key: KeySource
  private let context: Data

  init(model: String, key: @escaping KeySource, purpose: Purpose = .responses) {
    self.key = key
    context = Data("lmd.\(purpose.rawValue).reasoning.v1\u{0}\(model)".utf8)
  }

  static func ephemeralKey() -> KeySource {
    let generated = SymmetricKey(size: .bits256)
    return { generated }
  }

  static func requested(_ fields: OpenAIResponses.Fields, store: Bool) throws -> Bool {
    guard let include = fields["include"], include != .null else { return !store }
    guard case .array(let values) = include,
      values.allSatisfy({ $0 == .string("reasoning.encrypted_content") })
    else { throw OpenAIResponses.Failure.invalid("Use reasoning.encrypted_content in include.") }
    return !store || !values.isEmpty
  }

  private func secret() throws -> SymmetricKey {
    do {
      let value = try key()
      guard value.bitCount == SymmetricKeySize.bits256.bitCount else {
        throw OpenAIResponses.Failure.keyUnavailable
      }
      return value
    } catch {
      throw OpenAIResponses.Failure.keyUnavailable
    }
  }

  func seal(_ text: String, id: String) throws -> String {
    let data = try JSONEncoder().encode(Contents(id: id, text: text))
    let box = try AES.GCM.seal(data, using: secret(), authenticating: context)
    guard let combined = box.combined else { throw OpenAIResponses.Failure.backend }
    log.debug("responses.reasoning_sealed")
    return "lmd1." + combined.base64EncodedString()
  }

  func open(_ value: JSONValue, id: JSONValue?) throws -> String {
    let invalid = OpenAIResponses.Failure.invalid(
      "Use an intact encrypted reasoning item from this LMD installation and model.")
    let prefix = "lmd1."
    guard case .string(let encoded) = value, encoded.hasPrefix(prefix),
      let data = Data(base64Encoded: String(encoded.dropFirst(prefix.count))),
      prefix + data.base64EncodedString() == encoded
    else { throw invalid }
    let secret = try secret()
    do {
      let box = try AES.GCM.SealedBox(combined: data)
      let decoded = try AES.GCM.open(box, using: secret, authenticating: context)
      let contents = try JSONDecoder().decode(Contents.self, from: decoded)
      guard id == nil || id == .null || id == .string(contents.id) else { throw invalid }
      return contents.text
    } catch {
      log.debug("responses.invalid_reasoning")
      throw invalid
    }
  }
}
