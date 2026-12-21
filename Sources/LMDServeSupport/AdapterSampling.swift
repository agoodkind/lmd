//
//  AdapterSampling.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "AdapterSampling")

// MARK: - AdapterSampling

enum AdapterSampling {
  typealias Fields = [String: JSONValue]
  private typealias Invalid = AnthropicMessages.Invalid

  // The Messages decoder converts top-level keys from snake case. Read only these
  // fields from the same decoder to preserve nulls without reparsing media content.
  private enum MessageKey: String, CodingKey {
    case frequencyPenalty
    case ignoreEos
    case kvBits
    case logitBias
    case minP
    case normalizeGreedy
    case presencePenalty
    case repetitionPenalty
    case returnProgress
    case seed
    case stop
    case stopSequences
    case stream
    case temperature
    case topK
    case topP
  }

  static func messageFields(from decoder: Decoder) throws -> Fields {
    let container = try decoder.container(keyedBy: MessageKey.self)
    let keys: [(MessageKey, String)] = [
      (.temperature, "temperature"), (.topP, "top_p"), (.topK, "top_k"), (.minP, "min_p"),
      (.presencePenalty, "presence_penalty"), (.frequencyPenalty, "frequency_penalty"),
      (.repetitionPenalty, "repetition_penalty"), (.seed, "seed"), (.logitBias, "logit_bias"),
      (.stop, "stop"), (.stopSequences, "stop_sequences"), (.stream, "stream"),
      (.ignoreEos, "ignore_eos"), (.returnProgress, "return_progress"),
      (.normalizeGreedy, "normalize_greedy"), (.kvBits, "kv_bits"),
    ]
    var fields: Fields = [:]
    for (key, name) in keys where container.contains(key) {
      fields[name] = try container.decode(JSONValue.self, forKey: key)
    }
    return fields
  }

  static func apply(
    _ fields: Fields, to body: inout Fields, messages: Bool = false, countOnly: Bool = false
  ) throws {
    let stream = try flag(fields, "stream")
    let progress = try flag(fields, "return_progress")
    let ignore = try flag(fields, "ignore_eos")
    _ = try flag(fields, "normalize_greedy")
    guard !progress || (stream && !countOnly) else {
      throw Invalid("Set stream to true to use return_progress during generation.")
    }
    guard !ignore || !constrainedOutput(body) else {
      throw Invalid("Remove ignore_eos when using structured output or constrained tool calls.")
    }
    if let bias = fields["logit_bias"], bias != .null, bias != .object([:]) {
      throw Invalid("Use an empty object or null for logit_bias.")
    }
    let samples = try sampling(fields)
    let stop = try stops(fields, messages: messages)
    guard !countOnly else { return }
    body["stream"] = .bool(stream)
    if stream { body["stream_options"] = .object(["include_usage": .bool(true)]) }
    body["ignore_eos"] = fields["ignore_eos"]
    body["normalize_greedy"] = fields["normalize_greedy"]
    body["return_progress"] = fields["return_progress"]
    body["stop"] = stop
    for (key, value) in samples { body[key] = value }
    log.debug("sampling.applied streaming=\(stream, privacy: .public)")
  }

  private static func flag(_ fields: Fields, _ key: String) throws -> Bool {
    guard case .bool(let value) = fields[key] ?? .bool(false) else {
      throw Invalid("Set \(key) to true or false.")
    }
    return value
  }

  private static func constrainedOutput(_ body: Fields) -> Bool {
    if let choice = body["tool_choice"], choice != .string("auto") { return true }
    let outputKeys = ["response_format", "structured_outputs", "guided_grammar"]
    return outputKeys.contains { body[$0] != nil && body[$0] != .null }
  }

  private static func sampling(_ fields: Fields) throws -> Fields {
    var result: Fields = [:]
    if let bits = fields["kv_bits"] {
      guard case .int(let value) = bits, ChatLoadOptions.AffineBits(rawValue: value) != nil else {
        throw Invalid("Set kv_bits to 4 or 8.")
      }
      result["kv_bits"] = bits
    }
    let numeric = [
      "temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty",
      "repetition_penalty",
    ]
    let minimumTemperature = 0.01
    for key in numeric {
      guard let value = fields[key], value != .null else { continue }
      let number: Double
      switch value {
      case .int(let integer): number = Double(integer)
      case .double(let decimal): number = decimal
      default: throw Invalid("Use a number for \(key).")
      }
      guard number.isFinite, inRange(number, for: key) else {
        throw Invalid("The value for \(key) is outside its supported range.")
      }
      if key == "temperature", number > 0, number < minimumTemperature {
        result[key] = .double(minimumTemperature)
      } else {
        result[key] = value
      }
    }
    for key in ["top_k", "seed"] {
      guard let value = fields[key], value != .null else { continue }
      guard case .int(let integer) = value else { throw Invalid("Use an integer for \(key).") }
      guard key != "top_k" || integer >= -1 else {
        throw Invalid("Use -1, zero or a positive integer for top_k.")
      }
      result[key] = value
    }
    return result
  }

  private static func inRange(_ number: Double, for key: String) -> Bool {
    let limit = 2.0
    switch key {
    case "temperature": return (0...limit).contains(number)
    case "top_p": return number > 0 && number <= 1
    case "min_p": return (0...1).contains(number)
    case "repetition_penalty": return number > 0
    default: return (-limit...limit).contains(number)
    }
  }

  private static func stops(_ fields: Fields, messages: Bool) throws -> JSONValue? {
    let key = messages ? "stop_sequences" : "stop"
    let other = messages ? "stop" : "stop_sequences"
    guard fields[other] == nil || fields[other] == .null else {
      throw Invalid("Use \(key) instead of \(other).")
    }
    guard let value = fields[key], value != .null else { return nil }
    let limit = 4
    let maximumLength = 16_384
    let items: [JSONValue]
    switch value {
    case .string where !messages: items = [value]
    case .array(let stops) where stops.count <= limit: items = stops
    default: throw Invalid("Use an array of up to four strings for \(key).")
    }
    for item in items {
      guard case .string(let text) = item, !text.isEmpty,
        text.unicodeScalars.count <= maximumLength,
        !messages || !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      else { throw Invalid("Each \(key) string must contain text and fit in 16384 characters.") }
    }
    return value
  }
}
