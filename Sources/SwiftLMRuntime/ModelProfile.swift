//
//  ModelProfile.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ModelProfile")

public struct ModelProfile: Codable, Sendable {
  public let modelID: String
  public let name: String
  private let defaults: [String: JSONValue]

  public var id: String { "\(modelID):\(name)" }

  struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  init(modelID: String, name: String, data: Data) throws {
    self.modelID = modelID
    self.name = name
    defaults = try JSONDecoder().decode([String: JSONValue].self, from: data)
    try validate()
  }

  public func settings() throws -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    return try encoder.encode(defaults)
  }

  /// Resolve equivalent request fields before applying defaults. SwiftLM reads
  /// max_tokens before max_completion_tokens and top-level thinking before template options.
  public func applying(to body: Data) throws -> Data {
    var fields = try JSONDecoder().decode([String: JSONValue].self, from: body)
    var options = defaults
    let minimumTemperature = 0.01
    if case .double(let temperature) = options["temperature"], temperature > 0,
      temperature < minimumTemperature
    {
      options["temperature"] = .double(minimumTemperature)
    }
    if fields["max_tokens"] != nil || fields["max_completion_tokens"] != nil {
      options.removeValue(forKey: "max_tokens")
      options.removeValue(forKey: "max_completion_tokens")
    }
    Reasoning(fields).removeOverriddenDefaults(from: &options)
    fields.merge(options) { current, fallback in
      guard case .object(let supplied) = current, case .object(let saved) = fallback else {
        return current
      }
      return .object(supplied.merging(saved) { value, _ in value })
    }
    fields["model"] = .string(modelID)
    log.debug("profile.applied")
    return try JSONEncoder().encode(fields)
  }

  public func reasoning(for base: BackendReasoning) -> BackendReasoning {
    guard base.forcedEffort == nil, base.thinks != nil else { return base }
    let options = Reasoning(defaults)
    guard let level = options.profileEffort else { return base }
    let actual = base.aliases[level.rawValue] ?? level.rawValue
    let grade = base.efforts.contains(actual) ? actual : nil
    return BackendReasoning(
      efforts: base.efforts,
      defaultEffort: level.enabled ? grade : "none",
      aliases: base.aliases,
      thinks: .init(rawValue: level.enabled)
    )
  }

  func validate() throws {
    guard !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      !name.isEmpty, name.allSatisfy({ $0.isLetter || $0.isNumber || "._-".contains($0) })
    else {
      throw Invalid(
        "Provide a model ID and a profile name with letters, numbers, dots, dashes or underscores.")
    }
    guard !defaults.isEmpty else { throw Invalid("Provide at least one profile default.") }
    guard defaults["max_tokens"] == nil || defaults["max_completion_tokens"] == nil else {
      throw Invalid("Choose either max_tokens or max_completion_tokens.")
    }
    try Reasoning(defaults).validate()
    for (key, value) in defaults {
      guard try Self.supports(key, value: value) else {
        throw Invalid("Invalid value for profile field \(key).")
      }
    }
  }

  private static func supports(_ key: String, value: JSONValue) throws -> Bool {
    switch key {
    case "kv_bits":
      guard case .int(let bits) = value else { return false }
      return ChatLoadOptions.AffineBits(rawValue: bits) != nil
    case "ignore_eos":
      guard case .bool = value else { return false }
      return true
    case "temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty",
      "repetition_penalty":
      return validNumber(key, value: value)
    case "top_k", "thinking_budget", "thinking_token_budget", "max_tokens", "max_completion_tokens",
      "seed":
      return validInteger(key, value: value)
    case "stop":
      let limit = 4
      let maximumLength = 16_384
      func validStop(_ entry: JSONValue) -> Bool {
        guard case .string(let text) = entry else { return false }
        return !text.isEmpty && text.unicodeScalars.count <= maximumLength
      }
      switch value {
      case .string: return validStop(value)
      case .array(let sequences):
        return sequences.count <= limit && sequences.allSatisfy(validStop)
      default: return false
      }
    case "chat_template_kwargs", "enable_thinking", "reasoning_effort":
      // Reasoning validates these fields together across both request locations.
      return true
    default:
      throw Invalid("Unsupported profile field \(key).")
    }
  }

  private static func validInteger(_ key: String, value: JSONValue) -> Bool {
    guard case .int(let number) = value else { return false }
    if key == "seed" { return true }
    if key == "top_k" { return number >= -1 }
    if key == "max_tokens" || key == "max_completion_tokens" { return number > 0 }
    return number >= 0
  }

  private static func validNumber(_ key: String, value: JSONValue) -> Bool {
    let number: Double
    switch value {
    case .int(let integer): number = Double(integer)
    case .double(let decimal): number = decimal
    default: return false
    }
    guard Float(number).isFinite else { return false }
    let limit = 2.0
    switch key {
    case "temperature": return (0...limit).contains(number)
    case "top_p": return Float(number) > 0 && number <= 1
    case "min_p": return (0...1).contains(number)
    case "presence_penalty", "frequency_penalty": return (-limit...limit).contains(number)
    case "repetition_penalty": return Float(number) > 0
    default: return false
    }
  }
}

// MARK: - ModelProfile

extension ModelProfile {
  private struct Reasoning {
    private static let controls = ["enable_thinking", "reasoning_effort"]
    private let fields: [String: JSONValue]
    private let template: [String: JSONValue]
    private let thinking: JSONValue?
    private let effort: JSONValue?
    private let hasBudget: Bool

    init(_ fields: [String: JSONValue]) {
      self.fields = fields
      if case .object(let values) = fields["chat_template_kwargs"] {
        template = values
      } else {
        template = [:]
      }
      thinking = fields["enable_thinking"] ?? template["enable_thinking"]
      effort = fields["reasoning_effort"] ?? template["reasoning_effort"]
      hasBudget = fields["thinking_budget"] != nil || fields["thinking_token_budget"] != nil
    }

    private var level: ReasoningEffort? {
      guard case .string(let name) = effort else { return nil }
      return ReasoningEffort(rawValue: name)
    }

    var profileEffort: ReasoningEffort? {
      if let level { return level }
      if let thinking { return thinking == .bool(true) ? .on : .disabled }
      return nil
    }

    private var disabled: Bool {
      thinking == .bool(false) || level?.enabled == false
    }

    func validate() throws {
      if fields["chat_template_kwargs"] != nil {
        guard !template.isEmpty, template.keys.allSatisfy(Self.controls.contains) else {
          throw Invalid("Use enable_thinking or reasoning_effort in chat_template_kwargs.")
        }
      }
      for key in Self.controls where fields[key] != nil && template[key] != nil {
        throw Invalid("Provide \(key) once at the top level or in chat_template_kwargs.")
      }
      try validateControls()
      guard fields["thinking_budget"] == nil || fields["thinking_token_budget"] == nil else {
        throw Invalid("Choose either thinking_budget or thinking_token_budget.")
      }
      if hasBudget, disabled { throw Invalid("A thinking budget requires enabled thinking.") }
    }

    private func validateControls() throws {
      if effort != nil, level == nil {
        throw Invalid(
          "Set reasoning_effort to none, off, on, minimal, low, medium, high, xhigh or max.")
      }
      if let thinking {
        guard case .bool(let enabled) = thinking else {
          throw Invalid("Set enable_thinking to true or false.")
        }
        if let level, level.enabled != enabled {
          throw Invalid("enable_thinking conflicts with reasoning_effort \(level.rawValue).")
        }
      }
    }

    func removeOverriddenDefaults(from options: inout [String: JSONValue]) {
      if thinking != nil || effort != nil || (hasBudget && Reasoning(options).disabled) {
        for key in Self.controls { options.removeValue(forKey: key) }
        options.removeValue(forKey: "chat_template_kwargs")
      }
      if hasBudget || disabled {
        options.removeValue(forKey: "thinking_budget")
        options.removeValue(forKey: "thinking_token_budget")
      }
    }
  }
}
