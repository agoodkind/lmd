//
//  AnthropicMessages+Thinking.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ThinkingOptions")

// MARK: - AnthropicMessages

extension AnthropicMessages {
  static func replayThinking(_ fields: Fields, cipher: ResponseReasoning) throws -> String {
    guard case .string(let visible) = fields["thinking"] ?? .string(""),
      case .string(let signature) = fields["signature"] ?? .string("")
    else { throw Invalid("Use strings for thinking and signature.") }
    log.debug("messages.thinking_replayed")
    if signature.isEmpty, !visible.isEmpty { return visible }
    do {
      return try cipher.open(.string(signature), id: nil)
    } catch OpenAIResponses.Failure.invalid {
      guard !visible.isEmpty else {
        throw Invalid("Provide visible thinking text or an intact signature from this model.")
      }
      return visible
    } catch {
      throw Invalid("Cannot open the thinking block with the local reasoning key.")
    }
  }

  struct ThinkingOptions {
    let override: JSONValue?
    let budget: Int?
    let effort: ReasoningEffort?
    let preserve: JSONValue?

    init(
      template: Fields?,
      explicit: JSONValue?,
      budgets: [Int?],
      effort: JSONValue? = nil,
      preserve: JSONValue? = nil
    ) throws {
      let options = template ?? [:]
      let valid = ["enable_thinking", "reasoning_effort", "preserve_thinking"]
      guard options.keys.allSatisfy(valid.contains) else {
        throw Invalid(
          "Use enable_thinking, reasoning_effort or preserve_thinking in chat_template_kwargs.")
      }
      self.preserve = try Self.preservation(preserve, template: options["preserve_thinking"])
      let direct = try Self.parse(effort)
      let nested = try Self.parse(options["reasoning_effort"])
      if let direct, let nested, direct.rawValue != nested.rawValue,
        direct.enabled || nested.enabled
      {
        throw Invalid("The reasoning effort values disagree.")
      }
      let requestedEffort = direct ?? nested
      self.effort = requestedEffort
      let switchValue = try Self.requestedSwitch(explicit, template: options["enable_thinking"])
      if let requestedEffort, let switchValue, switchValue != .bool(requestedEffort.enabled) {
        throw Invalid("The reasoning effort conflicts with enable_thinking.")
      }
      let requested = Set(budgets.compactMap(\.self))
      guard requested.count <= 1, requested.first.map({ $0 >= 0 }) != false else {
        throw Invalid("Provide one nonnegative integer thinking budget.")
      }
      override = switchValue
      budget = requested.first
    }

    private static func preservation(_ direct: JSONValue?, template: JSONValue?) throws
      -> JSONValue?
    {
      var selected: JSONValue?
      for value in [direct, template].compactMap(\.self) where value != .null {
        guard case .bool = value, selected == nil || selected == value else {
          throw Invalid("Provide one consistent Boolean value for preserve_thinking.")
        }
        selected = value
      }
      return selected
    }

    private static func parse(_ value: JSONValue?) throws -> ReasoningEffort? {
      guard let value, value != .null else { return nil }
      guard case .string(let name) = value, let parsed = ReasoningEffort(rawValue: name) else {
        throw Invalid(
          "Choose none, off, on, minimal, low, medium, high, xhigh or max for reasoning effort.")
      }
      return parsed
    }

    private static func requestedSwitch(_ explicit: JSONValue?, template: JSONValue?) throws
      -> JSONValue?
    {
      var switchValue: JSONValue?
      if let explicit, explicit != .null {
        guard case .bool = explicit else { throw Invalid("Set enable_thinking to true or false.") }
        switchValue = explicit
      }
      if let template {
        guard case .bool(let value) = template else {
          throw Invalid("Set chat_template_kwargs.enable_thinking to true or false.")
        }
        guard switchValue == nil || switchValue == .bool(value) else {
          throw Invalid("The enable_thinking values disagree.")
        }
        switchValue = .bool(value)
      }
      return switchValue
    }

    func apply(to body: inout Fields, enabled: JSONValue?) throws {
      let active = override ?? effort.map { JSONValue.bool($0.enabled) } ?? enabled
      if let budget {
        guard active != .bool(false) else {
          throw Invalid("A thinking budget requires enabled thinking.")
        }
        body["thinking_budget"] = .int(budget)
      }
      if let active { body["enable_thinking"] = active }
      body["preserve_thinking"] = preserve
      if let effort { body["reasoning_effort"] = .string(effort.rawValue) }
      log.debug("options.applied")
    }
  }
}
