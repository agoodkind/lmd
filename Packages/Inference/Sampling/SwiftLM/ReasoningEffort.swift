//
//  ReasoningEffort.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation

import struct Jinja.TemplateException

private let log = AppLogger.logger(category: "ReasoningEffort")

enum ReasoningEffort: String, CaseIterable, Decodable, ExpressibleByArgument, Sendable {
  case disabled = "none"
  case high, low, max, medium, minimal, off, on, xhigh

  static let allCases: [Self] = [
    .disabled, .off, .on, .minimal, .low, .medium, .high, .xhigh, .max,
  ]

  var enabled: Bool { self != .disabled && self != .off }

  // Only retry the tokenizer's render. Media preparation and inference run once.
  @TaskLocal static var directOnly = false

  var alternatives: [String?] {
    switch self {
    case .disabled: return ["off", nil]
    case .off: return [nil]
    case .minimal: return ["low"]
    case .medium: return ["high"]
    case .high, .max: return ["xhigh"]
    default: return []
    }
  }

  static func render(
    context: [String: any Sendable]?,
    using render: ([String: any Sendable]?) throws -> [Int]
  ) throws -> [Int] {
    guard var context, let name = context["reasoning_effort"] as? String,
      let effort = Self(rawValue: name)
    else {
      return try render(context)
    }
    let retries = directOnly ? [] : effort.alternatives
    for candidate in [Optional(name)] + retries {
      if let candidate {
        context["reasoning_effort"] = candidate
      } else {
        context.removeValue(forKey: "reasoning_effort")
      }
      do {
        return try render(context)
      } catch let error as TemplateException {
        let message = String(describing: error).lowercased()
          .replacingOccurrences(of: "_", with: " ")
        let rejections = [
          "unexpected reasoning effort", "unsupported reasoning effort", "invalid reasoning effort",
          "unknown reasoning effort", "reasoning effort must", "reasoning effort is not supported",
          "supported efforts", "invalid effort", "unsupported effort",
        ]
        guard candidate != nil, rejections.contains(where: { message.contains($0) }) else {
          throw ChatReasoning.invalid(
            .messages, "The template rejected this conversation: \(error)")
        }
      }
    }
    throw ChatReasoning.invalid(
      .reasoningEffort, "The model template does not accept reasoning_effort \(name).")
  }
}

// MARK: - ChatReasoning

struct ChatReasoning: Sendable {
  struct Switch: Codable, Sendable {
    let value: Bool

    init(_ value: Bool) { self.value = value }
    init(from decoder: Decoder) throws {
      value = try decoder.singleValueContainer().decode(Bool.self)
    }

    func encode(to encoder: Encoder) throws {
      var field = encoder.singleValueContainer()
      try field.encode(value)
    }
  }

  struct TemplateOptions: Decodable {
    let enableThinking: Switch?
    let reasoningEffort: ReasoningEffort?
    let preserveThinking: Switch?

    enum CodingKeys: String, CodingKey {
      case enableThinking = "enable_thinking"
      case reasoningEffort = "reasoning_effort"
      case preserveThinking = "preserve_thinking"
    }
  }

  let thinking: Switch?
  let kwargs: [String: AnyCodable]?
  let effort: ReasoningEffort?
  let budget: Int?
  private let preserveThinking: Switch?

  static func invalid(_ key: ChatCompletionRequest.CodingKeys, _ message: String) -> DecodingError {
    .dataCorrupted(.init(codingPath: [key], debugDescription: message))
  }

  init(_ request: ChatCompletionRequest, config: ServerConfig) throws {
    kwargs = request.chatTemplateKwargs
    let options = try kwargs.map { fields in
      let data = try JSONSerialization.data(withJSONObject: fields.mapValues(\.value))
      return try JSONDecoder().decode(TemplateOptions.self, from: data)
    }
    if let direct = request.preserveThinking, let nested = options?.preserveThinking?.value,
      direct != nested
    {
      throw Self.invalid(.preserveThinking, "Use matching preserve_thinking values.")
    }
    preserveThinking = request.preserveThinking.map(Switch.init) ?? options?.preserveThinking
    if let top = request.reasoningEffort, let nested = options?.reasoningEffort,
      top != nested, top.enabled || nested.enabled
    {
      throw Self.invalid(.reasoningEffort, "Use the same reasoning_effort in both locations.")
    }
    let grade = options?.reasoningEffort ?? request.reasoningEffort
    let switches = [request.enableThinking, options?.enableThinking?.value, grade?.enabled]
      .compactMap(\.self)
    guard Set(switches).count <= 1 else {
      throw Self.invalid(
        .enableThinking, "Use compatible enable_thinking and reasoning_effort values.")
    }
    if let first = request.thinkingBudget, let second = request.thinkingTokenBudget, first != second
    {
      throw Self.invalid(
        .thinkingTokenBudget, "thinking_token_budget and thinking_budget must agree.")
    }
    let fallback = switches.isEmpty ? config.defaultReasoningEffort : nil
    effort = config.reasoningEffort ?? grade ?? fallback
    budget = request.thinkingTokenBudget ?? request.thinkingBudget
    thinking = (effort?.enabled ?? switches.first ?? budget.map { _ in true }).map(Switch.init)
    if let limit = budget ?? config.thinkingBudget, limit < 0 || thinking?.value == false {
      let key: ChatCompletionRequest.CodingKeys =
        request.thinkingTokenBudget == nil
        ? .thinkingBudget : .thinkingTokenBudget
      throw Self.invalid(key, "Use a nonnegative thinking budget with thinking enabled.")
    }
  }

  func context(enabled: Bool) -> [String: any Sendable] {
    var context = chatTemplateContext(kwargs: kwargs, enableThinking: enabled)
    context.removeValue(forKey: "reasoning_effort")
    if let effort, effort != .on { context["reasoning_effort"] = effort.rawValue }
    if let preserveThinking { context["preserve_thinking"] = preserveThinking.value }
    return context
  }
}
