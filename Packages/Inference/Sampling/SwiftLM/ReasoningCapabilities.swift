//
//  ReasoningCapabilities.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ReasoningCapabilities")

// MARK: - ReasoningCapabilities

struct ReasoningCapabilities: Encodable, Sendable {
  let efforts: [String]
  let defaultEffort: String?
  let aliases: [String: String]
  let forced: String?
  let thinks: ChatReasoning.Switch?

  enum CodingKeys: String, CodingKey {
    case efforts, aliases, forced, thinks
    case defaultEffort = "default"
  }

  static func measure(
    _ tokenizer: any Tokenizer,
    thinking: Bool,
    defaultEffort: ReasoningEffort?,
    forced: ReasoningEffort?
  ) -> Self? {

    let selection = forced ?? defaultEffort
    let enabled = selection?.enabled ?? thinking
    func render(_ grade: String?, enabled: Bool) throws -> [Int] {
      var context: [String: any Sendable] = [
        "enable_thinking": enabled, "add_generation_prompt": true,
      ]
      if let grade { context["reasoning_effort"] = grade }
      return try tokenizer.applyChatTemplate(
        messages: [["role": "user", "content": "ping"]], tools: nil, additionalContext: context)
    }

    // Compare actual token sequences, including templates that ignore the grade.
    let baseline: [Int]
    do {
      baseline = try render(selection == .on ? nil : selection?.rawValue, enabled: enabled)
    } catch {
      return nil
    }
    if let forced {
      return Self(
        efforts: [], defaultEffort: nil, aliases: [:], forced: forced.rawValue, thinks: nil)
    }
    return compare(
      baseline: baseline,
      enabled: enabled,
      render: render)
  }

  private static func compare(
    baseline: [Int], enabled: Bool, render: (String?, Bool) throws -> [Int]
  ) -> Self {
    let grades: [ReasoningEffort] = [.minimal, .low, .medium, .high, .xhigh, .max]
    var prompts: [String: [Int]] = [:]
    var rejected = Set<String>()
    ReasoningEffort.$directOnly.withValue(true) {
      for effort in grades + [.disabled, .off] {
        do {
          prompts[effort.rawValue] = try render(effort.rawValue, effort.enabled)
        } catch DecodingError.dataCorrupted(let context)
          where context.codingPath.last?.stringValue == "reasoning_effort"
        {
          log.notice("reasoning.grade_rejected effort=\(effort.rawValue, privacy: .public)")
          rejected.insert(effort.rawValue)
        } catch {
          // A failed probe cannot establish support for this effort.
          continue
        }
      }
    }
    var mapping: [String: String] = [:]
    for effort in grades + [.disabled] where rejected.contains(effort.rawValue) {
      if let target = effort.alternatives.compactMap(\.self).first(where: { prompts[$0] != nil }) {
        mapping[effort.rawValue] = target
      }
    }
    var names: [String] = []
    for grade in grades.map(\.rawValue) {
      guard let tokens = prompts[grade] else { continue }
      if let other = names.first(where: { prompts[$0] == tokens }) {
        mapping[grade] = other
      } else {
        names.append(grade)
      }
    }
    let minimumGrades = 2
    if names.count < minimumGrades {
      names.removeAll()
      mapping = mapping.filter { rejected.contains($0.key) }
    }
    func probe(_ value: Bool) -> [Int]? {
      do {
        return try render(nil, value)
      } catch {
        return nil
      }
    }
    let off = probe(false)
    let on = probe(true)
    let switchable = (off != nil && on != nil && off != on) || !names.isEmpty
    let match = names.first { prompts[$0] == baseline }
    let effectiveDefault = enabled ? match : (switchable ? "none" : nil)
    return Self(
      efforts: names,
      defaultEffort: effectiveDefault,
      aliases: mapping,
      forced: nil,
      thinks: switchable ? ChatReasoning.Switch(enabled) : nil)
  }
}
