//
//  ModelProfileStoreTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import XCTest

@testable import SwiftLMRuntime

final class ModelProfileStoreTests: XCTestCase {
  private struct Applied: Decodable {
    let model: String
    let temperature: Double
    let topP: Double
    let maxTokens: Int?
    let maxCompletionTokens: Int
    let chatTemplateKwargs: [String: Bool]
  }

  private struct Template: Decodable {
    let reasoningEffort: String?
    let enableThinking: JSONValue?
    let addGenerationPrompt: JSONValue?
  }

  private struct ReasoningBody: Decodable {
    let ignoreEos: JSONValue?
    let kvBits: Int?
    let reasoningEffort: String?
    let enableThinking: JSONValue?
    let thinkingBudget: Int?
    let thinkingTokenBudget: Int?
    let chatTemplateKwargs: Template?
    let temperature: Double?
  }

  private let base = ModelDescriptor(id: "org/chat:4bit", displayName: "tiny", path: "/models/chat")

  private func directory() throws -> URL {
    let manager = FileManager.default
    let parent = manager.temporaryDirectory.appending(path: UUID().uuidString)
    try manager.createDirectory(at: parent, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: parent) }
    return parent.appending(path: "profiles")
  }

  private func lookup(_ id: String) -> ModelDescriptor? {
    id == base.id ? base : nil
  }

  private func apply(_ defaults: String, to request: String = "{}") throws -> ReasoningBody {
    let profile = try ModelProfile(modelID: base.id, name: "test", data: Data(defaults.utf8))
    let data = try profile.applying(to: Data(request.utf8))
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(ReasoningBody.self, from: data)
  }

  func testRequestOverridesProfileCachePrecision() throws {
    let defaults = #"{"kv_bits":4}"#
    expect(try self.apply(defaults).kvBits) == 4
    expect(try self.apply(defaults, to: #"{"kv_bits":8}"#).kvBits) == 8
    expect(try self.apply(#"{"kv_bits":5}"#)).to(throwError())
  }

  func testExplicitFalseOverridesAnIgnoreEOSProfileDefault() throws {
    let defaults = #"{"ignore_eos":true}"#
    expect(try self.apply(defaults).ignoreEos) == .bool(true)
    expect(try self.apply(defaults, to: #"{"ignore_eos":false}"#).ignoreEos) == .bool(false)
    expect(try self.apply(#"{"ignore_eos":"true"}"#)).to(throwError())
  }

  func testSavedSamplingControlsSurviveReloadAndExplicitOverrides() throws {
    let path = try directory()
    let defaults = """
      {"temperature":0.001,"top_p":1,"min_p":0,"top_k":-1,"presence_penalty":-2,
       "frequency_penalty":-0.75,"repetition_penalty":0.5,"seed":-42,
       "stop":["one","two","three","four"],"ignore_eos":true,"reasoning_effort":"low"}
      """
    let saved = try ModelProfileStore(directory: path).save(
      modelID: base.id, name: "sample", defaults: Data(defaults.utf8), lookup: lookup)
    let profile = try ModelProfileStore(directory: path).show(saved.id)
    let decoder = JSONDecoder()
    var expected = try decoder.decode([String: JSONValue].self, from: Data(defaults.utf8))
    expect(try decoder.decode([String: JSONValue].self, from: profile.settings())) == expected
    expected["model"] = .string(base.id)
    expected["temperature"] = .double(0.01)
    let applied = try profile.applying(to: Data("{}".utf8))
    expect(try decoder.decode([String: JSONValue].self, from: applied)) == expected
    let explicit = Data(
      #"{"temperature":0,"presence_penalty":0,"top_k":4,"ignore_eos":false}"#.utf8)
    let overrides = try decoder.decode([String: JSONValue].self, from: explicit)
    expected.merge(overrides) { _, supplied in supplied }
    let updated = try profile.applying(to: explicit)
    expect(try decoder.decode([String: JSONValue].self, from: updated)) == expected
  }

  func testSamplingBoundariesAndStopLengths() throws {
    let maximum = String(repeating: "猫", count: 16_384)
    let defaults = """
      {"temperature":2,"top_p":0.01,"min_p":1,"top_k":0,"presence_penalty":2,
       "frequency_penalty":-2,"repetition_penalty":1,"stop":"\(maximum)"}
      """
    expect(try self.apply(defaults).temperature) == 2
    expect(try self.apply(#"{"temperature":0,"frequency_penalty":2}"#).temperature) == 0
    expect(try self.apply(#"{"stop":"\#(maximum)x"}"#)).to(throwError())
  }

  func testRejectsInvalidSamplingDefaultsWithTheFieldName() throws {
    let invalid: [(String, JSONValue)] = [
      ("temperature", .double(-0.1)), ("temperature", .double(2.1)), ("temperature", .bool(false)),
      ("top_p", .int(0)), ("top_p", .double(1.1)), ("top_p", .double(1e-100)),
      ("min_p", .double(-0.1)), ("min_p", .double(1.1)),
      ("top_k", .int(-2)), ("top_k", .double(0.5)), ("seed", .string("5")),
      ("presence_penalty", .double(-2.1)), ("presence_penalty", .int(3)),
      ("frequency_penalty", .int(-3)), ("frequency_penalty", .double(2.1)),
      ("repetition_penalty", .int(0)), ("repetition_penalty", .double(-0.1)),
      ("repetition_penalty", .double(1e100)), ("frequency_penalty", .string("0")),
      ("stop", .array(Array(repeating: .string("end"), count: 5))),
      ("stop", .array([.string("")])), ("logit_bias", .object(["1": .int(2)])),
    ]
    for (key, value) in invalid {
      let input = try JSONEncoder().encode([key: value])
      do {
        _ = try ModelProfile(modelID: base.id, name: "invalid", data: input)
        fail("The profile accepted an invalid \(key).")
      } catch {
        guard let failure = error as? ModelProfile.Invalid else { throw error }
        expect(failure.localizedDescription).to(contain(key))
      }
    }
  }

  func testEffortsPreserveTheirLevelAndDoNotSetABudget() throws {
    for level in ["none", "off", "on", "minimal", "low", "medium", "high", "xhigh", "max"] {
      let defaults = #"{"reasoning_effort":"\#(level)"}"#
      let body = try apply(defaults)
      expect(body.reasoningEffort) == level
      expect(body.thinkingBudget) == nil
      expect(body.thinkingTokenBudget) == nil
      let nested = try apply(
        #"{"chat_template_kwargs":\#(defaults)}"#,
        to: #"{"chat_template_kwargs":{"add_generation_prompt":true}}"#)
      expect(nested.chatTemplateKwargs?.reasoningEffort) == level
      expect(nested.chatTemplateKwargs?.addGenerationPrompt) == .bool(true)
      expect(nested.thinkingBudget) == nil
      expect(nested.thinkingTokenBudget) == nil
    }
  }

  func testAdvertisedEffortReflectsAliasesAndForcedLoads() throws {
    let defaults = Data(#"{"reasoning_effort":"medium"}"#.utf8)
    let profile = try ModelProfile(modelID: "tiny", name: "thinking", data: defaults)
    let loaded = BackendReasoning(
      efforts: ["low", "high", "xhigh"],
      defaultEffort: "none",
      aliases: ["medium": "high"],
      thinks: .init(rawValue: false))
    let result = profile.reasoning(for: loaded)
    expect(result.defaultEffort) == "high"
    expect(result.thinks?.rawValue) == true
    let forced = BackendReasoning(efforts: [], forcedEffort: "none")
    expect(profile.reasoning(for: forced)) == forced
  }

  func testRequestCanDisableProfileThinkingAcrossLocations() throws {
    let defaults = """
      {"temperature":0.2,"enable_thinking":true,"thinking_token_budget":128,
       "chat_template_kwargs":{"reasoning_effort":"high"}}
      """
    let disabled = try apply(
      defaults,
      to: #"{"chat_template_kwargs":{"enable_thinking":false,"add_generation_prompt":true}}"#)
    expect(disabled.temperature) == 0.2
    expect(disabled.enableThinking) == nil
    expect(disabled.chatTemplateKwargs?.enableThinking) == .bool(false)
    expect(disabled.chatTemplateKwargs?.reasoningEffort) == nil
    expect(disabled.chatTemplateKwargs?.addGenerationPrompt) == .bool(true)
    expect(disabled.thinkingTokenBudget) == nil

    let off = try apply(defaults, to: #"{"reasoning_effort":"off"}"#)
    expect(off.reasoningEffort) == "off"
    expect(off.enableThinking) == nil
    expect(off.chatTemplateKwargs?.reasoningEffort) == nil
    expect(off.thinkingTokenBudget) == nil

    let none = try apply(
      #"{"reasoning_effort":"max","thinking_budget":128}"#,
      to: #"{"chat_template_kwargs":{"reasoning_effort":"none"}}"#)
    expect(none.reasoningEffort) == nil
    expect(none.chatTemplateKwargs?.reasoningEffort) == "none"
    expect(none.thinkingBudget) == nil
  }

  func testRequestBudgetAliasesOverrideTheProfileCap() throws {
    let defaults = #"{"reasoning_effort":"high","thinking_budget":128}"#
    let lower = try apply(defaults, to: #"{"reasoning_effort":"low"}"#)
    expect(lower.reasoningEffort) == "low"
    expect(lower.thinkingBudget) == 128
    let zero = try apply(defaults, to: #"{"thinking_token_budget":0}"#)
    expect(zero.reasoningEffort) == "high"
    expect(zero.thinkingTokenBudget) == 0
    expect(zero.thinkingBudget) == nil
    let override = try apply(#"{"thinking_token_budget":8}"#, to: #"{"thinking_budget":32}"#)
    expect(override.thinkingBudget) == 32
    expect(override.thinkingTokenBudget) == nil
    let budget = try apply(#"{"reasoning_effort":"off"}"#, to: #"{"thinking_budget":4}"#)
    expect(budget.reasoningEffort) == nil
    expect(budget.thinkingBudget) == 4
  }

  func testRejectsConflictingOrInvalidReasoningDefaults() {
    func reject(_ defaults: String) {
      let data = Data(defaults.utf8)
      expect(try ModelProfile(modelID: self.base.id, name: "test", data: data))
        .to(throwError(), description: defaults)
    }
    reject(#"{"reasoning_effort":"extreme"}"#)
    reject(#"{"chat_template_kwargs":{"reasoning_effort":false}}"#)
    reject(#"{"reasoning_effort":"max","chat_template_kwargs":{"reasoning_effort":"low"}}"#)
    reject(#"{"enable_thinking":false,"chat_template_kwargs":{"reasoning_effort":"high"}}"#)
    reject(#"{"reasoning_effort":"none","enable_thinking":true}"#)
    reject(#"{"chat_template_kwargs":{"reasoning_effort":"off"},"thinking_budget":16}"#)
    reject(#"{"thinking_token_budget":2,"thinking_budget":1}"#)
    reject(#"{"thinking_token_budget":-1}"#)
  }

  func testRequestOverridesEquivalentFieldsAndKeepsTheBaseModelID() throws {
    let path = try directory()
    let writer = ModelProfileStore(directory: path)
    let defaults = """
      {"temperature":0.4,"top_p":0.9,"max_tokens":50,"enable_thinking":true}
      """
    let profile = try writer.save(
      modelID: base.id, name: "brief", defaults: Data(defaults.utf8), lookup: lookup)
    let reader = ModelProfileStore(directory: path)
    let resolved = try reader.resolve("org/chat:4bit:brief", lookup: lookup)
    let input = """
      {"model":"org/chat:4bit:brief","temperature":0,"max_completion_tokens":12,
       "chat_template_kwargs":{"enable_thinking":false}}
      """
    guard let resolved else { throw ModelProfile.Invalid("Expected the saved profile.") }
    let data = try resolved.applying(to: Data(input.utf8))
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let body = try decoder.decode(Applied.self, from: data)
    expect(body.model) == base.id
    expect(body.temperature) == 0
    expect(body.topP) == 0.9
    expect(body.maxTokens) == nil
    expect(body.maxCompletionTokens) == 12
    expect(body.chatTemplateKwargs["enable_thinking"]) == false
    expect(try reader.profiles().map(\.id)) == [profile.id]
    try writer.delete(profile.id)
    expect(try reader.profiles().isEmpty) == true
  }

  func testReplacementKeepsPrivatePermissionsAndExactModelsTakePrecedence() throws {
    let path = try directory()
    let store = ModelProfileStore(directory: path)
    let data = Data(#"{"top_k":2}"#.utf8)
    _ = try store.save(modelID: base.id, name: "test", defaults: data, lookup: lookup)
    let replacement = Data(#"{"top_k":3}"#.utf8)
    let profile = try store.save(
      modelID: base.id, name: "test", defaults: replacement, lookup: lookup)
    let files = try FileManager.default.contentsOfDirectory(
      at: path, includingPropertiesForKeys: nil)
    expect(files.count) == 1
    let folder = try FileManager.default.attributesOfItem(atPath: path.path)
    expect(folder[.posixPermissions] as? Int) == 0o700
    for file in files {
      let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
      expect(attributes[.posixPermissions] as? Int) == 0o600
    }
    let settings = try store.show(profile.id).settings()
    expect(try JSONDecoder().decode([String: Int].self, from: settings)) == ["top_k": 3]
    let exact = try store.resolve(profile.id) { _ in self.base }
    expect(exact?.id) == nil
    expect(try store.save(modelID: self.base.id, name: "test", defaults: data) { _ in self.base })
      .to(throwError())
  }
}
