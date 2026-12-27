//
//  BrokerProtocolTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//
//  Round-trips every BrokerRequest/BrokerResponse case through
//  JSONEncoder + JSONDecoder so an enum-evolution mistake (renamed
//  case, dropped associated value) fails loudly at build time.
//

import Nimble
import XCTest

@testable import SwiftLMControl
@testable import SwiftLMCore
@testable import SwiftLMRuntime

final class BrokerProtocolTests: XCTestCase {
  func testActiveAttentionDiskQuotaAllowsConcurrentText() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 64)
    func arguments(_ settings: String) throws -> [String]? {
      let json = #"{"model":"tiny","chat":{"active_kv_disk_mb":\#(settings)}}"#
      let request = try JSONDecoder().decode(ModelLoadRequest.self, from: Data(json.utf8))
      let config = try request.resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { _ in nil },
        sameTokenizer: { _, _ in false })
      return config.chat?.swiftLMArguments(for: target.path)
    }
    expect(try arguments("8")) == ["--active-kv-disk-mb", "8"]
    expect(try arguments(#"8,"parallel":2"#)) == ["--active-kv-disk-mb", "8", "--parallel", "2"]
    for invalid in [
      "0", "-1", String(Int.max), #"8,"speculation":"mtp""#, #"8,"prompt_cache_disk_mb":4"#,
      #"8,"kv_format":"bf16""#, #"8,"kv_bits":4"#, #"8,"preemption":true"#,
    ] {
      expect(try arguments(invalid)).to(throwError())
    }
  }

  func testSelectsRecurrentStorageSeparatelyFromQwen4Attention() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 64)
    func arguments(_ fields: String) throws -> [String]? {
      let json = #"{"model":"tiny","chat":{\#(fields)}}"#
      let request = try JSONDecoder().decode(ModelLoadRequest.self, from: Data(json.utf8))
      let config = try request.resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { _ in nil },
        sameTokenizer: { _, _ in false })
      return config.chat?.swiftLMArguments(for: target.path)
    }

    expect(try arguments(#""kv_format":"int8""#)) == ["--int8-kv"]
    expect(try arguments(#""kv_format":"bf16""#)) == ["--bf16-kv"]
    expect(try arguments(#""kv_format":"fp32""#)).to(throwError())
    let flags = #""kv_format":"nvfp4","state_format":"bf16""#
    expect(try arguments(flags)) == ["--nvfp4-kv", "--state-format", "bf16"]
    expect(try arguments(#""state_format":"fp32""#)) == ["--state-format", "fp32"]
    expect(try arguments(#""state_format":"int8""#)).to(throwError())
    for option in [#""kv_bits":4"#, #""turbo_kv":true"#, #""speculation":"mtp""#] {
      expect(try arguments(flags + "," + option)).to(throwError())
    }
  }

  func testNativePredictionAndTurboQuantOptionsSelectDistinctSwiftLMPaths() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny.gguf", sizeBytes: 64)
    func arguments(_ json: String) throws -> [String]? {
      let data = Data(json.utf8)
      let request = try JSONDecoder().decode(ModelLoadRequest.self, from: data)
      let config = try request.resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { _ in nil },
        sameTokenizer: { _, _ in false })
      return config.chat?.swiftLMArguments(for: target.path)
    }
    expect(try arguments(#"{"model":"tiny","chat":{"speculation":"mtp"}}"#)) == ["--mtp"]
    expect(try arguments(#"{"model":"tiny","chat":{"turbo_kv":true}}"#)) == ["--turbo-kv"]
    for bits in ["2", "2.5", "3", "3.5", "4", "6", "8"] {
      let request = #"{"model":"tiny","chat":{"turbo_kv_bits":\#(bits)}}"#
      expect(try arguments(request)) == ["--turbo-kv-bits", bits]
    }
    for bits in ["4", "8"] {
      let request = #"{"model":"tiny","chat":{"kv_bits":\#(bits)}}"#
      expect(try arguments(request)) == ["--kv-bits", bits]
    }
    for extra in [#""turbo_kv":true"#, #""preemption":true"#, #""speculation":"mtp""#] {
      let request = #"{"model":"tiny","chat":{"kv_bits":4,\#(extra)}}"#
      expect(try arguments(request)).to(throwError())
    }
    let saved = #"{"model":"tiny","chat":{"kv_bits":4,"prompt_cache_disk_mb":8}}"#
    expect(try arguments(saved)) == ["--kv-bits", "4", "--prompt-cache-disk-mb", "8"]
    let cappedAffine = #"{"model":"tiny","context_length":512,"chat":{"kv_bits":4}}"#
    expect(try arguments(cappedAffine)).to(throwError())
    let snapshot = """
      {"model":"tiny","chat":{"recurrent_snapshot":"int8","prompt_cache_disk_mb":1}}
      """
    expect(try arguments(snapshot)) == [
      "--recurrent-snapshot", "int8", "--prompt-cache-disk-mb", "1",
    ]
    for setting in [#""turbo_kv":true"#, #""turbo_kv_bits":4"#, #""kv_bits":8"#] {
      let invalidSnapshot = """
        {"model":"tiny","chat":{"recurrent_snapshot":"int8","prompt_cache_disk_mb":1,\(setting)}}
        """
      expect(try arguments(invalidSnapshot)).to(throwError())
    }
    let missingDisk = #"{"model":"tiny","chat":{"recurrent_snapshot":"int8"}}"#
    expect(try arguments(missingDisk)).to(throwError())
    let invalid = #"{"model":"tiny","chat":{"turbo_kv_bits":2.25}}"#
    expect(try arguments(invalid)).to(throwError())
    let window = #"{"model":"tiny","context_length":512,"chat":{"turbo_kv_bits":2.5}}"#
    expect(try arguments(window)).to(throwError())
    expect(try arguments(#"{"model":"tiny","chat":{"preemption":true,"parallel":2}}"#)) == [
      "--preemption", "--parallel", "2",
    ]
    let incompatible = #"{"model":"tiny","chat":{"preemption":true,"turbo_kv":true}}"#
    expect(try arguments(incompatible)).to(throwError())
    let conflict = #"{"model":"tiny","chat":{"turbo_kv":true,"speculation":"mtp"}}"#
    expect(try arguments(conflict)).to(throwError())
    let capped = #"{"model":"tiny","context_length":500,"chat":{"turbo_kv":true}}"#
    expect(try arguments(capped)).to(throwError())
  }

  func testMTPVisionUsesLocalWeightsAndCatalogCapabilitiesAfterHostEncoding() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let vision = ModelCapabilities(vision: true)
    let target = ModelDescriptor(
      id: "target", displayName: "target", path: directory.path, capabilities: vision)
    let assistant = ModelDescriptor(id: "head", displayName: "head", path: "/head", sizeBytes: 1)
    func arguments(_ model: ModelDescriptor, _ fields: String) throws -> [String] {
      let json = #"{"model":"target","chat":{\#(fields)}}"#
      let request = try JSONDecoder().decode(ModelLoadRequest.self, from: Data(json.utf8))
      let config = try request.resolvedConfig(
        for: model, maxParallel: 1, resolve: { _ in assistant }, sameTokenizer: { _, _ in false })
      let chat = try XCTUnwrap(config.chat)
      let encoded = try JSONEncoder().encode(chat)
      let host = try JSONDecoder().decode(ChatLoadOptions.self, from: encoded)
      expect(host) == chat
      let flags = host.swiftLMArguments(for: model.path)
      if host.speculation == .mtp {
        expect(model.loaded(with: host).capabilities.vision) == flags.contains("--vision")
      } else {
        let payload = try XCTUnwrap(String(data: encoded, encoding: .utf8))
        expect(payload).notTo(contain("mtp_target"))
      }
      return flags
    }
    let mtp = #""speculation":"mtp""#
    let forced = mtp + #","mtp_target":"vision""#
    try Data([1]).write(to: directory.appendingPathComponent("model.npz"))
    expect(try arguments(target, forced)) == ["--mtp"]
    try Data([1]).write(to: directory.appendingPathComponent("model-00001-of-00001.safetensors"))
    expect(try arguments(target, mtp)) == ["--vision", "--mtp"]
    expect(try arguments(target, mtp + #","draft_model":"head","mtp_target":"text""#)) == [
      "--vision", "--mtp", "--mtp-assistant-model", "/head",
    ]
    expect(try arguments(target, forced + #","language_only":true"#)) == ["--no-vision", "--mtp"]
    expect(try arguments(target, #""mtp_target":"vision""#)).to(beEmpty())
    let text = ModelDescriptor(id: "target", displayName: "target", path: directory.path)
    expect(try arguments(text, forced)) == ["--mtp"]
    let gguf = ModelDescriptor(
      id: "target", displayName: "target", path: "/target.gguf", capabilities: vision)
    expect(try arguments(gguf, mtp + #","mtp_target":"text""#)) == ["--vision", "--mtp"]
    expect(try arguments(gguf, forced + #","language_only":true"#)) == ["--no-vision", "--mtp"]
  }

  func testChatOptionsResolveLocalDraftAndReserveBothModels() throws {
    let body = """
      {"model":"tiny","pinned":false,"estimate_only":true,"echo_load_config":true,
       "chat":{"draft_model":"draft","prompt_cache_entries":2,"parallel":2,
       "prefill_size":128,"memory_limit_mb":512}}
      """
    let request = try JSONDecoder().decode(ModelLoadRequest.self, from: Data(body.utf8))
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 64)
    let draft = ModelDescriptor(id: "draft", displayName: "draft", path: "/draft", sizeBytes: 16)
    let config = try request.resolvedConfig(
      for: target,
      maxParallel: 2,
      resolve: { $0 == draft.id ? draft : nil },
      sameTokenizer: { $0 == target.path && $1 == draft.path }
    )
    expect(config.weightBytes(for: target)) == 80
    expect(config.chat?.swiftLMArguments(for: target.path)) == [
      "--draft-model", "/draft", "--prompt-cache-entries", "2", "--prefill-size", "128",
      "--parallel", "2", "--mem-limit", "512",
    ]
    expect {
      try request.resolvedConfig(
        for: target, maxParallel: 2, resolve: { _ in draft }, sameTokenizer: { _, _ in false })
    }.to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .invalidRequest
      })
  }

}

// MARK: - Draft models and request validation

extension BrokerProtocolTests {
  func testSpecPrefillRequiresAMatchingScorerAndKeepsOrdinaryDecoding() throws {
    let data = Data(
      #"{"model":"target","chat":{"prefill_backend":"specprefill","draft_model":"draft"}}"#.utf8)
    let request = try JSONDecoder().decode(ModelLoadRequest.self, from: data)
    let target = ModelDescriptor(
      id: "target", displayName: "target", path: "/target", sizeBytes: 64)
    let draft = ModelDescriptor(id: "draft", displayName: "draft", path: "/draft", sizeBytes: 16)
    func load(_ request: ModelLoadRequest, matching: Bool = true) throws -> ModelLoadConfig {
      try request.resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { $0 == draft.id ? draft : nil },
        sameTokenizer: { _, _ in matching })
    }
    let config = try load(request)
    expect(config.weightBytes(for: target)) == 80
    expect(config.chat?.swiftLMArguments(for: target.path)) == ["--spec-prefill-draft", "/draft"]
    expect(try load(request, matching: false)).to(throwError())
    let invalid: [ChatLoadOptions] = [
      .init(prefillBackend: .specPrefill),
      .init(prefillBackend: .specPrefill, draftModel: "draft", speculation: .mtp),
      .init(prefillBackend: .specPrefill, draftModel: "draft", preemption: true),
      .init(prefillBackend: .specPrefill, draftModel: "draft", parallel: 2),
    ]
    for options in invalid {
      let conflict = ModelLoadRequest(model: "target", chat: options)
      expect(try load(conflict)).to(throwError())
    }
  }

  func testMTPAssistantUsesTargetTokenizerAndReservesBothCheckpoints() throws {
    let data = Data(
      #"{"model":"target","chat":{"speculation":"mtp","draft_model":"assistant"}}"#.utf8)
    let request = try JSONDecoder().decode(ModelLoadRequest.self, from: data)
    let draft = ModelDescriptor(
      id: "assistant", displayName: "assistant", path: "/assistant", sizeBytes: 16)
    func resolve(_ target: ModelDescriptor) throws -> ModelLoadConfig {
      try request.resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { $0 == draft.id ? draft : nil },
        sameTokenizer: { _, _ in
          fail("MTP uses the target tokenizer.")
          return false
        })
    }
    let target = ModelDescriptor(
      id: "target", displayName: "target", path: "/target", sizeBytes: 64)
    let config = try resolve(target)
    expect(config.weightBytes(for: target)) == 80
    expect(config.chat?.swiftLMArguments(for: target.path)) == [
      "--mtp", "--mtp-assistant-model", "/assistant",
    ]
    let gguf = ModelDescriptor(
      id: "target", displayName: "target", path: "/target.gguf", capabilities: .init(vision: true))
    expect(try resolve(gguf)).to(throwError())
  }

  func testDiskCacheRejectsAnUnverifiedStandardDraftPair() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 64)
    let local = try draftDirectory(["draft"]).appendingPathComponent("draft")
    let draft = ModelDescriptor(id: "draft", displayName: "draft", path: local.path, sizeBytes: 16)
    func resolve(_ options: ChatLoadOptions) throws -> ModelLoadConfig {
      try ModelLoadRequest(model: target.id, chat: options).resolvedConfig(
        for: target, maxParallel: 2, resolve: { _ in draft }, sameTokenizer: { _, _ in true })
    }
    var options = ChatLoadOptions(draftModel: draft.id, promptCacheDiskMB: 64)
    expect(try resolve(options)).to(throwError())
    options = ChatLoadOptions(draftModel: draft.id, speculation: .dflash2, promptCacheDiskMB: 64)
    let config = try resolve(options)
    expect(config.chat?.promptCacheDiskMB) == 64
    expect(config.chat?.draftModel) == draft.path
  }

  func testExpertStreamingUsesTheTextHostAndRejectsUnavailableCombinations() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 128)
    func resolve(_ options: ChatLoadOptions, for model: ModelDescriptor) throws -> ModelLoadConfig {
      try ModelLoadRequest(model: model.id, chat: options).resolvedConfig(
        for: model, maxParallel: 8, resolve: { _ in nil }, sameTokenizer: { _, _ in true })
    }
    let decoder = JSONDecoder()
    let original = try decoder.decode(ChatLoadOptions.self, from: Data("{}".utf8))
    expect(original.streamExperts) == false
    let body = Data(#"{"stream_experts":true}"#.utf8)
    let options = try decoder.decode(ChatLoadOptions.self, from: body)
    let config = try resolve(options, for: target)
    expect(config.chat?.swiftLMArguments(for: target.path)) == ["--no-vision", "--stream-experts"]
    let encoded = try JSONEncoder().encode(options)
    expect(try decoder.decode(ChatLoadOptions.self, from: encoded)) == options
    let incompatible: [ChatLoadOptions] = [
      .init(streamExperts: true, parallel: 9),
      .init(streamExperts: true, preemption: true),
      .init(prefillBackend: .coreML, streamExperts: true),
      .init(streamExperts: true, turboKV: true),
      .init(draftModel: "other", streamExperts: true),
      .init(speculation: .mtp, streamExperts: true, preemption: true),
      .init(speculation: .dflash2, streamExperts: true),
    ]
    for selection in incompatible {
      expect(try resolve(selection, for: target)).to(throwError())
    }
    let gguf = ModelDescriptor(id: "file", displayName: "file", path: "/file.gguf", sizeBytes: 128)
    let fileConfig = try resolve(options, for: gguf)
    let flags = ["--no-vision", "--stream-experts"]
    expect(fileConfig.chat?.swiftLMArguments(for: gguf.path)) == flags
    let directory = try draftDirectory(["qwen"]).appendingPathComponent("qwen")
    let metadata = directory.appendingPathComponent("config.json")
    let vision = ModelDescriptor(
      id: "qwen", displayName: "qwen", path: directory.path, capabilities: .init(vision: true))
    try Data(#"{"model_type":"qwen3_5_moe"}"#.utf8).write(to: metadata)
    expect(try resolve(options, for: vision)).to(throwError())
    try Data(#"{"model_type":"qwen4_moe"}"#.utf8).write(to: metadata)
    let data = try JSONEncoder().encode(resolve(options, for: vision))
    let host = try decoder.decode(ModelLoadConfig.self, from: data)
    expect(vision.loaded(with: host.chat).capabilities) == vision.capabilities
    expect(host.chat?.swiftLMArguments(for: vision.path)) == ["--vision", "--stream-experts"]
    let language = ChatLoadOptions(languageOnly: true, streamExperts: true)
    let text = try resolve(language, for: vision)
    expect(text.chat?.swiftLMArguments(for: vision.path)) == ["--no-vision", "--stream-experts"]
  }

  func testLanguageOnlyLoadDisablesAutomaticVisionSelection() throws {
    let body = Data(#"{"model":"fixture","chat":{"language_only":true}}"#.utf8)
    let request = try JSONDecoder().decode(ModelLoadRequest.self, from: body)
    expect(request.chat?.swiftLMArguments(for: "/models/qwen.gguf")) == ["--no-vision"]
    expect(ChatLoadOptions().swiftLMArguments(for: "/models/qwen.gguf")).to(beEmpty())
  }

  func testReasoningModesPreserveExplicitNoneAndChildArguments() throws {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny")
    func arguments(_ chat: String) throws -> [String]? {
      let body = Data(#"{"model":"tiny","chat":\#(chat)}"#.utf8)
      let request = try JSONDecoder().decode(ModelLoadRequest.self, from: body)
      let encoded = try JSONEncoder().encode(request)
      let decoded = try JSONDecoder().decode(ModelLoadRequest.self, from: encoded)
      expect(decoded) == request
      let config = try decoded.resolvedConfig(
        for: target, maxParallel: 2, resolve: { _ in nil }, sameTokenizer: { _, _ in false })
      return config.chat?.swiftLMArguments(for: target.path)
    }

    expect(try arguments("{}")).to(beEmpty())
    for effort in ["none", "xhigh"] {
      let fallback = try arguments(#"{"default_reasoning_effort":"\#(effort)"}"#)
      expect(fallback) == ["--default-reasoning-effort", effort]
      let forced = try arguments(#"{"reasoning_effort":"\#(effort)"}"#)
      expect(forced) == ["--reasoning-effort", effort]
    }
    expect(try arguments(#"{"reasoning_effort":"unknown"}"#)).to(throwError())
    expect(try arguments(#"{"default_reasoning_effort":false}"#)).to(throwError())
  }

  func testCoreMLPrefillUsesTheResolvedModelDirectory() throws {
    let options = ChatLoadOptions(prefillBackend: .coreML)
    let target = ModelDescriptor(id: "tiny", displayName: "test", path: "/local/test")
    let request = ModelLoadRequest(model: "tiny", chat: options)
    let config = try request.resolvedConfig(
      for: target, maxParallel: 2, resolve: { _ in nil }, sameTokenizer: { _, _ in false })
    expect(config.chat?.swiftLMArguments(for: target.path)) == [
      "--coreml-prefill", "/local/test/prefill.mlmodelc",
    ]
    let splitBody = #"{"model":"tiny","chat":{"prefill_backend":"coreml_split"}}"#
    let split = try JSONDecoder().decode(ModelLoadRequest.self, from: Data(splitBody.utf8))
    let splitConfig = try split.resolvedConfig(
      for: target, maxParallel: 2, resolve: { _ in nil }, sameTokenizer: { _, _ in false })
    expect(splitConfig.chat?.swiftLMArguments(for: target.path)) == [
      "--coreml-prefill", "/local/test/prefill.swiftlmsplit",
    ]
  }

  func testRejectInvalidChatOptionsBeforeLaunch() {
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny")
    let invalid: [ChatLoadOptions] = [
      .init(promptCacheEntries: 0), .init(parallel: 3), .init(memoryLimitMB: .max),
      .init(prefillSize: -1), .init(draftModel: "tiny"), .init(promptCacheDiskMB: -1),
      .init(speculation: .dflash2, promptCacheDiskMB: .max),
      .init(defaultReasoningEffort: .high, reasoningEffort: .disabled),
      .init(defaultReasoningEffort: .medium, reasoningEffort: .medium),
      .init(prefillBackend: .coreML, parallel: 2),
    ]
    for options in invalid {
      let request = ModelLoadRequest(model: target.id, chat: options)
      expect {
        try request.resolvedConfig(
          for: target, maxParallel: 2, resolve: { _ in target }, sameTokenizer: { _, _ in true })
      }.to(
        throwError { (error: BrokerError) in
          expect(error.kind) == .invalidRequest
        })
    }
  }

  func testModelOnlyHTTPControlRequestsUseTheCLIOptions() throws {
    let body = Data(#"{"model":"fixture/dense"}"#.utf8)
    let decoder = JSONDecoder()
    let load = try decoder.decode(ModelLoadRequest.self, from: body)
    let unload = try decoder.decode(ModelUnloadRequest.self, from: body)
    expect(load) == ModelLoadRequest(model: "fixture/dense")
    expect(unload) == ModelUnloadRequest(model: "fixture/dense")
    let invalid = Data(#"{"model":"fixture/dense","pinned":"true"}"#.utf8)
    expect { try decoder.decode(ModelLoadRequest.self, from: invalid) }.to(throwError())
    expect { try decoder.decode(ModelLoadRequest.self, from: Data("{}".utf8)) }.to(throwError())
  }

  func testRequestRoundTrip() throws {
    let cases: [BrokerRequest] = [
      .health,
      .loaded,
      .preload(request: .init(model: "qwen3", contextLength: 4_096, echoLoadConfig: true)),
      .unload(request: .init(model: "qwen3")),
      .pullStart(slug: "BAAI/bge-m3"),
      .embed(model: "snowflake", inputs: ["one", "two"]),
      .events,
    ]
    for request in cases {
      let encoded = try JSONEncoder().encode(request)
      let decoded = try JSONDecoder().decode(BrokerRequest.self, from: encoded)
      expect(self.describe(decoded)) == self.describe(request)
    }
  }

  func testResponseRoundTrip() throws {
    let snapshot = LoadedSnapshot(
      allocatedGB: 12.5,
      models: [
        .init(
          modelID: "qwen3",
          sizeGB: 12.5,
          lastUsed: Date(timeIntervalSince1970: 1_700_000_000),
          inFlightRequests: 1,
          kind: "chat",
          identifier: "reviewer",
          contextLength: 4_096,
          ttlSeconds: 300,
          loadConfig: ModelLoadConfig(
            identifier: "reviewer", contextLength: 4_096, ttlSeconds: 300),
          capabilities: ModelCapabilities(text: true, vision: true, video: true)
        )
      ]
    )
    let cases: [BrokerResponse] = [
      .ok,
      .loaded(snapshot),
      .preloaded(
        .init(
          type: "llm",
          instanceID: "reviewer",
          loadTimeSeconds: 1.2,
          status: "loaded",
          loadConfig: ModelLoadConfig(identifier: "reviewer", contextLength: 4_096)
        )),
      .unloaded(.init(status: "unloaded", modelIDs: ["qwen3"])),
      .event(.init(kind: .note, model: "qwen3", message: "loaded")),
      .pullEvent(.started(slug: "BAAI/bge-m3", destination: "/tmp/x")),
      .pullEvent(.progress(line: "12% done")),
      .pullCompleted(slug: "BAAI/bge-m3", destination: "/tmp/x"),
      .embeddings([[0.1, 0.2], [0.3, 0.4]]),
      .error(
        .init(
          kind: .servicePaused,
          message: "service paused to preserve battery (low_power_mode)"
        )),
      .error(.init(kind: .modelNotFound, message: "missing")),
    ]
    for response in cases {
      let encoded = try JSONEncoder().encode(response)
      let decoded = try JSONDecoder().decode(BrokerResponse.self, from: encoded)
      expect(self.describe(decoded)) == self.describe(response)
    }
  }

  func testServiceNameStable() {
    expect(brokerXPCServiceName) == "io.goodkind.lmd.control"
  }

  // String(describing:) is good enough to compare enums with associated
  // values without forcing every payload type to conform to Equatable.
  private func describe<T>(_ value: T) -> String {
    String(describing: value)
  }
}
