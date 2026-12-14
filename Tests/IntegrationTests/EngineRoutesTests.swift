//
//  EngineRoutesTests.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class EngineRoutesTests: XCTestCase {
  private struct Readiness: Decodable {
    let ready: Bool
  }

  private struct Weights: Decodable {
    let released: Bool
    let releasedModels: [String]
    let restores: Int
    let restoreFailures: Int

    enum CodingKeys: String, CodingKey {
      case released
      case releasedModels = "released_models"
      case restores
      case restoreFailures = "restore_failures"
    }
  }

  private struct Status: Decodable {
    let instanceID: UUID
    let ready: Bool
    let weights: Weights
    let models: [LoadedSnapshot.LoadedModel]

    enum CodingKeys: String, CodingKey {
      case instanceID = "instance_id"
      case ready
      case weights
      case models
    }
  }

  private struct Release: Decodable {
    let released: Bool
    let weights: Weights
  }

  private struct Rejection: Decodable {
    struct Detail: Decodable {
      let type: String
      let message: String
    }

    let error: Detail
  }

  private struct Usage: Decodable {
    let promptTokens: Int
    let completionTokens: Int

    enum CodingKeys: String, CodingKey {
      case promptTokens = "prompt_tokens"
      case completionTokens = "completion_tokens"
    }
  }

  private struct Chat: Decodable {
    let model: String
    let usage: Usage
  }

  private struct Cache: Decodable {
    let diskEntries: Int
    let diskHits: Int

    enum CodingKeys: String, CodingKey {
      case diskEntries = "disk_entries"
      case diskHits = "disk_hits"
    }
  }

  private struct UnexpectedStatus: Error, CustomStringConvertible {
    let path: String
    let expected: Int
    let actual: Int

    var description: String {
      "\(path) returned HTTP \(actual). The test expected HTTP \(expected)."
    }
  }

  private func localDaemon() throws -> URL {
    let environment = ProcessInfo.processInfo.environment
    guard environment["LMD_XPC_USE_LAUNCHD_DAEMON"] == "1",
      let value = environment["LMD_TEST_BASE_URL"], let url = URL(string: value),
      url.scheme == "http", let host = url.host,
      ["localhost", "127.0.0.1", "[::1]"].contains(host),
      url.port != nil, url.user == nil, url.password == nil,
      url.query == nil, url.fragment == nil, url.path.isEmpty || url.path == "/"
    else { throw XCTSkip("Run make test-integration with the local launchd test daemon.") }
    return url
  }

  private func request<Body: Decodable>(
    _ base: URL, _ path: String, body: Data? = nil, status: Int = 200
  ) async throws -> Body {
    let url = try XCTUnwrap(URL(string: path, relativeTo: base)?.absoluteURL)
    var request = URLRequest(url: url)
    if let body {
      request.httpMethod = "POST"
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
      request.httpBody = body
    }
    let (data, response) = try await URLSession.shared.data(for: request)
    let http = try XCTUnwrap(response as? HTTPURLResponse)
    guard http.statusCode == status else {
      throw UnexpectedStatus(path: path, expected: status, actual: http.statusCode)
    }
    if body == nil { expect(http.value(forHTTPHeaderField: "Cache-Control")) == "no-store" }
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    return try decoder.decode(Body.self, from: data)
  }

  func testReadinessStatusAndInvalidReleaseRequests() async throws {
    let base = try localDaemon()
    let readiness: Readiness = try await request(base, "/ready")
    let status: Status = try await request(base, "/status")
    expect(readiness.ready) == true
    expect(status.ready) == readiness.ready
    for invalid in [#"{"model":"tiny"}"#, "[]"] {
      let rejection: Rejection = try await request(
        base, "/v1/memory/release", body: Data(invalid.utf8), status: 400)
      expect(rejection.error.type) == "invalid_request_error"
      expect(rejection.error.message).to(contain("{}"))
    }
  }

  func testRepeatedParallelBatchesFinishEveryRequest() async throws {
    let base = try localDaemon()
    let environment = ProcessInfo.processInfo.environment
    guard environment["LMD_TEST_HUB_SERVICE"]?.hasPrefix("io.goodkind.lmd.control.test") == true,
      environment["LMD_TEST_BATCH_MODEL"] == "fixture/utf17"
    else {
      throw XCTSkip("Use the isolated eight-slot broker with LMD_TEST_BATCH_MODEL=fixture/utf17.")
    }
    let slots = 8
    let alias = "batch-\(UUID().uuidString.lowercased())"
    let load = ModelLoadRequest(
      model: "fixture/utf17", identifier: alias, chat: ChatLoadOptions(parallel: slots))
    let _: ModelLoadResponse = try await request(
      base, "/api/v1/models/load", body: JSONEncoder().encode(load), status: 202)
    do {
      let configuration = URLSessionConfiguration.ephemeral
      configuration.httpMaximumConnectionsPerHost = slots
      let session = URLSession(configuration: configuration)
      defer { session.invalidateAndCancel() }
      let url = try XCTUnwrap(URL(string: "/v1/chat/completions", relativeTo: base)?.absoluteURL)
      for _ in 0..<3 {
        try await withThrowingTaskGroup(of: Int.self) { group in
          for _ in 0..<slots {
            group.addTask {
              var call = URLRequest(url: url)
              call.httpMethod = "POST"
              call.setValue("application/json", forHTTPHeaderField: "Content-Type")
              call.httpBody = Data(
                """
                {"model":"\(alias)","messages":[{"role":"user","content":"Hello"}],
                 "max_tokens":128,"ignore_eos":true,"temperature":0,"cache_salt":"\(UUID())"}
                """.utf8)
              let (data, response) = try await session.data(for: call)
              let http = try XCTUnwrap(response as? HTTPURLResponse)
              guard http.statusCode == 200 else {
                throw UnexpectedStatus(path: url.path, expected: 200, actual: http.statusCode)
              }
              expect(http.value(forHTTPHeaderField: "Connection")?.lowercased()) == "close"
              return try JSONDecoder().decode(Chat.self, from: data).usage.completionTokens
            }
          }
          for try await count in group {
            expect(count) == 128
          }
        }
      }
    } catch {
      try await unload(base, alias: alias)
      throw error
    }
    try await unload(base, alias: alias)
  }

  func testReleaseAndAliasReloadKeepDenseModelConfigurationAndDiskCache() async throws {
    let base = try localDaemon()
    let environment = ProcessInfo.processInfo.environment
    guard let service = environment["LMD_TEST_HUB_SERVICE"],
      service.hasPrefix("io.goodkind.lmd.control.test"),
      let model = environment["LMD_TEST_DENSE_MODEL"], model == "fixture/dense"
    else { throw XCTSkip("Use the isolated test daemon with LMD_TEST_DENSE_MODEL=fixture/dense.") }
    let initial: Status = try await request(base, "/status")
    // The release route stops every idle model in the daemon.
    guard initial.models.isEmpty, initial.weights.releasedModels.isEmpty else {
      throw XCTSkip("Use a dedicated test daemon without resident or released models.")
    }
    let alias = "engine-dense-\(UUID().uuidString.lowercased())"
    let options = ChatLoadOptions(promptCacheDiskMB: 4, promptCacheEntries: 3, parallel: 2)
    let load = ModelLoadRequest(
      model: model, identifier: alias, echoLoadConfig: true, chat: options)
    do {
      let loaded: ModelLoadResponse = try await request(
        base, "/api/v1/models/load", body: JSONEncoder().encode(load), status: 202)
      expect(loaded.status) == "loaded"
      expect(loaded.instanceID) == alias
      let config = try XCTUnwrap(loaded.loadConfig)
      expect(config.chat) == options
      try await verifyRelease(base, alias: alias, config: config, initial: initial)
    } catch {
      let failure = error
      do {
        try await unload(base, alias: alias)
      } catch {
        fail("Could not unload the dense fixture after the request failed. \(error)")
        throw failure
      }
      throw failure
    }
    try await unload(base, alias: alias)
  }

  private func verifyRelease(
    _ base: URL, alias: String, config: ModelLoadConfig, initial: Status
  ) async throws {
    let prompt = Data(
      """
      {"model":"\(alias)","messages":[{"role":"user","content":"Hello"}],
       "max_tokens":2,"temperature":0,"enable_thinking":false,"cache_salt":"\(alias)"}
      """.utf8)
    let first: Chat = try await request(base, "/v1/chat/completions", body: prompt)
    expect(first.model) == alias
    expect(first.usage.promptTokens) > 1
    let cachePath = "/swiftlmd/prompt-cache?model=\(alias)"
    let cold: Cache = try await request(base, cachePath)
    expect(cold.diskEntries) > 0
    expect(cold.diskHits) == 0

    let before: Status = try await request(base, "/status")
    let owned = try XCTUnwrap(before.models.first { $0.identifier == alias })
    guard before.instanceID == initial.instanceID, before.models.count == 1,
      before.weights.releasedModels.isEmpty
    else { throw XCTSkip("Only the dedicated dense fixture can be resident during release.") }
    expect(owned.loadConfig) == config
    let result: Release = try await request(base, "/v1/memory/release", body: Data("{}".utf8))
    expect(result.released) == true
    expect(result.weights.released) == true
    expect(result.weights.releasedModels) == [owned.modelID]
    let released: Status = try await request(base, "/status")
    expect(released.models).to(beEmpty())
    expect(released.weights.releasedModels) == [owned.modelID]
    expect(released.ready) == true

    let next: Chat = try await request(base, "/v1/chat/completions", body: prompt)
    expect(next.model) == alias
    expect(next.usage.promptTokens) == first.usage.promptTokens
    let restored: Status = try await request(base, "/status")
    expect(restored.instanceID) == initial.instanceID
    expect(restored.weights.released) == false
    expect(restored.weights.releasedModels).to(beEmpty())
    expect(restored.weights.restores) == before.weights.restores + 1
    expect(restored.weights.restoreFailures) == before.weights.restoreFailures
    expect(restored.models.count) == 1
    let model = try XCTUnwrap(restored.models.first)
    expect(model.modelID) == owned.modelID
    expect(model.identifier) == alias
    expect(model.loadConfig) == config
    let warm: Cache = try await request(base, cachePath)
    expect(warm.diskHits) == 1
  }

  private func unload(_ base: URL, alias: String) async throws {
    let result: ModelUnloadResponse = try await request(
      base,
      "/api/v1/models/unload",
      body: JSONEncoder().encode(ModelUnloadRequest(identifier: alias)))
    expect(result.status) == "unloaded"
    expect(result.modelIDs.count) == 1
  }
}
