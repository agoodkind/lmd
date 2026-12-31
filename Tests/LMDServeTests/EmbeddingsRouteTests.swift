//
//  EmbeddingsRouteTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-30.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

final class EmbeddingsRouteTests: XCTestCase {
  private struct Model: Decodable {
    let id: String
    let kind: String
  }

  private struct Catalog: Decodable {
    let data: [Model]
  }

  private struct Batch: Decodable {
    struct Row: Decodable {
      let embedding: [Double]
    }

    let data: [Row]
  }

  private struct Loaded: Decodable {
    struct Host: Decodable {
      let kind: String
    }

    let models: [Host]
  }

  func testEmbeddingsBatchAgainstRunningBroker() async throws {
    guard let base = ProcessInfo.processInfo.environment["LMD_TEST_BASE_URL"] else {
      throw XCTSkip("Run make test-integration to start an isolated broker.")
    }
    let root = try XCTUnwrap(URL(string: base))
    let catalog: Catalog = try await fetch(root.appending(path: "v1/models"))
    let name = "nvidia/NV-EmbedCode-7b-v1"
    let model = try XCTUnwrap(catalog.data.first { $0.id == name })
    expect(model.kind) == "embedding"

    struct Request: Encodable {
      let model: String
      let input: [String]
    }
    let inputs = ["integration probe", "a longer line of code for the second probe"]
    let body = try JSONEncoder().encode(Request(model: name, input: inputs))
    let result: Batch = try await fetch(root.appending(path: "v1/embeddings"), body: body)
    expect(result.data.count) == inputs.count
    for row in result.data {
      expect(row.embedding.count) == 4_096
      let norm = sqrt(row.embedding.reduce(0) { $0 + $1 * $1 })
      expect(norm) == (expected: 1, delta: 0.001)
    }

    let loaded: Loaded = try await fetch(root.appending(path: "swiftlmd/loaded"))
    expect(loaded.models.contains { $0.kind == "embedding" }) == true
  }

  private func fetch<Value: Decodable>(_ url: URL, body: Data? = nil) async throws -> Value {
    var request = URLRequest(url: url)
    if let body {
      request.httpMethod = "POST"
      request.httpBody = body
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    }
    let (data, response) = try await URLSession.shared.data(for: request)
    let http = try XCTUnwrap(response as? HTTPURLResponse)
    expect(http.statusCode) == 200
    return try JSONDecoder().decode(Value.self, from: data)
  }
}
