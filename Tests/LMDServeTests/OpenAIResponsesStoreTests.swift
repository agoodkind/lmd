//
//  OpenAIResponsesStoreTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class OpenAIResponsesStoreTests: XCTestCase {
  private struct Response: Decodable {
    let id: String
  }

  private func create(_ storage: OpenAIResponses, previous: String? = nil) async throws -> String {
    var request = ["model": "tiny", "input": "Q"]
    request["previous_response_id"] = previous
    let result = try await storage.serve(JSONEncoder().encode(request)) { _ in
      let reply = """
        {"choices":[{"message":{"content":"A"},"finish_reason":"stop"}],
         "usage":{"prompt_tokens":4,"completion_tokens":1}}
        """
      return .buffered(statusCode: 200, contentType: "application/json", body: Data(reply.utf8))
    }
    guard case .buffered(200, _, let body) = result else {
      throw OpenAIResponses.Failure.backend
    }
    return try JSONDecoder().decode(Response.self, from: body).id
  }

  private func check(_ storage: OpenAIResponses, id: String, status: Int) async {
    guard case .buffered(let code, _, _) = await storage.retrieve(id) else {
      XCTFail("Expected a buffered response.")
      return
    }
    expect(code) == status
  }

  func testRetrievalProtectsTheResponseAtTheEntryLimit() async throws {
    let storage = OpenAIResponses(capacity: 2)
    let first = try await create(storage)
    let second = try await create(storage)
    let before = await storage.storeStatus()
    await check(storage, id: first, status: 200)
    let third = try await create(storage)
    let after = await storage.storeStatus()
    expect(after.bytes) == before.bytes
    expect(after.hits) == 1
    expect(after.evictions) == 1
    await check(storage, id: second, status: 404)
    await check(storage, id: first, status: 200)
    await check(storage, id: third, status: 200)
  }

  func testContinuationKeepsItsPreviousResponseUnderBytePressure() async throws {
    // Reserve enough bytes for the original response and its longer continuation.
    let sample = OpenAIResponses()
    let original = try await create(sample)
    _ = try await create(sample, previous: original)
    let budget = await sample.storeStatus().bytes

    let storage = OpenAIResponses(capacity: 3, byteLimit: budget)
    let first = try await create(storage)
    let second = try await create(storage)
    let third = try await create(storage, previous: first)
    let after = await storage.storeStatus()
    expect(after.bytes) == budget
    expect(after.hits) == 1
    expect(after.evictions) == 1
    await check(storage, id: second, status: 404)
    await check(storage, id: first, status: 200)
    await check(storage, id: third, status: 200)
  }
}
