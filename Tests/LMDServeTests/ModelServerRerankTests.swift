//
//  ModelServerRerankTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import LMDServeSupport

final class ModelServerRerankTests: XCTestCase {
  func testRerankSendsTheOriginalBodyToTheEmbeddingHost() async throws {
    let requestID = UUID()
    let input = Data(#"{"model":"tiny","query":"one","documents":["two"]}"#.utf8)
    let output = Data(#"{"model":"tiny","results":[{"index":0,"relevance_score":1}]}"#.utf8)
    let server = FakeModelServer(modelID: "tiny", sizeBytes: 42) { request in
      [
        .responseStarted(
          requestID: request.requestID, statusCode: 200, contentType: "application/json"),
        .chunk(requestID: request.requestID, data: output),
        .done(requestID: request.requestID),
      ]
    }
    let result = try await rerankWithEmbeddingServer(
      server: server, body: input, requestID: requestID)
    guard case .buffered(200, _, let body) = result else {
      fail("The reranking host must return a JSON reply.")
      return
    }
    expect(body) == output
    expect(server.lastRequest?.requestID) == requestID
    expect(server.lastRequest?.kind) == .embedding
    expect(server.lastRequest?.endpointPath) == "/v1/rerank"
    expect(server.lastRequest?.openAIBody) == input
  }
}
