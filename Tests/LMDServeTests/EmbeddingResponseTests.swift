//
//  EmbeddingResponseTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import LMDServeSupport

final class EmbeddingResponseTests: XCTestCase {
  func testEmbeddingMediaAndUsageSurviveTransportAndOutputReduction() async throws {
    struct Reply: Decodable {
      struct Row: Decodable {
        let embedding: Data
        let index: Int
      }

      let data: [Row]
      let usage: [String: Int]
    }
    let body = Data(
      """
      {"model":"tiny","items":[{"image":"data:image/png;base64,AQID"},{"text":"caption"}],
       "encoding_format":"base64","dimensions":2}
      """.utf8)
    let server = FakeModelServer(modelID: "tiny", sizeBytes: 42) { request in
      let (dims, payload) = VectorBlob.encode([[3, 4, 12], [0, 2, 3]])
      return [
        .vectors(requestID: request.requestID, dims: dims, payload: payload),
        .usage(requestID: request.requestID, promptTokens: 91, completionTokens: 0),
        .done(requestID: request.requestID),
      ]
    }
    let result = try await embedWithModelServer(server: server, body: body, requestID: UUID())
    expect(server.lastRequest?.openAIBody) == body
    let request = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)
    let data = try result.responseData(modelID: "tiny", request: request)
    let reply = try JSONDecoder().decode(Reply.self, from: data)
    expect(reply.data.map(\.index)) == [0, 1]
    expect(reply.usage) == ["prompt_tokens": 91, "total_tokens": 91]
    // The shortened first vector is [0.6, 0.8] in little-endian Float32.
    expect(reply.data.first?.embedding) == Data([154, 153, 25, 63, 205, 204, 76, 63])
    expect(reply.data.last?.embedding) == Data([0, 0, 0, 0, 0, 0, 128, 63])
  }

  func testEmbeddingFloatOutputPreservesFullWidthAndRejectsInvalidRows() throws {
    struct Reply: Decodable {
      struct Row: Decodable { let embedding: [Float] }

      let data: [Row]
    }
    let request = try JSONDecoder().decode(
      OpenAIEmbeddingRequest.self, from: Data(#"{"input":"test","dimensions":8}"#.utf8))
    let result = EmbeddingServerResult(vectors: [[0.2, 0.5]], promptTokens: 3)
    let data = try result.responseData(modelID: "tiny", request: request)
    expect(try JSONDecoder().decode(Reply.self, from: data).data.first?.embedding) == [0.2, 0.5]
    let invalid = EmbeddingServerResult(vectors: [[.nan]], promptTokens: 3)
    expect(try invalid.responseData(modelID: "tiny", request: request)).to(throwError())
  }
}
