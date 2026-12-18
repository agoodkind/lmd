//
//  EmbeddingMatrixResponseTests.swift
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

final class EmbeddingMatrixResponseTests: XCTestCase {
  func testMatrixFramePreservesOneMatrixPerItemThroughHTTP() async throws {
    struct Reply: Decodable {
      struct Row: Decodable {
        let embedding: [[Float]]
        let index: Int
      }

      let data: [Row]
      let usage: [String: Int]
    }
    let body = Data(#"{"input":["query","page"]}"#.utf8)
    let matrices: [[[Float]]] = [[[0, 1], [1, 0]], [[-1, 0]]]
    let blob = try MatrixBlob.encode(matrices)
    let server = FakeModelServer(modelID: "tiny", sizeBytes: 42) { request in
      [
        .matrices(
          requestID: request.requestID, dims: blob.dims, rows: blob.rows, payload: blob.payload),
        .usage(requestID: request.requestID, promptTokens: 3, completionTokens: 0),
        .done(requestID: request.requestID),
      ]
    }
    let result = try await embedWithModelServer(server: server, body: body, requestID: UUID())
    expect(result.output) == .matrices(matrices)
    let request = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)
    let reply = try JSONDecoder().decode(
      Reply.self, from: result.responseData(modelID: "tiny", request: request))
    expect(reply.data.map(\.embedding)) == matrices
    expect(reply.data.map(\.index)) == [0, 1]
    expect(reply.usage) == ["prompt_tokens": 3, "total_tokens": 3]
  }

  func testBase64MatrixReportsItsReducedRowMajorShape() throws {
    struct Reply: Decodable {
      struct Row: Decodable {
        let embedding: Data
        let shape: [Int]
      }

      let data: [Row]
    }
    let body = Data(#"{"input":"query","encoding_format":"base64","dimensions":2}"#.utf8)
    let request = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)
    let result = EmbeddingServerResult(
      output: .matrices([[[3, 4, 12], [0, 2, 3]]]), promptTokens: 2)
    let reply = try JSONDecoder().decode(
      Reply.self, from: result.responseData(modelID: "tiny", request: request))
    let row = try XCTUnwrap(reply.data.first)
    expect(row.shape) == [2, 2]
    expect(row.embedding) == Data([154, 153, 25, 63, 205, 204, 76, 63, 0, 0, 0, 0, 0, 0, 128, 63])
  }
}
