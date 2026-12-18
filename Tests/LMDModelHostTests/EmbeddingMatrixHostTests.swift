//
//  EmbeddingMatrixHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMBackend
import SwiftLMHostProtocol
import XCTest

@testable import lmd_model_host

final class EmbeddingMatrixHostTests: XCTestCase {
  private final class Backend: EmbeddingBackendProtocol {
    let modelID = "tiny"
    let sizeBytes: Int64 = 1
    let matrices: [[[Float]]] = [[[1, 0], [0, 1]], [[-1, 0]]]

    func launch() { fail("Expected the host to reuse the loaded backend.") }
    func shutdown() { /* The fixture does not allocate GPU resources. */  }

    func embed(inputs: [String]) -> EmbeddingForwardResult {
      expect(inputs) == ["query", "page"]
      return EmbeddingForwardResult(output: .matrices(matrices), realTokens: 3)
    }
  }

  func testModelHostEmitsVariableRowCountsAndUsage() async throws {
    let backend = Backend()
    let host = EmbeddingHost(modelPath: backend.modelID, backend: backend, gpuThread: nil)
    let id = UUID()
    let body = Data(#"{"input":["query","page"]}"#.utf8)
    let frames = await host.frames(
      for: BackendRequest(requestID: id, kind: .embedding, openAIBody: body, stream: false))
    let blob = try MatrixBlob.encode(backend.matrices)
    expect(frames) == [
      .matrices(requestID: id, dims: blob.dims, rows: [2, 1], payload: blob.payload),
      .usage(requestID: id, promptTokens: 3, completionTokens: 0),
      .done(requestID: id),
    ]
  }
}
