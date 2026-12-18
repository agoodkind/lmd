//
//  ColQwenRerankResponse.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMEmbed
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ColQwenRerankResponse")

enum ColQwenRerankResponse {
  private static let success = 200
  private static let invalidRequest = 400
  private static let tooLarge = 413

  static func frames(_ request: BackendRequest, using backend: MLXEmbeddingBackend) async
    -> [BackendFrame]
  {
    let id = request.requestID
    do {
      try Task.checkCancellation()
      guard request.openAIBody.count <= OpenAIEmbeddingRequest.maximumBodyBytes else {
        throw OpenAIRerankRequest.Failure.workLimit
      }
      let input = try JSONDecoder().decode(OpenAIRerankRequest.self, from: request.openAIBody)
      let result = try await backend.rerank(input)
      try Task.checkCancellation()
      return response(id, status: success, data: try JSONEncoder().encode(result))
    } catch let error as OpenAIRerankRequest.Failure {
      return rejection(id, error.localizedDescription, oversized: error == .workLimit)
    } catch let error as OpenAIEmbeddingRequest.Failure {
      return rejection(id, error.description)
    } catch let error as EmbeddingMediaError {
      return rejection(id, error.description)
    } catch is DecodingError {
      return rejection(id, "Provide a text query and an array of text or inline image documents.")
    } catch is CancellationError {
      return [.failed(requestID: id, message: "Reranking request canceled.")]
    } catch {
      log.error("rerank.failed reason=\(String(describing: error), privacy: .private)")
      return [.failed(requestID: id, message: "ColQwen2.5 reranking failed.")]
    }
  }

  private static func rejection(_ id: UUID, _ message: String, oversized: Bool = false)
    -> [BackendFrame]
  {
    do {
      if oversized {
        let body = try JSONEncoder().encode(["detail": message])
        return response(id, status: tooLarge, data: body)
      }
      let body = try JSONEncoder().encode([
        "error": ["message": message, "type": "invalid_request_error"]
      ])
      return response(id, status: invalidRequest, data: body)
    } catch {
      log.error(
        "rerank.error_encoding_failed reason=\(String(describing: error), privacy: .public)")
      return [.failed(requestID: id, message: "The host could not encode the reranking error.")]
    }
  }

  private static func response(_ id: UUID, status: Int, data: Data) -> [BackendFrame] {
    [
      .responseStarted(requestID: id, statusCode: status, contentType: "application/json"),
      .chunk(requestID: id, data: data),
      .done(requestID: id),
    ]
  }
}
