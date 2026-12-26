//
//  VisionOCR.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "VisionOCR")

public enum VisionOCR {
  public static let model = "apple-vision-ocr"
  private static let success = 200
  // Apple Vision recognizes pixels without tokenizing a prompt or sampling model tokens.
  private static let usage = BackendUsage(promptTokens: 0, completionTokens: 0, totalTokens: 0)

  private struct Request: Decodable {
    let messages: [Message]
  }

  private struct Message: Decodable {
    let parts: [Part]

    enum CodingKeys: String, CodingKey {
      case content
      case role
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      guard try fields.decode(String.self, forKey: .role) == "user" else {
        parts = []
        return
      }
      do {
        parts = try fields.decode([Part].self, forKey: .content)
      } catch {
        guard case DecodingError.typeMismatch = error else { throw error }
        _ = try fields.decode(String.self, forKey: .content)
        parts = []
      }
    }
  }

  private struct Part: Decodable {
    struct Image: Decodable {
      let url: String
    }

    let type: String
    let imageURL: Image?

    enum CodingKeys: String, CodingKey {
      case imageURL = "image_url"
      case type
    }
  }

  private struct Choice: Encodable {
    struct Message: Encodable {
      let role = "assistant"
      let content: String
    }

    let index = 0
    let message: Message
    let finishReason = "stop"

    enum CodingKeys: String, CodingKey {
      case finishReason = "finish_reason"
      case index
      case message
    }
  }

  private struct Completion: Encodable {
    let id: String
    let object = "chat.completion"
    let model = VisionOCR.model
    let created: Int
    let choices: [Choice]
    let usage = VisionOCR.usage
  }

  public static func images(from data: Data) throws -> [Data] {
    let request: Request
    do {
      request = try JSONDecoder().decode(Request.self, from: data)
    } catch {
      throw MediaRecognition.Failure.invalid("Provide user messages with image_url content.")
    }
    var images: [Data] = []
    for part in request.messages.flatMap(\.parts) where part.type != "text" {
      guard part.type == "image_url", let url = part.imageURL?.url,
        let comma = url.firstIndex(of: ",")
      else {
        throw MediaRecognition.Failure.invalid("Provide image_url objects with base64 data URLs.")
      }
      let header = url[..<comma].lowercased()
      guard header.hasPrefix("data:image/"), header.hasSuffix(";base64"),
        let bytes = Data(base64Encoded: String(url[url.index(after: comma)...])), !bytes.isEmpty
      else {
        throw MediaRecognition.Failure.invalid("Send a base64 image data URL for each image.")
      }
      images.append(bytes)
    }
    guard !images.isEmpty else {
      throw MediaRecognition.Failure.invalid(
        "Attach an image to a user message for text recognition.")
    }
    log.debug("ocr.accepted images=\(images.count, privacy: .public)")
    return images
  }

  public static func recognizeWithComputeRecovery<Value>(
    _ recognize: () async throws -> Value,
    retryOnCPU: (any Error) async throws -> Value,
    retryFast: (any Error) async throws -> Value
  ) async throws -> Value {
    try await retryReaderFailure {
      try await retryReaderFailure(recognize, retry: retryOnCPU)
    } retry: { error in
      try await retryFast(error)
    }
  }

  private static func retryReaderFailure<Value>(
    _ recognize: () async throws -> Value,
    retry: (any Error) async throws -> Value
  ) async throws -> Value {
    do {
      return try await recognize()
    } catch {
      try Task.checkCancellation()
      let failure = error as NSError
      let readerError = "TextRecognition.CRImageReaderError"
      guard failure.domain == readerError || String(reflecting: type(of: error)) == readerError
      else { throw error }
      return try await retry(error)
    }
  }

  public static func response(_ text: String, streaming: Bool) throws -> BackendChatResult {
    let id = "chatcmpl-\(UUID().uuidString)"
    let created = Int(Date().timeIntervalSince1970)
    if streaming {
      let events = AsyncThrowingStream<BackendStreamEvent, Error> { stream in
        stream.yield(.role(id: id, created: created, model: model, role: "assistant"))
        stream.yield(.content(id: id, created: created, model: model, content: text))
        stream.yield(
          .finish(id: id, created: created, model: model, finishReason: "stop", usage: usage))
        stream.finish()
      }
      return .streaming(
        statusCode: success,
        contentType: "text/event-stream",
        events: events,
        appendDoneFrame: true,
        lifetimeToken: nil
      )
    }
    let result = Completion(
      id: id, created: created, choices: [.init(message: .init(content: text))])
    return .buffered(
      statusCode: success, contentType: "application/json", body: try JSONEncoder().encode(result))
  }
}
