//
//  VisionOCRTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class VisionOCRTests: XCTestCase {
  func testRetriesTextRecognitionFailureOnceOnCPU() async throws {
    let failure = NSError(domain: "TextRecognition.CRImageReaderError", code: 0)
    var attempts: [String] = []
    let text: String = try await VisionOCR.recognizeWithComputeRecovery {
      attempts.append("default")
      throw failure
    } retryOnCPU: { error in
      attempts.append("cpu")
      expect(error as NSError) == failure
      return "ORANGE 975"
    } retryFast: { _ in
      fail("Unexpected fast retry.")
      return ""
    }
    expect(text) == "ORANGE 975"
    expect(attempts) == ["default", "cpu"]
  }

  func testPreservesCancellationAndInvalidInput() async throws {
    for failure: any Error in [
      CancellationError(), MediaRecognition.Failure.invalid("Provide a decodable image."),
    ] {
      do {
        let _: String = try await VisionOCR.recognizeWithComputeRecovery {
          throw failure
        } retryOnCPU: { _ in
          fail("Unexpected CPU retry.")
          return ""
        } retryFast: { _ in
          fail("Unexpected fast retry.")
          return ""
        }
        fail("Expected the original failure.")
      } catch {
        guard String(reflecting: error) == String(reflecting: failure) else { throw error }
      }
    }
  }

  func testUsesFastRecognitionAfterCPUFailure() async throws {
    let first = NSError(domain: "TextRecognition.CRImageReaderError", code: 0)
    let second = NSError(domain: "TextRecognition.CRImageReaderError", code: 1)
    let text: String = try await VisionOCR.recognizeWithComputeRecovery {
      throw first
    } retryOnCPU: { _ in
      throw second
    } retryFast: { error in
      expect(error as NSError) == second
      return "ORANGE 975"
    }
    expect(text) == "ORANGE 975"
  }

  func testPropagatesFastFailureWithoutAnotherAttempt() async throws {
    let first = NSError(domain: "TextRecognition.CRImageReaderError", code: 0)
    let last = NSError(domain: "TextRecognition.CRImageReaderError", code: 2)
    var attempts = 0
    do {
      let _: String = try await VisionOCR.recognizeWithComputeRecovery {
        throw first
      } retryOnCPU: { error in
        throw error
      } retryFast: { _ in
        attempts += 1
        throw last
      }
      fail("Expected the fast recognition failure.")
    } catch {
      guard error as NSError == last else { throw error }
    }
    expect(attempts) == 1
  }

  private func request(_ url: String) -> Data {
    let input = """
      {"model":"apple-vision-ocr","messages":[
        {"role":"system","content":"Read text."},
        {"role":"user","content":[{"type":"text","text":"Read this."},
          {"type":"image_url","image_url":{"url":"\(url)"}},
          {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BAU="}}]}
      ]}
      """
    return Data(input.utf8)
  }

  func testPreservesImageOrderAndRejectsRemoteURLs() throws {
    let body = request("data:image/png;base64,AQID")
    let images = try VisionOCR.images(from: body)
    expect(images) == [Data([1, 2, 3]), Data([4, 5])]
    for url in ["https://example.org/a.png", "file:///local.png", "data:image/png;base64,???"] {
      let invalid = request(url)
      expect(try VisionOCR.images(from: invalid)).to(throwError())
    }
  }

  func testMessagesAcceptsOCRTextWithoutLanguageModelTokens() throws {
    let result = try VisionOCR.response("Sample", streaming: false)
    guard
      case let .buffered(status, _, data) = AnthropicMessages.response(
        result, model: VisionOCR.model)
    else {
      fail("Expected a Messages response.")
      return
    }
    struct Response: Decodable {
      struct Block: Decodable { let text: String }

      let content: [Block]
      let usage: [String: Int]
    }
    let response = try JSONDecoder().decode(Response.self, from: data)
    expect(status) == 200
    expect(response.content.first?.text) == "Sample"
    expect(response.usage) == ["input_tokens": 0, "output_tokens": 0]
  }

  func testReturnsAssistantTextInBothResponseFormats() async throws {
    struct Choice: Decodable {
      struct Message: Decodable {
        let content: String
        let role: String
      }

      let message: Message
    }
    struct Reply: Decodable {
      let choices: [Choice]
      let model: String
    }
    let text = "Hello\nWorld"
    guard case .buffered(_, _, let body) = try VisionOCR.response(text, streaming: false) else {
      fail("The response did not contain JSON.")
      return
    }
    let reply = try JSONDecoder().decode(Reply.self, from: body)
    expect(reply.model) == "apple-vision-ocr"
    expect(reply.choices.first?.message.role) == "assistant"
    expect(reply.choices.first?.message.content) == text
    guard
      case .streaming(_, _, let events, true, _) = try VisionOCR.response(text, streaming: true)
    else {
      fail("The response did not contain a stream.")
      return
    }
    var content = ""
    var usage: BackendUsage?
    for try await event in events {
      if case .content(_, _, _, let value) = event { content += value }
      if case .finish(_, _, _, _, let counts) = event { usage = counts }
    }
    expect(usage) == BackendUsage(promptTokens: 0, completionTokens: 0, totalTokens: 0)
    expect(content) == text
  }
}
