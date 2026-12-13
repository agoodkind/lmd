//
//  InlinePDFTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class InlinePDFTests: XCTestCase {
  private typealias Failure = MediaRecognition.Failure
  private typealias Page = InlinePDF.Page

  private let file = #"{"type":"file","file":{"file_data":"JVBERi1vbmU="}}"#
  private let image = #"{"type":"image_url","image_url":{"url":"data:image/png;base64,WA=="}}"#

  private actor Renderer {
    private(set) var calls: [InlinePDF.Input] = []

    func render(_ input: InlinePDF.Input) -> [[Page]] {
      calls.append(input)
      return [
        [Page(text: "First", png: Data("A".utf8)), Page(text: "", png: Data("B".utf8))],
        [Page(text: "Last", png: Data("C".utf8))],
      ]
    }
  }

  private func request(
    _ messages: String, endpoint: OpenAIChatEndpoint = .chatCompletions
  ) throws -> ParsedChatIngress {
    try parseChatIngress(
      endpoint: endpoint,
      bodyData: Data(
        """
        {"model":"tiny","stream":true,"seed":1,"messages":[\(messages)]}
        """.utf8))
  }

  private func user(_ parts: String) -> String {
    #"{"role":"user","content":[\#(parts)]}"#
  }

  func testExpandsAllDocumentsInOrderWithOneRenderCall() async throws {
    let second = """
      {"type":"file","file":{"filename":"b.pdf","file_data":"data:application/pdf;base64,JVBERi10d28="}}
      """
    let before = #"{"type":"text","text":"before"}"#
    let after = #"{"type":"text","text":"after"}"#
    let assistant = #"{"role":"assistant","content":"reply"}"#
    let messages =
      "\(user("\(before),\(file),\(image)")),\(assistant),\(user("\(second),\(after)"))"
    let firstParts = """
      \(before),{"type":"text","text":"First"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,Qg=="}},\(image)
      """
    let lastParts = """
      {"type":"text","text":"Last"},{"type":"image_url","image_url":{"url":"data:image/png;base64,Qw=="}},\(after)
      """
    let expected = "\(user(firstParts)),\(assistant),\(user(lastParts))"
    for endpoint in [OpenAIChatEndpoint.chatCompletions, .countTokens, .applyTemplate] {
      let renderer = Renderer()
      let ingress = try request(messages, endpoint: endpoint)
      let output = try await InlinePDF.expand(ingress) { await renderer.render($0) }
      let calls = await renderer.calls
      expect(calls.count) == 1
      expect(calls.first?.imageCount) == 1
      expect(calls.first?.documents) == [Data("%PDF-one".utf8), Data("%PDF-two".utf8)]
      let reference = try request(expected, endpoint: endpoint)
      expect(output.endpoint) == endpoint
      expect(output.wantsStream) == reference.wantsStream
      expect(output.modelID) == reference.modelID
      expect(JSONValue.from(output.json)) == JSONValue.from(reference.json)
      expect(try JSONDecoder().decode(JSONValue.self, from: output.bodyData))
        == JSONValue.from(reference.json)
    }
  }

  func testOrdinaryAndUnrelatedRequestsPreserveTheirOriginalBytes() async throws {
    for input in [
      try request(user(image)), try request(user(file), endpoint: .completions),
      try request(user(file), endpoint: .tokenize),
    ] {
      let result = try await InlinePDF.expand(input) { _ in
        fail("Ordinary requests must skip the renderer.")
        return []
      }
      expect(result.bodyData) == input.bodyData
    }
  }

  func testRejectsUnsupportedFilesAndRolesBeforeRenderingAnyDocument() async throws {
    let invalid = [
      #"{"type":"file","file":{"file_data":"https://example.com/input.pdf"}}"#,
      #"{"type":"file","file":{"file_data":"data:text/plain;base64,JVBERi1vbmU="}}"#,
      #"{"type":"file","file":{"file_data":"YWJj"}}"#,
      #"{"type":"file","file":{"file_data":"***"}}"#,
      #"{"type":"file","file":{"file_id":"123"}}"#,
      #"{"type":"file","file":{"file_data":"JVBERi1vbmU=","password":"test"}}"#,
      #"{"type":"file","file":{"file_data":"JVBERi1vbmU=","filename":1}}"#,
      #"{"type":"file","file":{"file_data":"JVBERi1vbmU="},"citations":true}"#,
      #"{"type":"input_file","file_data":"JVBERi1vbmU="}"#,
    ]
    let wrongRole = #"{"role":"assistant","content":[\#(file)]}"#
    for message in invalid.map(user) + [wrongRole] {
      let input = try request("\(user(file)),\(message)")
      do {
        _ = try await InlinePDF.expand(input) { _ in
          fail("The renderer must receive only valid requests.")
          return []
        }
        fail("The request contains an unsupported file part.")
      } catch {
        guard case Failure.invalid(let reason) = error else { throw error }
        expect(reason).notTo(beEmpty())
      }
    }
  }

  func testCountsExistingImagesAcrossMessagesBeforeAndAfterFiles() async throws {
    let images = Array(repeating: image, count: InlinePDF.maximumImages).joined(separator: ",")
    for messages in ["\(user(images)),\(user(file))", "\(user(file)),\(user(images))"] {
      let input = try request(messages)
      do {
        _ = try await InlinePDF.expand(input) { _ in
          fail("The existing images already fill the request limit.")
          return []
        }
        fail("The PDF would exceed the image limit.")
      } catch Failure.tooLarge {
        continue
      }
    }
    let input = try request("\(user(image)),\(user(file))")
    let page = Page(text: "", png: Data("A".utf8))
    try await assertTooLarge(input, pages: Array(repeating: page, count: InlinePDF.maximumImages))
  }

  func testCountsSourceAndTextAlongsideRenderedBytes() async throws {
    let input = try request(user(file))
    let count = InlinePDF.maximumImages
    let pageBytes = InlinePDF.maximumBytes / count
    let png = Data(repeating: 0, count: pageBytes)
    let pages = Array(repeating: Page(text: "", png: png), count: count)
    try await assertTooLarge(input, pages: pages)
    let page = Page(text: "é", png: Data(png.dropLast(1)))
    try await assertTooLarge(input, pages: Array(repeating: page, count: count))
  }

  private func assertTooLarge(_ input: ParsedChatIngress, pages: [Page]) async throws {
    do {
      _ = try await InlinePDF.expand(input) { _ in [pages] }
      fail("The PDF response exceeded the shared request budget.")
    } catch {
      guard case Failure.tooLarge = error else { throw error }
    }
  }

  func testRejectsIncompleteOrExtraRendererResults() async throws {
    let input = try request(user(file))
    let page = Page(text: "text", png: Data("A".utf8))
    let results: [[[Page]]] = [[], [[]], [[page], [page]], [[Page(text: "text", png: Data())]]]
    for result in results {
      do {
        _ = try await InlinePDF.expand(input) { _ in result }
        fail("Each source document requires a nonempty list of page images.")
      } catch {
        guard case Failure.unavailable(let reason) = error else { throw error }
        expect(reason).notTo(beEmpty())
      }
    }
  }
}
