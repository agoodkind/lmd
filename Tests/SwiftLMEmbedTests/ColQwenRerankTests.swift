//
//  ColQwenRerankTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLXVLM
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import SwiftLMEmbed

final class ColQwenRerankTests: XCTestCase {
  func testMixedDocumentsDecodeAndPreserveTheirOriginalIndices() throws {
    let image = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 16, height: 16))
    let context = CIContext(options: [.useSoftwareRenderer: true])
    let png = try XCTUnwrap(
      context.pngRepresentation(
        of: image, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()))
    let uri = "data:image/png;base64," + png.base64EncodedString()
    let body = Data(
      """
      {"model":"tiny","query":"red","documents":["red",{"image":"\(uri)"},{"text":"blue"}],
       "return_documents":true}
      """.utf8)
    let request = try JSONDecoder().decode(OpenAIRerankRequest.self, from: body)
    try request.validate()
    expect(request.documents) == [.text("red"), .image(uri), .text("blue")]
    expect(request.returnDocuments) == true
    let input = try ColQwenMedia.itemInput(request.documents[1].embeddingItem())
    guard case .image(let source) = input, case .ciImage(let pixels) = source.source else {
      fail("The reranking image must use the ColQwen2.5 image decoder.")
      return
    }
    expect(pixels.extent.size) == image.extent.size

    let response = OpenAIRerankRequest.Response(
      model: request.model,
      results: [
        .init(index: 1, relevanceScore: 2, document: request.documents[1]),
        .init(index: 0, relevanceScore: 1, document: request.documents[0]),
        .init(index: 2, relevanceScore: 0, document: nil),
      ])
    let encoded = try JSONEncoder().encode(response)
    let decoded = try JSONDecoder().decode(RerankEcho.self, from: encoded)
    expect(decoded.results.map(\.index)) == [1, 0, 2]
    expect(decoded.results.map(\.document)) == [["image": uri], ["text": "red"], nil]
  }

  func testImageDocumentsRejectRemoteURLsAndCombinedContent() throws {
    let remote = OpenAIRerankRequest.Document.image("https://example.com/image.png")
    expect(try remote.embeddingItem()).to(throwError(OpenAIEmbeddingRequest.Failure.invalidMedia))
    let body = Data(
      #"{"model":"tiny","query":"red","documents":[{"image":"AQID","text":"red"}]}"#.utf8)
    expect(try JSONDecoder().decode(OpenAIRerankRequest.self, from: body))
      .to(throwError(OpenAIRerankRequest.Failure.documents))
  }

  func testEveryQueryTokenSelectsItsOwnBestDocumentToken() throws {
    var budget: Int64 = 24
    let query: [[Float]] = [[1, 0], [0, 1]]
    let document: [[Float]] = [[0, -1], [1, 0], [0, 1]]
    let score = try ColQwenRerank.score(
      query: query, document: document, remainingOperations: &budget)
    expect(score) == 2
    expect(budget) == 12
  }

  func testNegativeSimilarityAndWorkLimit() throws {
    let query: [[Float]] = [[1, 0]]
    let document: [[Float]] = [[-1, 0], [-0.5, -sqrt(0.75)]]
    var budget: Int64 = 4
    let score = try ColQwenRerank.score(
      query: query, document: document, remainingOperations: &budget)
    expect(score) == -0.5
    expect {
      try ColQwenRerank.score(query: query, document: document, remainingOperations: &budget)
    }.to(throwError(OpenAIRerankRequest.Failure.workLimit))
  }

  private struct RerankEcho: Decodable {
    let results: [Result]

    struct Result: Decodable {
      let index: Int
      let document: [String: String]?
    }
  }
}
