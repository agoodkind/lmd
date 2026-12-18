//
//  EmbeddingMediaTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLXVLM
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import XCTest

@testable import SwiftLMEmbed

final class EmbeddingMediaTests: XCTestCase {
  private struct Encoder: CountedMultimodalEmbedding {
    let supportedModalities: Set<EmbeddingModality>

    func embed(_: sending [EmbeddingInput], task _: EmbeddingTask) throws -> [[Float]] {
      throw EmbeddingMediaError.invalidItem
    }

    func embedWithUsage(_ inputs: sending [EmbeddingInput]) throws -> EmbeddingBatch {
      var vectors: [[Float]] = []
      var lengths: [Int] = []
      for input in inputs {
        var length = 2
        for part in input.parts {
          switch part {
          case .text(let text):
            length += text.count
          case .image(let image):
            guard case .ciImage(let pixels) = image.source else {
              throw EmbeddingMediaError.image
            }
            length += Int(pixels.extent.width)
          default:
            throw EmbeddingMediaError.unsupported
          }
        }
        vectors.append([Float(length)])
        lengths.append(length)
      }
      return EmbeddingBatch(vectors: vectors, tokenCounts: lengths)
    }
  }

  func testInlineImageExpansionUsesTheModelTokenCountAndInputOrder() async throws {
    let image = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 16, height: 16))
    let bytes = try XCTUnwrap(
      CIContext().pngRepresentation(
        of: image, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()))
    let url = "data:image/png;base64," + bytes.base64EncodedString()
    let payload = try JSONEncoder().encode([
      "items": [["text": "a"], ["text": "abc", "image": url], ["image": url]]
    ])
    let request = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: payload)
    let model = Encoder(supportedModalities: [.text, .image])
    let result = try await EmbeddingMedia.forward(request.items, model: model)
    expect(result.output) == .vectors([[3], [21], [18]])
    expect(result.realTokens) == 42
  }

  func testTextOnlyModelsRejectInlineMediaBeforeDecoding() async throws {
    let body = Data(#"{"items":[{"text":"one"},{"audio":"AQID"}]}"#.utf8)
    let request = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)
    let model = Encoder(supportedModalities: [.text])
    await expect {
      try await EmbeddingMedia.forward(request.items, model: model)
    }.to(throwError(EmbeddingMediaError.unsupported))
  }

  func testQwenVisionEmbeddingRequiresAnEmbeddingCheckpoint() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let metadata = Data(
      #"{"model_type":"qwen3_vl","architectures":["Qwen3VLForConditionalGeneration"]}"#.utf8)
    for label in ["Embedding", "Instruct", "Reranker"] {
      let folder = root.appendingPathComponent("Qwen3-VL-" + label + "-2B")
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
      try metadata.write(to: folder.appendingPathComponent("config.json"))
      let target = ModelDescriptor(
        id: label, displayName: label, path: folder.path, kind: .embedding)
      if label == "Embedding" {
        expect(try EmbeddingBackendSelector.select(descriptor: target)) == .mlx
      } else {
        expect(try EmbeddingBackendSelector.select(descriptor: target)).to(throwError())
      }
    }
  }
}
