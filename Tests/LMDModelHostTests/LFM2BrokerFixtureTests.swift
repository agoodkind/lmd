//
//  LFM2BrokerFixtureTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import LMDServeSupport
import MLX
import MLXEmbedders
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime
import XCTest

@testable import lmd_model_host

final class LFM2BrokerFixtureTests: XCTestCase {
  private static let inputs = ["red", "blue", "red"]
  private static let tokens = [[1, 3, 4, 5], [1, 6, 7, 8, 4], [1, 3, 4, 5]]
  private static let promptTokens = 13
  private static let fullDimensions = 16
  private static let reducedDimensions = 4
  private static let tolerance = 1e-5
  private static let metadata = """
    {"model_type":"lfm2","architectures":["Lfm2BidirectionalModel"],
     "mlx":{"head":"embedding","pooling":"cls"},"bos_token_id":1,"vocab_size":32,
     "hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":2,
     "layer_types":["conv","full_attention"],"intermediate_size":32,"block_multiple_of":8,
     "max_position_embeddings":64}
    """

  func testCheckpointMatchesSerialCLSAndExportsBrokerRequests() async throws {
    let environment = ProcessInfo.processInfo.environment
    let path =
      environment["LMD_LFM2_FIXTURE_DIR"] ?? environment["TEST_RUNNER_LMD_LFM2_FIXTURE_DIR"]
    let directory = try Self.createDirectory(exportPath: path)
    if path == nil {
      addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    }
    try await Device.withDefaultDevice(.cpu) {
      try await Self.verifyCheckpoint(in: directory, export: path != nil)
    }
  }

  private static func verifyCheckpoint(in directory: URL, export: Bool) async throws {
    let modelDirectory = directory.appendingPathComponent(
      "lfm2-embedding-fixture", isDirectory: true)
    let reference = try writeCheckpoint(to: modelDirectory)
    let discovered = ModelCatalog(roots: [directory.path]).allModels()
    let descriptor = try XCTUnwrap(discovered.first { $0.path == modelDirectory.path })
    expect(descriptor.kind) == .embedding
    expect(descriptor.capabilities) == .textOnly

    let cacheLimit = Memory.cacheLimit
    defer { Memory.cacheLimit = cacheLimit }
    let host = EmbeddingHost(modelPath: descriptor.path, gpuThread: nil)
    try await host.load()
    let fullRequest = HTTPRequest(model: descriptor.id, input: inputs, dimensions: nil)
    let reducedRequest = HTTPRequest(
      model: descriptor.id, input: inputs, dimensions: reducedDimensions)
    let fullBody = try await response(for: fullRequest, host: host)
    let reducedBody = try await response(for: reducedRequest, host: host)
    let serial = try tokens.map { ids in try serialCLS(ids, model: reference) }
    try compareResponse(fullBody, with: serial)
    try compareResponse(
      reducedBody, with: serial.map { normalized(Array($0.prefix(reducedDimensions))) })
    guard export else { return }
    try write(fullRequest, as: "batch-embedding-request.json", in: directory)
    try write(reducedRequest, as: "reduced-embedding-request.json", in: directory)
    try fullBody.write(
      to: directory.appendingPathComponent("batch-embedding-expected.json"),
      options: .withoutOverwriting)
    try reducedBody.write(
      to: directory.appendingPathComponent("reduced-embedding-expected.json"),
      options: .withoutOverwriting)
  }

  private static func response(for request: HTTPRequest, host: EmbeddingHost) async throws -> Data {
    let body = try JSONEncoder().encode(request)
    let decoded = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: body)
    let requestID = UUID()
    let frames = await host.frames(
      for: BackendRequest(requestID: requestID, kind: .embedding, openAIBody: body, stream: false))
    guard case let .vectors(_, width, payload)? = frames.first else {
      throw FixtureError.unexpectedFrames(frames)
    }
    expect(width) == fullDimensions
    expect(frames.dropFirst()) == [
      .usage(requestID: requestID, promptTokens: promptTokens, completionTokens: 0),
      .done(requestID: requestID),
    ]
    let vectors = try VectorBlob.decode(dims: width, payload: payload)
    return try EmbeddingServerResult(vectors: vectors, promptTokens: promptTokens)
      .responseData(modelID: request.model, request: decoded)
  }

  private static func compareResponse(_ data: Data, with expected: [[Float]]) throws {
    let reply = try JSONDecoder().decode(HTTPResponse.self, from: data)
    expect(reply.data.map(\.index)) == Array(expected.indices)
    expect(reply.usage.promptTokens) == promptTokens
    expect(reply.usage.totalTokens) == promptTokens
    for (row, reference) in zip(reply.data, expected) {
      expect(row.embedding.count) == reference.count
      for (value, expectedValue) in zip(row.embedding, reference) {
        expect(abs(Double(value) - Double(expectedValue))) < tolerance
      }
    }
  }

  private static func serialCLS(_ tokens: [Int], model: LFM2BidirectionalModel) throws -> [Float] {
    let activations = model(MLXArray(tokens).reshaped(1, tokens.count))
    let hidden = try XCTUnwrap(activations.hiddenStates)
    return normalized(hidden[0, 0].asType(.float32).asArray(Float.self))
  }

  private static func normalized(_ values: [Float]) -> [Float] {
    let norm = values.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
    return values.map { Float(Double($0) / norm) }
  }

  private static func writeCheckpoint(to directory: URL) throws -> LFM2BidirectionalModel {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let data = Data(metadata.utf8)
    try data.write(
      to: directory.appendingPathComponent("config.json"), options: .withoutOverwriting)
    try Data(tokenizer.utf8).write(
      to: directory.appendingPathComponent("tokenizer.json"), options: .withoutOverwriting)
    try Data(tokenizerConfig.utf8).write(
      to: directory.appendingPathComponent("tokenizer_config.json"), options: .withoutOverwriting)
    let config = try JSONDecoder().decode(LFM2BidirectionalConfiguration.self, from: data)
    let model = withRandomState(.init(seed: 42)) { LFM2BidirectionalModel(config) }
    let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
    return model
  }

  private static func createDirectory(exportPath: String?) throws -> URL {
    let directory: URL
    if let exportPath {
      guard exportPath.hasPrefix("/") else { throw FixtureError.exportPath }
      directory = URL(fileURLWithPath: exportPath, isDirectory: true).standardizedFileURL
    } else {
      directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }
    guard mkdir(directory.path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: directory.path]
      )
    }
    return directory
  }

  private static func write(_ request: HTTPRequest, as name: String, in directory: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(request).write(
      to: directory.appendingPathComponent(name), options: .withoutOverwriting)
  }

  private enum FixtureError: Error, LocalizedError {
    case exportPath
    case unexpectedFrames([BackendFrame])

    var errorDescription: String? {
      switch self {
      case .exportPath: "Set LMD_LFM2_FIXTURE_DIR to a new absolute path."
      case .unexpectedFrames(let frames): "Expected LFM2 embedding vectors, received \(frames)."
      }
    }
  }

  private struct HTTPRequest: Encodable {
    let model: String
    let input: [String]
    let dimensions: Int?
  }

  private struct HTTPResponse: Decodable {
    let data: [HTTPRow]
    let usage: HTTPUsage
  }

  private struct HTTPRow: Decodable {
    let index: Int
    let embedding: [Float]
  }

  private struct HTTPUsage: Decodable {
    let promptTokens: Int
    let totalTokens: Int

    enum CodingKeys: String, CodingKey {
      case promptTokens = "prompt_tokens"
      case totalTokens = "total_tokens"
    }
  }

  private static let tokenizer = """
    {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
     "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},
     "model":{"type":"BPE","unk_token":"<unk>","fuse_unk":false,"byte_fallback":false,
      "merges":[],"vocab":{"<unk>":0,"<s>":1,"</s>":2,"r":3,"e":4,"d":5,"b":6,"l":7,"u":8}}}
    """

  private static let tokenizerConfig = """
    {"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<s>","eos_token":"</s>",
     "unk_token":"<unk>","max_length":64,"add_bos_token":true,"add_eos_token":false}
    """
}
