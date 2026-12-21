//
//  InferenceEmbeddingChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceEmbeddingChecks")

enum InferenceEmbeddingChecks {
  static func run(context: InferenceContext) async throws {
    let suite = Checks(context: context)
    let catalog = try await context.request("/v1/models", label: "embedding-catalog").dList(
      "data")
    let models: [(Model, () async throws -> Void)] = [
      (.colqwen, suite.colqwen),
      (.gemma, suite.gemma),
      (.qwen, suite.qwenVision),
      (.lfm, suite.lfm),
      (
        .code, { try await suite.referenceBatch(.code, "batch-embedding", width: Checks.fullWidth) }
      ),
      (.siglip, suite.siglip),
      (.fixed, suite.fixedSiglip),
    ]
    var checks = InferenceChecks()
    for (model, verify) in models {
      try await checks.attempt(model.id) {
        try suite.discover(model, in: catalog)
        try await verify()
      }
    }
    try checks.finish(at: context.evidence.appending(component: "embedding-checks.json"))
    log.notice("inference.embeddings_verified")
  }

  enum Model: String {
    case code = "qwen2-code"
    case colqwen = "colqwen25"
    case fixed = "siglip-fixed"
    case gemma = "gemma2"
    case lfm = "lfm2"
    case qwen = "qwen3-vl"
    case siglip = "siglip2"

    var id: String {
      switch self {
      case .code: "fixture/qwen2-code-embedding"
      case .colqwen: "fixture/colqwen25"
      case .fixed: "fixture/siglip-fixed"
      case .gemma: "fixture/embedding-gemma2"
      case .lfm: "fixture/lfm2-embedding"
      case .qwen: "fixture/qwen3-vl-embedding"
      case .siglip: "fixture/siglip2-naflex"
      }
    }

    var required: [String] {
      switch self {
      case .code, .lfm: ["text"]
      case .fixed: ["vision"]
      case .gemma: ["text", "vision", "audio"]
      default: ["text", "vision"]
      }
    }
  }

  struct Checks {
    let context: InferenceContext
    static let fullWidth = 16
    static let compactWidth = 8
    static let tolerance = 1e-5
    static let referenceTolerance = 5e-4
    static let normalizationTolerance = 1e-4

    func discover(_ model: Model, in entries: [JSONValue]) throws {
      guard let row = try entries.first(where: { try $0.dString("id") == model.id }),
        try row.dString("kind") == "embedding"
      else { throw InferenceFailure("Missing embedding model \(model.id).") }
      let capabilities = try row.dField("capabilities")
      for key in model.required {
        try context.require(
          try capabilities.dField(key) == .bool(true), "\(model.id) lacks \(key).")
      }
      let excluded =
        model == .lfm ? ["vision", "audio", "video"] : model == .fixed ? ["text"] : []
      for key in excluded {
        try context.require(
          try capabilities.dField(key) == .bool(false), "\(model.id) advertised \(key).")
      }
    }

    func read(_ model: Model, _ name: String) throws -> JSONValue {
      let url = context.fixtures.appending(path: "\(model.rawValue)/\(name).json")
      return try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: url))
    }

    func input(_ model: Model, _ name: String) throws -> JSONValue {
      var fields = try read(model, "\(name)-request").dMap()
      fields["model"] = .string(model.id)
      return .object(fields)
    }

    func embed(_ model: Model, _ name: String, status: Int = 200) async throws -> JSONValue {
      try await context.request(
        "/v1/embeddings",
        label: "\(model.rawValue)-\(name)",
        body: input(model, name),
        status: status)
    }

    func number(_ raw: JSONValue) throws -> Double {
      switch raw {
      case .int(let count): return Double(count)
      case .double(let value) where value.isFinite: return value
      default: throw InferenceFailure("Expected a finite embedding value.")
      }
    }

    func vector(_ value: JSONValue) throws -> [Double] {
      guard case .array(let entries) = value else { throw InferenceFailure("Missing vector.") }
      return try entries.map(number)
    }

    func unpack(_ row: JSONValue, width: Int) throws -> [Double] {
      let stride = MemoryLayout<Float>.size
      guard let data = try Data(base64Encoded: row.dString("embedding")),
        data.count == width * stride
      else {
        throw InferenceFailure("Invalid Base64 embedding or byte count.")
      }
      return data.withUnsafeBytes { bytes in
        (0..<width).map { index in
          let bits = bytes.loadUnaligned(fromByteOffset: index * stride, as: UInt32.self)
          return Double(Float(bitPattern: UInt32(littleEndian: bits)))
        }
      }
    }

    func pooled(_ reply: JSONValue, count: Int, width: Int, encoded: Bool = false) throws
      -> [[Double]]
    {
      let rows = try reply.dList("data")
      try context.require(rows.count == count, "Expected \(count) embedding rows.")
      return try rows.enumerated().map { index, row in
        let values = try encoded ? unpack(row, width: width) : vector(row.dField("embedding"))
        let norm = values.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
        guard try row.dInt("index") == index, values.count == width,
          values.allSatisfy(\.isFinite), abs(norm - 1) < Self.normalizationTolerance
        else { throw InferenceFailure("Invalid embedding shape or norm at row \(index).") }
        return values
      }
    }

    func compare(_ actual: [Double], _ expected: [Double], _ label: String, reference: Bool = false)
      throws
    {
      let limit = reference ? Self.referenceTolerance : Self.tolerance
      guard actual.count == expected.count,
        zip(actual, expected).allSatisfy({ abs($0 - $1) < limit })
      else { throw InferenceFailure("\(label) differs from its reference vector.") }
    }

    func referenceBatch(_ model: Model, _ name: String, width: Int) async throws {
      let expected = try read(model, "\(name)-expected")
      let reply = try await embed(model, name)
      let count = 3
      let vectors = try pooled(reply, count: count, width: width)
      let baseline = try expected.dList("data")
      try context.require(baseline.count == count, "Invalid reference row count for \(name).")
      for (actual, row) in zip(vectors, baseline) {
        try compare(actual, vector(row.dField("embedding")), name, reference: true)
      }
      try context.require(vectors.first == vectors.last, "Duplicate batch inputs differ.")
      try context.require(
        try reply.dField("usage") == expected.dField("usage"), "Wrong \(name) usage.")
    }
  }
}
