//
//  ExpertStream.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import LMDGGUF
import MLX
import MLXNN

public protocol CheckedExpertModel {
  var expertStreaming: ExpertStream? { get }
}

// MARK: - ExpertMetrics

public struct ExpertMetrics: Codable, Sendable {
  public internal(set) var bytesRead: Int64 = 0
  public internal(set) var readCount: Int64 = 0
  public internal(set) var cacheHits: Int64 = 0
  public internal(set) var cacheMisses: Int64 = 0
  public internal(set) var residentBytes: Int64 = 0
  public internal(set) var peakResidentBytes: Int64 = 0
  public internal(set) var evictions: Int64 = 0
}

// MARK: - ExpertStream

/// Per-layer buffers use the cache lock. The status lock protects counters and read errors.
public final class ExpertStream: @unchecked Sendable {
  public typealias Operation = @Sendable (MLXArray, MLXArray) -> MLXArray

  @TaskLocal public static var loadingDeepSeek: ExpertStream?

  public static func limitedProduct(
    _ gate: MLXArray, _ up: MLXArray, limit: Float, precise: Bool
  ) -> MLXArray {
    let left = precise ? gate.asType(.float32) : gate
    let right = precise ? up.asType(.float32) : up
    return (silu(minimum(left, limit)) * clip(right, min: -limit, max: limit)).asType(up.dtype)
  }

  public enum Weighting {
    case standard
    case expertPrecision
    case float32
  }

  private let activate: Operation
  private let weightedSum: Operation
  private let weighting: Weighting
  private static let inputRank = 3
  private static let readLimit = 4_194_304
  private static let reductionAxis = -2

  private struct Projection {
    let weight: MLXArray
    let scales: MLXArray?
    let biases: MLXArray?
    let quantization: ExpertQuantization?

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      if let quantization, let scales {
        return quantizedMM(
          input,
          weight,
          scales: scales,
          biases: biases,
          groupSize: quantization.groupSize,
          bits: quantization.bits,
          mode: quantization.mode)
      }
      // Use the same matrix-vector reduction as SwitchLinear for each routed token.
      // A grouped FP32 matrix multiply can select TF32 on M5.
      let indices = MLXArray.zeros([input.dim(0)], dtype: .uint32)
      return gatherMM(
        input.expandedDimensions(axis: ExpertStream.reductionAxis),
        weight.T.expandedDimensions(axis: 0),
        rhsIndices: indices
      ).squeezed(axis: ExpertStream.reductionAxis)
    }

    var buffers: [MLXArray] { [weight, scales, biases].compactMap(\.self) }
  }

  private struct Entry {
    let expert: Int
    let gate: Projection
    let up: Projection
    let down: Projection

    let bytes: Int64

    init(expert: Int, gate: Projection, up: Projection, down: Projection) {
      self.expert = expert
      self.gate = gate
      self.up = up
      self.down = down
      // Data-backed arrays already own their buffers. Count the allocator's actual lengths
      // once per insert and subtract the same number on eviction.
      bytes = Int64(Memory.bufferSize(gate.buffers + up.buffers + down.buffers))
    }
  }

  private let cacheLock = NSLock()
  private let statusLock = NSLock()

  private enum Source {
    case safetensors(ExpertPlan.Layer)
    case gguf(GGUFExpertLayer)
  }

  private let layers: [Source]
  private let slots: [Int: Int]
  private let hidden: Int
  private let experts: Int
  private let topK: Int
  private var cache: [[Entry]]
  private var counters = ExpertMetrics()
  private var failure: ExpertCheckpointError?

  public let reservation: ExpertReservation
  public let namespaces: [String]
  public var shouldStop: Bool { Task.isCancelled || failed }
  public var failed: Bool { statusLock.withLock { failure != nil } }

  public init(
    plan: ExpertPlan,
    weighting: Weighting,
    activate: @escaping Operation,
    weightedSum: @escaping Operation
  ) {
    self.weighting = weighting
    self.activate = activate
    self.weightedSum = weightedSum
    layers = plan.layers.map(Source.safetensors)
    slots = Dictionary(uniqueKeysWithValues: zip(plan.layers.map(\.index), plan.layers.indices))
    reservation = plan.reservation
    namespaces = plan.namespaces
    hidden = plan.hidden
    experts = plan.experts
    topK = plan.topK
    cache = Array(repeating: [], count: plan.layers.count)
  }

  public init(
    layout: GGUFExpertLayout,
    activate: @escaping Operation,
    weightedSum: @escaping Operation
  ) {
    weighting = .standard
    self.activate = activate
    self.weightedSum = weightedSum
    layers = layout.layers.map(Source.gguf)
    slots = Dictionary(uniqueKeysWithValues: layout.layers.indices.map { ($0, $0) })
    reservation = layout.reservation
    namespaces = []
    hidden = layout.hidden
    experts = layout.experts
    topK = layout.topK
    cache = Array(repeating: [], count: layout.layers.count)
  }

  public func metrics() -> ExpertMetrics { statusLock.withLock { counters } }

  public func throwIfFailed() throws {
    try Task.checkCancellation()
    if let error = statusLock.withLock({ failure }) { throw error }
  }

  // Routed reads use the validated descriptor even if a different checkpoint later
  // appears at the same path. A short read must never publish a partial weight.
  private func read(_ tensor: ExpertTensor, expert: Int) throws -> MLXArray {
    let data = try read(
      tensor.handle,
      name: tensor.name,
      start: tensor.offset + Int64(expert) * Int64(tensor.bytes),
      count: tensor.bytes)
    return MLXArray(data, tensor.shape, dtype: tensor.dtype)
  }

  private func read(_ handle: FileHandle, name: String, start: Int64, count: Int) throws -> Data {
    try Task.checkCancellation()
    var data = Data(count: count)
    try data.withUnsafeMutableBytes { destination in
      guard let address = destination.baseAddress else {
        throw ExpertCheckpointError.invalid("Empty tensor \(name).")
      }
      var consumed = 0
      while consumed < count {
        try Task.checkCancellation()
        let length = min(Self.readLimit, count - consumed)
        let amount = pread(
          handle.fileDescriptor,
          address.advanced(by: consumed),
          length,
          start + Int64(consumed))
        if amount < 0 {
          if errno == EINTR { continue }
          throw ExpertCheckpointError.read(
            "\(name): \(String(cString: strerror(errno)))")
        }
        guard amount > 0 else { throw ExpertCheckpointError.truncated(name) }
        consumed += amount
        statusLock.withLock {
          counters.readCount += 1
          counters.bytesRead += Int64(amount)
        }
      }
    }
    return data
  }

  private func projection(_ spec: GGUFExpertProjection, expert: Int) throws -> Projection {
    let data = try read(
      spec.span.shard.handle, name: spec.span.name, start: spec.offset(expert), count: spec.bytes)
    try Task.checkCancellation()
    let tensor = GGUFArchive.Tensor(shape: spec.shape, storage: spec.storage, data: data)
    var weights = [String: MLXArray]()
    let bits = try tensor.materialize(path: "part", into: &weights)
    guard let weight = weights["part.weight"],
      (bits != nil) == (weights["part.scales"] != nil),
      (bits != nil) == (weights["part.biases"] != nil)
    else { throw ExpertCheckpointError.invalid("Incomplete GGUF expert projection.") }
    let result = Projection(
      weight: weight,
      scales: weights["part.scales"],
      biases: weights["part.biases"],
      quantization: bits.map { .init(groupSize: UInt32.bitWidth, bits: $0, mode: .affine) })
    try checkedEval(result.buffers)
    return result
  }

  private func projection(_ spec: ExpertProjection, expert: Int) throws -> Projection {
    try Projection(
      weight: read(spec.weight, expert: expert),
      scales: spec.scales.map { try read($0, expert: expert) },
      biases: spec.biases.map { try read($0, expert: expert) },
      quantization: spec.quantization)
  }

  private func entry(layer: Int, expert: Int) throws -> Entry {
    if let index = cache[layer].firstIndex(where: { $0.expert == expert }) {
      let hit = cache[layer].remove(at: index)
      cache[layer].append(hit)
      statusLock.withLock { counters.cacheHits += 1 }
      return hit
    }
    let evicted = cache[layer].count == topK ? cache[layer].removeFirst().bytes : nil
    statusLock.withLock {
      counters.cacheMisses += 1
      if let evicted {
        counters.residentBytes -= evicted
        counters.evictions += 1
      }
    }
    let entry: Entry
    switch layers[layer] {
    case .safetensors(let spec):
      entry = try Entry(
        expert: expert,
        gate: projection(spec.gate, expert: expert),
        up: projection(spec.up, expert: expert),
        down: projection(spec.down, expert: expert))
    case .gguf(let spec):
      try spec.validateSources()
      entry = try Entry(
        expert: expert,
        gate: projection(spec.gate, expert: expert),
        up: projection(spec.up, expert: expert),
        down: projection(spec.down, expert: expert))
      try spec.validateSources()
    }
    try Task.checkCancellation()
    let bytes = entry.bytes
    cache[layer].append(entry)
    statusLock.withLock {
      counters.residentBytes += bytes
      counters.peakResidentBytes = max(counters.peakResidentBytes, counters.residentBytes)
    }
    return entry
  }

  private func project(
    layer: Int, expert: Int, inputs: MLXArray, tokens: [Int]
  ) throws -> MLXArray {
    try Task.checkCancellation()
    let selected = try entry(layer: layer, expert: expert)
    let rows = inputs[MLXArray(tokens)]
    let gate = selected.gate(rows)
    let up = selected.up(rows)
    let product = activate(gate, up)
    let output = selected.down(product)
    try checkedEval(output)
    try Task.checkCancellation()
    return output
  }

}

// MARK: - ExpertStream

extension ExpertStream {
  private func route(
    layer: Int,
    inputs: MLXArray,
    choices: MLXArray,
    start: Int
  ) throws -> MLXArray {
    try checkedEval(choices)
    let ids = choices.asArray(Int32.self)
    var groups = [Int: [Int]]()
    for (index, id) in ids.enumerated() {
      guard id >= 0, Int(id) < experts else {
        throw ExpertCheckpointError.invalid("The router selected an unknown expert.")
      }
      groups[Int(id), default: []].append(index)
    }
    var inverse = [Int](repeating: 0, count: ids.count)
    var next = 0
    var parts = [MLXArray]()
    for (expert, positions) in groups.sorted(by: { $0.key < $1.key }) {
      for position in positions {
        inverse[position] = next
        next += 1
      }
      let tokens = positions.map { start + $0 / topK }
      let output = try project(layer: layer, expert: expert, inputs: inputs, tokens: tokens)
      parts.append(output)
    }
    return concatenated(parts, axis: 0)[MLXArray(inverse)].reshaped(choices.dim(0), topK, hidden)
  }

  private func sum(_ routed: MLXArray, scores: MLXArray, preserveExpertType: Bool) -> MLXArray {
    switch weighting {
    case .float32:
      return weightedSum(routed.asType(.float32), scores)
    case .expertPrecision:
      return weightedSum(routed, scores.asType(routed.dtype))
    case .standard:
      if preserveExpertType { return weightedSum(routed, scores).asType(routed.dtype) }
      return (routed * scores.expandedDimensions(axis: -1)).sum(axis: Self.reductionAxis)
    }
  }

  private func checkedReduce(
    _ x: MLXArray,
    indices: MLXArray,
    weights: MLXArray,
    layer: Int,
    preserveExpertType: Bool = false
  ) throws -> MLXArray {
    try Task.checkCancellation()
    return try cacheLock.withLock {
      try throwIfFailed()
      guard let slot = slots[layer], x.ndim == Self.inputRank, !x.shape.contains(0),
        x.dim(-1) == hidden,
        indices.dtype == .uint32 || indices.dtype == .int32,
        indices.shape == [x.dim(0), x.dim(1), topK], weights.shape == indices.shape
      else { throw ExpertCheckpointError.invalid("Check the routed activation dimensions.") }
      let width = x.dim(-1)
      let inputs = x.reshaped(-1, width)
      let choices = indices.reshaped(-1, topK)
      let scores = weights.reshaped(-1, topK)
      var outputs = [MLXArray]()
      for start in stride(from: 0, to: inputs.dim(0), by: ExpertReservation.chunkTokens) {
        try Task.checkCancellation()
        let end = min(inputs.dim(0), start + ExpertReservation.chunkTokens)
        let routed = try route(
          layer: slot,
          inputs: inputs,
          choices: choices[start..<end],
          start: start)
        let output = sum(
          routed,
          scores: scores[start..<end],
          preserveExpertType: preserveExpertType)
        try checkedEval(output)
        outputs.append(output)
      }
      return concatenated(outputs, axis: 0).reshaped(x.shape)
    }
  }

  public func reduce(
    _ x: MLXArray,
    indices: MLXArray,
    weights: MLXArray,
    layer: Int,
    preserveExpertType: Bool = false
  ) -> MLXArray {
    do {
      return try checkedReduce(
        x,
        indices: indices,
        weights: weights,
        layer: layer,
        preserveExpertType: preserveExpertType)
    } catch is CancellationError {
      // The cancelled task discards the forward pass. Do not poison the next request.
      return MLXArray.zeros(x.shape, dtype: x.dtype)
    } catch {
      let reason = (error as? ExpertCheckpointError) ?? .read(error.localizedDescription)
      statusLock.withLock {
        if failure == nil { failure = reason }
      }
      // LanguageModel cannot throw here. The checked boundaries reject this forward pass.
      return MLXArray.zeros(x.shape, dtype: x.dtype)
    }
  }
}
