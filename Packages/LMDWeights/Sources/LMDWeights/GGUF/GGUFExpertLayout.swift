//
//  GGUFExpertLayout.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import LMDGGUF

private struct ProjectionCosts {
  let resident: Int
  let staging: Int
  let casts: Int

  init(_ projection: GGUFExpertProjection, page: Int) throws {
    let shape = projection.shape
    let storage = projection.storage
    let bytes = projection.bytes
    let valuesPerScale = 8
    let scaleBytes = 4
    let castBuffers = 2
    let matrix = GGUFArchive.Tensor(shape: shape, storage: storage, data: Data())
    let measured = try GGUFBufferPlan([matrix])
    resident = try measured.buffers.reduce(0) { total, size in
      try ExpertAllocation.add(total, ExpertAllocation.residentBufferBytes(Int(size), page: page))
    }
    let elements = try ExpertAllocation.multiply(shape[0], shape[1])
    let decoder: Int
    if storage.affineBits != nil {
      // Repacking stages a group of 32 codes, two half scales and a second copy of the words.
      let words = Int(measured.bytes) - elements / valuesPerScale
      decoder = try ExpertAllocation.add(Int(measured.bytes), words)
      let scales = try ExpertAllocation.allocationBytes(
        elements / GGUFBlocks.groupSize * scaleBytes, page: page)
      casts = try ExpertAllocation.multiply(scales, castBuffers)
    } else {
      decoder = [.f32, .f16, .bf16].contains(storage) ? 0 : Int(measured.bytes)
      casts =
        try Int(measured.bytes) / elements == MemoryLayout<Float>.size
        ? 0
        : ExpertAllocation.allocationBytes(
          ExpertAllocation.multiply(elements, MemoryLayout<Float>.size), page: page)
    }
    var temporary = decoder
    if [.q4K, .q5K, .q6K].contains(storage) {
      // Reserve the decoder batch input and
      // unpacking scratch for low/high codes, shifts, scales and intermediate halves.
      let blocks = min(bytes / storage.block.bytes, GGUFBlocks.batch)
      let input = try ExpertAllocation.allocationBytes(blocks * storage.block.bytes, page: page)
      let bytePlanes = 6
      let halfPlanes = 3
      let planes = (bytePlanes + halfPlanes * MemoryLayout<Float16>.size) * storage.block.elements
      let scratch = try ExpertAllocation.allocationBytes(blocks * planes, page: page)
      temporary = max(temporary, try ExpertAllocation.add(input, scratch))
    }
    staging = try ExpertAllocation.add(bytes, temporary)
  }
}

// MARK: - GGUFExpertLayout

public struct GGUFExpertLayout: Sendable {
  public let layers: [GGUFExpertLayer]
  public let hidden: Int
  public let experts: Int
  public let topK: Int
  public let reservation: ExpertReservation

  public init(
    layers: [GGUFExpertLayer],
    expertCount: Int?,
    activeExpertCount: Int?,
    layerCount: Int,
    hiddenSize: Int,
    intermediateSize: Int
  ) throws {
    guard let count = expertCount, let active = activeExpertCount,
      active > 0, active <= count, layers.count == layerCount, !layers.isEmpty
    else { throw GGUFError("Expected a routed expert stack for every decoder layer.") }
    let page = Int(getpagesize())
    var streamed = 0
    var limit = 0
    var peak = 0
    for layer in layers {
      var entry = 0
      var staging = 0
      var casts = 0
      for projection in [layer.gate, layer.up, layer.down] {
        guard projection.experts == count else { throw GGUFError("Inconsistent expert counts.") }
        let sizes = try ProjectionCosts(projection, page: page)
        entry = try ExpertAllocation.add(entry, sizes.resident)
        streamed = try ExpertAllocation.add(
          streamed, ExpertAllocation.multiply(projection.bytes, count))
        staging = max(staging, sizes.staging)
        if sizes.casts > 0 { casts = try ExpertAllocation.add(casts, sizes.casts) }
      }
      limit = try ExpertAllocation.add(limit, ExpertAllocation.multiply(entry, active))
      peak = max(peak, staging, casts)
    }
    self.layers = layers
    self.hidden = hiddenSize
    self.experts = count
    self.topK = active
    self.reservation = try ExpertReservation(
      streamed: streamed,
      cache: limit,
      readSize: peak,
      hidden: hiddenSize,
      intermediate: intermediateSize,
      topK: active)
  }
}
