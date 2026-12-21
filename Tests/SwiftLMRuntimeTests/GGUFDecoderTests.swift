//
//  GGUFDecoderTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import Nimble
import XCTest

final class GGUFDecoderTests: XCTestCase {
  func testIQ2DecodesGridAndSignParity() throws {
    // FP16 scale 1, grid index 1 and a single negative sign. Parity adds the eighth sign.
    var block = Data(count: 66)
    block[1] = 0x3C
    block[2] = 1
    block[6] = 1
    let decoded = try GGUFStorage.iq2XXS.decode(block, checkCancellation: Task.checkCancellation)
    guard case .half(let values) = decoded else {
      fail("Expected FP16 output.")
      return
    }
    expect(values.count) == 256
    expect(Array(values.prefix(8))) == [-5.375, 1, 1, 1, 1, 1, 1, -1]
    expect(values.last) == 1
  }

  func testQ4PacksEachHalfOfTheBlockInProjectionOrder() throws {
    var block = Data(count: 18)
    block[1] = 0x3C
    block[2] = 0x31
    block[3] = 0x42
    let decoded = try GGUFStorage.q4Zero.decode(block, checkCancellation: Task.checkCancellation)
    guard case .affine(let projection) = decoded else {
      fail("Expected affine output.")
      return
    }
    expect(projection.bits) == 4
    expect(projection.scales) == [1]
    expect(projection.biases) == [-8]
    expect(projection.bytes[0]) == 0x21
    expect(projection.bytes[8]) == 0x43
    expect(
      try GGUFStorage.q4Zero.decode(block.dropLast(), checkCancellation: Task.checkCancellation)
    ).to(throwError())
  }

  func testFP32RowsReserveDenseProjectionAndQuantizationCasts() throws {
    let casts = try GGUFCastWorkspace(
      architecture: "qwen2",
      layers: 1,
      float32Embedding: true
    ) { name in
      switch name {
      case "blk.0.attn_q.weight": ([64, 64], .f16)
      case "output.weight": ([64, 64], .q4Zero)
      default: nil
      }
    }
    expect(casts.layerCastBufferSizes) == [16_384]
    expect(casts.outputCastBufferSizes) == [512, 512]
  }
}
