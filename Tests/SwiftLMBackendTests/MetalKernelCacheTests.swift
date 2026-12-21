//
//  MetalKernelCacheTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import Nimble
import XCTest

private let log = AppLogger.logger(category: "MetalKernelCacheTests")

final class MetalKernelCacheTests: XCTestCase {
  func testRepeatedFloat16MatmulMatchesTheScalarReference() {
    Device.withDefaultDevice(.gpu) {
      let width = 128
      let shape = [width, width]
      let weights = MLXArray(Array(repeating: Float16(0.25), count: width * width), shape)
      for input in [Float16(0.5), Float16(0.75)] {
        let values = MLXArray(Array(repeating: input, count: width * width), shape)
        let product = matmul(values, weights)
        let expected = MLXArray(input * Float16(width) * Float16(0.25))
        expect(product.shape) == shape
        expect(all(product .== expected).item(Bool.self)) == true
      }
      log.debug("metal.repeated_matmul width=\(width, privacy: .public)")
    }
  }
}
