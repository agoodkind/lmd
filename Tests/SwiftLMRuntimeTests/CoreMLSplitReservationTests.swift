//
//  CoreMLSplitReservationTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class CoreMLSplitReservationTests: XCTestCase {
  func testSplitPrefillReservesModelCopiesAndPrefixWorkspace() throws {
    let metadata = Data(
      """
      {"model_type":"qwen2","vocab_size":288,"hidden_size":64,"intermediate_size":128,
       "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
       "max_position_embeddings":512,"dtype":"float16"}
      """.utf8)
    let bytes: Int64 = 100_000
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: bytes,
      contextLength: nil,
      options: ChatLoadOptions(prefillBackend: .coreML))
    let split = try ChatMemoryEstimate.estimate(
      metadata: metadata,
      modelBytes: bytes,
      contextLength: nil,
      options: ChatLoadOptions(prefillBackend: .coreMLSplit))
    expect(split.cacheBytes) == ordinary.cacheBytes
    expect(split.totalBytes - ordinary.totalBytes) >= 2 * bytes
    expect(split.prefillBytes - ordinary.prefillBytes) > 2 * bytes
  }
}
