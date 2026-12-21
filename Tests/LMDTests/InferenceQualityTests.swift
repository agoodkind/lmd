//
//  InferenceQualityTests.swift
//  LMDTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd

final class InferenceQualityTests: XCTestCase {
  func testCosineSimilarityAndMaximumDifference() throws {
    expect(try InferenceQuality.cosineSimilarity([1, 0], [0, 1])) == 0
    expect(try InferenceQuality.cosineSimilarity([1, 1], [2, 2])).to(beCloseTo(1, within: 1e-12))
    expect(try InferenceQuality.cosineSimilarity([0, 0], [1, 0])).to(throwError())
    expect(try InferenceQuality.cosineSimilarity([1], [1, 0])).to(throwError())
    expect(try InferenceQuality.maximumAbsoluteDifference([1, -2, 3], [1, 2, 2.5])) == 4
  }
}
