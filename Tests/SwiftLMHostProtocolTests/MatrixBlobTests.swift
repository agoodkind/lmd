//
//  MatrixBlobTests.swift
//  SwiftLMHostProtocolTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMHostProtocol

final class MatrixBlobTests: XCTestCase {
  func testRoundTripsVariableRowCountsWithoutPooling() throws {
    let matrices: [[[Float]]] = [[[1, 2], [3, 4]], [[5, 6]]]
    let blob = try MatrixBlob.encode(matrices)
    let frame = BackendFrame.matrices(
      requestID: UUID(), dims: blob.dims, rows: blob.rows, payload: blob.payload)
    let restored = try JSONDecoder().decode(
      BackendFrame.self, from: JSONEncoder().encode(frame))
    expect(restored) == frame
    expect(try MatrixBlob.decode(dims: blob.dims, rows: blob.rows, payload: blob.payload))
      == matrices
  }

  func testRejectsInvalidShapeAndOversizedDeclaredPayload() throws {
    let blob = try MatrixBlob.encode([[[1, 2]]])
    expect(try MatrixBlob.decode(dims: 2, rows: [0, 1], payload: blob.payload)).to(throwError())
    expect(try MatrixBlob.decode(dims: 2, rows: [2], payload: blob.payload)).to(throwError())
    expect(try MatrixBlob.decode(dims: 2, rows: [Int.max], payload: blob.payload))
      .to(throwError(MatrixBlobError.payloadTooLarge))
    expect(try MatrixBlob.encode([[[1, 2], [3]]])).to(throwError(MatrixBlobError.invalidShape))
  }
}
