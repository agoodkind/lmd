//
//  ExpertAllocation.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import LMDGGUF

public enum ExpertAllocation {
  public static func multiply(_ lhs: Int, _ rhs: Int) throws -> Int {
    let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    guard !overflow, value > 0 else { throw ExpertCheckpointError.invalid("Expert size overflow.") }
    return value
  }

  public static func add(_ lhs: Int, _ rhs: Int) throws -> Int {
    let (value, overflow) = lhs.addingReportingOverflow(rhs)
    guard !overflow, value > 0 else { throw ExpertCheckpointError.invalid("Expert size overflow.") }
    return value
  }

  // Metal rounds larger buffers to a page before applying the MLX allocator's size buckets.
  public static func residentBufferBytes(_ bytes: Int, page: Int) throws -> Int {
    let allocated = try allocationBytes(bytes, page: page)
    // Metal can reuse a subpage buffer smaller than twice the requested size.
    // The next size after one page is two pages, outside the reuse limit.
    guard allocated < page else { return allocated }
    return try min(page, add(allocated, allocated - 1))
  }

  public static func allocationBytes(_ bytes: Int, page: Int) throws -> Int {
    guard bytes > 0, page > 0 else {
      throw ExpertCheckpointError.invalid("Invalid Metal allocation size.")
    }
    func rounded(_ size: Int, to alignment: Int) throws -> Int {
      let remainder = size % alignment
      if remainder == 0 { return size }
      return try add(size, alignment - remainder)
    }
    let aligned = bytes > page ? try rounded(bytes, to: page) : bytes
    let minimum = 32_768
    guard aligned > minimum else { return aligned }
    let exponent = Int.bitWidth - 1 - aligned.leadingZeroBitCount
    let bucketShift = 2
    let bucket = max(minimum, 1 << (exponent - bucketShift))
    return try rounded(aligned, to: bucket)
  }

}

// MARK: - ExpertReservation

public struct ExpertReservation: Codable, Sendable, Equatable {
  public static let chunkTokens = 32
  public let streamedBytes: Int64
  public let cacheLimitBytes: Int64
  public let workspaceBytes: Int64

  public init(streamedBytes: Int64, cacheLimitBytes: Int64, workspaceBytes: Int64) {
    self.streamedBytes = streamedBytes
    self.cacheLimitBytes = cacheLimitBytes
    self.workspaceBytes = workspaceBytes
  }
}
