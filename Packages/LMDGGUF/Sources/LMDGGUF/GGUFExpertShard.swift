//
//  GGUFExpertShard.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import os

/// Validate the same open file before and after decoding a group of expert projections.
public final class GGUFExpertShard: Sendable {
  public let handle: FileHandle
  public let size: Int
  private let revision: OSAllocatedUnfairLock<stat>

  init(url: URL) throws {
    let file = try FileHandle(forReadingFrom: url)
    let initial = try Self.status(file)
    guard let length = Int(exactly: initial.st_size), length > 0 else {
      throw GGUFError("Invalid GGUF expert shard size.")
    }
    handle = file
    size = length
    revision = OSAllocatedUnfairLock(initialState: initial)
  }

  private static func status(_ handle: FileHandle) throws -> stat {
    var status = stat()
    guard fstat(handle.fileDescriptor, &status) == 0, status.st_mode & S_IFMT == S_IFREG else {
      throw ExpertCheckpointError.read("Cannot inspect the open GGUF expert shard.")
    }
    return status
  }

  public func validate() throws {
    let current = try Self.status(handle)
    try revision.withLock { previous in
      guard previous.st_dev == current.st_dev, previous.st_ino == current.st_ino,
        previous.st_size == current.st_size,
        previous.st_mtimespec.tv_sec == current.st_mtimespec.tv_sec,
        previous.st_mtimespec.tv_nsec == current.st_mtimespec.tv_nsec,
        current.st_nlink < previous.st_nlink
          || (previous.st_ctimespec.tv_sec == current.st_ctimespec.tv_sec
            && previous.st_ctimespec.tv_nsec == current.st_ctimespec.tv_nsec)
      else { throw ExpertCheckpointError.read("The GGUF expert shard changed. Reload the model.") }
      // Atomic replacement removes a link to the open file. Record its new change time
      // to detect subsequent writes even when a writer restores the modification time.
      previous = current
    }
  }
}

// MARK: - GGUFExpertSpan

/// The archive bounds each span against its shard before constructing the expert layout.
public struct GGUFExpertSpan: Sendable {
  public let shard: GGUFExpertShard
  public let name: String
  public let start: Int
  public let count: Int
}

// MARK: - ExpertCheckpointError

public enum ExpertCheckpointError: LocalizedError, Sendable {
  case invalid(String)
  case read(String)
  case truncated(String)

  public var errorDescription: String? {
    switch self {
    case .invalid(let reason): "Invalid expert checkpoint. \(reason)"
    case .truncated(let name): "Incomplete expert read for \(name)."
    case .read(let reason): "Expert read failed. \(reason)"
    }
  }
}
