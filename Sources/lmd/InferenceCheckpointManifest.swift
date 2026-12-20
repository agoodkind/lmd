//
//  InferenceCheckpointManifest.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceCheckpointManifest")

struct InferenceCheckpoint: Codable, Equatable, Sendable {
  static let downloadedStatus = "downloaded"

  let repo: String
  let revision: String
  let role: String
  let wave: String
  let pairsWith: [String]
  let quantization: String
  let sizeBytes: Int64
  let localPath: String
  let status: String
  let note: String

  enum CodingKeys: String, CodingKey {
    case repo, revision, role, wave, quantization, status, note
    case pairsWith = "pairs_with"
    case sizeBytes = "size_bytes"
    case localPath = "local_path"
  }

  var isDownloaded: Bool { status == Self.downloadedStatus }
  var location: URL { URL(fileURLWithPath: localPath, isDirectory: true) }
}

// MARK: - InferenceCheckpointManifest

struct InferenceCheckpointManifest: Sendable {
  let entries: [InferenceCheckpoint]

  init(data: Data) throws {
    entries = try JSONDecoder().decode([InferenceCheckpoint].self, from: data)
  }

  init(contentsOf file: URL) throws {
    do {
      try self.init(data: Data(contentsOf: file))
    } catch {
      throw InferenceFailure(
        "Cannot read the checkpoint manifest at \(file.path). \(error.localizedDescription)")
    }
    let count = entries.count
    log.notice(
      "checkpoints.manifest_loaded entries=\(count, privacy: .public) path=\(file.path, privacy: .public)"
    )
  }

  func downloaded(_ repo: String) throws -> InferenceCheckpoint {
    let matches = entries.filter { $0.repo == repo }
    guard matches.count == 1, let entry = matches.first else {
      throw InferenceFailure(
        "The checkpoint manifest lists \(matches.count) entries for \(repo). Expected one.")
    }
    guard entry.isDownloaded else {
      throw InferenceFailure(
        "The checkpoint manifest marks \(repo) as \(entry.status), not \(InferenceCheckpoint.downloadedStatus)."
      )
    }
    return entry
  }

  static func link(_ checkpoints: [InferenceCheckpoint], into catalog: URL) throws {
    let files = FileManager.default
    for checkpoint in checkpoints {
      let components = checkpoint.repo.split(separator: "/", omittingEmptySubsequences: false)
      let expectedComponents = 2
      guard components.count == expectedComponents,
        components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." })
      else {
        throw InferenceFailure("Use an <org>/<repo> name for \(checkpoint.repo).")
      }
      let destination = catalog.appending(path: checkpoint.repo)
      try files.createDirectory(
        at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
      try files.createSymbolicLink(at: destination, withDestinationURL: checkpoint.location)
      log.info(
        "checkpoints.linked repo=\(checkpoint.repo, privacy: .public) path=\(checkpoint.localPath, privacy: .public)"
      )
    }
  }
}
