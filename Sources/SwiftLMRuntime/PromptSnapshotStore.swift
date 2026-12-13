//
//  PromptSnapshotStore.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Darwin
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "PromptSnapshotStore")
private let signposter = AppLogger.signposter()

/// Inspect the file metadata for SwiftLM's disk snapshots without opening their contents.
public struct PromptSnapshotStore: Sendable {
  public struct Usage: Sendable, Equatable {
    public let model: String
    public let count: Int
    public let bytes: Int64
  }

  public enum StoreError: Error, CustomStringConvertible {
    case ambiguousModel
    case missingModel
    case sizeOverflow

    public var description: String {
      switch self {
      case .ambiguousModel: "Several models match. Specify the full model path."
      case .missingModel: "Select an installed chat model from lmd ls."
      case .sizeOverflow: "The disk snapshot sizes exceed the supported range."
      }
    }
  }

  private struct Snapshot {
    let name: String
    let device: dev_t
    let inode: ino_t
    let bytes: Int64
  }

  private static let fileSuffix = ".safetensors"
  private static let blockSuffix = ".block.safetensors"
  private static let hex = Set("0123456789abcdef".utf8)
  private static let digestLength = 64
  private static let directoryFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC
  private let root: URL

  public init(root: URL = URL.cachesDirectory.appendingPathComponent("io.goodkind.lmd/prompts")) {
    self.root = root
  }

  public func list(models: [ModelDescriptor]) throws -> [Usage] {
    let interval = signposter.beginInterval("cache.list", id: signposter.makeSignpostID())
    defer { signposter.endInterval("cache.list", interval) }
    guard let parent = try openRoot() else { return [] }
    defer { close(parent) }
    var labels = [String: String]()
    for model in models where model.kind == .chat {
      labels[Self.directoryName(for: model.path)] = model.slug ?? model.displayName
    }
    var result = [Usage]()
    for name in try names(in: parent) where Self.validDigest(name) {
      guard let directory = try openModel(name, in: parent) else { continue }
      defer { close(directory) }
      let files = try snapshots(in: directory)
      guard !files.isEmpty else { continue }
      let label = labels[name] ?? "(model absent from catalog)"
      result.append(try usage(files, model: label))
    }
    log.debug("cache.listed count=\(result.count, privacy: .public)")
    return result.sorted { $0.model < $1.model }
  }

  /// Return nil on cancellation. Recheck the original files after confirmation.
  public func clear(
    model: String, models: [ModelDescriptor], confirm: (Usage) throws -> Bool
  ) throws -> Usage? {
    let interval = signposter.beginInterval("cache.clear", id: signposter.makeSignpostID())
    defer { signposter.endInterval("cache.clear", interval) }
    let matches = models.filter { entry in
      entry.kind == .chat && ModelCatalog.matches(entry, id: model)
    }
    guard let match = matches.first else { throw StoreError.missingModel }
    guard matches.allSatisfy({ $0.path == match.path }) else { throw StoreError.ambiguousModel }
    let label = match.slug ?? match.displayName
    let empty = Usage(model: label, count: 0, bytes: 0)
    guard let parent = try openRoot() else { return empty }
    defer { close(parent) }
    let name = Self.directoryName(for: match.path)
    guard let directory = try openModel(name, in: parent) else { return empty }
    defer { close(directory) }
    let files = try snapshots(in: directory)
    guard !files.isEmpty else { return empty }
    guard try confirm(usage(files, model: label)) else { return nil }
    var removed = [Snapshot]()
    for file in files {
      guard let current = try snapshot(file.name, in: directory),
        current.device == file.device, current.inode == file.inode, current.bytes == file.bytes
      else { continue }
      // Without AT_REMOVEDIR, unlinkat can only remove a directory entry for a file.
      guard unlinkat(directory, file.name, 0) == 0 else {
        if errno == ENOENT { continue }
        throw failure()
      }
      removed.append(file)
    }
    log.notice("cache.cleared count=\(removed.count, privacy: .public)")
    return try usage(removed, model: label)
  }

  static func directoryName(for path: String) -> String {
    let model = URL(fileURLWithPath: path, isDirectory: false).standardizedFileURL
    return SHA256.hash(data: Data(model.path.utf8)).map { String(format: "%02x", $0) }.joined()
  }

  private static func validDigest(_ value: String) -> Bool {
    value.utf8.count == digestLength && value.utf8.allSatisfy { hex.contains($0) }
  }

  private func usage(_ files: [Snapshot], model: String) throws -> Usage {
    let bytes = try files.reduce(Int64.zero) { total, file in
      let (sum, overflow) = total.addingReportingOverflow(file.bytes)
      guard !overflow else { throw StoreError.sizeOverflow }
      return sum
    }
    let manifests = files.count { !$0.name.hasSuffix(Self.blockSuffix) }
    return Usage(model: model, count: manifests, bytes: bytes)
  }

  private func failure() -> NSError {
    NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
  }

  private func openRoot() throws -> Int32? {
    log.debug("cache.open_started")
    // Foundation shortens /private/var to /var for temporary macOS home directories.
    let path = root.path
    let directory = path.hasPrefix("/var/") ? "/private" + path : path
    let descriptor = open(directory, Self.directoryFlags)
    guard descriptor >= 0 else {
      if errno == ENOENT { return nil }
      throw failure()
    }
    return descriptor
  }

  private func openModel(_ name: String, in parent: Int32) throws -> Int32? {
    var info = stat()
    guard fstatat(parent, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else {
      if errno == ENOENT { return nil }
      throw failure()
    }
    guard info.st_mode & S_IFMT == S_IFDIR else { return nil }
    let descriptor = openat(parent, name, Self.directoryFlags)
    guard descriptor >= 0 else {
      if errno == ENOENT { return nil }
      throw failure()
    }
    return descriptor
  }

  private func names(in descriptor: Int32) throws -> [String] {
    let copy = dup(descriptor)
    guard copy >= 0 else { throw failure() }
    guard let directory = fdopendir(copy) else {
      let error = failure()
      close(copy)
      throw error
    }
    defer { closedir(directory) }
    var entries = [String]()
    while true {
      errno = 0
      guard let entry = readdir(directory) else {
        if errno != 0 { throw failure() }
        return entries
      }
      let count = Int(entry.pointee.d_namlen)
      let name = withUnsafeBytes(of: entry.pointee.d_name) { raw in
        String(bytes: raw.prefix(count), encoding: .utf8)
      }
      if let name { entries.append(name) }
    }
  }

  private func snapshots(in directory: Int32) throws -> [Snapshot] {
    try names(in: directory).compactMap { try snapshot($0, in: directory) }
  }

  private func snapshot(_ name: String, in directory: Int32) throws -> Snapshot? {
    let suffix = name.hasSuffix(Self.blockSuffix) ? Self.blockSuffix : Self.fileSuffix
    guard name.hasSuffix(suffix), Self.validDigest(String(name.dropLast(suffix.count)))
    else { return nil }
    var info = stat()
    guard fstatat(directory, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else {
      if errno == ENOENT { return nil }
      throw failure()
    }
    guard info.st_mode & S_IFMT == S_IFREG else { return nil }
    return Snapshot(name: name, device: info.st_dev, inode: info.st_ino, bytes: info.st_size)
  }
}
