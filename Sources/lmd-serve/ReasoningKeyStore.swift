//
//  ReasoningKeyStore.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Darwin
import Foundation
import Synchronization

private let log = AppLogger.logger(category: "ReasoningKeyStore")
private let signposter = AppLogger.signposter(category: "Performance")

enum ReasoningKeyStore {
  private static let cached = Mutex<SymmetricKey?>(nil)
  private static let byteCount = 32
  private static let access: mode_t = S_IRUSR | S_IWUSR
  private static let directory = URL.applicationSupportDirectory
    .appending(path: "io.goodkind.lmd", directoryHint: .isDirectory)
  private static let file = directory.appending(component: "reasoning.key")

  static func resolve() throws -> SymmetricKey {
    try cached.withLock { current in
      if let current { return current }
      let span = signposter.beginInterval("ResponseKey", id: signposter.makeSignpostID())
      defer { signposter.endInterval("ResponseKey", span) }
      do {
        let key = try load() ?? create()
        current = key
        return key
      } catch {
        log.error("responses.key_unavailable path=\(file.path, privacy: .public)")
        throw error
      }
    }
  }

  private static func load() throws -> SymmetricKey? {
    let descriptor = open(file.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
    guard descriptor >= 0 else {
      if errno == ENOENT { return nil }
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    var info = stat()
    guard fstat(descriptor, &info) == 0,
      info.st_uid == geteuid(), info.st_mode == S_IFREG | access,
      info.st_size == byteCount, let data = try handle.read(upToCount: byteCount),
      data.count == byteCount
    else { throw CocoaError(.fileReadCorruptFile) }
    log.debug("responses.key_loaded")
    return SymmetricKey(data: data)
  }

  private static func create() throws -> SymmetricKey {
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    let temporary = directory.appending(component: ".reasoning-\(UUID().uuidString)")
    let descriptor = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, access)
    guard descriptor >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
    defer {
      if unlink(temporary.path) != 0 { log.error("responses.key_cleanup_failed") }
    }
    let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    let key = SymmetricKey(size: .bits256)
    try key.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
    try handle.synchronize()
    try handle.close()
    // A concurrent broker may have published a complete key first.
    guard link(temporary.path, file.path) == 0 else {
      let code = errno
      if code == EEXIST, let existing = try load() { return existing }
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(code))
    }
    log.notice("responses.key_created")
    return key
  }
}
