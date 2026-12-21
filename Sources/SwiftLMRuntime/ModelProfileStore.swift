//
//  ModelProfileStore.swift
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

private let log = AppLogger.logger(category: "ModelProfileStore")
private let signposter = AppLogger.signposter()

public struct ModelProfileStore: Sendable {
  private let directory: URL
  private let directoryMode = 0o700
  private let fileMode = 0o600

  public init() {
    self.init(
      directory: URL.applicationSupportDirectory.appending(path: "io.goodkind.lmd/profiles"))
  }

  init(directory: URL) {
    self.directory = directory
  }

  // Model IDs can include paths and colons. Only the full ID identifies a profile.
  private func file(for id: String) -> URL {
    let hash = SHA256.hash(data: Data(id.precomposedStringWithCanonicalMapping.utf8))
    let key = Data(hash).base64EncodedString().replacingOccurrences(of: "/", with: "_")
    return directory.appending(path: key).appendingPathExtension("json")
  }

  public func profiles() throws -> [ModelProfile] {
    let interval = signposter.beginInterval("ListProfiles", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ListProfiles", interval) }
    let files: [URL]
    do {
      files = try FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
    } catch CocoaError.fileReadNoSuchFile {
      return []
    }
    var result: [ModelProfile] = []
    for url in files where url.pathExtension == "json" {
      result.append(try read(url))
    }
    return result.sorted { $0.id < $1.id }
  }

  public func resolve(
    _ id: String, lookup: (String) -> ModelDescriptor?
  ) throws -> ModelProfile? {
    guard id.contains(":") else { return nil }
    let profile: ModelProfile
    do {
      profile = try read(file(for: id))
    } catch CocoaError.fileReadNoSuchFile {
      return nil
    }
    guard profile.id == id else {
      throw ModelProfile.Invalid("The saved profile does not match \(id).")
    }
    // A newly installed model or active alias takes precedence over a saved profile.
    guard lookup(id) == nil else { return nil }
    return profile
  }

  private func read(_ url: URL) throws -> ModelProfile {
    let data = try Data(contentsOf: url)
    let profile = try JSONDecoder().decode(ModelProfile.self, from: data)
    try profile.validate()
    guard file(for: profile.id).lastPathComponent == url.lastPathComponent else {
      throw ModelProfile.Invalid("The profile ID does not match its file at \(url.path).")
    }
    return profile
  }

  public func show(_ id: String) throws -> ModelProfile {
    do {
      return try read(file(for: id))
    } catch CocoaError.fileReadNoSuchFile {
      throw ModelProfile.Invalid("Cannot find profile \(id).")
    }
  }

  public func save(
    modelID: String,
    name: String,
    defaults: Data,
    lookup: (String) -> ModelDescriptor?
  ) throws -> ModelProfile {
    let interval = signposter.beginInterval("SaveProfile", id: signposter.makeSignpostID())
    defer { signposter.endInterval("SaveProfile", interval) }
    let profile = try ModelProfile(modelID: modelID, name: name, data: defaults)
    guard let model = lookup(modelID), model.kind == .chat else {
      throw ModelProfile.Invalid("Choose a local chat model for \(modelID).")
    }
    guard lookup(profile.id) == nil else {
      throw ModelProfile.Invalid("A model or alias already uses \(profile.id).")
    }
    try write(JSONEncoder().encode(profile), to: file(for: profile.id))
    return profile
  }

  private func write(_ data: Data, to destination: URL) throws {
    let manager = FileManager.default
    try manager.createDirectory(
      at: directory,
      withIntermediateDirectories: true,
      attributes: [.posixPermissions: directoryMode]
    )
    let attributes = try manager.attributesOfItem(atPath: directory.path)
    guard attributes[.type] as? FileAttributeType == .typeDirectory else {
      throw ModelProfile.Invalid("Use a directory for profiles at \(directory.path).")
    }
    try manager.setAttributes([.posixPermissions: directoryMode], ofItemAtPath: directory.path)
    // Set permissions before the atomic rename. Concurrent saves to different
    // profile IDs never replace one another's defaults.
    let temporary = directory.appending(path: ".\(UUID().uuidString)")
    try data.write(to: temporary, options: .withoutOverwriting)
    do {
      try manager.setAttributes([.posixPermissions: fileMode], ofItemAtPath: temporary.path)
      guard Darwin.rename(temporary.path, destination.path) == 0 else {
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
      log.notice("profile.saved")
    } catch {
      try manager.removeItem(at: temporary)
      throw error
    }
  }

  public func delete(_ id: String) throws {
    _ = try show(id)
    try FileManager.default.removeItem(at: file(for: id))
    log.notice("profile.deleted")
  }
}
