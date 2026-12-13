//
//  HubDownloadCoordinator.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HuggingFace
import SwiftLMControl
import SwiftLMRuntime
import Synchronization

private let log = AppLogger.logger(category: "HubDownload")
private let signposter = AppLogger.signposter(category: "Performance")

actor HubDownloadCoordinator {
  private typealias Events = AsyncThrowingStream<PullEvent, Error>

  func search(
    query: String, format: HubSelection.Format?, draftsOnly: Bool, limit: Int
  ) async throws -> [HubSelection.Match] {
    let interval = signposter.beginInterval("hub.search", id: signposter.makeSignpostID())
    defer { signposter.endInterval("hub.search", interval) }
    let maximum = 100
    guard !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      (1...maximum).contains(limit)
    else {
      throw HubSelection.Invalid("Provide search text and a limit from 1 through \(maximum).")
    }

    let client = HubClient()
    var page = try await client.listModels(
      search: query,
      filter: draftsOnly ? nil : format?.rawValue,
      sort: "downloads",
      direction: .descending,
      limit: maximum,
      full: true
    )
    var matches: [HubSelection.Match] = []
    repeat {
      for model in page.items {
        guard let files = model.siblings, model.isDisabled != true else { continue }
        var labels = model.tags ?? []
        if let library = model.library { labels.append(library) }
        matches += HubSelection.matches(
          slug: model.id.description,
          tags: labels,
          paths: files.map(\.relativeFilename),
          format: format,
          draftsOnly: draftsOnly
        )
        if matches.count >= limit { return Array(matches.prefix(limit)) }
      }
      guard let next = try await client.nextPage(after: page) else { break }
      page = next
    } while !page.items.isEmpty
    log.info("hub.search_completed count=\(matches.count, privacy: .public)")
    return matches
  }

  nonisolated func start(
    slug: String,
    selection: HubSelection,
    onCompletion: @escaping @Sendable () -> Void
  ) -> AsyncThrowingStream<PullEvent, Error> {
    Events { continuation in
      let task = Task {
        let interval = signposter.beginInterval("hub.download", id: signposter.makeSignpostID())
        defer { signposter.endInterval("hub.download", interval) }
        do {
          try await download(slug: slug, selection: selection, sink: continuation)
          onCompletion()
          log.notice("hub.download_completed slug=\(slug, privacy: .public)")
          continuation.finish()
        } catch {
          log.error("hub.download_failed slug=\(slug, privacy: .public)")
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { @Sendable _ in task.cancel() }
    }
  }

  private func download(slug: String, selection: HubSelection, sink: Events.Continuation)
    async throws
  {
    let parts = try HubSelection.repository(slug)
    let repo = Repo.ID(namespace: parts.namespace, name: parts.name)
    // LMD scans both the explicit destination and the Hub cache for models.
    let client = HubClient(cache: nil)
    let metadata = try await client.getModel(repo, full: true, filesMetadata: true)
    guard let revision = metadata.sha, !revision.isEmpty, let siblings = metadata.siblings else {
      throw HubSelection.Invalid(
        "Hugging Face did not provide a revision and file list for \(slug).")
    }
    let files = try selection.selectedFiles(in: siblings.map(\.relativeFilename))
    let root = URL.homeDirectory.appending(path: ".lmstudio/models", directoryHint: .isDirectory)
    let destination = root.appending(path: slug, directoryHint: .isDirectory)
    let manifest = "model.safetensors.index.json"
    let ordered = selection.publicationOrder(for: files)
    var staging = try selection.projector.map { projector in
      try ProjectorPublication(root: root, model: "\(slug)/\(files[0])", projector: projector)
    }
    defer { staging?.cleanUp() }
    let location = destination.appending(path: files[0])
    let target = location.pathExtension.lowercased() == "gguf" ? location : destination
    sink.yield(.started(slug: slug, destination: target.path))
    log.notice(
      "hub.download_started slug=\(slug, privacy: .public) files=\(files.count, privacy: .public)")
    for (index, path) in ordered.enumerated() {
      try Task.checkCancellation()
      let label = "[\(index + 1)/\(files.count)] \(path)"
      sink.yield(.progress(line: label))
      let progress = Progress(totalUnitCount: 0)
      let observation = observe(progress, label: label, sink: sink)
      defer { observation.invalidate() }
      let local = try await client.downloadFile(
        at: path,
        from: repo,
        to: staging?.file(for: path)
          ?? destination.appending(path: path, directoryHint: .notDirectory),
        revision: revision,
        progress: progress
      )
      let size = try local.resourceValues(forKeys: [.fileSizeKey]).fileSize
      let expected = siblings.first { $0.relativeFilename == path }?.size
      guard let size, expected == nil || expected == size else {
        throw HubSelection.Invalid("The downloaded size of \(path) does not match the Hub file.")
      }
      if path == manifest {
        try HubSelection.validateIndex(Data(contentsOf: local), files: files)
      }
      sink.yield(.progress(line: "\(label) complete (\(size) bytes)"))
    }
    try staging?.publish(ordered)
  }

  private func observe(
    _ progress: Progress, label: String, sink: Events.Continuation
  ) -> NSKeyValueObservation {
    let lastPercent = Mutex(0)
    let complete = 100
    return progress.observe(\.fractionCompleted, options: .new) { value, _ in
      guard value.totalUnitCount > 0 else { return }
      let percent = Int(value.fractionCompleted * Double(complete))
      lastPercent.withLock { previous in
        guard percent > previous, percent < complete else { return }
        previous = percent
        let bytes = "\(value.completedUnitCount)/\(value.totalUnitCount)"
        sink.yield(.progress(line: "\(label) \(percent)% (\(bytes) bytes)"))
      }
    }
  }
}

// MARK: - ProjectorPublication

private struct ProjectorPublication {
  private let directory: URL
  private let staging: URL
  private let modelName: String
  private let projector: String
  private var keepBackups = false

  init(root: URL, model: String, projector: String) throws {
    let manager = FileManager.default
    try manager.createDirectory(at: root, withIntermediateDirectories: true)
    var parent = root
    for component in model.split(separator: "/").dropLast() {
      parent = parent.appending(component: String(component), directoryHint: .isDirectory)
      if !manager.fileExists(atPath: parent.path) {
        try manager.createDirectory(at: parent, withIntermediateDirectories: false)
      }
      let attributes = try manager.attributesOfItem(atPath: parent.path)
      guard attributes[.type] as? FileAttributeType == .typeDirectory else {
        throw HubSelection.Invalid("Choose a model directory without symbolic links.")
      }
    }
    directory = parent
    modelName = (model as NSString).lastPathComponent
    self.projector = projector
    staging = parent.appending(component: ".lmd-\(UUID().uuidString)", directoryHint: .isDirectory)
    try manager.createDirectory(
      at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
  }

  func file(for path: String) -> URL {
    let name = path == projector ? "mmproj-lmd-" + modelName : (path as NSString).lastPathComponent
    return staging.appending(component: name, directoryHint: .notDirectory)
  }

  mutating func publish(_ ordered: [String]) throws {
    try Task.checkCancellation()
    let files = ordered.map(file(for:))
    guard let first = files.last, first.lastPathComponent == modelName else {
      throw HubSelection.Invalid("Publish the first GGUF shard last.")
    }
    try ModelCatalog.validateVisionPair(at: first)
    try Task.checkCancellation()
    let manager = FileManager.default
    let backup = staging.appending(component: "backup", directoryHint: .isDirectory)
    try manager.createDirectory(at: backup, withIntermediateDirectories: false)
    let targets = files.map { directory.appending(component: $0.lastPathComponent) }
    var previous: [URL] = []
    var installed: [URL] = []
    do {
      // Hide an existing first shard before changing any of its companion files.
      for target in targets.reversed() where manager.fileExists(atPath: target.path) {
        let attributes = try manager.attributesOfItem(atPath: target.path)
        guard attributes[.type] as? FileAttributeType == .typeRegular else {
          throw HubSelection.Invalid("A non-regular file occupies \(target.lastPathComponent).")
        }
        try manager.moveItem(at: target, to: backup.appending(component: target.lastPathComponent))
        previous.append(target)
      }
      for (file, target) in zip(files, targets) {
        try Task.checkCancellation()
        try manager.moveItem(at: file, to: target)
        installed.append(target)
      }
      log.notice("hub.pair_published model=\(first.lastPathComponent, privacy: .public)")
    } catch {
      let failure = error
      do {
        for target in installed.reversed() {
          try manager.moveItem(
            at: target, to: staging.appending(component: target.lastPathComponent))
        }
        for target in previous.reversed() {
          try manager.moveItem(
            at: backup.appending(component: target.lastPathComponent), to: target)
        }
      } catch {
        keepBackups = true
        throw HubSelection.Invalid(
          "Cannot restore the previous GGUF files. Recover them from \(backup.path).")
      }
      throw failure
    }
  }

  func cleanUp() {
    guard !keepBackups else { return }
    do {
      try FileManager.default.removeItem(at: staging)
    } catch {
      log.error(
        "hub.staging_cleanup_failed path=\(staging.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
    }
  }
}
