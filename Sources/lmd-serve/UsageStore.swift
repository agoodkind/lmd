//
//  UsageStore.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import Hummingbird
import LMDServeSupport

private let log = AppLogger.logger(category: "UsageStore")
private let signposter = AppLogger.signposter(category: "Performance")

actor UsageStore {
  private let url: URL
  private let enabled: Bool
  private var totals: UsageTotals?
  private var pendingWrite = false
  private(set) var cacheCounts = CacheCounts()

  struct CacheCounts: Encodable {
    private(set) var samples: Int64 = 0
    private(set) var hits: Int64 = 0
    private(set) var promptTokens: Int64 = 0
    private(set) var reusedTokens: Int64 = 0
    private(set) var tokenHitRate: Double?
    private(set) var hitRate: Double?

    mutating func record(_ usage: ChatUsage) {
      guard let input = usage.input, let cached = usage.cached, input > 0 else { return }
      samples += 1
      if cached > 0 { hits += 1 }
      promptTokens = Int64(clamping: Int128(promptTokens) + Int128(input))
      reusedTokens = Int64(clamping: Int128(reusedTokens) + Int128(cached))
      tokenHitRate = Double(reusedTokens) / Double(promptTokens)
      hitRate = Double(hits) / Double(samples)
    }
  }

  init(dataDir: String, enabled: Bool) {
    self.enabled = enabled
    url = URL(fileURLWithPath: dataDir, isDirectory: true).appendingPathComponent("usage.json")
  }

  func observe(_ result: BackendChatResult, modelID: String) async -> BackendChatResult {
    await ChatUsage.observe(result) { sample in
      await self.record(sample, modelID: modelID)
    }
  }

  private func record(_ sample: ChatUsage, modelID: String) {
    cacheCounts.record(sample)
    guard enabled else { return }
    do {
      var current = try load()
      try current.record(sample, modelID: modelID, at: Date())
      totals = current
      pendingWrite = true
      try save(current)
    } catch {
      log.error("usage.record_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    }
  }

  private func load() throws -> UsageTotals {
    if let totals { return totals }
    let interval = signposter.beginInterval("usage.read", id: signposter.makeSignpostID())
    defer { signposter.endInterval("usage.read", interval) }
    do {
      let saved = try UsageTotals(archive: Data(contentsOf: url))
      totals = saved
      return saved
    } catch CocoaError.fileReadNoSuchFile {
      log.info("usage.new_archive path=\(self.url.path, privacy: .public)")
      return UsageTotals()
    }
  }

  private func save(_ current: UsageTotals) throws {
    guard pendingWrite else { return }
    let interval = signposter.beginInterval("usage.write", id: signposter.makeSignpostID())
    defer { signposter.endInterval("usage.write", interval) }
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try replaceArchive(with: current.archive())
    pendingWrite = false
    log.debug("usage.saved")
  }

  private func replaceArchive(with data: Data) throws {
    let temporary = url.deletingLastPathComponent().appendingPathComponent(".usage-\(UUID())")
    let descriptor = open(
      temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR)
    guard descriptor >= 0 else { throw CocoaError(.fileWriteUnknown) }
    let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    do {
      try handle.write(contentsOf: data)
      try handle.close()
      guard rename(temporary.path, url.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
    } catch {
      if unlink(temporary.path) != 0 { log.error("usage.cleanup_failed") }
      throw error
    }
  }

  func report(query: String?) throws -> Data {
    guard enabled else { return try UsageTotals().report(enabled: false, query: query) }
    let current = try load()
    try save(current)
    return try current.report(enabled: true, query: query)
  }
}

func registerUsageRoutes(on router: Router<BasicRequestContext>, store: UsageStore) {
  router.get("/swiftlmd/usage") { request, _ async -> Response in
    do {
      let report = try await store.report(query: request.uri.query)
      return Response(
        status: .ok,
        headers: [.contentType: "application/json", .cacheControl: "no-store"],
        body: .init(byteBuffer: ByteBuffer(data: report)))
    } catch UsageTotals.Failure.invalidQuery {
      return errorResponse(
        status: .badRequest,
        message:
          "Use model, from, or to once each. Set from and to to increasing ISO 8601 hour boundaries.",
        type: "invalid_request_error"
      )
    } catch {
      log.error("usage.query_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      return errorResponse(
        status: .serviceUnavailable,
        message: "Check the usage archive in the broker data directory.",
        type: "usage_unavailable"
      )
    }
  }
}
