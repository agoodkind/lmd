//
//  ActiveAttentionDisk.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import MLXLMCommon
import NIOCore
import os

private let log = AppLogger.logger(category: "ActiveAttentionDisk")

// MARK: - ActiveAttentionDisk

/// One admitted generation owns one temporary file shared by all its attention layers.
final class ActiveAttentionDisk: Sendable {
  struct Totals: Sendable {
    var readBytes: Int64 = 0
    var writeBytes: Int64 = 0
    var reads: Int64 = 0
    var writes: Int64 = 0
    var failures: Int64 = 0
  }

  let quotaBytes: Int64
  private let directory: URL
  private let quota: ActiveAttentionQuota
  private let counters = OSAllocatedUnfairLock(initialState: Totals())
  var totals: Totals { counters.withLock { $0 } }

  init(quotaBytes: Int64, directory: URL = FileManager.default.temporaryDirectory) {
    self.quotaBytes = quotaBytes
    self.directory = directory
    self.quota = ActiveAttentionQuota(limit: quotaBytes)
  }

  func open() throws -> ActiveAttentionStore {
    do {
      return try ActiveAttentionStore(directory: directory, quota: quota)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      counters.withLock { $0.failures += 1 }
      throw error
    }
  }

  func finish(_ store: ActiveAttentionStore) {
    store.close()
    let result = store.metrics()
    let failed: Bool
    do {
      try store.check()
      failed = false
    } catch {
      failed = !(error is CancellationError)
      if failed {
        log.error("attention.failed error=\(error.localizedDescription, privacy: .private)")
      }
    }
    counters.withLock { totals in
      totals.readBytes += result.bytesRead
      totals.writeBytes += result.bytesWritten
      totals.reads += result.readCount
      totals.writes += result.writeCount
      if failed { totals.failures += 1 }
    }
  }

  var prometheus: [String] {
    let current = totals
    return [
      "# TYPE swiftlm_active_kv_quota_bytes gauge",
      "swiftlm_active_kv_quota_bytes \(quotaBytes)",
      "# TYPE swiftlm_active_kv_read_bytes_total counter",
      "swiftlm_active_kv_read_bytes_total \(current.readBytes)",
      "# TYPE swiftlm_active_kv_write_bytes_total counter",
      "swiftlm_active_kv_write_bytes_total \(current.writeBytes)",
      "# TYPE swiftlm_active_kv_reads_total counter",
      "swiftlm_active_kv_reads_total \(current.reads)",
      "# TYPE swiftlm_active_kv_writes_total counter",
      "swiftlm_active_kv_writes_total \(current.writes)",
      "# TYPE swiftlm_active_kv_failures_total counter",
      "swiftlm_active_kv_failures_total \(current.failures)",
    ]
  }
}

// MARK: - GenerationSlot

extension GenerationSlot {
  struct ActiveRequest {
    let disk: ActiveAttentionDisk
    let input: LMInput
    let parameters: GenerateParameters
    let context: ModelContext
    let draft: DraftModelRef?
    let proposals: Int
    let components: GenerationComponents
    let handler: ChatTokenLoopHandler
  }

  func activeGeneration(_ request: ActiveRequest) throws -> AsyncStream<Generation> {
    let disk = request.disk
    let input = request.input
    let context = request.context
    log.debug("attention.started")
    try Task.checkCancellation()
    let store = try disk.open()
    activeAttention = (disk, store)
    var parameters = request.parameters
    parameters.activeAttention = store
    let iterator: any TokenIteratorProtocol
    if let draft = request.draft {
      iterator = try SpeculativeTokenIterator(
        input: input,
        mainModel: context.model,
        draftModel: draft.model,
        parameters: parameters,
        numDraftTokens: request.proposals,
        components: request.components)
    } else {
      iterator = try TokenIterator(
        input: input, model: context.model, parameters: parameters, components: request.components)
    }
    try store.check()
    let (stream, producer) = generateLoopTask(
      promptTokenCount: input.text.tokens.size,
      modelConfiguration: context.configuration,
      tokenizer: context.tokenizer,
      iterator: iterator,
      handler: request.handler)
    setReplyFinalizer {
      producer.cancel()
      await producer.value
    }
    return stream
  }

  func bufferedGeneration(
    _ channel: (any Channel)?, _ body: @escaping @Sendable () async throws -> Response
  ) async throws -> Response {
    do {
      return try await cancellingOnClientDisconnect(channel, body)
    } catch {
      if activeAttention != nil || error is ActiveAttentionStoreError {
        await finishReply()
        await finishStats()
        release()
      }
      guard let failure = error as? ActiveAttentionStoreError else { throw error }
      let insufficientStorage = 507
      return Response(
        status: failure == .quotaExceeded
          ? .init(code: insufficientStorage, reasonPhrase: "Insufficient Storage")
          : .internalServerError,
        headers: jsonHeaders(),
        body: .init(byteBuffer: ByteBuffer(string: errorJSON(failure))))
    }
  }
}

// MARK: - ActiveAttentionStoreError

extension ActiveAttentionStoreError {
  var responseCode: String {
    switch self {
    case .quotaExceeded: return "kv_disk_quota"
    case .io, .closed: return "kv_disk_io"
    case .invalidGeometry, .invalidTile: return "kv_disk_invalid"
    }
  }
}
