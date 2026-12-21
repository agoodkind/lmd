//
//  ReleaseResponse.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import LMDServeSupport
import SwiftLMMonitor
import SwiftLMRuntime

private let log = AppLogger.logger(category: "EngineRoutes")
private let signposter = AppLogger.signposter()
private let releaseBodyLimit = 4_096
private let controlTimeoutSeconds = 5

func registerEngineRoutes(
  on router: Router<BasicRequestContext>, state: BrokerState, pressure: MemoryPressureMonitor
) {
  router.get("/ready") { _, _ async throws -> Response in
    let current = await state.router.weightStatus()
    let ready =
      !state.engine.shuttingDown && !current.paused && !state.activity.snapshot().releasing
      && pressure.currentLevel() != .critical
    return try engineJSON(["ready": ready], status: ready ? .ok : .serviceUnavailable)
  }
  router.get("/status") { _, _ async throws -> Response in
    let status = await EngineStatus.capture(state, pressure: pressure.currentLevel())
    return try engineJSON(status)
  }
  router.post("/v1/memory/release") { request, _ async throws -> Response in
    do {
      let body = try await request.body.collect(upTo: releaseBodyLimit)
      try validateReleaseBody(Data(buffer: body))
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      return errorResponse(
        status: .badRequest, message: "Send an empty body or {}.", type: "invalid_request_error")
    }
    return try await releaseWeights(state)
  }
}

private func engineJSON(_ value: some Encodable, status: HTTPResponse.Status = .ok) throws
  -> Response
{
  let encoder = JSONEncoder()
  encoder.keyEncodingStrategy = .convertToSnakeCase
  encoder.dateEncodingStrategy = .iso8601
  let data = try encoder.encode(value)
  return Response(
    status: status,
    headers: [.contentType: "application/json", .cacheControl: "no-store"],
    body: .init(byteBuffer: ByteBuffer(data: data)))
}

private func validateReleaseBody(_ body: Data) throws {
  guard !body.isEmpty else { return }
  let fields = try JSONDecoder().decode([String: String].self, from: body)
  guard fields.isEmpty
  else { throw CocoaError(.propertyListReadCorrupt) }
}

// MARK: - ReleaseResponse

private struct ReleaseResponse: Encodable {
  let released = true
  let weights: EngineWeights
}

private func releaseWeights(_ state: BrokerState) async throws -> Response {
  let interval = signposter.beginInterval("ReleaseWeights", id: signposter.makeSignpostID())
  defer { signposter.endInterval("ReleaseWeights", interval) }
  guard !state.engine.shuttingDown else {
    return errorResponse(
      status: .serviceUnavailable, message: "The broker is shutting down.", type: "server_shutdown")
  }
  let busy = errorResponse(
    status: .conflict,
    message: "Wait for active requests and model loads to finish.",
    type: "engine_busy")
  guard state.activity.beginRelease() else { return busy }
  defer { state.activity.endRelease() }
  let deadline = RequestDeadline(instant: .now.advanced(by: .seconds(controlTimeoutSeconds)))
  do {
    let result = try await deadline.run {
      try Task.checkCancellation()
      return try await state.router.releaseHosts(state.hostServers)
    }
    guard let result else { return busy }
    log.notice("memory.released models=\(result.releasedIDs.count, privacy: .public)")
    return try engineJSON(ReleaseResponse(weights: EngineWeights(result, config: state.config)))
  } catch let error as URLError where error.code == .timedOut {
    return errorResponse(
      status: .serviceUnavailable,
      message: "The router did not answer within five seconds.",
      type: "engine_busy")
  }
}

// MARK: - ModelRouter

extension ModelRouter {
  func releaseHosts(_ hosts: HostServerStore) async throws -> WeightStatus? {
    let processes = loadedModelInfos().compactMap { hosts.server(forModelID: $0.modelID) }
    guard let status = releaseIdleWeights() else { return nil }
    for process in processes { try await process.waitForExit() }
    return status
  }
}
