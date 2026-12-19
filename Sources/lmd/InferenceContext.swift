//
//  InferenceContext.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceContext")

struct InferenceContext: Sendable {
  let fixtures: URL
  let endpoint: URL
  let evidence: URL
  static let requestTimeout: TimeInterval = 180

  private struct ResponseMetadata: Codable {
    let status: Int
    let contentType: String?
  }

  func require(_ condition: Bool, _ message: String) throws {
    guard condition else { throw InferenceFailure(message) }
  }

  func request(
    _ route: String,
    label: String,
    body: JSONValue? = nil,
    status: Int = 200,
    timeout: TimeInterval = Self.requestTimeout
  ) async throws -> JSONValue {
    let data = try await exchange(route, label: label, body: body, status: status, timeout: timeout)
    return try JSONDecoder().decode(JSONValue.self, from: data)
  }

  func exchange(
    _ route: String,
    label: String,
    body: JSONValue? = nil,
    status: Int = 200,
    timeout: TimeInterval = Self.requestTimeout
  ) async throws -> Data {
    _ = try InferenceProcess.checkMemory()
    guard route.hasPrefix("/"), let url = URL(string: endpoint.absoluteString + route) else {
      throw InferenceFailure("Invalid isolated broker route \(route).")
    }
    var request = URLRequest(url: url, timeoutInterval: timeout)
    if let body {
      request.httpMethod = "POST"
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
      let bytes = try JSONEncoder().encode(body)
      request.httpBody = bytes
      let destination = evidence.appendingPathComponent("\(label)-request.json")
      try bytes.write(to: destination, options: .atomic)
    }
    log.debug("inference.request_prepared label=\(label, privacy: .public)")
    return try await send(request, label: label, status: status)
  }

  func send(
    _ request: URLRequest, label: String, status: Int, contentType: String? = nil
  ) async throws -> Data {
    let (data, response) = try await URLSession.shared.data(for: request)
    let path = evidence.appendingPathComponent("\(label)-response")
    try data.write(to: path, options: .atomic)
    guard let http = response as? HTTPURLResponse else {
      throw InferenceFailure("\(label) did not receive an HTTP response. See \(path.path).")
    }
    let metadata = ResponseMetadata(
      status: http.statusCode, contentType: http.value(forHTTPHeaderField: "Content-Type"))
    let descriptor = evidence.appendingPathComponent("\(label)-http.json")
    try JSONEncoder().encode(metadata).write(to: descriptor, options: .atomic)
    guard http.statusCode == status else {
      throw InferenceFailure("\(label) expected HTTP \(status). See \(path.path).")
    }
    if let contentType {
      try require(metadata.contentType == contentType, "\(label) expected \(contentType).")
    }
    log.debug("inference.request_verified label=\(label, privacy: .public)")
    return data
  }
}
