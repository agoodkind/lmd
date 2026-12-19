//
//  InferenceContext.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CFNetwork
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

  static func sessionConfiguration(timeout: TimeInterval) -> URLSessionConfiguration {
    log.debug("inference.session_configured timeout=\(timeout, privacy: .public)")
    let configuration = URLSessionConfiguration.ephemeral
    configuration.timeoutIntervalForRequest = timeout
    configuration.timeoutIntervalForResource = timeout
    configuration.connectionProxyDictionary = [
      kCFNetworkProxiesHTTPEnable as String: 0,
      kCFNetworkProxiesHTTPSEnable as String: 0,
      kCFNetworkProxiesSOCKSEnable as String: 0,
      kCFNetworkProxiesProxyAutoConfigEnable as String: 0,
      kCFNetworkProxiesProxyAutoDiscoveryEnable as String: 0,
    ]
    return configuration
  }

  func url(for route: String) throws -> URL {
    guard route.hasPrefix("/"), let url = URL(string: endpoint.absoluteString + route) else {
      throw InferenceFailure("Invalid isolated broker route \(route).")
    }
    try checkDestination(url)
    return url
  }

  private func checkDestination(_ url: URL?) throws {
    let loopback = ["localhost", "127.0.0.1", "::1", "[::1]"]
    guard let url, let host = url.host, loopback.contains(host), url.scheme == "http",
      url.host == endpoint.host, let port = url.port, port > 0, port == endpoint.port,
      url.user == nil, url.password == nil
    else {
      throw InferenceFailure("The inference request must use the isolated loopback endpoint.")
    }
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
    let url = try url(for: route)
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
    try checkDestination(request.url)
    let configuration = Self.sessionConfiguration(timeout: request.timeoutInterval)
    let session = URLSession(
      configuration: configuration, delegate: InferenceHTTPDelegate(), delegateQueue: nil)
    defer { session.invalidateAndCancel() }
    let (data, response) = try await session.data(for: request)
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

// MARK: - InferenceHTTPDelegate

class InferenceHTTPDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
  func urlSession(
    _: URLSession,
    task _: URLSessionTask,
    willPerformHTTPRedirection _: HTTPURLResponse,
    newRequest _: URLRequest,
    completionHandler: @Sendable (URLRequest?) -> Void
  ) {
    log.debug("inference.redirect_rejected")
    completionHandler(nil)
  }
}
