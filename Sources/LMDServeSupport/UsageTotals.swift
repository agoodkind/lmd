//
//  UsageTotals.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "UsageTotals")

public struct UsageTotals: Sendable {
  public enum Failure: Error {
    case invalidArchive
    case invalidQuery
    case overflow
  }

  private struct Key: Hashable, Sendable {
    let model: String
    let hour: Date
  }

  public struct Hour: Codable, Sendable, Equatable {
    public let model: String
    public let hour: Date
    public private(set) var responses: Int64 = 0
    public private(set) var inputTokens: Int64?
    public private(set) var completionTokens: Int64?
    public private(set) var cachedTokens: Int64?
    public private(set) var inputReports: Int64 = 0
    public private(set) var completionReports: Int64 = 0
    public private(set) var cacheReports: Int64 = 0

    mutating func add(_ sample: ChatUsage) throws {
      guard responses < Int64.max else { throw Failure.overflow }
      responses += 1
      try Self.add(sample.input, to: &inputTokens, reports: &inputReports)
      try Self.add(sample.completion, to: &completionTokens, reports: &completionReports)
      try Self.add(sample.cached, to: &cachedTokens, reports: &cacheReports)
    }

    private static func add(_ value: Int64?, to total: inout Int64?, reports: inout Int64) throws {
      guard let value else { return }
      let (updated, overflow) = (total ?? 0).addingReportingOverflow(value)
      guard !overflow else { throw Failure.overflow }
      total = updated
      reports += 1
    }

    var valid: Bool {
      guard !model.isEmpty, responses > 0 else { return false }
      let metrics = [
        (inputTokens, inputReports), (completionTokens, completionReports),
        (cachedTokens, cacheReports),
      ]
      return metrics.allSatisfy { value, count in
        if let value { return value >= 0 && count > 0 && count <= responses }
        return count == 0
      }
    }
  }

  private struct Report: Encodable {
    let enabled: Bool
    let hours: [Hour]
  }

  private static let secondsPerHour: TimeInterval = 3_600
  private var hours: [Key: Hour]

  public init() {
    hours = [:]
  }

  public init(archive: Data) throws {
    self.init()
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    for item in try decoder.decode([Hour].self, from: archive) {
      let key = Key(model: item.model, hour: item.hour)
      guard item.valid, hours[key] == nil, Self.hourStart(item.hour) == item.hour else {
        throw Failure.invalidArchive
      }
      hours[key] = item
    }
  }

  private static func hourStart(_ date: Date) -> Date {
    let index = (date.timeIntervalSince1970 / secondsPerHour).rounded(.down)
    return Date(timeIntervalSince1970: index * secondsPerHour)
  }

  public mutating func record(_ sample: ChatUsage, modelID: String, at date: Date) throws {
    guard !modelID.isEmpty else { throw Failure.invalidArchive }
    let key = Key(model: modelID, hour: Self.hourStart(date))
    var item = hours[key] ?? Hour(model: key.model, hour: key.hour)
    try item.add(sample)
    hours[key] = item
    log.debug("usage.recorded model=\(modelID, privacy: .public)")
  }

  public func archive() throws -> Data {
    try Self.encode(rows)
  }

  public func report(enabled: Bool, query: String?) throws -> Data {
    let filter = try Filter(query: query)
    let items = rows.filter { filter.includes($0) }
    return try Self.encode(Report(enabled: enabled, hours: items))
  }

  private var rows: [Hour] {
    hours.values.sorted { ($0.hour, $0.model) < ($1.hour, $1.model) }
  }

  private static func encode(_ value: some Encodable) throws -> Data {
    let encoder = JSONEncoder()
    encoder.dateEncodingStrategy = .iso8601
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = .sortedKeys
    return try encoder.encode(value)
  }

  private struct Filter {
    var model: String?
    var from: Date?
    var to: Date?

    init(query: String?) throws {
      guard let query, !query.isEmpty else { return }
      guard let fields = URLComponents(string: "?\(query)")?.queryItems else {
        throw Failure.invalidQuery
      }
      for field in fields {
        guard let value = field.value, !value.isEmpty else { throw Failure.invalidQuery }
        switch field.name {
        case "model" where model == nil: model = value
        case "from" where from == nil: from = try Self.date(value)
        case "to" where to == nil: to = try Self.date(value)
        default: throw Failure.invalidQuery
        }
      }
      if let from, let to, from >= to { throw Failure.invalidQuery }
    }

    private static func date(_ value: String) throws -> Date {
      guard let date = ISO8601DateFormatter().date(from: value),
        UsageTotals.hourStart(date) == date
      else { throw Failure.invalidQuery }
      return date
    }

    func includes(_ item: Hour) -> Bool {
      if let model, item.model != model { return false }
      if let from, item.hour < from { return false }
      if let to, item.hour >= to { return false }
      return true
    }
  }
}
