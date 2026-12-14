//
//  LMDConfigFile.swift
//  BrokerConfigKeys
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-06.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import TOMLDecoder

private let log = AppLogger.logger(category: "LMDConfigFile")

public enum LMDConfigFile {
  public static var defaultURL: URL {
    let home = FileManager.default.homeDirectoryForCurrentUser
    let root = ProcessInfo.processInfo.environment["XDG_CONFIG_HOME"]
    let directory =
      root.flatMap { $0.hasPrefix("/") ? URL(fileURLWithPath: $0) : nil }
      ?? home.appendingPathComponent(".config")
    return directory.appendingPathComponent("lmd/config.toml")
  }

  public static func read(_ url: URL = defaultURL, allowMissing: Bool = true) throws -> Data {
    do {
      return try Data(contentsOf: url)
    } catch let error as CocoaError where allowMissing && error.code == .fileReadNoSuchFile {
      return Data()
    }
  }

  public static func decode<Value: Decodable>(_ type: Value.Type, from data: Data) throws -> Value {
    try TOMLDecoder().decode(type, from: data)
  }

  public static func brokerOverrides(from data: Data) throws -> [BrokerConfigKey: String] {
    let file = try decode(BrokerConfigFile.self, from: data)
    let keys = Dictionary(uniqueKeysWithValues: BrokerConfigKey.allCases.map { ($0.tomlKey, $0) })
    var overrides: [BrokerConfigKey: String] = [:]
    for (name, value) in file.broker ?? [:] {
      guard let key = keys[name] else { throw BrokerConfigFile.UnknownSetting(name: name) }
      overrides[key] = value.text
    }
    return overrides
  }

  // Test tools write broker settings to an isolated config.toml.
  public static func writeBrokerOverrides(
    _ overrides: [BrokerConfigKey: String],
    to url: URL
  ) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .withoutEscapingSlashes
    let lines = try overrides.sorted { $0.key.tomlKey < $1.key.tomlKey }.map { key, value in
      guard let quoted = String(bytes: try encoder.encode(value), encoding: .utf8) else {
        throw CocoaError(.fileWriteInapplicableStringEncoding)
      }
      return "\(key.tomlKey) = \(quoted)"
    }
    try (["[broker]"] + lines + [""]).joined(separator: "\n")
      .write(to: url, atomically: true, encoding: .utf8)
    log.debug("config.written path=\(url.path, privacy: .public)")
  }
}

// MARK: - BrokerConfigFile

private struct BrokerConfigFile: Decodable {
  let broker: [String: Scalar]?

  struct UnknownSetting: LocalizedError {
    let name: String
    var errorDescription: String? { "Unknown broker setting: \(name)" }
  }

  struct Scalar: Decodable {
    let text: String

    init(from decoder: Decoder) throws {
      let value = try decoder.singleValueContainer()
      text =
        try Self.decode(String.self, from: value)
        ?? Self.decode(Bool.self, from: value).map { String($0) }
        ?? Self.decode(Int.self, from: value).map { String($0) }
        ?? String(value.decode(Double.self))
    }

    private static func decode<Value: Decodable>(
      _ type: Value.Type, from container: any SingleValueDecodingContainer
    ) throws -> Value? {
      do {
        return try container.decode(type)
      } catch is TOMLError {
        return nil
      } catch DecodingError.typeMismatch, DecodingError.valueNotFound {
        return nil
      }
    }
  }
}
