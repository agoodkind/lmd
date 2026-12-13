//
//  Output.swift
//  LMDToolSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation

// MARK: - Output

/// Lightweight output and diagnostic boundary for repository tools.
public enum Output {
  public enum Level: Int, Sendable {
    case debug = 0
    case info = 1
    case notice = 2
    case warning = 3
    case error = 4
  }

  private static let levelEnvironmentName = "SWIFT_MK_LOG_LEVEL"

  public static func log(_ message: String) {
    emit(message + "\n", to: .standardOutput)
  }

  public static func logError(_ message: String) {
    emit(message + "\n", to: .standardError)
  }

  public static func emitStandardOutput(_ text: String) {
    emit(text, to: .standardOutput)
  }

  public static func emitStandardError(_ text: String) {
    emit(text, to: .standardError)
  }

  public static func debug(_ message: String) {
    diagnose(message, at: .debug)
  }

  public static func info(_ message: String) {
    diagnose(message, at: .info)
  }

  public static func notice(_ message: String) {
    diagnose(message, at: .notice)
  }

  public static func warning(_ message: String) {
    diagnose(message, at: .warning)
  }

  public static func error(_ message: String) {
    emit(message + "\n", to: .standardError)
  }

  private static func diagnose(_ message: String, at level: Level) {
    guard let threshold = configuredLevel(), level.rawValue >= threshold.rawValue else {
      return
    }
    emit("[\(levelName(level))] \(message)\n", to: .standardError)
  }

  private static func configuredLevel() -> Level? {
    guard
      let raw = ProcessInfo.processInfo.environment[levelEnvironmentName]?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased(),
      !raw.isEmpty
    else {
      return nil
    }
    switch raw {
    case "debug": return .debug
    case "info": return .info
    case "notice": return .notice
    case "warning", "warn": return .warning
    case "error": return .error
    default: return nil
    }
  }

  private static func levelName(_ level: Level) -> String {
    switch level {
    case .debug: return "debug"
    case .info: return "info"
    case .notice: return "notice"
    case .warning: return "warning"
    case .error: return "error"
    }
  }

  private static func emit(_ text: String, to handle: FileHandle) {
    guard let data = text.data(using: .utf8), !data.isEmpty else {
      return
    }
    do {
      try handle.write(contentsOf: data)
    } catch {
      // Standard stream writes cannot recover if the stream is closed.
    }
  }
}
