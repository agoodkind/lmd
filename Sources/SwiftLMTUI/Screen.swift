//
//  Screen.swift
//  SwiftLMTUI
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "Screen")

// MARK: - Screen lifecycle

/// Terminal-side setup and teardown helpers.
///
/// The TUI runs in an alternate screen buffer with the cursor hidden,
/// line wrapping disabled, and SGR mouse reporting enabled. ``Screen``
/// packages those one-time side effects so callers never type the
/// escapes by hand.
public enum Screen {
  // MARK: - Enter / leave alternate screen

  /// Switch into the alternate screen buffer, hide the cursor, disable
  /// wrap, enable SGR mouse reporting, and clear the viewport.
  public static func enter(enableMouse: Bool = true) {
    var seq = Ansi.altOn + Ansi.hideCursor + Ansi.wrapOff
    if enableMouse {
      seq += Ansi.mouseOn
    }
    seq += "\u{001B}[2J" + Ansi.home
    write(seq)
  }

  /// Restore everything ``enter`` changed.
  public static func leave() {
    let seq = Ansi.mouseOff + Ansi.showCursor + Ansi.wrapOn + Ansi.altOff + Ansi.reset
    write(seq)
  }

  /// Install `leave()` as an `atexit` handler so the terminal is
  /// restored on any exit path including crashes and signals.
  public static func installRestoreOnExit() {
    atexit {
      Screen.leave()
    }
  }

  // MARK: - Size

  /// Terminal size as (rows, columns).
  public static func currentSize(fallback: (rows: Int, cols: Int) = (rows: 40, cols: 120)) -> (
    rows: Int, cols: Int
  ) {
    let terminal = Darwin.open("/dev/tty", O_RDONLY | O_NOCTTY | O_CLOEXEC)
    guard terminal >= 0 else {
      // A process without a controlling terminal can still inherit a PTY on standard input.
      return currentSize(fileDescriptor: STDIN_FILENO, fallback: fallback)
    }
    defer { Darwin.close(terminal) }
    return currentSize(fileDescriptor: terminal, fallback: fallback)
  }

  static func currentSize(
    fileDescriptor: Int32, fallback: (rows: Int, cols: Int)
  ) -> (rows: Int, cols: Int) {
    var size = winsize()
    guard Darwin.ioctl(fileDescriptor, UInt(TIOCGWINSZ), &size) == 0,
      size.ws_row > 0, size.ws_col > 0
    else { return fallback }
    return (Int(size.ws_row), Int(size.ws_col))
  }

  // MARK: - Write primitives

  /// Write raw bytes to stdout. Uses POSIX write() so a closed PTY (e.g. VHS
  /// teardown) returns EPIPE silently instead of throwing NSFileHandleOperationException.
  public static func write(_ s: String) {
    guard let data = s.data(using: .utf8) else { return }
    data.withUnsafeBytes { ptr in
      guard var base = ptr.baseAddress else { return }
      var remaining = ptr.count
      while remaining > 0 {
        let n = Darwin.write(STDOUT_FILENO, base, remaining)
        if n <= 0 {
          if errno == EINTR || errno == EAGAIN { continue }
          return
        }
        base = base.advanced(by: n)
        remaining -= n
      }
    }
  }

  /// Clear the entire viewport.
  public static func clearViewport() {
    write("\u{001B}[2J" + Ansi.home)
  }

  /// Write a string anchored at a 1-based `row`. Appends a line clear so
  /// old content in the same row is overwritten.
  public static func writeRow(_ row: Int, _ text: String) {
    write(Ansi.move(row, 1) + text + Ansi.clearLine)
  }

  // MARK: - Resize observation

  /// Install a SIGWINCH handler that calls `onResize` whenever the
  /// terminal window is resized.
  @preconcurrency
  public static func onResize(_ handler: @escaping @Sendable () -> Void) -> DispatchSourceSignal {
    signal(SIGWINCH, SIG_IGN)
    let src = DispatchSource.makeSignalSource(signal: SIGWINCH)
    src.setEventHandler(handler: handler)
    src.resume()
    return src
  }
}
