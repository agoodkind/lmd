//
//  main.swift
//  swiftlmui
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//
//  Phase 3 unified TUI. Hosts a TabRouter with monitor and library tabs.
//  Reads sensor state from memory.jsonl (populated by swiftmon) and
//  broker state from XPC and ModelRouter snapshots.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime
import SwiftLMTUI

private let log = AppLogger.logger(category: "TUIHost")

// MARK: - Configuration

private func sayErr(_ s: String) {
  FileHandle.standardError.write((s + "\n").data(using: .utf8) ?? Data())
}

let broker: BrokerClient = {
  do {
    return try BrokerClient()
  } catch {
    log.error("tui.broker_unavailable err=\(String(describing: error), privacy: .public)")
    sayErr("lmd-tui: broker unavailable, install deploy/io.goodkind.lmd.serve.plist.example")
    sayErr("    underlying error: \(error)")
    exit(7)
  }
}()

let memoryPath = "/Users/agoodkind/Sites/lm-review-stress-test/configs-battery/memory.jsonl"

// MARK: - Snapshot readers

/// Parse the latest memory.jsonl row into a MonitorSnapshot.
func latestMonitorSnapshot() -> MonitorSnapshot {
  guard let fh = FileHandle(forReadingAtPath: memoryPath) else { return .empty }
  defer { try? fh.close() }
  let size = (try? fh.seekToEnd()) ?? 0
  let tail: UInt64 = min(size, 8_192)
  try? fh.seek(toOffset: size - tail)
  let data = fh.readDataToEndOfFile()
  guard let text = String(data: data, encoding: .utf8) else { return .empty }
  let lines = text.split(separator: "\n").map(String.init)
  for line in lines.reversed() where !line.isEmpty {
    guard let jsonData = line.data(using: .utf8),
      let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any]
    else { continue }
    return MonitorSnapshot.from(json: obj)
  }
  return .empty
}

/// Build LibraryTab entries by unioning the on-disk catalog with the
/// broker's `/loaded` snapshot.
func latestLibraryEntries() -> [LibraryEntry] {
  let catalog = ModelCatalog(roots: ModelCatalog.defaultRoots)
  let disk = catalog.allModels().filter { $0.sizeBytes > 0 }
  let loadedByID: [String: LoadedSnapshot.LoadedModel] = {
    let result = runBlocking { try await broker.loaded() }
    switch result {
    case .success(let snap):
      var next: [String: LoadedSnapshot.LoadedModel] = [:]
      for model in snap.models {
        next[model.modelID] = model
      }
      return next
    case .failure(let err):
      log.error("library.loaded_failed err=\(String(describing: err), privacy: .public)")
      return [:]
    }
  }()

  return disk.map { desc in
    let loaded = loadedByID[desc.id]
    var entry = LibraryEntry(
      id: desc.id,
      displayName: desc.displayName,
      slug: desc.slug ?? "-",
      sizeGB: Double(desc.sizeBytes) / 1_073_741_824,
      isLoaded: loaded != nil,
      inFlightRequests: loaded?.inFlightRequests ?? 0
    )
    if let loaded, let config = loaded.loadConfig, desc.kind == .chat {
      entry.chat = chatDetails(config, loaded: loaded, catalog: disk)
    }
    return entry
  }
}

private func chatDetails(
  _ config: ModelLoadConfig, loaded: LoadedSnapshot.LoadedModel, catalog: [ModelDescriptor]
) -> LibraryEntry.ChatDetails? {
  let options = config.chat
  guard
    loaded.memory != nil || config.memoryEstimate != nil || config.contextLength != nil
      || (options != nil && options != ChatLoadOptions())
  else {
    return nil
  }
  let estimate = config.memoryEstimate
  var details = LibraryEntry.ChatDetails(
    estimatedBytes: estimate?.totalBytes, isLowerBound: estimate?.isLowerBound == true)
  details.activeBytes = loaded.memory?.gpuActiveBytes
  details.cacheBytes = loaded.memory?.gpuCacheBytes
  details.loadPeakBytes = loaded.memory?.allocator?.loadPeakBytes
  details.peakBytes = loaded.memory?.allocator?.peakBytes
  details.parallel = options?.parallel ?? estimate?.parallel
  details.prefillSize = options?.prefillSize
  details.prefillBackend = options?.prefillBackend?.rawValue
  details.contextLength = config.contextLength
  details.promptCacheDiskMB = options?.promptCacheDiskMB
  details.promptCacheEntries = options?.promptCacheEntries
  details.memoryLimitMB = options?.memoryLimitMB
  details.kvBits = options?.kvBits?.rawValue ?? estimate?.kvBits
  if options?.speculation == .mtp {
    details.speculation = "MTP"
  }
  if let path = options?.draftModel {
    let draft = catalog.first { $0.path == path }
    details.draftModel = draft?.displayName ?? URL(fileURLWithPath: path).lastPathComponent
    if options?.speculation == .dflash {
      details.speculation = "DFlash"
    } else {
      details.speculation = options?.speculation == .dflash2 ? "DFlash2" : "standard"
    }
  }
  return details
}

// MARK: - Boot

/// Fetch the merged broker metrics snapshot over XPC (no HTTP port). Returns the
/// raw JSON the `perf` tab decodes, or nil when the broker is unreachable.
func latestMetricsData() -> Data? {
  let result = runBlocking { try await broker.metrics() }
  switch result {
  case .success(let data):
    return data
  case .failure(let err):
    log.error("tui.metrics_failed err=\(String(describing: err), privacy: .public)")
    return nil
  }
}

// Use explicit KeyParser + MouseParser inputs; tests never see raw stdin.
let monitor = MonitorTab()
let library = LibraryTab()
let bench = BenchTab()
let events = EventsTab()
let perf = MetricsTab()
let router = TabRouter(tabs: [monitor, library, bench, events, perf])

private let shutdown = AsyncStream<Void>.makeStream()
let sigInt = DispatchSource.makeSignalSource(signal: SIGINT)
let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM)

// Global state shared between render and input threads.
let stateLock = NSLock()

func appendEvent(_ event: BrokerEvent) {
  let message = event.message.isEmpty ? event.kind.rawValue : event.message
  stateLock.lock()
  events.append(
    EventEntry(
      kind: event.kind.rawValue,
      model: event.model ?? "-",
      message: message,
      timestamp: event.ts
    ))
  stateLock.unlock()
  renderFrame()
}

// Raw terminal mode: disable echo and canonical line buffering so individual
// keystrokes are delivered immediately and not echoed back to the screen.
var origTermios = termios()
var rawTermios = termios()

func restoreTerminalMode() {
  tcsetattr(0, TCSANOW, &origTermios)
}

// Non-blocking stdin for the input loop.
let tcFlags = fcntl(0, F_GETFL, 0)

// MARK: - Render

final class TerminalBuffer: ScreenBuffer {
  var rows: Int
  var cols: Int
  private(set) var rowsPainted: [Int: String] = [:]
  init(rows: Int, cols: Int) {
    self.rows = rows
    self.cols = cols
  }
  func put(row: Int, _ text: String) { rowsPainted[row] = text }
  func reset() { rowsPainted.removeAll(keepingCapacity: true) }
}

var previousFrame: [Int: String] = [:]

func renderFrame() {
  let (rows, cols) = Screen.currentSize()
  let buffer = TerminalBuffer(rows: rows, cols: cols)

  // Top bar: full-width background with tab labels.
  let barBg = Theme.barBg
  let barFg = Theme.barFg
  let barAccent = Theme.barAccent
  let title = " \(barAccent)▌ lmd \(barFg)  "
  let tabBar = router.tabBar(
    active: barAccent, dim: Theme.barDim, reset: Ansi.reset + barBg + barFg)
  let topFill = max(0, cols - VisibleText.width(title) - VisibleText.width(tabBar) - 1)
  let topBar = barBg + title + tabBar + String(repeating: " ", count: topFill) + Ansi.reset
  buffer.put(row: 1, topBar)

  // Content area rows 3..<rows
  router.render(into: buffer, contentRows: 3...(rows - 1))

  // Bottom bar. The "1-N" hint mirrors the actual tab count so the
  // user never sees digits that do nothing. Also drop typographic
  // dashes in favor of ASCII slashes and dots for copy-paste safety
  // and to stay out of the `remove-emdashes` audit lane.
  let footBg = Theme.footBg
  let footFg = Theme.footFg
  let tabCount = router.tabs.count
  let keys =
    " \(footBg)\(footFg)tab/1-\(tabCount) switch . j/k move . l load . u unload . q quit \(Ansi.reset)"
  let bottomFill = max(0, cols - VisibleText.width(keys))
  let bottomBar = keys + footBg + String(repeating: " ", count: bottomFill) + Ansi.reset
  buffer.put(row: rows, bottomBar)

  // Flush: only write rows that changed.
  var written: Set<Int> = []
  var out = ""
  for (row, text) in buffer.rowsPainted {
    written.insert(row)
    if previousFrame[row] == text {
      continue
    }
    previousFrame[row] = text
    out += Ansi.move(row, 1) + Ansi.clearLine + text
  }
  // Clear rows that were painted last frame but not this one.
  for (row, _) in previousFrame where !written.contains(row) {
    out += Ansi.move(row, 1) + Ansi.clearLine
    previousFrame.removeValue(forKey: row)
  }

  if !out.isEmpty {
    Screen.write(out)
  }
}

// MARK: - Background refresher

let refreshQueue = DispatchQueue(label: "swiftlmui.refresh", qos: .utility)

// MARK: - Input loop

let inputQueue = DispatchQueue(label: "swiftlmui.input", qos: .userInteractive)

func handleAction(_ action: TabAction) {
  switch action {
  case .quit:
    shutdown.continuation.finish()
  case .command(let name, let payload):
    switch name {
    case "preload":
      if let m = payload["model"] {
        Task.detached {
          do {
            _ = try await broker.preload(model: m)
          } catch {
            log.error(
              "tui.preload_failed model=\(m, privacy: .public) err=\(String(describing: error), privacy: .public)"
            )
          }
        }
      }
    case "unload":
      if let m = payload["model"] {
        Task.detached {
          do {
            _ = try await broker.unload(model: m)
          } catch {
            log.error(
              "tui.unload_failed model=\(m, privacy: .public) err=\(String(describing: error), privacy: .public)"
            )
          }
        }
      }
    default:
      break
    }
  case .switchTo, .none:
    break
  }
}

private func editSearch(_ library: LibraryTab, byte: UInt8) -> Bool {
  switch byte {
  case UInt8(ascii: "\u{1B}"):
    library.cancelSearch()
  case UInt8(ascii: "\r"), UInt8(ascii: "\n"):
    library.commitSearch()
  case UInt8(ascii: "\u{7F}"), UInt8(ascii: "\u{08}"):
    library.backspaceSearch()
  case UInt8(ascii: " ")...UInt8(ascii: "~"):
    library.appendSearchChar(Character(UnicodeScalar(byte)))
  default:
    return false
  }
  return true
}

private func routeInput(_ bytes: [UInt8]) -> TabAction {
  stateLock.lock()
  defer { stateLock.unlock() }
  if bytes.count == 1, let byte = bytes.first {
    let activeLibrary = router.activeTab as? LibraryTab
    let index: Int
    if byte == UInt8(ascii: "\t") {
      index = (router.activeIndex + 1) % router.tabs.count
    } else if let activeLibrary, activeLibrary.searchActive, editSearch(activeLibrary, byte: byte) {
      return .none
    } else if (UInt8(ascii: "1")...UInt8(ascii: "9")).contains(byte) {
      index = min(Int(byte - UInt8(ascii: "1")), router.tabs.count - 1)
    } else {
      let character = Character(UnicodeScalar(byte))
      if let activeLibrary, "luds/p".contains(character) {
        return activeLibrary.handleChar(character)
      }
      return router.handle(.key(KeyParser.parse(bytes, start: 0, length: bytes.count)))
    }
    router.setActive(index: index)
    previousFrame.removeAll()
    Screen.clearViewport()
    return .none
  }
  let mouseMinimum = 6
  if bytes.count >= mouseMinimum, bytes.first == UInt8(ascii: "\u{1B}"),
    let event = MouseParser.parse(bytes, start: 0, length: bytes.count)
  {
    let wheel = event.isWheelUp || event.isWheelDown
    return router.handle(wheel ? .mouseWheel(event) : .mouseClick(event))
  }
  return router.handle(.key(KeyParser.parse(bytes, start: 0, length: bytes.count)))
}

// MARK: - LMDTUIHost

public enum LMDTUIHost {
  private static func setupTerminal() {
    Screen.installRestoreOnExit()
    Screen.enter(enableMouse: true)

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    signal(SIGPIPE, SIG_IGN)
    sigInt.setEventHandler { shutdown.continuation.finish() }
    sigTerm.setEventHandler { shutdown.continuation.finish() }
    sigInt.resume()
    sigTerm.resume()

    tcgetattr(0, &origTermios)
    rawTermios = origTermios
    rawTermios.c_lflag &= ~(UInt(ICANON) | UInt(ECHO))
    tcsetattr(0, TCSANOW, &rawTermios)
    atexit(restoreTerminalMode)
    _ = fcntl(0, F_SETFL, tcFlags | O_NONBLOCK)
  }

  public static func run() async -> Never {
    AppLogger.bootstrap(subsystem: "io.goodkind.lmd")
    log.info("tui.starting pid=\(getpid(), privacy: .public)")

    setupTerminal()

    monitor.snapshot = latestMonitorSnapshot()
    library.entries = latestLibraryEntries()
    if let metricsData = latestMetricsData() {
      perf.update(from: metricsData)
    } else {
      perf.markUnavailable()
    }
    Screen.clearViewport()
    renderFrame()

    let eventsStream = broker.events()
    Task.detached {
      do {
        for try await event in eventsStream {
          appendEvent(event)
        }
      } catch {
        log.error("tui.events_stream_failed err=\(String(describing: error), privacy: .public)")
      }
    }

    refreshQueue.async {
      while true {
        Thread.sleep(forTimeInterval: 2.0)
        let snap = latestMonitorSnapshot()
        let entries = latestLibraryEntries()
        let metricsData = latestMetricsData()
        stateLock.lock()
        monitor.snapshot = snap
        library.entries = entries
        if let metricsData {
          perf.update(from: metricsData)
        } else {
          perf.markUnavailable()
        }
        stateLock.unlock()
        renderFrame()
      }
    }

    inputQueue.async {
      var buf = [UInt8](repeating: 0, count: 32)
      while true {
        let n = read(0, &buf, 32)
        if n <= 0 {
          Thread.sleep(forTimeInterval: 0.05)
          continue
        }

        handleAction(routeInput(Array(buf.prefix(n))))
        renderFrame()
      }
    }

    // ArgumentParser can start the async command on a background thread.
    var iterator = shutdown.stream.makeAsyncIterator()
    _ = await iterator.next()
    broker.close()
    exit(0)
  }
}
