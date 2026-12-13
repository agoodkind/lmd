//
//  ClusterDiscovery.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import Network
import SwiftLMMonitor

private let log = AppLogger.logger(category: "ClusterDiscovery")

enum ClusterDiscovery {
  private static let serviceType = "_lmd-peer._tcp"
  private static let budgetKey = "availableBytes"
  private static let updateInterval = 10

  struct Advertise: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
      commandName: "advertise",
      abstract: "Publish this Mac's peer ID and available memory over Bonjour until interrupted.",
      discussion: """
        Anyone on the local network can read these values. The listener rejects all connections.
        Use a peer ID that also identifies this Mac in SSH configuration.
        """
    )

    @Argument(help: "Publish this peer ID.")
    var id: String

    @Option(help: "Subtract these bytes from available memory for the OS and model activations.")
    var reserveBytes: Int64 = 0

    func validate() throws {
      let maximumBytes = 63
      guard !id.isEmpty, id.utf8.count <= maximumBytes, !id.hasPrefix("-"),
        id.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "._-".contains($0)) })
      else { throw ValidationError("Use an SSH host alias of 1 to 63 ASCII characters.") }
      guard reserveBytes >= 0 else { throw ValidationError("Reserve zero or more bytes.") }
    }

    private func service() -> NWListener.Service {
      let available = max(0, AvailableMemory.read().availableBytes - reserveBytes)
      log.debug("cluster.budget_measured bytes=\(available, privacy: .public)")
      let metadata = NWTXTRecord([budgetKey: String(available)])
      var service = NWListener.Service(name: id, type: serviceType, txtRecord: metadata)
      service.noAutoRename = true
      return service
    }

    func run() async throws {
      let listener = try NWListener(using: .tcp)
      let queue = DispatchQueue(label: "io.goodkind.lmd.advertise")
      let updates = DispatchSource.makeTimerSource(queue: queue)
      let status = AsyncThrowingStream<Void, Error>.makeStream()
      listener.newConnectionHandler = { connection in connection.cancel() }
      listener.stateUpdateHandler = { state in
        switch state {
        case .failed(let error), .waiting(let error): status.continuation.finish(throwing: error)
        case .cancelled: status.continuation.finish()
        case .ready: status.continuation.yield()
        default: break
        }
      }
      listener.service = service()
      updates.schedule(
        deadline: .now() + .seconds(updateInterval), repeating: .seconds(updateInterval))
      updates.setEventHandler { listener.service = service() }
      updates.activate()
      listener.start(queue: queue)
      defer {
        updates.cancel()
        listener.cancel()
      }
      for try await _ in status.stream {
        log.notice("cluster.advertising_started")
        let message = "Advertising \(id) over Bonjour. Press Control-C to stop.\n"
        try FileHandle.standardOutput.write(contentsOf: Data(message.utf8))
      }
    }
  }

  struct Peers: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
      commandName: "peers",
      abstract: "List Bonjour announcements with memory budgets and local network interfaces.",
      discussion:
        "Treat announcements as unverified. Only cluster infer --ssh selects a remote host."
    )

    @Option(help: "Browse for this many seconds.")
    var seconds = 3

    private struct Peer: Encodable {
      let id: String
      let availableBytes: Int64
      let interfaces: [String]

      init?(_ result: NWBrowser.Result) {
        guard case .service(let name, _, _, _) = result.endpoint,
          case .bonjour(let metadata) = result.metadata,
          let string = metadata[budgetKey], let budget = Int64(string), budget >= 0
        else { return nil }
        id = name
        availableBytes = budget
        interfaces = result.interfaces.map { "\($0.name) (\($0.type))" }.sorted()
      }
    }

    func run() async throws {
      let maxSeconds = 300
      guard (1...maxSeconds).contains(seconds) else {
        throw ValidationError("Choose 1 to \(maxSeconds) seconds for discovery.")
      }
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("ClusterBrowse", id: signposter.makeSignpostID())
      defer { signposter.endInterval("ClusterBrowse", interval) }
      let browser = NWBrowser(
        for: .bonjourWithTXTRecord(type: serviceType, domain: nil), using: .tcp)
      let queue = DispatchQueue(label: "io.goodkind.lmd.peers")
      let status = AsyncThrowingStream<[Peer], Error>.makeStream(
        bufferingPolicy: .bufferingNewest(1))
      browser.stateUpdateHandler = { state in
        switch state {
        case .failed(let error), .waiting(let error): status.continuation.finish(throwing: error)
        case .ready: log.info("cluster.browse_started")
        default: break
        }
      }
      browser.browseResultsChangedHandler = { results, _ in
        status.continuation.yield(results.compactMap(Peer.init).sorted { $0.id < $1.id })
      }
      browser.start(queue: queue)
      defer { browser.cancel() }
      queue.asyncAfter(deadline: .now() + .seconds(seconds)) { status.continuation.finish() }
      var peers: [Peer] = []
      for try await snapshot in status.stream { peers = snapshot }
      try Task.checkCancellation()
      let data = try JSONEncoder().encode(["peers": peers])
      try FileHandle.standardOutput.write(contentsOf: data + Data("\n".utf8))
    }
  }
}
