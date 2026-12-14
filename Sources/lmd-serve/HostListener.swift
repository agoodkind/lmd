//
//  HostListener.swift
//  lmd-serve
//
//  The broker's second XPC listener, on io.goodkind.lmd.host. Model host
//  children dial in here; the first frame is hello, whose token binds the
//  session to the XPCModelServer the router spawned. Distinct from the control
//  listener (io.goodkind.lmd.control), which serves the CLI and TUI.
//

import AppLogger
import Foundation
import LMDServeSupport
import SwiftLMHostProtocol
import XPC

/// Mach service the model-host children dial in on. `LMD_HOST_SERVICE` overrides
/// it (default `io.goodkind.lmd.host`) so an isolated test LaunchAgent registers
/// a distinct service and never collides with the production daemon. The same
/// value is forwarded to children as `--host-service`, so the listener and the
/// spawned children always agree.
let brokerHostServiceName =
  ProcessInfo.processInfo.environment["LMD_HOST_SERVICE"] ?? "io.goodkind.lmd.host"

/// The launchd LaunchAgent label this broker expects as its process identity.
/// launchd sets `XPC_SERVICE_NAME` to the plist `Label`; both XPC listeners
/// refuse to start unless it matches, since `XPCListener(service:)` traps when
/// the Mach service is not bootstrapped by launchd. `LMD_LAUNCHD_LABEL` overrides
/// the expected label (default `io.goodkind.lmd.serve`) so an isolated test agent
/// labeled `io.goodkind.lmd.serve.test` passes the same guard.
let brokerLaunchdLabel =
  ProcessInfo.processInfo.environment["LMD_LAUNCHD_LABEL"] ?? "io.goodkind.lmd.serve"

private let log = AppLogger.logger(category: "HostListener")

@discardableResult
func startHostListener(pending: PendingSpawns<XPCModelServer>) throws -> XPCListener {
  let env = ProcessInfo.processInfo.environment
  guard env["XPC_SERVICE_NAME"] == brokerLaunchdLabel else {
    throw XPCListenerSkippedError(
      reason: "XPC_SERVICE_NAME=\(env["XPC_SERVICE_NAME"] ?? "<unset>")")
  }
  let listener = try XPCListener(
    service: brokerHostServiceName
  ) { request in
    // Install the session before activation. XPC processes each session's frames in order.
    final class Binder: @unchecked Sendable {
      var session: XPCSession?
      weak var server: XPCModelServer?
    }
    let binder = Binder()
    let (decision, session) = request.accept(
      incomingMessageHandler: { (frame: BackendFrame) -> (any Encodable)? in
        if case .hello(let token) = frame {
          guard let session = binder.session else { return nil }
          binder.session = nil
          guard let server = pending.claim(token: token), server.bind(session: session) else {
            log.error("host.hello_unmatched token_present=\(!token.isEmpty, privacy: .public)")
            session.cancel(reason: "Unknown or canceled model host")
            return nil
          }
          binder.server = server
          log.notice("host.bound model=\(server.modelID, privacy: .public)")
        } else {
          binder.server?.deliver(frame)
        }
        return nil
      },
      cancellationHandler: { reason in
        binder.session = nil
        log.notice("host.session_canceled reason=\(String(describing: reason), privacy: .public)")
      }
    )
    binder.session = session
    do {
      try session.activate()
    } catch {
      binder.session = nil
      log.error("host.session_activation_failed")
    }
    return decision
  }
  log.notice("host.listener_started service=\(brokerHostServiceName, privacy: .public)")
  return listener
}
