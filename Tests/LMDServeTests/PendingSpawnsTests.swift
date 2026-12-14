import Nimble
import XCTest

@testable import LMDServeSupport

final class PendingSpawnsTests: XCTestCase {
  private final class Server: Sendable {
    let modelID: String

    init(modelID: String) { self.modelID = modelID }
  }

  func testSameModelIDBindsEachGreetingToItsOwnServer() {
    let registry = PendingSpawns<Server>()
    let first = Server(modelID: "chat")
    let second = Server(modelID: first.modelID)
    registry.register(token: "first", server: first)
    registry.register(token: "second", server: second)
    let replacement = registry.claim(token: "second")
    let delayed = registry.claim(token: "first")
    expect(replacement === second) == true
    expect(delayed === first) == true
    expect(registry.claim(token: "first") == nil) == true
  }

  func testCanceledSpawnCannotClaimTheReplacement() {
    let registry = PendingSpawns<Server>()
    let replacement = Server(modelID: "chat")
    registry.register(token: "old", server: Server(modelID: replacement.modelID))
    registry.drop(token: "old")
    registry.register(token: "new", server: replacement)
    expect(registry.claim(token: "old") == nil) == true
    expect(registry.claim(token: "missing") == nil) == true
    let claimed = registry.claim(token: "new")
    expect(claimed === replacement) == true
  }
}
