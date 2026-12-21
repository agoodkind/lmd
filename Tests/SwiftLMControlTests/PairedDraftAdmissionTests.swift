//
//  PairedDraftAdmissionTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

@testable import SwiftLMControl

final class PairedDraftAdmissionTests: XCTestCase {
  func testDiskCacheAcceptsNativeQwen2PairAndRejectsOtherDrafts() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let target = try checkpoint("target", in: directory)
    let draft = try checkpoint("draft", in: directory)
    let quota = 4
    let options = ChatLoadOptions(
      draftModel: draft.id, speculation: .standard, promptCacheDiskMB: quota)
    let request = ModelLoadRequest(model: target.id, chat: options)
    let accepted = try resolved(request, target: target, draft: draft)
    expect(accepted.chat?.promptCacheDiskMB) == quota
    expect(accepted.chat?.draftModel) == draft.path

    let contextLimit = 512
    let capped = ModelLoadRequest(model: target.id, contextLength: contextLimit, chat: options)
    expect(try self.resolved(capped, target: target, draft: draft)).to(throwError())

    let configuration = URL(fileURLWithPath: draft.path).appending(component: "config.json")
    try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: configuration)
    expect(try self.resolved(request, target: target, draft: draft)).to(throwError())
  }

  func testDiskCachePinsProposalWidthForStoredQwen2Pairs() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let target = try checkpoint("target", in: directory)
    let draft = try checkpoint("draft", in: directory)
    let quota = 4
    func options(
      _ format: ChatLoadOptions.KVFormat, quota: Int? = nil
    ) -> ChatLoadOptions {
      ChatLoadOptions(
        draftModel: draft.id, speculation: .standard, kvFormat: format, promptCacheDiskMB: quota)
    }
    let request = ModelLoadRequest(model: target.id, chat: options(.bf16, quota: quota))
    let result = try resolved(request, target: target, draft: draft)
    let chat = try XCTUnwrap(result.chat)
    expect(chat.kvFormat) == .bf16
    let arguments = chat.swiftLMArguments(for: target.path)
    let flag = try XCTUnwrap(arguments.firstIndex(of: "--num-draft-tokens"))
    expect(Array(arguments.dropFirst(flag).prefix(2))) == ["--num-draft-tokens", "4"]

    let noDisk = ModelLoadRequest(model: target.id, chat: options(.bf16))
    expect(try self.resolved(noDisk, target: target, draft: draft)).to(throwError())
    let int8 = ModelLoadRequest(model: target.id, chat: options(.int8, quota: quota))
    let stored = try resolved(int8, target: target, draft: draft)
    let flags = try XCTUnwrap(stored.chat).swiftLMArguments(for: target.path)
    expect(flags).to(contain("--int8-kv"))
    let width = try XCTUnwrap(flags.firstIndex(of: "--num-draft-tokens"))
    expect(Array(flags.dropFirst(width).prefix(2))) == ["--num-draft-tokens", "4"]
    let packed = ModelLoadRequest(model: target.id, chat: options(.nvfp4, quota: quota))
    expect(try self.resolved(packed, target: target, draft: draft)).to(throwError())
    let configuration = URL(fileURLWithPath: draft.path).appending(component: "config.json")
    try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: configuration)
    expect(try self.resolved(request, target: target, draft: draft)).to(throwError())
  }

  private func checkpoint(_ id: String, in root: URL) throws -> ModelDescriptor {
    let directory = root.appending(component: id)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let metadata = Data(#"{"model_type":"qwen2"}"#.utf8)
    try metadata.write(to: directory.appending(component: "config.json"))
    return ModelDescriptor(
      id: id, displayName: id, path: directory.path, sizeBytes: Int64(metadata.count))
  }

  private func resolved(
    _ request: ModelLoadRequest, target: ModelDescriptor, draft: ModelDescriptor
  ) throws -> ModelLoadConfig {
    try request.resolvedConfig(
      for: target,
      maxParallel: 1,
      resolve: { $0 == draft.id ? draft : nil },
      sameTokenizer: { _, _ in true })
  }
}
