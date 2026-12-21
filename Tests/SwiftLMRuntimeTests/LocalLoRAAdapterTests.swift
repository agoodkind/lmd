//
//  LocalLoRAAdapterTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class LocalLoRAAdapterTests: XCTestCase {
  private func adapterTarget(in folder: URL) throws -> ModelDescriptor {
    let target = folder.appendingPathComponent("target")
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false)
    let config = Data(
      """
      {"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":1,"vocab_size":128,"intermediate_size":128,"dtype":"float16"}
      """.utf8)
    try config.write(to: target.appendingPathComponent("config.json"))
    let header = Data(
      """
      {
        "model.layers.0.self_attn.v_proj.weight":{
          "dtype":"F16","shape":[32,64],"data_offsets":[0,4096]}
      }
      """.utf8)
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: 4_096))
    try file.write(to: target.appendingPathComponent("model.safetensors"))
    return ModelDescriptor(id: "tiny", displayName: "tiny", path: target.path, sizeBytes: 4_096)
  }

  func testAdapterRevisionChangesTheServerArgumentsAndMemoryReservation() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let options = ChatLoadOptions(adapter: folder.path)
    let model = try adapterTarget(in: folder)
    let base = try ChatMemoryEstimate.estimate(
      metadata: Data(contentsOf: folder.appendingPathComponent("target/config.json")),
      modelBytes: model.sizeBytes,
      contextLength: 16)
    let settings = Data(#"{"lora_parameters":{"rank":1,"scale":1}}"#.utf8)
    try settings.write(to: folder.appendingPathComponent("adapter_config.json"))
    let header = Data(
      """
      {
        "model.layers.0.self_attn.v_proj.lora_a":{"dtype":"F32","shape":[64,1],"data_offsets":[0,256]},
        "model.layers.0.self_attn.v_proj.lora_b":{"dtype":"F32","shape":[1,32],"data_offsets":[256,384]}
      }
      """.utf8)
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: 384))
    let weights = folder.appendingPathComponent("adapters.safetensors")
    try file.write(to: weights)
    var config = ModelLoadConfig(chat: options, memoryEstimate: base)
    try config.resolveAdapter(for: model)
    let digest = try XCTUnwrap(config.chat?.adapterDigest)
    let arguments = [
      "--adapter", folder.resolvingSymlinksInPath().path, "--adapter-digest", digest,
    ]
    expect(config.chat?.swiftLMArguments(for: model.path)) == arguments
    expect(config.normalized(for: .chat).weightBytes(for: model)) == 4_480
    // Each token adds a rank-one activation and 32 output values in FP32.
    expect(config.reservationBytes(for: model)) == base.totalBytes + 384 + 16 * 33 * 4
    file[file.count - 1] = 1
    try file.write(to: weights)
    var stale = ModelLoadConfig(chat: config.chat)
    expect { try stale.resolveAdapter(for: model) }.to(throwError())
    var fresh = ModelLoadConfig(chat: options)
    try fresh.resolveAdapter(for: model)
    expect(fresh.chat?.adapterDigest) != digest
  }

  func testPEFTAdapterChecksRankAndTargetBeforeAdmission() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let model = try adapterTarget(in: folder)
    let tensorHeader = Data(
      """
      {
        "__metadata__":{"format":"pt"},
        "model.layers.0.self_attn.v_proj.lora_A.default.weight":{
          "dtype":"F32","shape":[1,64],"data_offsets":[0,256]},
        "model.layers.0.self_attn.v_proj.lora_B.default.weight":{
          "dtype":"F32","shape":[32,1],"data_offsets":[256,384]}
      }
      """.utf8)
    var file = withUnsafeBytes(of: UInt64(tensorHeader.count).littleEndian) { Data($0) }
    file.append(tensorHeader)
    file.append(Data(count: 384))
    try file.write(to: folder.appendingPathComponent("adapter_model.safetensors"))

    func resolve(rank: Int, projection: String) throws -> ModelLoadConfig {
      let settings = Data(
        """
        {"peft_type":"LORA","r":\(rank),"lora_alpha":2,"target_modules":["\(projection)"]}
        """.utf8)
      try settings.write(to: folder.appendingPathComponent("adapter_config.json"))
      var config = ModelLoadConfig(chat: ChatLoadOptions(adapter: folder.path))
      try config.resolveAdapter(for: model)
      return config
    }

    let config = try resolve(rank: 1, projection: "v_proj")
    expect(config.normalized(for: .chat).weightBytes(for: model)) == 4_480
    expect(try resolve(rank: 2, projection: "v_proj")).to(throwError())
    expect(try resolve(rank: 1, projection: "q_proj")).to(throwError())
  }
}
