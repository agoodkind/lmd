//
//  CoreMLProgram.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "CoreMLProgram")

// Encode the public MIL, Model and FeatureTypes protobuf fields used by the prefill graph.
// https://github.com/apple/coremltools/tree/main/mlmodel/format
private enum Wire {
  private static let continuation: UInt64 = 0x80
  private static let payloadMask: UInt64 = 0x7F
  private static let payloadBits = 7
  private static let tagBits = 3
  private static let lengthDelimited = 2
  static let entryValue = 2

  static func varint(_ number: UInt64) -> Data {
    var value = number
    var bytes = Data()
    while value >= continuation {
      bytes.append(UInt8((value & payloadMask) | continuation))
      value >>= payloadBits
    }
    bytes.append(UInt8(value))
    return bytes
  }

  static func number(_ field: Int, _ value: Int) -> Data {
    varint(UInt64(field << tagBits)) + varint(UInt64(value))
  }

  static func message(_ field: Int, _ value: Data) -> Data {
    varint(UInt64((field << tagBits) | lengthDelimited)) + varint(UInt64(value.count)) + value
  }

  static func string(_ field: Int, _ value: String) -> Data {
    message(field, Data(value.utf8))
  }

  static func entry(_ field: Int, _ key: String, _ value: Data) -> Data {
    message(field, string(1, key) + message(entryValue, value))
  }
}

// MARK: - CoreMLProgram

final class CoreMLProgram {
  private enum Field {
    static let rank = 2
    static let dimension = 3
    static let valueType = 2
    static let arrayDataType = 2
    static let featureType = 3
    static let multiArray = 5
    static let immediateValue = 3
    static let blobFileValue = 5
    static let blobOffset = 2
    static let integers = 2
    static let booleans = 3
    static let strings = 4
    static let bytes = 7
    static let inputs = 2
    static let outputs = 3
    static let attributes = 5
    static let operations = 3
    static let modelOutput = 10
    static let blockOutput = 2
    static let metadata = 100
    static let creatorDefined = 100
    static let opset = 2
    static let blockSpecializations = 3
    static let functions = 2
    static let modelDescription = 2
    static let mlProgram = 502
  }

  private enum Blob {
    static let headerBytes = 64
    static let alignmentMask = UInt64(headerBytes - 1)
    static let fp16Tag: UInt64 = 0x1_DEAD_BEEF
    static let version: UInt32 = 2
  }

  private static let specificationVersion = 7
  private static let int32Array = 131_104
  private static let float16Array = 65_552

  enum Kind: Int {
    case bool = 1
    case string = 2
    case half = 10
    case float = 11
    case int = 23
  }

  struct Tensor {
    let name: String
    let shape: [Int]
    let kind: Kind

    var type: Data {
      var tensor = Wire.number(1, kind.rawValue) + Wire.number(Field.rank, shape.count)
      for size in shape {
        tensor += Wire.message(Field.dimension, Wire.message(1, Wire.number(1, size)))
      }
      return Wire.message(1, tensor)
    }

    var named: Data { Wire.string(1, name) + Wire.message(Field.valueType, type) }

    var feature: Data {
      var array = Data()
      for size in shape { array += Wire.number(1, size) }
      array += Wire.number(
        Field.arrayDataType, kind == .int ? CoreMLProgram.int32Array : CoreMLProgram.float16Array)
      return Wire.string(1, name)
        + Wire.message(Field.featureType, Wire.message(Field.multiArray, array))
    }
  }

  private struct Manifest: Encodable {
    let fileFormatVersion = "1.0.0"
    let rootModelIdentifier: String
    let itemInfoEntries: [String: [String: String]]
  }

  private let directory: URL
  private let weights: FileHandle
  private var blobCount: UInt32 = 0
  private var serial = 0
  private var operations = Data()
  private var inputs: [Tensor] = []
  private var outputs: [Tensor] = []

  init(package: URL) throws {
    directory = package.appendingPathComponent("Data/com.apple.CoreML")
    let bundle = directory.appendingPathComponent("weights")
    try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
    let file = bundle.appendingPathComponent("weight.bin")
    try Data(count: Blob.headerBytes).write(to: file, options: .withoutOverwriting)
    weights = try FileHandle(forWritingTo: file)
    try weights.seek(toOffset: UInt64(Blob.headerBytes))
    let root = UUID().uuidString
    let entries = [
      root: [
        "name": "model.mlmodel", "author": "com.apple.CoreML",
        "path": "com.apple.CoreML/model.mlmodel", "description": "Core ML model",
      ],
      UUID().uuidString: [
        "name": "weights", "author": "com.apple.CoreML",
        "path": "com.apple.CoreML/weights", "description": "Core ML weights",
      ],
    ]
    let manifest = Manifest(rootModelIdentifier: root, itemInfoEntries: entries)
    try JSONEncoder().encode(manifest)
      .write(to: package.appendingPathComponent("Manifest.json"))
  }

  func input(_ name: String, _ shape: [Int], kind: Kind = .int) -> Tensor {
    let result = Tensor(name: name, shape: shape, kind: kind)
    inputs.append(result)
    return result
  }

  func output(_ value: Tensor, as name: String) {
    let result = Tensor(name: name, shape: value.shape, kind: .half)
    append("identity", ["x": [value]], [result])
    outputs.append(result)
  }

  private func nextName() -> String {
    serial += 1
    return "v\(serial)"
  }

  private static func literal(_ kind: Kind, _ shape: [Int], _ field: Int, _ data: Data) -> Data {
    let type = Tensor(name: "", shape: shape, kind: kind).type
    let payload = Wire.message(field, data)
    return Wire.message(Field.valueType, type)
      + Wire.message(Field.immediateValue, Wire.message(1, payload))
  }

  private static func string(_ value: String) -> Data {
    literal(.string, [], Field.strings, Wire.string(1, value))
  }

  private func constant(_ kind: Kind, _ shape: [Int], _ data: Data) -> Tensor {
    let value = Tensor(name: nextName(), shape: shape, kind: kind)
    append("const", [:], [value], value: data)
    return value
  }

  func number(_ value: Int) -> Tensor {
    constant(.int, [], Self.literal(.int, [], Field.integers, Wire.number(1, value)))
  }

  func vector(_ values: [Int]) -> Tensor {
    let content = values.reduce(Data()) { $0 + Wire.number(1, $1) }
    return constant(
      .int, [values.count], Self.literal(.int, [values.count], Field.integers, content))
  }

  func boolean(_ value: Bool) -> Tensor {
    constant(.bool, [], Self.literal(.bool, [], Field.booleans, Wire.number(1, value ? 1 : 0)))
  }

  func scalar(_ value: Float, kind: Kind = .half) -> Tensor {
    if kind == .float {
      let bytes = withUnsafeBytes(of: value) { Data($0) }
      return constant(.float, [], Self.literal(.float, [], 1, Wire.message(1, bytes)))
    }
    let bytes = withUnsafeBytes(of: Float16(value)) { Data($0) }
    return constant(.half, [], Self.literal(.half, [], Field.bytes, Wire.message(1, bytes)))
  }

  func cast(_ x: Tensor, to kind: Kind) -> Tensor {
    let dtype = constant(.string, [], Self.string(kind == .half ? "fp16" : "fp32"))
    return op("cast", ["x": x, "dtype": dtype], x.shape, kind: kind)
  }

  // MIL aligns the file header and each tensor header to 64 bytes.
  func weight(_ shape: [Int], _ data: Data) throws -> Tensor {
    var byteCount = MemoryLayout<Float16>.stride
    for dimension in shape {
      let (size, overflow) = byteCount.multipliedReportingOverflow(by: dimension)
      guard dimension > 0, !overflow else {
        throw CoreMLPrefill.Failure("Check the dimensions of the FP16 weight.")
      }
      byteCount = size
    }
    guard byteCount == data.count else {
      throw CoreMLPrefill.Failure("The FP16 weight size does not match \(shape).")
    }
    let offset = try weights.offset()
    let aligned = (offset + Blob.alignmentMask) & ~Blob.alignmentMask
    try weights.seek(toOffset: aligned)
    let header: [UInt64] = [
      Blob.fp16Tag, UInt64(data.count), aligned + UInt64(Blob.headerBytes), 0, 0, 0, 0, 0,
    ]
    try weights.write(contentsOf: header.withUnsafeBytes { Data($0) })
    try weights.write(contentsOf: data)
    blobCount += 1
    let blob =
      Wire.string(1, "@model_path/weights/weight.bin") + Wire.number(Field.blobOffset, Int(aligned))
    let type = Tensor(name: "", shape: shape, kind: .half).type
    return constant(
      .half, shape, Wire.message(Field.valueType, type) + Wire.message(Field.blobFileValue, blob))
  }

  func op(_ name: String, _ arguments: [String: Tensor], _ shape: [Int], kind: Kind = .half)
    -> Tensor
  {
    let result = Tensor(name: nextName(), shape: shape, kind: kind)
    append(name, arguments.mapValues { [$0] }, [result])
    return result
  }

  func halves(_ value: Tensor) -> (Tensor, Tensor) {
    var shape = value.shape
    let axis = shape.count - 1
    let splitCount = 2
    shape[axis] /= splitCount
    let left = Tensor(name: nextName(), shape: shape, kind: value.kind)
    let right = Tensor(name: nextName(), shape: shape, kind: value.kind)
    append(
      "split",
      ["x": [value], "axis": [number(axis)], "num_splits": [number(splitCount)]],
      [left, right])
    return (left, right)
  }

  func join(_ left: Tensor, _ right: Tensor, shape: [Int]) -> Tensor {
    join([left, right], axis: shape.count - 1, shape: shape)
  }

  func join(_ values: [Tensor], axis: Int, shape: [Int]) -> Tensor {
    let result = Tensor(name: nextName(), shape: shape, kind: values[0].kind)
    append(
      "concat",
      [
        "values": values, "axis": [number(axis)],
        "interleave": [boolean(false)],
      ], [result])
    return result
  }

  private func append(
    _ type: String, _ inputs: [String: [Tensor]], _ results: [Tensor], value: Data? = nil
  ) {
    var op = Wire.string(1, type)
    for (key, bindings) in inputs.sorted(by: { $0.key < $1.key }) {
      let args = bindings.reduce(Data()) { $0 + Wire.message(1, Wire.string(1, $1.name)) }
      op += Wire.entry(Field.inputs, key, args)
    }
    for result in results { op += Wire.message(Field.outputs, result.named) }
    op += Wire.entry(Field.attributes, "name", Self.string(results[0].name))
    if let value { op += Wire.entry(Field.attributes, "val", value) }
    operations += Wire.message(Field.operations, op)
  }

  func finish(signature: String) throws {
    try weights.seek(toOffset: 0)
    let header: [UInt32] = [blobCount, Blob.version]
    try weights.write(contentsOf: header.withUnsafeBytes { Data($0) })
    try weights.close()
    let model = modelData(signature: signature)
    try model.write(to: directory.appendingPathComponent("model.mlmodel"))
    log.info(
      "coreml.model_written blobs=\(self.blobCount, privacy: .public) bytes=\(model.count, privacy: .public)"
    )
  }

  private func modelData(signature: String) -> Data {
    var description = Data()
    var function = Data()
    var block = Data()
    for input in inputs {
      description += Wire.message(1, input.feature)
      function += Wire.message(1, input.named)
    }
    for output in outputs {
      description += Wire.message(Field.modelOutput, output.feature)
      block += Wire.string(Field.blockOutput, output.name)
    }
    let metadata =
      Wire.string(1, CoreMLPrefill.signatureKey) + Wire.string(Wire.entryValue, signature)
    description += Wire.message(Field.metadata, Wire.message(Field.creatorDefined, metadata))
    function +=
      Wire.string(Field.opset, "CoreML6")
      + Wire.entry(Field.blockSpecializations, "CoreML6", block + operations)
    let program = Wire.number(1, 1) + Wire.entry(Field.functions, "main", function)
    var model =
      Wire.number(1, Self.specificationVersion) + Wire.message(Field.modelDescription, description)
    model += Wire.message(Field.mlProgram, program)
    return model
  }
}
