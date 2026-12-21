//
//  GGUFReader.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

struct GGUFReader {
  private enum Kind: UInt32 {
    case uint8, int8, uint16, int16, uint32, int32, float32, boolean, string, array, uint64, int64,
      float64
  }

  let bytes: UnsafeRawBufferPointer
  var offset = 0

  mutating func take(_ count: Int) throws -> Int {
    guard count >= 0, count <= bytes.count - offset else {
      throw GGUFError("Truncated data at byte \(offset).")
    }
    defer { offset += count }
    return offset
  }

  mutating func read<T: FixedWidthInteger>(_ type: T.Type) throws -> T {
    let start = try take(MemoryLayout<T>.size)
    return T(littleEndian: bytes.loadUnaligned(fromByteOffset: start, as: type))
  }

  mutating func size() throws -> Int {
    guard let value = Int(exactly: try read(UInt64.self)) else {
      throw GGUFError("The length exceeds the address space.")
    }
    return value
  }

  mutating func string() throws -> String {
    let length = try size()
    let start = try take(length)
    guard let value = String(bytes: bytes[start..<start + length], encoding: .utf8) else {
      throw GGUFError("Invalid UTF-8 at byte \(start).")
    }
    return value
  }

  mutating func value(for key: String) throws -> GGUFHeader.Value {
    let type = try read(UInt32.self)
    guard let kind = Kind(rawValue: type) else { throw GGUFError("Unknown metadata type \(type).") }
    switch kind {
    case .uint8, .boolean: return .integer(Int(try read(UInt8.self)))
    case .int8: return .integer(Int(try read(Int8.self)))
    case .uint16: return .integer(Int(try read(UInt16.self)))
    case .int16: return .integer(Int(try read(Int16.self)))
    case .uint32: return .integer(Int(try read(UInt32.self)))
    case .int32: return .integer(Int(try read(Int32.self)))
    case .float32: return .float(Float(bitPattern: try read(UInt32.self)))
    case .string: return .text(try string())
    case .array: return try array(for: key)
    case .uint64, .int64, .float64:
      _ = try take(MemoryLayout<UInt64>.size)
      return .unused
    }
  }

  private mutating func array(for key: String) throws -> GGUFHeader.Value {
    let element = try read(UInt32.self)
    let count = try size()
    let remaining = bytes.count - offset
    guard count <= remaining else { throw GGUFError("Invalid array size.") }
    guard let kind = Kind(rawValue: element), kind != .array else {
      throw GGUFError("Invalid metadata array of type \(element).")
    }
    switch kind {
    case .string: return .strings(try (0..<count).map { _ in try string() })
    case .int8 where key == "prism.hadamard.sign_values":
      return .integers(try (0..<count).map { _ in Int(try read(Int8.self)) })
    case .float32 where key == "clip.vision.image_mean" || key == "clip.vision.image_std":
      let channels = 3
      guard count == channels else { throw GGUFError("Expected three RGB values for \(key).") }
      return .floats(try (0..<count).map { _ in Float(bitPattern: try read(UInt32.self)) })
    case .boolean: return .integers(try (0..<count).map { _ in Int(try read(UInt8.self)) })
    case .uint64, .int64:
      guard count <= remaining / MemoryLayout<UInt64>.size else {
        throw GGUFError("Truncated 64-bit metadata array.")
      }
      return .integers(
        try (0..<count).map { _ in
          if kind == .uint64 { return try size() }
          return Int(try read(Int64.self))
        })
    case .uint32: return .integers(try (0..<count).map { _ in Int(try read(UInt32.self)) })
    case .int32: return .integers(try (0..<count).map { _ in Int(try read(Int32.self)) })
    default:
      return try skipArray(kind, count: count)
    }
  }

  private mutating func skipArray(_ kind: Kind, count: Int) throws -> GGUFHeader.Value {
    let width: Int
    switch kind {
    case .uint8, .int8: width = MemoryLayout<UInt8>.size
    case .uint16, .int16: width = MemoryLayout<UInt16>.size
    case .float32: width = MemoryLayout<Float>.size
    case .float64: width = MemoryLayout<Double>.size
    default: throw GGUFError("Invalid metadata array of type \(kind.rawValue).")
    }
    guard count <= (bytes.count - offset) / width else {
      throw GGUFError("Invalid metadata array of type \(kind.rawValue).")
    }
    _ = try take(count * width)
    return .unused
  }
}
