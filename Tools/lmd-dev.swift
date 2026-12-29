#!/usr/bin/env swift
import Foundation

let forwardedArguments = Array(CommandLine.arguments.dropFirst())
let toolsPackageDirectoryName = "Tools"
let toolProductName = "lmd-dev"
let quantizationCommandName = "quantize-nv-embed-mxfp8"
let quantizationTraitName = "ModelQuantization"
let quantizationScratchDirectoryName = ".build-quantize"

enum Output {
  static func error(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
  }
}

func runTool(
  _ executable: URL,
  arguments: [String],
  captureOutput: Bool = false
) throws -> String {
  let process = Process()
  process.executableURL = executable
  process.arguments = arguments
  let pipe = captureOutput ? Pipe() : nil
  if let pipe {
    process.standardOutput = pipe
  }
  try process.run()
  let output = pipe?.fileHandleForReading.readDataToEndOfFile() ?? Data()
  process.waitUntilExit()
  guard process.terminationStatus == 0 else {
    Output.error(
      "tool.failed name=\(executable.lastPathComponent) status=\(process.terminationStatus)")
    FileHandle.standardError.write(output)
    throw NSError(domain: executable.lastPathComponent, code: Int(process.terminationStatus))
  }
  guard let text = String(data: output, encoding: .utf8) else {
    throw CocoaError(.fileReadInapplicableStringEncoding)
  }
  return text.trimmingCharacters(in: .whitespacesAndNewlines)
}

func buildTool(in package: URL, quantization: Bool) throws -> URL {
  let path = ProcessInfo.processInfo.environment["SWIFT_MK_BIN"] ?? ".make/swift-mk"
  guard FileManager.default.isExecutableFile(atPath: path) else {
    throw NSError(
      domain: "Run make swift-mk-bin before launching lmd-dev.", code: Int(ENOENT))
  }
  let engine = URL(fileURLWithPath: path)
  let arguments = [
    "toolchain", "swiftpm", "build", "--package-path", package.path, "--product", toolProductName,
    "--",
  ]
  var options: [String] = []
  if quantization {
    options = [
      "--traits", quantizationTraitName,
      "--scratch-path", package.appendingPathComponent(quantizationScratchDirectoryName).path,
    ]
  }
  _ = try runTool(engine, arguments: arguments + options)
  let directory = try runTool(
    engine, arguments: arguments + options + ["--show-bin-path"], captureOutput: true)
  guard !directory.isEmpty else {
    throw NSError(domain: "SwiftPM did not report a binary directory.", code: Int(ENOENT))
  }
  return URL(fileURLWithPath: directory).appendingPathComponent(toolProductName)
}

func modificationDate(atPath path: String, fileManager: FileManager) -> Date? {
  do {
    let attrs = try fileManager.attributesOfItem(atPath: path)
    return attrs[.modificationDate] as? Date
  } catch {
    return nil
  }
}

func newerDate(_ lhs: Date?, _ rhs: Date?) -> Date? {
  guard let rhs else { return lhs }
  guard let lhs else { return rhs }
  return rhs > lhs ? rhs : lhs
}

func newestModificationDate(in urls: [URL], fileManager: FileManager) -> Date? {
  var newest: Date?
  for url in urls {
    var isDirectory: ObjCBool = false
    guard fileManager.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
      continue
    }
    if !isDirectory.boolValue {
      newest = newerDate(newest, modificationDate(atPath: url.path, fileManager: fileManager))
      continue
    }
    guard let enumerator = fileManager.enumerator(at: url, includingPropertiesForKeys: nil) else {
      continue
    }
    for case let item as URL in enumerator where item.pathExtension == "swift" {
      newest = newerDate(newest, modificationDate(atPath: item.path, fileManager: fileManager))
    }
  }
  return newest
}

func reusableBinaryURL(repoRoot: URL, fileManager: FileManager) -> URL? {
  let stampURL = repoRoot.appendingPathComponent("Products/.lmd-dev-bin")
  let rawPath: String
  do {
    rawPath = try String(contentsOf: stampURL, encoding: .utf8)
  } catch {
    return nil
  }
  let binaryPath = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
  guard !binaryPath.isEmpty, fileManager.isExecutableFile(atPath: binaryPath) else {
    return nil
  }
  guard let binaryModified = modificationDate(atPath: binaryPath, fileManager: fileManager) else {
    return nil
  }
  let inputURLs = [
    repoRoot.appendingPathComponent("Tools/Package.swift"),
    repoRoot.appendingPathComponent("Tools/Package.resolved"),
    repoRoot.appendingPathComponent("Tools/LMDToolSupport"),
    repoRoot.appendingPathComponent("Tools/lmd-dev"),
    repoRoot.appendingPathComponent("Sources/BrokerConfigKeys"),
  ]
  if let newestInput = newestModificationDate(in: inputURLs, fileManager: fileManager),
    newestInput > binaryModified
  {
    return nil
  }
  return URL(fileURLWithPath: binaryPath)
}

do {
  let fileManager = FileManager.default
  let currentDirectoryURL = URL(fileURLWithPath: fileManager.currentDirectoryPath)
  let toolsPackageDirectory = currentDirectoryURL.appendingPathComponent(
    toolsPackageDirectoryName)
  let isQuantization = forwardedArguments.first == quantizationCommandName
  let toolBinary: URL
  if !isQuantization,
    let cachedBinary = reusableBinaryURL(
      repoRoot: currentDirectoryURL, fileManager: fileManager)
  {
    toolBinary = cachedBinary
  } else {
    toolBinary = try buildTool(in: toolsPackageDirectory, quantization: isQuantization)
    if !isQuantization {
      let productsDir = currentDirectoryURL.appendingPathComponent("Products")
      try fileManager.createDirectory(at: productsDir, withIntermediateDirectories: true)
      let stampURL = productsDir.appendingPathComponent(".lmd-dev-bin")
      try (toolBinary.path + "\n").write(to: stampURL, atomically: true, encoding: .utf8)
    }
  }
  _ = try runTool(toolBinary, arguments: forwardedArguments)
} catch {
  Output.error("lmd-dev failed: \(error)")
  exit(EXIT_FAILURE)
}
