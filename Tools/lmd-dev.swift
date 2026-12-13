#!/usr/bin/env swift
import Foundation

let forwardedArguments = Array(CommandLine.arguments.dropFirst())
let toolsPackageDirectoryName = "Tools"
let toolProductName = "lmd-dev"
let quantizationCommandName = "quantize-nv-embed-mxfp8"
let quantizationTraitName = "ModelQuantization"
let quantizationScratchDirectoryName = ".build-quantize"

func environmentArguments(_ key: String) -> [String] {
  let environmentValue = ProcessInfo.processInfo.environment[key] ?? ""
  return environmentValue.split(whereSeparator: \.isWhitespace).map(String.init)
}

func swiftBuildArguments(
  packagePath: String,
  cacheArguments: [String],
  additionalArguments: [String]
) -> [String] {
  var arguments = ["swift", "build"]
  arguments.append(contentsOf: cacheArguments)
  arguments.append(contentsOf: ["--package-path", packagePath])
  arguments.append(contentsOf: additionalArguments)
  return arguments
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
    var cacheArguments = environmentArguments("SWIFT_MK_SWIFTPM_CACHE_ARGS")
    if let swiftMkBin = ProcessInfo.processInfo.environment["SWIFT_MK_BIN"],
      !swiftMkBin.isEmpty,
      fileManager.isExecutableFile(atPath: swiftMkBin)
    {
      let cacheArgsProcess = Process()
      let cacheArgsPipe = Pipe()
      cacheArgsProcess.executableURL = URL(fileURLWithPath: swiftMkBin)
      cacheArgsProcess.arguments = [
        "toolchain", "swiftpm", "cache-args", "--package-path", toolsPackageDirectory.path,
      ]
      cacheArgsProcess.currentDirectoryURL = currentDirectoryURL
      cacheArgsProcess.environment = ProcessInfo.processInfo.environment
      cacheArgsProcess.standardOutput = cacheArgsPipe
      cacheArgsProcess.standardError = FileHandle.nullDevice
      try cacheArgsProcess.run()
      cacheArgsProcess.waitUntilExit()
      if cacheArgsProcess.terminationStatus == 0 {
        let data = cacheArgsPipe.fileHandleForReading.readDataToEndOfFile()
        let output = String(data: data, encoding: .utf8) ?? ""
        cacheArguments =
          output.split(whereSeparator: \.isNewline).map(String.init).filter { !$0.isEmpty }
      }
    }
    var traitArguments: [String] = []
    if isQuantization {
      let quantizeScratchPath = toolsPackageDirectory.appendingPathComponent(
        quantizationScratchDirectoryName
      ).path
      traitArguments = [
        "--traits", quantizationTraitName,
        "--scratch-path", quantizeScratchPath,
      ]
    }

    let buildProcess = Process()
    buildProcess.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    buildProcess.arguments = swiftBuildArguments(
      packagePath: toolsPackageDirectory.path,
      cacheArguments: cacheArguments,
      additionalArguments: traitArguments + ["--product", toolProductName]
    )
    buildProcess.currentDirectoryURL = currentDirectoryURL
    buildProcess.environment = ProcessInfo.processInfo.environment
    try buildProcess.run()
    buildProcess.waitUntilExit()
    guard buildProcess.terminationStatus == 0 else {
      throw NSError(domain: "LmdDevWrapper", code: Int(buildProcess.terminationStatus))
    }

    let binPathProcess = Process()
    let outputPipe = Pipe()
    binPathProcess.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    binPathProcess.arguments = swiftBuildArguments(
      packagePath: toolsPackageDirectory.path,
      cacheArguments: cacheArguments,
      additionalArguments: traitArguments + ["--show-bin-path"]
    )
    binPathProcess.currentDirectoryURL = currentDirectoryURL
    binPathProcess.environment = ProcessInfo.processInfo.environment
    binPathProcess.standardOutput = outputPipe
    binPathProcess.standardError = FileHandle.standardError
    try binPathProcess.run()
    binPathProcess.waitUntilExit()

    let binPathData = outputPipe.fileHandleForReading.readDataToEndOfFile()
    let binPath =
      String(data: binPathData, encoding: .utf8)?
      .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    guard binPathProcess.terminationStatus == 0, !binPath.isEmpty else {
      throw NSError(domain: "LmdDevWrapper", code: Int(binPathProcess.terminationStatus))
    }

    toolBinary = URL(fileURLWithPath: binPath).appendingPathComponent(toolProductName)
    if !isQuantization {
      let productsDir = currentDirectoryURL.appendingPathComponent("Products")
      try fileManager.createDirectory(at: productsDir, withIntermediateDirectories: true)
      let stampURL = productsDir.appendingPathComponent(".lmd-dev-bin")
      try (toolBinary.path + "\n").write(to: stampURL, atomically: true, encoding: .utf8)
    }
  }
  let toolProcess = Process()
  toolProcess.executableURL = toolBinary
  toolProcess.arguments = forwardedArguments
  toolProcess.currentDirectoryURL = currentDirectoryURL
  toolProcess.environment = ProcessInfo.processInfo.environment
  try toolProcess.run()
  toolProcess.waitUntilExit()
  guard toolProcess.terminationStatus == 0 else {
    let renderedCommand = ([toolBinary.path] + forwardedArguments).joined(separator: " ")
    throw NSError(
      domain: "LmdDevWrapper",
      code: Int(toolProcess.terminationStatus),
      userInfo: [
        NSLocalizedDescriptionKey:
          "\(renderedCommand) failed with status \(toolProcess.terminationStatus)"
      ]
    )
  }
} catch {
  FileHandle.standardError.write(Data("failed to start lmd-dev: \(error)\n".utf8))
  throw error
}
