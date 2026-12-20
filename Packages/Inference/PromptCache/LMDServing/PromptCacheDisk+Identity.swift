//
//  PromptCacheDisk+Identity.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Darwin
import Foundation
import MLXLMCommon

extension PromptCacheDisk {
  static func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  static func modelFingerprint(path: URL, contextSize: Int?, execution: Execution) throws -> String
  {
    var identity = [
      "swiftlm-prompt-v2", path.path, contextSize.map(String.init) ?? "default",
      execution.vision ? "vision" : "text", execution.streamExperts ? "stream" : "resident",
    ]
    for file in try modelFiles(path: path, execution: execution) {
      let weights = ["gguf", "safetensors", "bin", "npz"].contains(file.pathExtension.lowercased())
      try appendRevision(file, hashContents: !weights, to: &identity)
    }
    if let format = execution.attentionFormat { identity.append(format.promptPrefix) }
    if execution.stateFormat == .bf16 { identity += ["recurrent-state", "bf16-v1"] }
    if let codec = execution.recurrentSnapshot.codec {
      identity += ["recurrent", codec]
    }
    if let digest = execution.adapterDigest {
      identity += ["lora", digest]
    }
    if let bundle = execution.coreMLPrefill {
      try appendPrefill(bundle, to: &identity)
    }
    if let draft = execution.dflash {
      identity += ["dflash2", String(draft.blockSize)]
      let config = draft.weights.deletingLastPathComponent().appendingPathComponent("config.json")
      try appendRevision(config, hashContents: true, to: &identity)
      try appendRevision(draft.weights, hashContents: false, to: &identity)
      if let mask = execution.dflashMaskURL {
        try appendRevision(mask, hashContents: true, to: &identity)
      }
    }
    if let draft = execution.standardDraft {
      let revision = try modelFingerprint(
        path: draft.model.standardizedFileURL, contextSize: contextSize, execution: .init())
      identity += ["standard-draft-v1", String(draft.tokens), revision]
    }
    if let width = execution.nativeMTP {
      identity += ["native-mtp-v1", String(width)]
    }
    return try digest(JSONEncoder().encode(identity))
  }

  private static func appendPrefill(_ bundle: URL, to identity: inout [String]) throws {
    identity += ["coreml", bundle.standardizedFileURL.path]
    for name in try FileManager.default.subpathsOfDirectory(atPath: bundle.path).sorted() {
      let file = bundle.appendingPathComponent(name)
      if try file.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true { continue }
      try appendRevision(file, hashContents: false, to: &identity)
    }
  }

  private static func modelFiles(path: URL, execution: Execution) throws -> [URL] {
    let manager = FileManager.default
    var files: [URL]
    if path.pathExtension.lowercased() == "gguf", !path.hasDirectoryPath {
      let filename = path.deletingPathExtension().lastPathComponent
      if let split = filename.wholeMatch(of: #/(.+)-00001-of-([0-9]{5})/#),
        let count = Int(split.2), count > 1
      {
        files = (1...count).map { index in
          let part = String(format: "%05d", index)
          return path.deletingLastPathComponent().appendingPathComponent(
            "\(split.1)-\(part)-of-\(split.2).\(path.pathExtension)")
        }
      } else {
        files = [path]
      }
      if execution.vision {
        guard let projector = execution.ggufProjectorURL else {
          throw StoreError.incompleteModel
        }
        files.append(projector)
      }
    } else {
      files = try manager.contentsOfDirectory(at: path, includingPropertiesForKeys: nil)
        .filter { file in
          ["json", "model", "tiktoken", "jinja", "txt", "safetensors", "bin", "npz"]
            .contains(file.pathExtension.lowercased())
        }
        .sorted { $0.path < $1.path }
      guard files.contains(where: { $0.lastPathComponent == "config.json" }),
        files.contains(where: { ["safetensors", "bin", "npz"].contains($0.pathExtension) }),
        files.contains(where: { $0.lastPathComponent.hasPrefix("tokenizer.") })
      else { throw StoreError.incompleteModel }
    }
    return files
  }

  // A writer can restore the modification time after an in-place edit.
  // The filesystem updates the change time even when the size stays constant.
  private static func appendRevision(_ file: URL, hashContents: Bool, to identity: inout [String])
    throws
  {
    let resolved = file.resolvingSymlinksInPath()
    var info = stat()
    guard lstat(resolved.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
      throw StoreError.incompleteModel
    }
    identity += [
      file.path, resolved.path, String(info.st_dev), String(info.st_ino), String(info.st_size),
      String(info.st_mtimespec.tv_sec), String(info.st_mtimespec.tv_nsec),
      String(info.st_ctimespec.tv_sec), String(info.st_ctimespec.tv_nsec),
    ]
    if hashContents {
      identity.append(try digest(Data(contentsOf: resolved, options: .mappedIfSafe)))
    }
  }
}
