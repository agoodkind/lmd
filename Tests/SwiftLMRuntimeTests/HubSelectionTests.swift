//
//  HubSelectionTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class HubSelectionTests: XCTestCase {
  private let first = "Q4/chat-Q4-00001-of-00002.gguf"
  private let last = "Q4/chat-Q4-00002-of-00002.gguf"
  private let projector = "Q4/mmproj-f16.gguf"

  func testSelectingAnyShardIncludesExactlyOneCompleteGGUFVariant() throws {
    let paths = [first, last, "chat-Q8.gguf", "mmproj-f16.gguf", "README.md"]
    let selection = HubSelection(format: .gguf, file: last)
    expect(try selection.selectedFiles(in: paths)) == [first, last]
    expect(try HubSelection(format: .gguf).selectedFiles(in: paths)).to(throwError())
    expect(try selection.selectedFiles(in: [self.last])).to(throwError())
    expect(try HubSelection().selectedFiles(in: [self.first])).to(throwError())
  }

  func testMLXSelectsWeightsAndTokenizerWithoutOtherFormats() throws {
    let files = [
      "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
      "model.safetensors.index.json", "tokenizer.json", "chat_template.jinja",
    ]
    let paths = files + ["README.md", "chat-Q8.gguf", "pytorch_model.bin"]
    let selection = HubSelection(format: .mlx)
    expect(try selection.selectedFiles(in: paths)) == files.sorted()
    let ordered = selection.publicationOrder(for: files.sorted())
    expect(ordered.first) == "model.safetensors.index.json"
    expect(ordered.last) == "config.json"
    expect(try HubSelection().selectedFiles(in: paths)).to(throwError())
    let incomplete = files.filter { !$0.hasPrefix("model-00001") }
    expect(try selection.selectedFiles(in: incomplete)).to(throwError())
    let manifest = Data(#"{"weight_map":{"layer.0":"extra.safetensors"}}"#.utf8)
    expect(try HubSelection.validateIndex(manifest, files: files)).to(throwError())
  }

  func testProjectorSelectionPreservesTheFirstShardAsTheReportedDestination() throws {
    let paths = [last, projector, "Q4/mmproj-q8.gguf", first]
    let onlyVariant = HubSelection(projector: projector)
    let selected = try onlyVariant.selectedFiles(in: paths)
    expect(selected) == [first, last, projector]
    expect(onlyVariant.publicationOrder(for: selected)) == [projector, last, first]
    let multiple = paths + ["Q4/other.gguf"]
    expect(try onlyVariant.selectedFiles(in: multiple)).to(throwError())
    let explicit = HubSelection(format: .gguf, file: last, projector: projector)
    expect(try explicit.selectedFiles(in: multiple)) == selected
    let single = HubSelection(projector: "mmproj.gguf")
    let pair = try single.selectedFiles(in: ["model.gguf", "mmproj.gguf"])
    expect(pair) == ["model.gguf", "mmproj.gguf"]
    expect(single.publicationOrder(for: pair)) == ["mmproj.gguf", "model.gguf"]
  }

  func testProjectorsNeverBecomeModelChoicesOrImplicitDownloads() throws {
    let paths = ["mmproj-f16.gguf", "MMPROJ-Q8.GGUF", "chat.gguf", projector]
    let result = HubSelection.matches(
      slug: "org/tiny", tags: [], paths: paths, format: nil, draftsOnly: false)
    expect(result.map(\.files)) == [["chat.gguf"]]
    let legacy = try JSONDecoder().decode(HubSelection.self, from: Data(#"{"format":"gguf"}"#.utf8))
    expect(legacy.projector) == nil
    expect(try legacy.selectedFiles(in: paths)) == ["chat.gguf"]
    expect(try HubSelection(file: self.projector).selectedFiles(in: paths)).to(throwError())
    let explicit = HubSelection(file: "chat.gguf", projector: "mmproj-f16.gguf")
    let data = try JSONEncoder().encode(explicit)
    let decoded = try JSONDecoder().decode(HubSelection.self, from: data)
    expect(try decoded.selectedFiles(in: paths)) == ["chat.gguf", "mmproj-f16.gguf"]
  }

  func testModelPrefixedProjectorsRequireTheMatchingModel() throws {
    let base = "Ternary-Bonsai-2.5-27B"
    let model = base + "-PQ2_0.gguf"
    let candidates = [base + "-mmproj-BF16.gguf", base + "-mmproj-Q8_0.gguf"]
    let paths = [model] + candidates
    expect(try HubSelection().selectedFiles(in: paths)) == [model]
    for candidate in candidates {
      let selected = HubSelection(file: model, projector: candidate)
      expect(try selected.selectedFiles(in: paths)) == [model, candidate]
      let alternate = "Ternary-Bonsai-2.5-27BExtra-PQ2_0.gguf"
      let wrong = HubSelection(file: alternate, projector: candidate)
      expect(try wrong.selectedFiles(in: paths + [alternate])).to(throwError())
      let implicit = HubSelection(projector: candidate)
      expect(try implicit.selectedFiles(in: [alternate, candidate])).to(throwError())
    }
    let incidental = ["mmprojection.gguf", "Tiny-nonmmproj-F16.gguf"]
    let result = HubSelection.matches(
      slug: "org/tiny", tags: [], paths: paths + incidental, format: .gguf, draftsOnly: false)
    expect(result.first?.files) == ([model] + incidental).sorted()

    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    for name in paths + incidental {
      try Data("GGUF".utf8).write(to: directory.appendingPathComponent(name))
    }
    let catalog = ModelCatalog(roots: [directory.path])
    let local = catalog.ggufVariants().map { URL(fileURLWithPath: $0.firstPath).lastPathComponent }
    expect(local) == ([model] + incidental).sorted()
  }

  func testProjectorRequiresExistingMatchingGGUFFilesInOneDirectory() {
    let paths = [
      first, last, projector, "mmproj.gguf", "Q8/mmproj.gguf", "Q4/model.gguf",
      "Q4/mmproj.json", "Q4/mmproj-00001-of-00002.gguf",
    ]
    for invalid in [
      "", "Q4/mmproj-missing.gguf", "Q4/model.gguf", "mmproj.gguf", "Q8/mmproj.gguf",
      "Q4/mmproj.json", "Q4/mmproj-00001-of-00002.gguf",
    ] {
      let selection = HubSelection(file: first, projector: invalid)
      expect(try selection.selectedFiles(in: paths)).to(throwError())
    }
    let chosen = HubSelection(projector: projector)
    expect(try chosen.selectedFiles(in: [self.projector])).to(throwError())
    expect(try chosen.selectedFiles(in: [self.first, self.projector])).to(throwError())
    expect(try chosen.selectedFiles(in: ["other.gguf", self.projector])).to(throwError())
    let mlx = ["config.json", "model.safetensors", projector]
    expect(try chosen.selectedFiles(in: mlx)).to(throwError())
    expect(try chosen.selectedFiles(in: mlx + [self.first, self.last])).to(throwError())
    let conflict = HubSelection(format: .mlx, projector: projector)
    expect(try conflict.selectedFiles(in: mlx)).to(throwError())
    let same = HubSelection(file: projector, projector: projector)
    expect(try same.selectedFiles(in: paths)).to(throwError())
  }

  func testUnsafeProjectorPathsFailBeforeRepositoryLookup() {
    for path in [
      "/mmproj.gguf", "../mmproj.gguf", "./mmproj.gguf", "Q4//mmproj.gguf",
      "Q4/../mmproj.gguf", "Q4\\mmproj.gguf", "mmproj\n.gguf", "mmproj\0.gguf",
      "C:/mmproj.gguf", "~/mmproj.gguf", "https://host/mmproj.gguf",
    ] {
      expect(try HubSelection(projector: path).validate()).to(throwError())
    }
  }

  func testSearchFiltersDraftRepositoriesAndOmitsIncompleteVariants() {
    let paths = ["config.json", "model.safetensors", first, "Q8.gguf"]
    let matches = HubSelection.matches(
      slug: "org/tiny-DFlash", tags: [], paths: paths, format: nil, draftsOnly: true)
    expect(matches.map(\.format)) == [.mlx, .gguf]
    expect(matches.last?.files) == ["Q8.gguf"]
    let ordinary = HubSelection.matches(
      slug: "org/tiny", tags: ["mlx"], paths: paths, format: .mlx, draftsOnly: true)
    expect(ordinary.isEmpty) == true
    let filtered = HubSelection.matches(
      slug: "org/tiny", tags: ["mlx"], paths: paths, format: .gguf, draftsOnly: false)
    expect(filtered.map(\.format)) == [.gguf]
  }

  func testRejectsPathsOutsideTheRepository() {
    for id in ["../model", "owner/..", "owner/model/subdir", "/owner/name"] {
      expect(try HubSelection.repository(id)).to(throwError())
    }
    expect(try HubSelection().selectedFiles(in: ["../file.gguf"])).to(throwError())
  }
}
