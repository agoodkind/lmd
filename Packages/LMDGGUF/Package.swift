// swift-tools-version: 6.2
//
//  Package.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import PackageDescription

let package = Package(
  name: "LMDGGUF",
  platforms: [.macOS(.v14)],
  products: [.library(name: "LMDGGUF", targets: ["LMDGGUF"])],
  targets: [
    .target(name: "CGGMLCodebooks"),
    .target(name: "LMDGGUF", dependencies: ["CGGMLCodebooks"]),
  ])
