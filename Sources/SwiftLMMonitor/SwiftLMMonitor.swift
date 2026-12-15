//
//  SwiftLMMonitor.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// Namespace for sensor sampling primitives.
///
/// Reads IOKit power sources and wraps `vm_stat`, `memory_pressure`, and
/// `macmon`. Produces `Sample` values that clients can serialize or feed
/// to fan controllers. Does not make orchestration decisions.
public enum SwiftLMMonitor {
  public static let version = "0.1.0"
}
