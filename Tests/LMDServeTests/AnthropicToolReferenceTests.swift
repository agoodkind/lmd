//
//  AnthropicToolReferenceTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class AnthropicToolReferenceTests: XCTestCase {
  func testRejectsSearchResultForUndeclaredTool() {
    let request = """
      {"model":"tiny","max_tokens":8,
       "tools":[{"name":"search","input_schema":{}},{"name":"read","input_schema":{},"defer_loading":true}],
       "messages":[
        {"role":"user","content":"Find a tool"},
        {"role":"assistant","content":[{"type":"tool_use","name":"search","input":{},"id":"s"}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"s",
          "content":[{"type":"tool_reference","tool_name":"missing"}]}]}]}
      """
    for countOnly in [true, false] {
      expect(try AnthropicMessages.chatBody(Data(request.utf8), countOnly: countOnly))
        .to(
          throwError { error in
            expect(error.localizedDescription).to(contain("Declare the referenced tool missing"))
          })
    }
  }
}
