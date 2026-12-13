//
//  OpenAIDecisionsTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class OpenAIDecisionsTests: XCTestCase {
  private typealias Fields = [String: JSONValue]

  private func prepare() throws -> OpenAIDecisions {
    let request = """
      {
        "model": "tiny",
        "input": [{"content":"Ticket"}, {"role":"user","content":[
          {"type":"input_text","text":"Checkout fails."}
        ]}],
        "questions": [
          {"name":"urgent","type":"predicate","instructions":"Is it urgent?"},
          {"name":"assign","type":"choice","instructions":"Assign?",
           "choices":[true,{"value":"later","description":"Defer"}]},
          {"name":"impact","type":"score","instructions":"Rate impact.",
           "levels":["low",{"label":"high","description":"Everyone"}]}
        ]
      }
      """
    return try OpenAIDecisions(Data(request.utf8))
  }

  func testConvertsTextAndCriteriaToSystemOne() throws {
    let body = try prepare().systemBody
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    expect(fields["state"]) == .string("Ticket\n\nCheckout fails.")
    expect(fields["questions"])
      == .object([
        "urgent": .object(["type": .string("noul"), "instructions": .string("Is it urgent?")]),
        "assign": .object([
          "type": .string("choice"), "instructions": .string("Assign?"),
          "criteria": .object(["true": .null, "later": .string("Defer")]),
        ]),
        "impact": .object([
          "type": .string("score"), "instructions": .string("Rate impact."),
          "criteria": .array([.string("low"), .string("high: Everyone")]),
        ]),
      ])
  }

  func testRestoresQuestionOrderAndBooleanChoicesAndComputesConfidence() throws {
    let reply = """
      {
        "answers":{
          "impact":{"type":"score","probabilities":{"0":0.125,"1":0.875}},
          "assign":{"type":"choice","probabilities":{"later":0.2,"true":0.8}},
          "urgent":{"type":"noul","noul":0.123456}
        },
        "usage":{"input_tokens":75,"output_tokens":0}
      }
      """
    let result = try prepare().response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(reply.utf8)))
    guard case .buffered(200, _, let body) = result else {
      fail("Expected a decision.")
      return
    }
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    expect(fields["model"]) == .string("tiny")
    expect(fields["object"]) == .string("decision")
    expect(fields["usage"]) == .object(["input_tokens": .int(75), "output_tokens": .int(0)])
    expect(fields["answers"])
      == .array([
        .object([
          "name": .string("urgent"), "type": .string("predicate"), "probability": .double(0.1235),
        ]),
        .object([
          "name": .string("assign"), "type": .string("choice"), "choice": .bool(true),
          "confidence": .double(0.6),
          "probabilities": .array([
            .object(["value": .bool(true), "probability": .double(0.8)]),
            .object(["value": .string("later"), "probability": .double(0.2)]),
          ]),
        ]),
        .object([
          "name": .string("impact"), "type": .string("score"), "score": .double(0.875),
          "confidence": .double(0.75),
          "probabilities": .array([
            .object(["value": .int(0), "label": .string("low"), "probability": .double(0.125)]),
            .object(["value": .int(1), "label": .string("high"), "probability": .double(0.875)]),
          ]),
        ]),
      ])
  }

  func testRejectsDuplicateChoicesAndImages() {
    let duplicate = """
      {"model":"tiny","input":"text","questions":[
        {"type":"choice","name":"a","instructions":"Choose","choices":[true,"true"]}
      ]}
      """
    let image = """
      {"model":"tiny","input":[{"content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}],
       "questions":[{"type":"predicate","name":"a","instructions":"Check"}]}
      """
    expect(try OpenAIDecisions(Data(duplicate.utf8))).to(throwError())
    expect(try OpenAIDecisions(Data(image.utf8))).to(throwError())
  }

  func testRejectsMissingScoresAndPreservesBackendErrors() throws {
    let request = try prepare()
    let body = Data("{}".utf8)
    let malformed = request.response(
      .buffered(statusCode: 200, contentType: "application/json", body: body))
    guard case .buffered(502, _, _) = malformed else {
      fail("Expected a host error.")
      return
    }
    let unavailable = request.response(
      .buffered(statusCode: 503, contentType: "application/json", body: body))
    guard case .buffered(503, _, let payload) = unavailable else {
      fail("Expected the original status.")
      return
    }
    expect(payload) == body
  }
}
