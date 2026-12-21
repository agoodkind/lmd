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
    expect(fields["decisions_api"]) == .bool(true)
    expect(fields["question_order"])
      == .array([.string("urgent"), .string("assign"), .string("impact")])
    expect(fields["questions"])
      == .object([
        "urgent": .object(["type": .string("noul"), "instructions": .string("Is it urgent?")]),
        "assign": .object([
          "type": .string("choice"), "instructions": .string("Assign?"),
          "criteria": .object(["true": .null, "later": .string("Defer")]),
          "choice_order": .array([.string("true"), .string("later")]),
        ]),
        "impact": .object([
          "type": .string("score"), "instructions": .string("Rate impact."),
          "criteria": .array([.string("low"), .string("high: Everyone")]),
          "score_labels": .array([.string("low"), .string("high")]),
          "score_descriptions": .array([.string(""), .string("Everyone")]),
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

  func testD3PreservesReadoutConfidenceAndRejectsOutOfRangeScores() throws {
    let reply = """
      {"readout":"d3-code-readout-v1","answers":{
        "impact":{"type":"score","probabilities":{"0":0.125,"1":0.875},"confidence":0.456436},
        "assign":{"type":"choice","probabilities":{"later":0.2,"true":0.8},"confidence":0.278072},
        "urgent":{"type":"noul","noul":0.9}},
        "usage":{"input_tokens":75,"output_tokens":0}}
      """
    let request = try prepare()
    func decode(_ json: String) -> BackendChatResult {
      request.response(
        .buffered(statusCode: 200, contentType: "application/json", body: Data(json.utf8)))
    }

    guard case .buffered(200, _, let data) = decode(reply),
      case .array(let answers) = try JSONDecoder().decode(Fields.self, from: data)["answers"],
      answers.count == 3,
      case .object(let choice) = answers[1], case .object(let score) = answers[2]
    else {
      fail("Expected D3 choice and score answers.")
      return
    }
    expect(choice["confidence"]) == .double(0.2781)
    expect(score["confidence"]) == .double(0.4564)
    let invalid = reply.replacingOccurrences(of: "0.278072", with: "1.01")
    guard case .buffered(502, _, _) = decode(invalid) else {
      fail("Expected an invalid D3 confidence error.")
      return
    }
  }

  func testD1UsesTheWinningProbabilityForConfidence() throws {
    let reply = """
      {"readout":"d1","answers":{
        "impact":{"type":"score","probabilities":{"0":0.1,"1":0.9},"confidence":0.9},
        "assign":{"type":"choice","choice":"later","probabilities":{"later":0.6,"true":0.4},
                  "confidence":0.6},
        "urgent":{"type":"noul","noul":0.8}},
        "usage":{"input_tokens":91,"output_tokens":0}}
      """
    let response = try prepare().response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(reply.utf8)))
    guard case .buffered(200, _, let data) = response,
      case .array(let answers) = try JSONDecoder().decode(Fields.self, from: data)["answers"],
      answers.count == 3,
      case .object(let choice) = answers[1], case .object(let score) = answers[2]
    else {
      fail("Expected D1 choice and score answers.")
      return
    }
    expect(choice["confidence"]) == .double(0.6)
    expect(score["confidence"]) == .double(0.9)
  }

  func testClefBreaksTiesInTheOriginalChoiceOrderAndPreservesConfidence() throws {
    let reply = """
      {"readout":"clef","answers":{
        "impact":{"type":"score","probabilities":{"0":0.125,"1":0.875},"confidence":0.875},
        "assign":{"type":"choice","choice":"later","probabilities":{"later":0.5,"true":0.5},
                  "confidence":0.5},
        "urgent":{"type":"noul","noul":0.9}},
        "usage":{"input_tokens":75,"output_tokens":0}}
      """
    let decoded = try prepare().response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(reply.utf8)))
    guard case .buffered(200, _, let body) = decoded,
      case .array(let answers) = try JSONDecoder().decode(Fields.self, from: body)["answers"],
      answers.count == 3, case .object(let choice) = answers[1],
      case .object(let score) = answers[2]
    else {
      fail("Expected a decision response.")
      return
    }
    expect(choice["choice"]) == .bool(true)
    expect(choice["confidence"]) == .double(0.5)
    expect(score["confidence"]) == .double(0.875)
  }

  func testChatRefusalPreservesTheOtherAnswersAndUsage() throws {
    let reply = """
      {"answers":{"urgent":{"type":"refusal"},"assign":{"type":"refusal"},
        "impact":{"type":"score","probabilities":{"0":0.125,"1":0.875}}},
        "usage":{"input_tokens":123,"output_tokens":0}}
      """
    let result = try prepare().response(
      .buffered(statusCode: 200, contentType: "application/json", body: Data(reply.utf8)))
    guard case .buffered(200, _, let data) = result else {
      fail("Expected the answers and refusals in one response.")
      return
    }
    let response = try JSONDecoder().decode(Fields.self, from: data)
    guard case .array(let answers) = response["answers"], answers.count == 3,
      case .object(let score) = answers[2]
    else {
      fail("Expected three answers in request order.")
      return
    }
    expect(answers[0]) == .object(["name": .string("urgent"), "type": .string("refusal")])
    expect(answers[1]) == .object(["name": .string("assign"), "type": .string("refusal")])
    expect(score["score"]) == .double(0.875)
    expect(response["usage"]) == .object(["input_tokens": .int(123), "output_tokens": .int(0)])
  }

  func testConvertsMixedDecisionInputWithoutDuplicatingTheImages() throws {
    let first = "data:image/png;base64,AQ=="
    let second = "data:image/png;base64,Ag=="
    let request = """
      {"model":"tiny","input":[{"content":[
        {"type":"input_image","image_url":"\(first)"},{"type":"input_text","text":"Both?"}
      ]},{"role":"user","content":[
        {"type":"input_image","image_url":"\(second)"}
      ]}],"questions":[{"type":"predicate","name":"match","instructions":"Compare"}]}
      """
    let body = try OpenAIDecisions(Data(request.utf8)).systemBody
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    expect(fields["state"]) == .string("Both?")
    expect(fields["images"]) == .array([.string(first), .string(second)])
    expect(fields["input_parts"]) == .array([.null, .string("Both?"), .null])
  }

  func testDecisionsAcceptImageOnlyInput() throws {
    let image = """
      {"model":"tiny","input":[{"content":[
        {"type":"input_image","image_url":"data:image/png;base64,AA=="}
      ]}],"questions":[{"type":"predicate","name":"a","instructions":"Check"}]}
      """
    let body = try OpenAIDecisions(Data(image.utf8)).systemBody
    let fields = try JSONDecoder().decode(Fields.self, from: body)
    expect(fields["state"]) == .string("(see image)")
    expect(fields["images"]) == .array([.string("data:image/png;base64,AA==")])
  }

  func testRejectsDuplicateChoicesAndRemoteImages() {
    let duplicate = """
      {"model":"tiny","input":"text","questions":[
        {"type":"choice","name":"a","instructions":"Choose","choices":[true,"true"]}
      ]}
      """
    let image = """
      {"model":"tiny","input":[{"content":[
        {"type":"input_image","image_url":"https://example.com/a.png"}
      ]}],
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
