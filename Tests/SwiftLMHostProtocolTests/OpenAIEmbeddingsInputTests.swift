import Nimble
import XCTest

@testable import SwiftLMHostProtocol

final class OpenAIEmbeddingsInputTests: XCTestCase {
  private func request(_ text: String) throws -> OpenAIEmbeddingRequest {
    try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: Data(text.utf8))
  }

  func testContentPartsRepresentOneEmbeddingAndItemsRepresentIndependentInputs() throws {
    let parts = try request(
      """
      {"input":[{"type":"text","text":"a"},{"type":"text","text":"b"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},
                {"type":"input_audio","input_audio":{"data":"BAUG","format":"wav"}}]}
      """)
    expect(parts.items.count) == 1
    let item = try XCTUnwrap(parts.items.first)
    expect(item.text) == "a\nb"
    expect(item.image) == Data([1, 2, 3])
    expect(item.audio) == Data([4, 5, 6])
    expect(item.audioFormat) == "wav"
    let batch = try request(
      """
      {"items":[{"text":"a\\nb","image":"data:image/png;base64,AQID","audio":"BAUG"},
                {"text":"other"}],"dimensions":256,"encoding_format":"base64"}
      """)
    expect(batch.items.count) == 2
    expect(batch.items.first) == item
    expect(batch.items.last?.text) == "other"
    expect(batch.dimensions) == 256
    expect(batch.format) == .base64
    let texts = try request(#"{"input":["a","b"]}"#)
    expect(texts.items.compactMap(\.text)) == ["a", "b"]
  }

  func testRejectsAmbiguousSourcesExternalMediaAndInvalidOptions() {
    for body in [
      #"{"input":["a",{"type":"text","text":"b"}]}"#,
      #"{"items":[{"text":"a"}],"input":"b"}"#,
      #"{"items":[]}"#, #"{"items":[{}]}"#,
      #"{"items":[{"video":"data:video/mp4;base64,AQID"}]}"#,
      #"{"items":[{"image":"https://example.com/x.png"}]}"#,
      #"{"items":[{"audio":"file:///sample.wav"}]}"#,
      #"{"input":[{"type":"input_audio","input_audio":{"format":"../wav","data":"AQID"}}]}"#,
      #"{"items":[{"image":"data:image/png;base64,!!"}]}"#,
      #"{"input":"a","dimensions":0}"#, #"{"input":"a","encoding_format":"hex"}"#,
      #"{"input":"a","stream":true}"#,
    ] {
      expect(try self.request(body)).to(throwError(), description: body)
    }
  }

  func testParsesSingleStringInput() throws {
    let body = Data(#"{"model":"m","input":"hello"}"#.utf8)
    let inputs = try OpenAIEmbeddingsInput.parse(body)
    expect(inputs) == ["hello"]
  }

  func testParsesArrayOfStringsInput() throws {
    let body = Data(#"{"model":"m","input":["a","b","c"]}"#.utf8)
    let inputs = try OpenAIEmbeddingsInput.parse(body)
    expect(inputs) == ["a", "b", "c"]
  }

  func testEmptyArrayInputParsesToEmpty() throws {
    let body = Data(#"{"model":"m","input":[]}"#.utf8)
    let inputs = try OpenAIEmbeddingsInput.parse(body)
    expect(inputs) == []
  }

  func testMissingInputThrows() {
    let body = Data(#"{"model":"m"}"#.utf8)
    expect { try OpenAIEmbeddingsInput.parse(body) }
      .to(throwError(OpenAIEmbeddingsInputError.inputMissingOrWrongType))
  }

  func testNumericInputThrows() {
    let body = Data(#"{"model":"m","input":123}"#.utf8)
    expect { try OpenAIEmbeddingsInput.parse(body) }
      .to(throwError(OpenAIEmbeddingsInputError.inputMissingOrWrongType))
  }

  func testArrayWithNonStringElementThrows() {
    let body = Data(#"{"model":"m","input":["a",2]}"#.utf8)
    expect { try OpenAIEmbeddingsInput.parse(body) }
      .to(throwError(OpenAIEmbeddingsInputError.inputMissingOrWrongType))
  }

  func testMalformedJSONThrows() {
    let body = Data("not json".utf8)
    expect { try OpenAIEmbeddingsInput.parse(body) }
      .to(throwError(OpenAIEmbeddingsInputError.malformedJSON))
  }
}
