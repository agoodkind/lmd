//
//  D1SystemOne.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

@preconcurrency import AVFoundation
import AppLogger
import Foundation
import ImageIO
import LMDModels
import MLXDecisions
import MLXLMCommon

private let log = AppLogger.logger(category: "D1SystemOne")

// MARK: - D1Checkpoint

public struct D1Checkpoint {
  private static let omniContext = 16_384
  public let context: Int

  private struct TextConfiguration: Decodable {
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  private struct Metadata: Decodable {
    let textConfig: TextConfiguration?
    let maxLength: Int?

    enum CodingKeys: String, CodingKey {
      case textConfig = "text_config"
      case maxLength = "max_length"
    }
  }

  public static func detect(
    configuration: ModelConfiguration, family: String?, downloader: any Downloader
  ) async throws -> Self? {
    guard let family, family.hasPrefix("lfm") || family.hasPrefix("d1") else { return nil }
    let directory: URL
    switch configuration.id {
    case .directory(let url):
      directory = url
    case let .id(id, revision):
      directory = try await downloader.download(
        id: id, revision: revision, matching: ["config.json"], useLatest: false
      ) { _ in
        // SwiftLM reports progress for the model weights separately.
      }
    }
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    guard try D1ModelLoader.supportsD1(configuration: data) else { return nil }
    for name in [
      "joint_head_config.json", "joint_head.safetensors", "decision_config.json",
      "readout.safetensors",
    ]
    where FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) {
      throw ScoringError("model", "Remove the conflicting \(name) from the D1 checkpoint.")
    }
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let metadata = try decoder.decode(Metadata.self, from: data)
    let limit =
      family == "d1_omni"
      ? metadata.maxLength ?? omniContext : metadata.textConfig?.maxPositionEmbeddings
    guard let limit, limit > 0 else {
      throw ScoringError("model", "Provide a positive D1 context length.")
    }
    return Self(context: limit)
  }
}

// MARK: - D1SystemOne

struct D1SystemOne: Decodable {
  private static let questionRange = 1...64
  private static let imageLimit = 4
  private static let sampleRates = 8_000.0...96_000.0
  private static let modelSampleRate = 16_000.0
  private static let audioChannels: ClosedRange<AVAudioChannelCount> = 1...2
  private static let maximumDuration = 30.0
  private static let choiceRange = 2...255
  private static let scoreRange = 2...10

  private enum CodingKeys: String, CodingKey {
    case model, state, questions, images, videos, audio, audios, truncate
    case questionOrder = "question_order"
  }

  let model: String
  let state: JSONValue?
  let questions: [String: DecisionScorer.Question]
  let questionOrder: [String]?
  let images: [String]?
  let videos: [JSONValue]?
  let audio: JSONValue?
  let audios: [JSONValue]?

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    model = try fields.decode(String.self, forKey: .model)
    state = try fields.decodeIfPresent(JSONValue.self, forKey: .state)
    questions = try fields.decode([String: DecisionScorer.Question].self, forKey: .questions)
    questionOrder = try fields.decodeIfPresent([String].self, forKey: .questionOrder)
    images = try fields.decodeIfPresent([String].self, forKey: .images)
    videos = try fields.decodeIfPresent([JSONValue].self, forKey: .videos)
    audio = try fields.decodeIfPresent(JSONValue.self, forKey: .audio)
    audios = try fields.decodeIfPresent([JSONValue].self, forKey: .audios)
    _ = try fields.decodeIfPresent(Bool.self, forKey: .truncate)
  }

  func request(
    imagesAllowed: Bool, audioAllowed: Bool = false
  ) async throws -> DecisionRequest {
    guard !model.isEmpty, Self.questionRange.contains(questions.count) else {
      throw ScoringError("questions", "Provide a model and 1 to 64 D1 questions.")
    }
    guard videos?.isEmpty != false else {
      throw ScoringError("videos", "D1 does not accept video.")
    }
    let clip = try await audioInput(allowed: audioAllowed)
    guard clip == nil || images?.isEmpty != false else {
      throw ScoringError("audio", "Send images or audio in a single D1 request.")
    }
    if audioAllowed, (images?.count ?? 0) > Self.imageLimit {
      throw ScoringError("images", "Send at most four images.")
    }
    let order = questionOrder ?? questions.keys.sorted()
    guard order.count == questions.count, Set(order) == Set(questions.keys), !order.contains("")
    else {
      throw ScoringError(
        "question_order", "List each D1 question name exactly once in question_order.")
    }
    let named = try order.map { name -> DecisionRequest.NamedQuestion in
      guard let source = questions[name] else {
        throw ScoringError("questions", "Missing D1 question.")
      }
      return try .init(name: name, question: Self.question(source, name: name))
    }
    let pictures = try (images ?? []).map { source -> UserInput.Image in
      guard imagesAllowed else { throw ScoringError("images", "This D1 server accepts text only.") }
      let data = try DecisionMediaData.decode(
        source, kind: "image", maximumBytes: DecisionMediaData.maximumImageBytes)
      if audioAllowed { try Self.checkImage(data) }
      guard let url = URL(string: source), url.scheme == "data" else {
        throw ScoringError("images", "Provide inline base64 image data.")
      }
      return .url(url)
    }
    return DecisionRequest(
      state: state.map { .json(DecisionJSON(sorting: $0)) },
      questions: named,
      images: pictures,
      audio: clip)
  }

  private static func checkImage(_ data: Data) throws {
    let maximumPixels = 16_777_216
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
      let fields = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: NSObject],
      let width = fields[kCGImagePropertyPixelWidth] as? Int, width > 0,
      let height = fields[kCGImagePropertyPixelHeight] as? Int, height > 0,
      width <= maximumPixels / height
    else {
      throw ScoringError("images", "Provide an image with at most 16,777,216 pixels.")
    }
  }

  private func audioInput(allowed: Bool) async throws -> UserInput.Audio? {
    let list = audios ?? []
    if audio == nil, list.isEmpty { return nil }
    guard allowed, list.count <= 1, audio == nil || list.isEmpty,
      case .string(let source)? = audio ?? list.first
    else {
      throw ScoringError("audio", "Provide one inline audio clip for D1 Omni.")
    }
    let data = try DecisionMediaData.decode(
      source, kind: "audio", maximumBytes: DecisionMediaData.maximumAudioBytes)
    let header = source.prefix { $0 != ";" }
    let format: String
    switch header {
    case "data:audio/wav", "data:audio/wave", "data:audio/x-wav": format = "wav"
    case "data:audio/flac", "data:audio/x-flac": format = "flac"
    case "data:audio/mpeg": format = "mp3"
    case "data:audio/mp4": format = "m4a"
    default: throw ScoringError("audio", "Use inline WAV, FLAC, MP3 or M4A audio.")
    }
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      .appendingPathExtension(format)
    try data.write(to: url, options: .withoutOverwriting)
    log.debug("audio.staged bytes=\(data.count, privacy: .public)")
    defer {
      do { try FileManager.default.removeItem(at: url) } catch {
        log.error("audio.cleanup_failed error=\(error.localizedDescription, privacy: .private)")
      }
    }
    try Task.checkCancellation()
    let file: AVAudioFile
    do {
      file = try AVAudioFile(forReading: url)
    } catch {
      throw ScoringError("audio", "Provide a readable audio clip.")
    }
    let sampleRate = file.processingFormat.sampleRate
    let duration = Double(file.length) / sampleRate
    guard duration.isFinite, duration > 0, duration <= Self.maximumDuration,
      Self.sampleRates.contains(sampleRate),
      Self.audioChannels.contains(file.processingFormat.channelCount)
    else {
      throw ScoringError("audio", "Use up to 30 seconds of mono or stereo audio at 8 to 96 kHz.")
    }
    // Both D1 audio models use 16 kHz mono samples.
    var processing = UserInput.AudioProcessing()
    processing.sampleRate = Self.modelSampleRate
    do {
      return .array(try await UserInput.Audio.url(url).asMLXArray(processing: processing))
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw ScoringError("audio", "Provide a readable audio clip.")
    }
  }

  private static func question(_ source: DecisionScorer.Question, name: String) throws
    -> DecisionQuestion
  {
    func description(_ value: JSONValue?) throws -> String? {
      switch value {
      case nil, .null: return nil
      case .string(let text): return text
      default: throw ScoringError("criteria", "Use text or null for a D1 description.")
      }
    }
    let instructions: String
    switch source.instructions {
    case nil, .null, .string(""): instructions = name
    case .string(let text): instructions = text
    default: throw ScoringError("instructions", "Use text instructions for D1.")
    }
    switch source.type {
    case .choice:
      guard case .object(let choices) = source.criteria, choiceRange.contains(choices.count) else {
        throw ScoringError("criteria", "Provide 2 to 255 D1 choices.")
      }
      let order = source.choiceOrder ?? choices.keys.sorted()
      guard order.count == choices.count, Set(order) == Set(choices.keys), !order.contains("")
      else {
        throw ScoringError(
          "choice_order", "List each of 2 to 255 distinct D1 choices in choice_order.")
      }
      let options = try order.map { try DecisionOption($0, description: description(choices[$0])) }
      return .choice(instructions, options: options)
    case .score:
      guard case .array(let levels) = source.criteria, scoreRange.contains(levels.count) else {
        throw ScoringError("criteria", "Provide 2 to 10 ordered score levels for D1.")
      }
      let labels = try levels.map { value -> String in
        guard case .string(let label) = value else {
          throw ScoringError("criteria", "Provide text for each D1 score level.")
        }
        return label
      }
      return .score(instructions, levels: labels)
    case .noul:
      guard case .object(let labels) = source.criteria ?? .object([:]),
        Set(labels.keys).isSubset(of: ["true", "false"])
      else {
        throw ScoringError("criteria", "Use true and false for D1 predicate descriptions.")
      }
      return try .bool(
        instructions, whenTrue: description(labels["true"]), whenFalse: description(labels["false"])
      )
    }
  }

  func response(_ result: DecisionResponse, questions: [DecisionRequest.NamedQuestion]) throws
    -> Data
  {
    var answers: [String: JSONValue] = [:]
    for (named, answer) in zip(questions, result.answers) {
      // MLX checks the probability sum to 1e-3. The broker checks to 1e-6 before rounding.
      let total = answer.probabilities.reduce(0, +)
      let shares = answer.probabilities.map { $0 / total }
      func distribution(_ labels: [String]) -> JSONValue {
        .object(Dictionary(uniqueKeysWithValues: zip(labels, shares.map(JSONValue.double))))
      }
      switch named.question.criteria {
      case .bool:
        // MLXDecisions returns false first and true second.
        answers[named.name] = .object(["type": .string("noul"), "noul": .double(shares[1])])
      case .choice(let options):
        guard case .choice(let choice) = answer.value else {
          throw DecisionError.invalidProbabilities("Expected a D1 choice.")
        }
        answers[named.name] = .object([
          "type": .string("choice"), "choice": .string(choice),
          "confidence": .double(answer.confidence / total),
          "probabilities": distribution(options.map(\.label)),
        ])
      case .score(let levels):
        let labels = levels.indices.map { String($0) }
        let legend = Dictionary(uniqueKeysWithValues: zip(labels, levels.map(JSONValue.string)))
        let score = shares.enumerated().reduce(0.0) { $0 + Double($1.offset) * $1.element }
        answers[named.name] = .object([
          "type": .string("score"), "score": .double(score), "legend": .object(legend),
          "confidence": .double(answer.confidence / total), "probabilities": distribution(labels),
        ])
      }
    }
    let output: [String: JSONValue] = [
      "model": .string(model), "readout": .string("d1"), "answers": .object(answers),
      "usage": .object(["input_tokens": .int(result.inputTokens), "output_tokens": .int(0)]),
    ]
    return try JSONEncoder().encode(output)
  }
}

// MARK: - DecisionJSON

extension DecisionJSON {
  /// Sort the keys because `JSONValue` does not preserve the order of object members.
  init(sorting value: JSONValue) {
    switch value {
    case .null: self = .null
    case .bool(let flag): self = .bool(flag)
    case .int(let number): self = .int(number)
    case .double(let number): self = .double(number)
    case .string(let text): self = .string(text)
    case .array(let items): self = .array(items.map { Self(sorting: $0) })
    case .object(let members):
      let ordered = members.sorted { $0.key < $1.key }
      self = .object(ordered.map { Member(key: $0.key, value: Self(sorting: $0.value)) })
    }
  }
}

// MARK: - DecisionScorer

extension DecisionScorer {
  func d1Answers(_ data: Data, container: DecisionContainer, imagesAllowed: Bool) async throws
    -> Data
  {
    let input = try JSONDecoder().decode(D1SystemOne.self, from: data)
    let request = try await input.request(
      imagesAllowed: imagesAllowed,
      audioAllowed: imagesAllowed && container.capabilities.media.contains(.audio))
    let questions = request.questions
    let options = DecisionExecutionOptions(
      tokenBudget: min(prefillSize, limit ?? prefillSize), maximumInputTokens: limit)
    do {
      let result = try await container.predict(request, options: options)
      try Task.checkCancellation()
      return try input.response(result, questions: questions)
    } catch let error as DecisionError {
      switch error {
      case .inputTooLong, .invalidProbabilities, .unsupportedModel, .missingToken:
        throw error
      case .invalidImage, .unsupportedMedia, .imagePlaceholderInText:
        throw ScoringError(
          "images", "Provide readable inline images without reserved image placeholders.")
      case .invalidAudio, .imagesWithAudio:
        throw ScoringError("audio", "Provide one readable inline audio clip without images.")
      case .missingState:
        throw ScoringError("state", "Provide a D1 state or at least one image.")
      default:
        throw ScoringError("questions", error.localizedDescription)
      }
    }
  }
}
