import CoreGraphics
import CoreML
import CoreText
import Foundation
import Metal
import Vision

func render(_ text: String) -> CGImage {
  let context = CGContext(
    data: nil, width: 720, height: 180, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpaceCreateDeviceRGB(),
    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  context.setFillColor(CGColor(gray: 1, alpha: 1))
  context.fill(CGRect(x: 0, y: 0, width: 720, height: 180))
  let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 68, nil)
  let label = NSAttributedString(
    string: text, attributes: [.init(kCTFontAttributeName as String): font])
  context.textPosition = CGPoint(x: 50, y: 60)
  CTLineDraw(CTLineCreateWithAttributedString(label), context)
  return context.makeImage()!
}

func explain(_ error: any Error) -> String {
  let value = error as NSError
  return "\(String(reflecting: type(of: error))) \(error) | domain=\(value.domain) "
    + "code=\(value.code) info=\(value.userInfo)"
}

func attempt(_ name: String, _ body: () async throws -> [String]) async {
  let start = Date()
  do {
    let lines = try await body()
    print("PASS \(name) \(lines) \(Date().timeIntervalSince(start))s")
  } catch {
    print("FAIL \(name) \(Date().timeIntervalSince(start))s\n     \(explain(error))")
  }
}

func lines(_ observations: [RecognizedTextObservation]) -> [String] {
  observations.compactMap { $0.topCandidates(1).first?.string }
}

func useCPU(_ request: inout RecognizeTextRequest) {
  for (stage, devices) in request.supportedComputeStageDevices {
    for device in devices {
      if case .cpu = device { request.setComputeDevice(device, for: stage) }
    }
  }
}

@main
struct Diagnose {
  static func main() async {
    setvbuf(stdout, nil, _IONBF, 0)
    let image = render("SAMPLE 482")
    print("Metal device: \(MTLCreateSystemDefaultDevice()?.name ?? "missing")")
    print("Core ML devices: \(MLComputeDevice.allComputeDevices)")
    print("Stages: \(RecognizeTextRequest().supportedComputeStageDevices)")

    var lmd = RecognizeTextRequest()
    lmd.recognitionLevel = .accurate
    lmd.automaticallyDetectsLanguage = true

    await attempt("cpu, new request before any other") {
      var request = RecognizeTextRequest()
      request.recognitionLevel = .accurate
      request.automaticallyDetectsLanguage = true
      useCPU(&request)
      return lines(try await request.perform(on: image))
    }
    await attempt("lmd first attempt") { lines(try await lmd.perform(on: image)) }
    await attempt("lmd cpu retry, copied request") {
      var copy = lmd
      useCPU(&copy)
      return lines(try await copy.perform(on: image))
    }
    await attempt("cpu, new request after a failure") {
      var request = RecognizeTextRequest()
      request.automaticallyDetectsLanguage = true
      useCPU(&request)
      return lines(try await request.perform(on: image))
    }
    await attempt("default request") {
      lines(try await RecognizeTextRequest().perform(on: image))
    }
    await attempt("cpu, no language detection or correction") {
      var request = RecognizeTextRequest()
      request.automaticallyDetectsLanguage = false
      request.usesLanguageCorrection = false
      request.recognitionLanguages = [Locale.Language(identifier: "en-US")]
      useCPU(&request)
      return lines(try await request.perform(on: image))
    }
    await attempt("fast level") {
      var request = RecognizeTextRequest()
      request.recognitionLevel = .fast
      return lines(try await request.perform(on: image))
    }
    for revision in VNRecognizeTextRequest.supportedRevisions {
      await attempt("older API, revision \(revision)") {
        let request = VNRecognizeTextRequest()
        request.revision = revision
        request.recognitionLevel = .accurate
        try VNImageRequestHandler(cgImage: image).perform([request])
        return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
      }
    }
    await attempt("lmd first attempt again") { lines(try await lmd.perform(on: image)) }
  }
}
