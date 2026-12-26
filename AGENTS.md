# AGENTS.md

Operating manual for any agent working in this repo. Source-of-truth files own the lists. This file owns the rules.

---

## 1. What this repo is

`lmd` is a macOS-native LM Studio replacement. It ships an XPC broker (`lmd-serve`) registered as a per-user `LaunchAgent`, a CLI dispatcher (`lmd`), a TUI, a benchmark harness, and a TUI QA driver. Every target shares the `Sources/AppLogger` module and a strict os.Logger discipline. Distribution is bare codesigned and notarized CLIs, with no `.app` or `.pkg` yet.

The project targets Apple platforms only, declared by `platforms: [.macOS(...)]` in `Package.swift`. It uses Apple frameworks first: XPC for interprocess communication, `os.Logger` for logging, `OSSignposter` for performance, `launchd` for service lifecycle, and `notarytool` for distribution.

## 2. Sources of truth

Edit the source of truth, not this file.

| Concern | Authoritative file |
|---|---|
| SwiftPM targets, dependencies, Swift language modes | `Package.swift` |
| Tuist project (Xcode workspace, used only for `default.metallib`) | `Project.swift`, `Tuist.swift`, `Tuist/Package.swift` |
| Build, test, lint, install, sign, notarize implementation | `Tools/lmd-dev.swift` |
| Build, test, lint, install, sign, notarize entry points | `Makefile` (thin aliases over `Tools/lmd-dev.swift`) |
| Local-machine signing config (gitignored) | `config/signing.env` (template: `config/signing.env.example`) |
| SwiftLM chat backend | [Dependency preparation](Tools/prepare-sources/main.swift) and [SwiftLM build](Tools/lmd-dev/DevTool+SwiftLM.swift) |
| LaunchAgent plist | `deploy/io.goodkind.lmd.serve.plist.example` |
| CI build and test pipeline | `.github/workflows/ci.yml` |
| CI release pipeline (sign, notarize, tag, release) | `.github/workflows/release.yml` |
| Active design notes | `Documentation/Plans/*.md` |
| User-facing overview | `README.md` |
| Feature inventory | Update [FEATURES.md](FEATURES.md) when a feature changes or its merge status changes. |
| Using and observing a running lmd | `Documentation/Guides/Operations.md` |
| Quantized embedding weights and how to put them in production | `Documentation/Explanation/Quantization.md` |

If you find yourself enumerating targets, categories, or filenames in prose, link to the source of truth instead.

## 3. Architecture invariants

- `lmd-serve` runs as a singleton LaunchAgent registered under the `MachServices` entry `io.goodkind.lmd.control`. Every other executable connects to it over `XPCSession`, as defined in `Sources/SwiftLMControl/BrokerClient.swift`.
- New Swift files stamp `Created by <name> <<email>> on YYYY-MM-DD` from `git config user.name` and `git config user.email`. Do not copy a commit `Co-authored-by` identity into a file header. Do not hardcode a person name.
- Every client calls `client.close()` before its process exits, which calls `session.cancel(reason:)`. Skipping this call triggers an `_xpc_api_misuse` SIGTRAP at deinit.
- `XPCListener(service:)` works only under launchd. `Sources/lmd-serve/XPCControl.swift` checks `XPC_SERVICE_NAME` and throws a typed skip error when the process runs outside launchd, such as in tests or a foreground `make run-serve`. Do not bypass that guard.
- Do not write application logs to files. Every plist sets `StandardOutPath` to `/dev/null`, and operators read logs with `log stream --subsystem io.goodkind.lmd`. `StandardErrorPath` points at a real file under `~/Library/Logs/` so Swift runtime crash banners survive long enough to diagnose, because the os.Logger pipeline does not capture stderr. Those banners include `Fatal error:`, `Precondition failed:`, and native `SIGSEGV` from MLX or NIO.
- Keep `library` targets pure. Put long-lived state, sockets, file IO, and process spawning in `Sources/lmd-serve` or its dedicated subsystems, never in a `library` target.

### 3.1 Model-host processes and chat

The broker starts one model host per loaded model. Clients use the control service to ask the broker for work. The broker uses a separate XPC service to call each host and monitors the memory that each child process uses.

Embedding and video hosts run their models directly. The chat host starts SwiftLM and sends OpenAI requests over loopback HTTP. SwiftLM implements the response stream in its executable. Its library does not expose that server.

LMD registers Flint, Kimi K2, Kimi K3, Kimi K3.1 and DeepSeek V4 through the public text model registry. It registers text and vision models for MiniMax M3, DeepSeek V4.1 and GLM-5 Next. LMD registers vision models and processors for GLM-4V, including GLM-4.5V. LMD also registers Inkling, OCR and Qwen3 Omni. Inkling and Qwen3 Omni share the library's Qwen2 message formatter.

Register the models before opening a checkpoint. LMD registers MiMo V2 for text. The server uses the library's Flash-Next decoder for text and vision. LMD registers Qwen4 MoE separately for expert streaming, GGUF loading and per-request cache state.

LMD registers a Gemma 4 video processor. It uses the library's text and image processor and preserves the timestamps of frames that LMD already sampled. Qwen4 and MiniMax M3 use the same frame sampling code.

LMD builds the DeepSeek OCR decoder with the model library's attention and expert layers. The Unlimited OCR loader checks the local tokenizer. Register the GGUF vision loader before opening a multimodal GGUF checkpoint.

The server and embedding host register ModernBERT. The embedding host also registers SigLIP and Qwen2 code embeddings.

LMD implements scoring, sampling penalties and prompt storage. It validates recurrent cache dimensions before restoring a prompt. The model library checks whether the cache format supports that operation.

LMD checks the checkpoint architecture before loading a decision model. It uses the library's loader for D1 and D1 Omni. LMD implements grouped scoring for the LFM3 variants.

SwiftLM binds the listening socket, manages the live model and writes streaming responses. LMD registers the routes, validates requests and selects a batcher. It counts tokens before SwiftLM decodes them into text. A fragment can include several tokens. DFlash reports the terminal token separately. The server excludes that token from completion and reasoning counts.

### 3.2 Build SwiftLM

Run `make prepare-sources` to reconstruct the dependencies from the pinned archives. The preparation tool checks each patch against its checksum and verifies the resulting Git tree. On macOS it also runs the `mlx-swift` kernel generator and verifies the generated files. Edit the original sources in LMD. The next preparation replaces the generated files.

The build patches link each feature to its compilation target. SwiftLM compiles [LMD's server extensions](Packages/Inference/) with its request and draft types. The model library compiles [LMD's model extensions](Packages/LMDModels/Sources/) with its decoder layers, cache updates and sampling state. Keep upstream edits limited to integration points and required compatibility fixes. The SwiftLM build excludes the upstream benchmark and audio profiling examples that require different model APIs.

Run `make build` to stage the SwiftLM executable, its Metal library and the GGML license. [LMDGGUF](Packages/LMDGGUF/) supplies the license, maps checkpoint files, validates tensor layouts, decodes weights on the CPU and estimates temporary memory. [LMDWeights](Packages/LMDWeights/) implements Qwen4 layers, expert reads and GGUF tensor conversion with MLX.

The server uses [LMDModels](Packages/LMDModels/) for vision and decision scoring. It uses the model library's draft iterator for multi-token prediction. The draft tests use checkpoint configurations from LMD and inspect the library's cache with a test-only import.

Compile the expert streaming settings in MLXInferenceCore. Both the inference engine and the server read those settings. The SwiftLM target compiles LMD's command options and route handlers alongside the executable's internal request types. LMD observes the library's token loop to report usage and token probabilities. LMDServing combines Qwen4 cache rows for draft verification.

When the server selects an attention format, LMD registers its cache types with the model library. The library uses this registry to create new layers and reopen saved prompts.

Before reusing a binary, the build checks the dependency versions, the linked sources and each local package manifest. Keep the model host and SwiftLM on the same MLX revisions.

## 4. Build and toolchain

`Package.swift` sets the Swift tools version. Match it locally by using the Xcode that bundles that Swift release, and match it in the CI runner choice.

CI runs on the GitHub macOS runner that bundles the Xcode release matching `swift-tools-version`. When bumping `swift-tools-version`, update `runs-on` in both workflows in the same commit. A mismatch causes `sending` or strict-concurrency errors that pass locally and fail on CI.

`make build` runs a hybrid build, because neither builder alone produces a usable binary:

- SwiftPM (`swift build -c release`) links `swift-nio` with the resilient layout the Swift runtime expects, but cannot compile `.metal` shaders.
- Tuist with xcodebuild compiles `.metal` into `default.metallib` inside `mlx-swift_Cmlx.bundle`, but produces executables that crash on the first socket allocation. The crash is `swift_allocObject` with null `ManagedAtomic<Bool>` metadata; see vapor/vapor#3369.
- `Tools/lmd-dev.swift` orchestrates both, then stages the SwiftPM binaries and the Xcode-built bundle into `Products/Build/Release/`. `make install` reads only from that staging directory.

`make debug` runs the SwiftPM half only, producing unoptimized binaries with no metallib refresh. `make test` runs the full suite through Tuist. There is no aggregate `make check` target; the CI workflow defines the canonical battery of build, test, and smoke.

## 5. Logging policy

Every target in this repository must follow this logging policy without exception.

### 5.1 Initialization

Every executable's `main.swift` calls `AppLogger.bootstrap(subsystem: "io.goodkind.lmd")` as its first executable statement. `bootstrap` is idempotent and never throws.

After `AppLogger.bootstrap`, every executable that depends on a `swift-log` package also calls `LoggingSystem.bootstrap`. That installs the `AppLogger` backend, so transitive `swift-log` events route to `os.Logger`.

### 5.2 Subsystem and category

The subsystem is exactly `io.goodkind.lmd`, one for the whole repo. Do not invent per-target subsystems.

Every source file declares exactly one logger:

```swift
private let log = AppLogger.logger(category: "ModelRouter")
```

Category names are PascalCase and map one-to-one with the file's logical type or module. Generic categories such as `app`, `misc`, or `default` are not acceptable.

Construct `Logger(subsystem:...)` only inside `Sources/AppLogger/`. Constructing it anywhere else violates this policy.

### 5.3 Privacy annotations

Every interpolated value requires an explicit privacy annotation. Default-private is forbidden because it renders as `<private>` in release.

- Use `.public` for model names, port numbers, file paths, durations, counts, enum values, error kinds, request IDs, and event names.
- Use `.private` for prompt text, model outputs, and anything user-proprietary.
- Use `.private(mask: .hash)` for stable correlation IDs derived from personal data.

### 5.4 Levels

| API | Use for |
|---|---|
| `log.debug` | High-frequency inner-loop events, discarded by default in release. |
| `log.info` | Operational events worth remembering, not surfaced. |
| `log.notice` | Operator-visible events: request proxied, model loaded, bench cell completed. |
| `log.error` | Recoverable failures where the process continues. |
| `log.fault` | A violated invariant, on a path that should be impossible. |

Apple provides no `.warn` level. Do not gate log calls behind `#if DEBUG`. Raise the level at runtime instead with `sudo log config --subsystem io.goodkind.lmd --mode level:debug`.

### 5.5 Call site discipline

Replace every `print`, `NSLog`, `debugPrint`, `dump`, and `FileHandle.standardError.write` with the matching `log.<level>(...)` call. The sole exception is CLI command output the user explicitly asked for, which may write to `FileHandle.standardOutput`.

Log every state mutation: inner loops at `.debug`, transitions at `.info` or `.notice`.

Name events in `<noun>.<verb>` dot notation, such as `model.loaded`, `router.request_accepted`, and `xpc.session_closed`.

Use structured interpolation. Never pre-concatenate strings or use `String(format:)`.

### 5.6 Signposts

Any code path that can exceed roughly 50ms of wall time brackets itself with `OSSignposter`, so Instruments and `xctrace record` can read it. Use a dedicated signposter for the `Performance` category. Do not measure and log with `CFAbsoluteTimeGetCurrent()` when a signpost expresses the same thing.

### 5.7 Verification

The lint gates check the owned Swift sources, meaning `Sources`, `Tests`, and `Tools/lmd-dev` as listed in `SWIFT_SOURCE_ROOTS`, against the repo's shared SwiftLint, format, dead-code, and swiftcheck rules. They must exit clean before any commit that modifies Swift files.

## 6. Concurrency

`Package.swift` enables strict concurrency on every first-party target. Anything captured into a `Task.detached` or a `@Sendable` closure must be `Sendable`, or marked `nonisolated(unsafe)` with a comment justifying it.

Older Swift point releases enforce this more strictly than newer ones, so a clean local build does not guarantee a clean CI build. Treat `.github/workflows/ci.yml` as ground truth.

## 7. Tests

- Tests live under `Tests/`, named `<TargetName>Tests` to match the convention `Package.swift` declares.
- Snapshot tests for the TUI regenerate goldens with `make snapshot-update`.
- Integration tests that need a live broker check `LMD_XPC_USE_LAUNCHD_DAEMON=1` and skip otherwise. Do not change a test to spawn `lmd-serve` itself, because that path traps inside `XPCListener`.
- The HTTP smoke test lives in `Tools/lmd-dev.swift` as the `smoke` and `video-smoke` subcommands, invoked through `make smoke` and `make video-smoke`. There are no shell-script smoke runners.

## 8. Distribution

Two parallel pipelines share one identity and one team, and both run through `Tools/lmd-dev.swift`.

For local builds, `make dist` runs `make build`, then `lmd-dev sign`, then `lmd-dev notarize`. It reads identity, team, bundle prefix, and notary keychain profile from `config/signing.env`. Create the keychain profile once with `make notary-setup`.

In CI, `.github/workflows/release.yml` runs on every push to `main` and supports manual dispatch. It imports a single-identity `.p12` from secrets into a temporary keychain with `lmd-dev ci-import-cert`, signs with `lmd-dev ci-sign`, and notarizes with `lmd-dev ci-notarize` using App Store Connect API key credentials. Main pushes publish stable releases with UTC calendar tags in `yy.m.d` form. If that day's base tag exists, the workflow appends the next `-rN` revision. Manual dispatch can instead select a prerelease, tagged `<yy.m.d>-pre.<YYYYMMDDHHmm>+<sha>`. Each release attaches the notarized zip.

Bare CLI binaries cannot run `stapler staple`, which causes first-launch Gatekeeper checks to query Apple servers over the network. Wrapping into a `.pkg` would allow offline distribution, and that remains an open task.

### 8.1 GitHub Actions secrets

The release pipeline requires these secrets on the repo. The `env:` blocks in `.github/workflows/release.yml` reference these names.

| Secret | Source |
|---|---|
| `APPLE_DEVELOPER_ID_P12_BASE64` | base64 of a single-identity Developer ID Application .p12 |
| `APPLE_DEVELOPER_ID_P12_PASSWORD` | import password for that .p12 |
| `APPLE_CODE_SIGN_IDENTITY` | SHA1 of the identity to use, which disambiguates duplicates |
| `APPLE_TEAM_ID` | 10-character team identifier |
| `APPLE_API_KEY_P8_BASE64` | base64 of `AuthKey_<keyid>.p8` from App Store Connect |
| `APPLE_API_KEY_ID` | 10-character key id |
| `APPLE_API_ISSUER_ID` | issuer UUID |

The .p12 must contain exactly one identity, because a full keychain export exceeds the GitHub 48KB secret limit. Extract a single identity using `openssl pkcs12` with `-legacy`.

## 9. Service lifecycle

- `make install` copies binaries into `~/Library/Application Support/io.goodkind.lmd/bin`, renders the LaunchAgent plist into `~/Library/LaunchAgents`, and bootstraps it under the GUI session.
- `make restart-serve` is the right command after a rebuild during development. It runs `launchctl kickstart -k`, which picks up the new binary without a full bootout and bootstrap cycle.
- `make uninstall` reverses install in the correct order: bootout, then remove the plist, then remove the binaries.

## 10. Conventions for new code

- A new executable target needs three entries that must agree: an `.executableTarget` in `Package.swift`, a `commandLineTarget` in `Project.swift`, and an entry in the `productBinaries` array in `Tools/lmd-dev.swift`.
- A new library target needs a `.target` in `Package.swift` and a `frameworkTarget` in `Project.swift`, plus a `.testTarget` in both when it needs tests. No other ceremony.
- A new file starts with `private let log = AppLogger.logger(category: "...")`, before any other declaration.
- A new plist under `deploy/` sets `StandardOutPath` to `/dev/null` and `StandardErrorPath` to a real file under `~/Library/Logs/`, so Swift runtime crash banners survive.
- Cross-language scripts live in their own files with the matching extension, such as `.sh` or `.py`, and are invoked from Swift, Make, or another shell. Do not inline a script through a heredoc. The lmd codebase itself targets pure Swift without a shell driver, per `Documentation/Plans/VideoRoutingFinalDecision.md`. This rule covers only the cases where calling another language is unavoidable.

## 11. Anti-patterns to reject on sight

- `Logger(subsystem: "io.goodkind.lmd", category: ...)` outside `Sources/AppLogger/`.
- `print`, `NSLog`, or `debugPrint` anywhere in `Sources/` outside `Sources/AppLogger/`.
- A new subsystem string anywhere.
- A `.warn` log call, which does not exist in Apple's API.
- File-based logging: a `FileHandle` writing diagnostic output, a `.log` path written from Swift, or a plist `StandardOutPath` pointing at a real path. The `StandardErrorPath` exception exists only to catch Swift-runtime crash banners that bypass `os.Logger`. Do not write to stderr from application code.
- A `swift build` invocation that does not go through `make build`, `make debug`, or the workflows. The Make targets and `Tools/lmd-dev.swift` are the contract.
- A certificate SHA1 typed inline in a script. The Make target reads from `config/signing.env` and CI reads from secrets. Never both.
- An XPC client that does not call `close()`, or `defer { client.close() }`, before its enclosing scope exits.

## 12. Stacks, dependency patches, and tests

Each pull request in an unmerged stack is a layer. Each file under [patches/](patches/) is also a layer in its dependency's patch series.

### 12.1 Stack and patch layers

- Introduce each new change, configuration, or design in its final shape on its first appearance in the stack.
- Do not modify, fix, replace, or delete code or configuration that an earlier unmerged layer introduced. Edit or amend the owning layer directly, rebase every dependent layer above it, and regenerate affected entries in [patches/manifest.json](patches/manifest.json).
- Split layers by feature according to the combined diff against the base branch or upstream commit. Do not split layers by work session or editing order.
- Compare each layer diff against the combined diff before submission. Collapse any pair of changes where one layer adds code and a later layer rewrites or deletes it.
- A later layer may modify code that already exists on the base branch or upstream commit. A later layer may also call an interface from an earlier layer without rewriting that earlier layer's implementation.

The table below contrasts violating and compliant layer splits.

Layer examples:

| Bad | Good |
|---|---|
| Add `0004-prompt-cache.patch` in the first layer with a hardcoded 512 MB disk limit, then add `0009-fix-cache-limit.patch` in the second layer to replace that constant with a configurable flag. | Edit `0004-prompt-cache.patch` in the first layer to accept the configurable flag directly. Rebase the second layer onto the updated branch and regenerate the patch manifest hashes. |
| Split a stack into `day1-wip` and `day2-cleanup`, where the second layer deletes temporary logging added in the first. | Inspect the combined diff against `main`. Split the stack into one layer for prompt cache persistence and one layer for expert streaming, omitting intermediate code. |
| Add `EvictionPolicy.swift` in the first layer using a linear scan, then rewrite that file into a heap in the second layer while the first layer remains open. | Add `EvictionPolicy.swift` in the first layer using a heap. In the second layer, edit `ModelRouter.swift` from `main` to invoke `EvictionPolicy` without changing the earlier file. |

### 12.2 Dependency patches

- Inspect the upstream default branch directly before authoring a patch. If upstream already ships the change, update the pinned commit in the patch manifest instead of adding a patch.
- Do not patch a dependency when `lmd` can perform the work through a public API, such as a model registry, or inside an `lmd` helper process.
- Include a patch in the patch manifest only when `lmd` production code calls every symbol, behavior, and command-line option that the patch adds. Delete any patch that adds symbols, behavior, or options that `lmd` production code does not call.
- When a patch adds a SwiftLM command-line option, `lmd` production code must pass that option.
- Start each retained patch with a comment that explains why LMD needs the dependency change. Link each related upstream issue and explain which part of the change it concerns.
- Reject speculative code, unused helpers, and uncalled fallbacks in patches.
- When a pull request adds, edits, or removes a patch under [patches/SwiftLM/](patches/SwiftLM/), update sections 3.1 and 3.2 in the same pull request to match the active patch set.

The table below contrasts avoidable or stale patches with valid dependency changes.

Dependency patch examples:

| Bad | Good |
|---|---|
| Add `0012-qwen3-rope.patch` against an older `mlx-swift-lm` pin without checking the upstream default branch, duplicating a RoPE fix that upstream already merged. | Inspect the upstream default branch first. When upstream already contains the RoPE commit, advance `upstream_commit` in the patch manifest instead of adding a patch. |
| Patch internal loader code in `mlx-swift-lm` to register a custom embedding architecture even though `ModelTypeRegistry` exposes a public registration method. | Register the custom embedding architecture from `lmd` startup code through `ModelTypeRegistry` without patching the dependency. |
| Patch `Server.swift` to add `--turbo-kv-bits` and a fallback parser. Leave the flag unused in `lmd-model-host`. | Patch `Server.swift` to add `--prompt-cache-disk-mb`. Pass that option from `lmd-model-host` in the same pull request. |
| Add `patches/SwiftLM/0002-batch-limits.patch` while section 3.2 still claims that `lmd` does not modify SwiftLM. | Update sections 3.1 and 3.2 in the same pull request that adds `patches/SwiftLM/0002-batch-limits.patch` to match the active patch set. |

### 12.3 Automated tests

- Add a test only when a change alters observable runtime behavior, fixes a confirmed defect that could recur, or changes a public contract. Do not add tests for documentation, formatting, metadata, mechanical refactors, static content checks, or guarantees that the compiler or linter already enforces.
- Run the `lmd` production code path under review and assert an outcome visible to a caller, operator, or downstream system.
- Every test must run under at least one of these runners:
  - `make test`
  - a CI workflow under [.github/workflows/](.github/workflows/)
  - an `lmd` command
  - a protection selector in the patch manifest
- Run that command or protection selector to confirm it executes the test before claiming coverage. Delete any test that those runners do not execute, that tests removed behavior, or that still passes when the protected behavior breaks.
- Inject dependencies at the boundary under test and replace clocks, timers, sleeps, retries, and backoff with controllable fakes. Do not sleep in tests or wait on real network, disk, or process latency when an injectable seam can run the same control flow.

The table below contrasts ineffective tests with verified, deterministic tests.

Test examples:

| Bad | Good |
|---|---|
| Add a test that reads `Package.swift` from disk to check for a literal string, or asserts that a compiler-checked `enum` case exists. | Add a test that sends an oversized batch to `ModelRouter` and asserts that it rejects the request with the expected error. |
| Add `ForkCacheTests.swift` inside a dependency patch without registering its selector in the patch manifest, or assert a non-nil result that passes on error paths too. | Register `MLXLMTests/MLXTestingSuite/ForkCacheCompatibilityTests` in the patch manifest and run the protection command. Assert decoded cache values that fail when the encoder breaks. |
| Call `Task.sleep` for five seconds in a timeout test, or start a live HTTP server against a real model directory to test retry backoff. | Inject a fake clock and an in-memory stub client into the retry loop. Advance the fake clock past the deadline immediately and assert the retry count and error. |

## 13. When in doubt

1. Read `Package.swift` for the target graph.
2. Read `Makefile` for the canonical commands.
3. Read `.github/workflows/*.yml` for the canonical CI commands.
4. Read `Documentation/Plans/*.md` for the latest design intent on the subsystem you are modifying.
5. Re-read this file and find the rule you were about to violate.
