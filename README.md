# lmd

`lmd` is a macOS-native server and command-line toolkit for running local MLX models.

Core capabilities:

- The broker listens on `localhost:5400` and serves an OpenAI-compatible HTTP API over local MLX models on disk.
- Just-in-time model routing spawns a dedicated model host process (using [SwiftLM](https://github.com/SharpAI/SwiftLM) for chat models) per loaded model, assigns ports from a pool, and evicts idle or excess processes under memory pressure.
- The sensor sampler records thermal, battery, and power time-series data in `memory.jsonl`.
- The interactive terminal interface renders monitor, library, benchmark, and events tabs in raw terminal mode.
- The benchmark orchestrator runs long model comparison jobs that survive terminal disconnects.

## Install

Run `make install` to build and install the binaries and register the `lmd-serve` LaunchAgent. The broker starts immediately and restarts automatically at every login.

The installation places five command-line binaries on disk.

Installed binaries:

| Binary | Role | Lifecycle |
|---|---|---|
| `lmd` | Dispatches `lmd serve`, `lmd tui`, `lmd bench`, and `lmd qa` to the matching sibling binary. | Runs when a user starts it. |
| `lmd-serve` | Runs the HTTP broker and sensor sampler. During the current moratorium, `lmd-serve` does not control fans. | Runs continuously as a LaunchAgent. |
| `lmd-tui` | Displays the interactive monitor, library, bench, and events dashboard. | Runs in the foreground while open. |
| `lmd-bench` | Orchestrates long-running benchmark jobs that survive terminal disconnects. | Runs in the foreground or detached with `nohup`. |
| `lmd-qa` | Drives terminal interface tests across tmux, pty, and iTerm drivers. | Runs in CI. |

Read [operations.md](docs/operations.md) to operate and inspect a running `lmd` instance from another tool or agent.

## Configuration

Read [configuration.md](docs/configuration.md) for every `lmd-serve` configuration key, its type, its valid values, and its behavior. The template at [io.goodkind.lmd.serve.plist.example](deploy/io.goodkind.lmd.serve.plist.example) sets the default values. Because `lmd-serve` exits at startup when the plist omits any required key, edit the LaunchAgent plist or run `make install` instead of relying on code defaults.

The `lmd` client dispatcher also reads `LMD_HOST` and `LMD_PORT` for commands such as `lmd status`, `lmd load`, and `lmd unload`.

## Embeddings

`POST /v1/embeddings` accepts an OpenAI-compatible JSON body containing `model`, `input` (a string or an array of strings), and an optional `encoding_format`. Do not set `stream` on embedding requests.

When the model catalog scans disk, `ModelCatalog.inferModelKind` in `SwiftLMRuntime` classifies each model as `chat` or `embedding`. The classifier inspects `sentence_bert_config.json`, `modules.json`, `config.json` architectures (including the BERT family and Snowflake Arctic Embed), `model_type` fields, and name patterns such as `embed` or `bge`.

`GET /v1/models` and `GET /swiftlmd/loaded` include a `kind` field (`chat` or `embedding`) for each entry. Chat requests targeting an embedding model ID return HTTP 400.

`SwiftLMEmbed` runs embedding inference in process using weights from the same model directories as chat models. Models with MLX-compatible embedder metadata use `MLXEmbedders`, and models with NVIDIA Mistral bidirectional SentenceTransformers metadata (such as `nvidia/NV-EmbedCode-7b-v1`) use the native NVIDIA embedding backend.

Run `lmd embed -h` followed by `lmd embed -m <id> -t "hello"` to test an embedding model from the dispatcher.

## Observability

`lmd` exposes runtime state over HTTP on `localhost:5400` at `/swiftlmd/loaded`, `/swiftlmd/metrics`, and `/swiftlmd/traces`. Read [metrics.md](docs/metrics.md) for the field-by-field HTTP metrics reference.

Every component writes structured diagnostic logs to `os.Logger` under the subsystem `io.goodkind.lmd`.

```sh
# Stream live informational logs.
log stream --subsystem io.goodkind.lmd --info

# Show Broker category logs from the last hour.
log show --predicate 'subsystem == "io.goodkind.lmd" AND category == "Broker"' --last 1h

# Export the last 30 minutes as NDJSON for automated parsing.
log show --subsystem io.goodkind.lmd --last 30m --style ndjson
```

`lmd` writes data artifacts (`memory.jsonl` and benchmark `results/*.json`) under `LMD_DATA_DIR`, separate from system logs. Read section 5 of [AGENTS.md](AGENTS.md) for the Apple-native logging policy, and run `make lint` to execute the shared formatting and static-analysis checks.

Additional technical documentation:

- [nax.md](docs/nax.md) covers M5 accelerator (NAX) kernels and the 16-bit Metal JIT workaround.
- [quantization.md](docs/quantization.md) covers quantized embedding weights and deployment steps.

## Develop

Install Tuist and CMake with `brew install tuist cmake`, then run `make build` from a standard clone. During preparation, `lmd` downloads pinned upstream source archives for SwiftLM, `mlx-swift` (including its `mlx` and `mlx-c` submodules), and `mlx-swift-lm`, verifies each archive's SHA-256 checksum, and applies the patches in [manifest.json](patches/manifest.json). SwiftPM and Tuist compile the same local patched MLX sources for both `lmd` and SwiftLM.

Run `make prepare-sources` before opening a fresh checkout in an IDE. After editing a patch, update its SHA-256 checksum and expected Git tree in the patch catalog so the next build applies the revised series. SwiftPM also resolves `macos-smc-fan` from its `main` branch.

Common development commands:

```sh
make build              # Run the hybrid SwiftPM binary build and Xcode Metal library build.
make debug              # Build debug SwiftPM binaries without refreshing the Metal library.
make test               # Run unit, snapshot, and integration tests.
make lint               # Run formatting and static-analysis checks.
make tui-qa             # Run interactive TUI QA across tmux, pty, and iTerm drivers.
make run-tui            # Start the TUI in the foreground.
make run-serve          # Start the broker in the foreground without launchd.
make restart-serve      # Reload the broker binary under launchd.
make uninstall          # Remove installed binaries and the LaunchAgent.
```

## Related projects

- [macos-smc-fan](https://github.com/agoodkind/macos-smc-fan) provides the Swift package that the fan policy library links against, although `lmd-serve` does not currently control fans.
- [Fan Curve](https://github.com/agoodkind/macos-fan-curve) runs as an independent LaunchAgent that controls fans during the current moratorium.
