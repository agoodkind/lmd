# lmd

`lmd` is a macOS-native server and command-line toolkit for running local MLX models.

Core capabilities:

- `lmd-serve` listens on `localhost:5400` and serves an OpenAI-compatible HTTP API over local MLX models on disk.
- Just-in-time model routing spawns a dedicated model host process (using [SwiftLM](https://github.com/SharpAI/SwiftLM) for chat models) per loaded model, assigns ports from a pool, and evicts idle or excess processes under memory pressure.
- `lmd-serve` records thermal, battery, and power sensor time-series data in `memory.jsonl`.
- `lmd-tui` renders monitor, library, benchmark, and events tabs in raw terminal mode.
- `lmd-bench` runs long model comparison jobs that survive terminal disconnects.

See the complete list of features in [FEATURES.md](FEATURES.md).

## Install

Run `make install` to build and install binaries and register `lmd-serve` as a LaunchAgent. `lmd-serve` starts immediately and restarts automatically at every login.

`make install` installs five command-line binaries on disk.

Installed binaries:

| Binary | Role | Lifecycle |
|---|---|---|
| `lmd` | Dispatches `lmd serve`, `lmd tui`, `lmd bench`, and `lmd qa` to each matching sibling binary. | Runs when a user starts it. |
| `lmd-serve` | Runs HTTP routing and sensor sampling. During a fan-control moratorium, `lmd-serve` does not control fans. | Runs continuously as a LaunchAgent. |
| `lmd-tui` | Displays interactive monitor, library, bench, and events tabs. | Runs in foreground while open. |
| `lmd-bench` | Runs long benchmark jobs that survive terminal disconnects. | Runs in foreground or detached with `nohup`. |
| `lmd-qa` | Drives terminal interface tests across tmux, pty, and iTerm drivers. | Runs in CI. |

Read [operations.md](docs/operations.md) to operate and inspect a running `lmd` instance from another tool or agent.

## Configuration

Read [configuration.md](docs/configuration.md) for every `lmd-serve` configuration key, its type, its valid values, and its behavior. [io.goodkind.lmd.serve.plist.example](deploy/io.goodkind.lmd.serve.plist.example) sets default values. Because `lmd-serve` exits at startup when a LaunchAgent plist omits any required key, edit that plist or run `make install` instead of relying on code defaults.

`lmd` also reads `LMD_HOST` and `LMD_PORT` for commands such as `lmd status`, `lmd load`, and `lmd unload`.

## Embeddings

`POST /v1/embeddings` accepts an OpenAI-compatible JSON body containing `model`, `input` (a string or an array of strings), and an optional `encoding_format`. Do not set `stream` on embedding requests.

When `ModelCatalog` scans disk, `ModelCatalog.inferModelKind` in `SwiftLMRuntime` classifies each model as `chat` or `embedding`. `ModelCatalog.inferModelKind` inspects `sentence_bert_config.json`, `modules.json`, `config.json` architectures (including BERT family models and Snowflake Arctic Embed), `model_type` fields, and name patterns such as `embed` or `bge`.

`GET /v1/models` and `GET /swiftlmd/loaded` include a `kind` field (`chat` or `embedding`) for each entry. Chat requests targeting an embedding model ID return HTTP 400.

`SwiftLMEmbed` runs embedding inference in process using weights from model directories shared with chat models. Models with MLX-compatible embedder metadata use `MLXEmbedders`, and models with NVIDIA Mistral bidirectional SentenceTransformers metadata (such as `nvidia/NV-EmbedCode-7b-v1`) use `NVEmbeddingBackend`.

Run `lmd embed -h` followed by `lmd embed -m <id> -t "hello"` to test an embedding model from `lmd`.

## Observability

`lmd` exposes runtime state over HTTP on `localhost:5400` at `/swiftlmd/loaded`, `/swiftlmd/metrics`, and `/swiftlmd/traces`. Read [metrics.md](docs/metrics.md) for a field-by-field HTTP metrics reference.

Every component writes structured diagnostic logs to `os.Logger` under subsystem `io.goodkind.lmd`.

```sh
# Stream live informational logs.
log stream --subsystem io.goodkind.lmd --info

# Show Broker category logs from one hour ago until now.
log show --predicate 'subsystem == "io.goodkind.lmd" AND category == "Broker"' --last 1h

# Export 30 minutes of logs as NDJSON for automated parsing.
log show --subsystem io.goodkind.lmd --last 30m --style ndjson
```

`lmd` writes data artifacts (`memory.jsonl` and benchmark `results/*.json`) under `LMD_DATA_DIR`, separate from system logs. Read section 5 of [AGENTS.md](AGENTS.md) for Apple-native logging rules, and run `make lint` to run formatting and static-analysis checks.

Additional technical documentation:

- [nax.md](docs/nax.md) explains M5 accelerator (NAX) kernels and a 16-bit Metal JIT workaround.
- [quantization.md](docs/quantization.md) explains quantized embedding weights and deployment steps.

## Develop

Install Tuist and CMake with `brew install tuist cmake`, then run `make build` from a standard clone. During preparation, `lmd` downloads pinned upstream source archives for SwiftLM, `mlx-swift` (including its `mlx` and `mlx-c` submodules), and `mlx-swift-lm`, verifies each archive's SHA-256 checksum, and applies patches from [manifest.json](patches/manifest.json). SwiftPM and Tuist compile one shared set of local patched MLX sources for both `lmd` and SwiftLM.

Run `make prepare-sources` before opening a fresh checkout in an IDE.

After editing a patch, update `patches/manifest.json`:

1. Update the edited patch's `sha256` checksum.
2. Update `expected_tree` for that patch and for every later patch in that dependency's series with a changed Git tree.
3. Run `make prepare-sources` to verify that every patch and tree hash matches.

SwiftPM also resolves `macos-smc-fan` from its `main` branch.

Common development commands:

```sh
make build              # Run hybrid SwiftPM binary build and Xcode Metal library build.
make debug              # Build debug SwiftPM binaries without refreshing default.metallib.
make test               # Run unit, snapshot, and integration tests.
make lint               # Run formatting and static-analysis checks.
make tui-qa             # Run interactive TUI QA across tmux, pty, and iTerm drivers.
make run-tui            # Start lmd-tui in foreground.
make run-serve          # Start lmd-serve in foreground without launchd.
make restart-serve      # Reload lmd-serve binary under launchd.
make uninstall          # Remove installed binaries and LaunchAgent plist.
```

## Related projects

- [macos-smc-fan](https://github.com/agoodkind/macos-smc-fan) provides a Swift package that `lmd` links for fan policy types, although `lmd-serve` does not currently control fans.
- [Fan Curve](https://github.com/agoodkind/macos-fan-curve) runs as an independent LaunchAgent that controls fans during `lmd-serve`'s fan-control moratorium.
