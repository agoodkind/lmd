# lmd

LMD runs NVIDIA bidirectional Mistral embeddings and local video inference on Apple silicon. Each model runs in a separate process. The broker manages memory and throttles work on battery power.

See the complete list of features in [FEATURES.md](FEATURES.md).

## Install

Run `make install` to build and install binaries and register `lmd-serve` as a LaunchAgent. `lmd-serve` starts immediately and restarts automatically at every login.

The command line client controls the broker over XPC. The broker starts a model host when a request needs one.

Read [Operations.md](Documentation/Guides/Operations.md) to operate and inspect a running `lmd` instance from another tool or agent.

## Configuration

LMD reads `config.toml` from its user configuration directory and uses built-in defaults for omitted settings. The [configuration reference](Documentation/Reference/Configuration.md) lists the settings and explains when edits take effect.

## Embeddings

`POST /v1/embeddings` accepts an OpenAI-compatible JSON body containing `model`, `input` (a string or an array of strings), and an optional `encoding_format`. Do not set `stream` on embedding requests.

LMD accepts checkpoints such as `nvidia/NV-EmbedCode-7b-v1` with mean pooling. The model host returns normalized vectors in input order.

Run `lmd embed -h` followed by `lmd embed -m <id> -t "hello"` to test an embedding model from `lmd`.

## Observability

`lmd` exposes runtime state over HTTP on `localhost:5400` at `/swiftlmd/loaded`, `/swiftlmd/metrics`, and `/swiftlmd/traces`. Read [Metrics.md](Documentation/Reference/Metrics.md) for a field-by-field HTTP metrics reference.

Every component writes structured diagnostic logs to `os.Logger` under subsystem `io.goodkind.lmd`.

```sh
# Stream live informational logs.
log stream --subsystem io.goodkind.lmd --info

# Show Broker category logs from one hour ago until now.
log show --predicate 'subsystem == "io.goodkind.lmd" AND category == "Broker"' --last 1h

# Export 30 minutes of logs as NDJSON for automated parsing.
log show --subsystem io.goodkind.lmd --last 30m --style ndjson
```

- [Quantization.md](Documentation/Explanation/Quantization.md) explains quantized embedding weights and deployment steps.

## Develop

Install Tuist, CMake and XcodeGen with `brew install tuist cmake xcodegen`. Run `make build` with Xcode and the Metal toolchain. SwiftPM and Tuist use the MLX revisions in the [patch manifest](patches/manifest.json).

Run `make prepare-sources` before opening a fresh checkout in an IDE.

The build applies one Metal allocator patch. A separate package manifest change makes the model library use that local MLX build. After changing a patch, update its checksum and expected Git tree. Run `make prepare-sources` to verify both.
```sh
make build              # Run hybrid SwiftPM binary build and Xcode Metal library build.
make test               # Run developer tool and Swift package tests.
make check              # Check formatting and static analysis.
make run-serve          # Start lmd-serve in foreground without launchd.
make restart-serve      # Reload lmd-serve binary under launchd.
make uninstall          # Remove installed binaries and LaunchAgent plist.
```
