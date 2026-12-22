# NAX accelerator kernels

lmd compiles the M5 GPU matrix-multiply accelerator (NAX) GEMM kernels ahead of time and loads those prebuilt kernels at runtime, because the macOS 26.5 Metal compiler miscompiles the runtime-compiled form. Without the prebuilt kernels, unquantized 16-bit models produce garbage output with no error, while the accelerator stays on the whole time.

## Why the prebuilt kernels exist

The accelerator's 16-bit matrix-multiply kernel is written against Apple's Metal 4 `mpp::tensor_ops`. On macOS 26.5 the Metal compiler miscompiles that kernel when it is compiled at runtime, so the result is NaN and the model emits token-salad. Compiling the same kernel source ahead of time from its `.metal` file is correct.

Quantized models are unaffected in practice: their matrix-multiply accumulates in float32 and their accelerator kernel is covered by the same prebuilt set. Only unquantized 16-bit weights (BF16 or FP16) surface the miscompile, and they do so silently.

## How the fix works

The build compiles the packaged NAX kernels ahead of time. It sets the host deployment target (`-mmacosx-version-min`), keeps the default Metal language standard, and uses `-fno-fast-math`. Forcing `-std=metal4.0` or omitting the deployment target reproduces the wrong 16-bit result. `buildNaxAotLibraries` owns the compiler flags.

MLX looks for precompiled 16-bit accelerator kernels in the `nax` directory beside the executable. When MLX cannot find a matching kernel, it compiles one at runtime. The startup log reports the directory and each kernel that MLX loads.

## Where the kernels live

Two processes need the prebuilt kernels, and each gets its own copy staged next to its binary at install.

- The in-process embedding and video hosts load from `<bin>/nax`. `buildNaxAotLibraries` builds these from lmd's `mlx-swift` and stages them through install and the release zip.
- The bundled SwiftLM chat binary loads from `<bin>/swiftlm/nax`. `build-swiftlm` builds these from SwiftLM's own `mlx-swift` submodule, so the chat kernels always match the MLX the chat binary links.

Both directories are additive: if the kernel source or the Metal compiler is absent, the directory stays empty and the runtime compiles the kernel itself, exactly as it did before.

## The accelerator stays enabled

LMD keeps the accelerator enabled. The precompiled kernels prevent the compiler error during 16-bit matrix multiplication.

## Verifying and diagnosing

Run an unquantized 16-bit chat model through the broker. A coherent reply, plus a `[nax-aot] ... loaded from steel_gemm_fused_nax.metallib` line in the SwiftLM log, confirms the prebuilt kernel path is active.

A regressed build shows the opposite: an unquantized 16-bit model returns garbage (repeated punctuation or unrelated tokens) with an HTTP 200 and no error, because the host silently compiled the miscompiled kernel at runtime. The usual cause is a missing or stale `nax/` directory beside the affected binary. Rebuild and reinstall so the current kernels stage next to the binary that loads them.
