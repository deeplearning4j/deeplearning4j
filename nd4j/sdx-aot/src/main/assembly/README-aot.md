# SDX AOT package (@PLATFORM@, @VARIANT@)

Ahead-of-time compiled (GraalVM native-image) export of the deeplearning4j Java
stack — no JVM required.

- `bin/sdx-llm` — CLI: `prepare`, `resolve`, `generate` (`--target`, `--stream`),
  `chat`, `import` (GGUF -> SDZ for the C runtime in the main SDX SDK package),
  `tokenize`, `info`, `vlm` (SmolDocling document extraction), `transcribe`
  (Whisper STT). Run with `--help`.
- `lib/libsdx_llm.*` — shared library exposing the ABI v2 `sdxLlm*` / `sdxVlm*` /
  `sdxAudio*` C API declared in `include/sdx_llm_c.h` (including multi-thread
  isolate attach/detach).
- `lib/` also carries the side-loaded native libraries (ND4J backend, BLAS,
  tokenizers, ffmpeg, JDK AWT/sound). Keep `bin/` and `lib/` siblings — the
  binaries resolve `../lib` at startup; `SDX_NATIVE_LIB_DIR` overrides.

Built by the `sdx-aot` Maven module (`-Psdx-aot,native`, plus `-Pcuda` or
`-Pvulkan` for GPU variants, or `src/main/scripts/build-desktop-aot-sdk.sh`).
See ADR 0109 in the deeplearning4j repository.
