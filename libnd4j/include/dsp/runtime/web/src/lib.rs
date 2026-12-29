/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! `sdx-web-runtime` — Fully executable WebAssembly + WebGPU runtime for SDX `.sdz` bundles.
//!
//! Compiles to both:
//! - Native headless targets (`wgpu` over Vulkan/Metal/D3D12) for CLI execution and CI parity tests
//! - Browser/Edge WebAssembly (`wasm32-unknown-unknown` + `wgpu` WebGPU) with zero JVM/libnd4j deps

pub mod executor;
pub mod f16_gemv_fusion;
pub mod plan;
pub mod sdz;
pub mod spirv_to_wgsl;
pub mod tokenizer;

#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
pub mod wasm_api;

pub use executor::{ExecutionReport, WebGpuExecutor};
pub use plan::{
    WebBufferDesc, WebBufferKind, WebDType, WebDispatchBinding, WebPlan, WebShaderBindingDesc,
    WebShaderBindingKind, WebShaderDesc, WebShaderFormat, WebStepDesc, WebWeightDesc,
    WebWeightStorage,
};
pub use sdz::{ByteRangeSource, InMemorySdzSource, SdnbHeader, SdzArchive, SdzEntryMeta};
pub use spirv_to_wgsl::{compile_spirv_to_wgsl, CompiledWgsl};
pub use tokenizer::{
    extract_last_position_logits, sample_next_token, ChatMessage, ChatTemplateStyle, WebTokenizer,
};
