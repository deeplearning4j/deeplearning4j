/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! End-to-end tests for `sdx-web-runtime`:
//!   1. SDZ (ZIP) + SDNB big-endian 32-byte header + STORED byte-range streaming
//!   2. SDWP v1 binary plan round-trip
//!   3. Real SPIR-V 1.3 -> Naga -> validated WGSL compilation & uniformity verification
//!   4. Full executable 2-layer MLP (.sdz with STORED .sdnb weight shard + SDWP plan.bin +
//!      colored intermediate arena + RuntimeShapeTable uniform + SPIR-V & WGSL compute kernels)
//!      executed on real GPU via `wgpu` with exact numerical parity vs CPU reference.

use std::sync::Arc;

use sdx_web_runtime::executor::WebGpuExecutor;
use sdx_web_runtime::plan::{
    WebBufferDesc, WebBufferKind, WebDType, WebDispatchBinding, WebPlan, WebShaderBindingDesc,
    WebShaderBindingKind, WebShaderDesc, WebShaderFormat, WebStepDesc, WebWeightDesc,
    WebWeightStorage, SDWP_NO_COLOR,
};
use sdx_web_runtime::sdz::{InMemorySdzSource, SdnbHeader, SdzArchive, SdzWriter};
use sdx_web_runtime::spirv_to_wgsl::compile_spirv_to_wgsl;

const LINEAR_RELU_WGSL: &str = r#"
struct ShapeTable {
    in_dim: u32,
    out_dim: u32,
    apply_relu: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> shape_tbl: ShapeTable;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= shape_tbl.out_dim) {
        return;
    }
    var acc: f32 = bias[o];
    for (var i: u32 = 0u; i < shape_tbl.in_dim; i = i + 1u) {
        acc = acc + x_in[i] * weight[o * shape_tbl.in_dim + i];
    }
    if (shape_tbl.apply_relu != 0u && acc < 0.0) {
        acc = 0.0;
    }
    y_out[o] = acc;
}
"#;

/// Compile a WGSL compute shader to real SPIR-V 1.3 binary words (simulating `WebGpuSpirvLowering`).
fn wgsl_to_spirv_bytes(wgsl_src: &str) -> Vec<u8> {
    let module = naga::front::wgsl::parse_str(wgsl_src).expect("WGSL parse");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator.validate(&module).expect("WGSL validate");
    let mut spv_opts = naga::back::spv::Options::default();
    spv_opts.lang_version = (1, 3);
    let words = naga::back::spv::write_vec(&module, &info, &spv_opts, None).expect("SPIR-V emit");
    bytemuck::cast_slice::<u32, u8>(&words).to_vec()
}

/// Build a valid SDNB binary shard with a 32-byte big-endian header and appended raw weight blobs.
fn build_sdnb_shard(blobs: &[&[u8]]) -> (Vec<u8>, Vec<u64>) {
    // Layout: [32-byte SDNB header][64-byte dummy metadata][appended raw blobs][16-byte manifest]
    let metadata_offset = 32u64;
    let appended_base = 96u64;
    let mut bytes = vec![0u8; appended_base as usize];
    let mut offsets = Vec::with_capacity(blobs.len());

    for blob in blobs {
        // Align each weight tensor to 256 bytes (WebGPU minStorageBufferOffsetAlignment).
        while bytes.len() % 256 != 0 {
            bytes.push(0);
        }
        offsets.push(bytes.len() as u64);
        bytes.extend_from_slice(blob);
    }

    let manifest_offset = bytes.len() as u64;
    bytes.extend_from_slice(b"SDNB_MANIFEST_V1");

    let hdr = SdnbHeader {
        version: 1,
        manifest_offset,
        manifest_length: 16,
        metadata_offset,
    };
    bytes[0..32].copy_from_slice(&hdr.encode());
    (bytes, offsets)
}

#[test]
fn test_sdz_sdnb_range_streaming_and_header() {
    let w1: Vec<f32> = vec![1.5, -2.25, 3.0, 4.75];
    let w2: Vec<f32> = vec![-0.5, 0.25];
    let (sdnb_bytes, offsets) = build_sdnb_shard(&[
        bytemuck::cast_slice(&w1),
        bytemuck::cast_slice(&w2),
    ]);

    let mut writer = SdzWriter::new();
    writer.add_stored("model_0.sdnb", &sdnb_bytes);
    writer.add_stored("manifest.json", br#"{"profile":"web-wasm-webgpu"}"#);
    let sdz_bytes = writer.finish();

    let archive = SdzArchive::open(Arc::new(InMemorySdzSource::new(sdz_bytes)))
        .expect("open SDZ archive");
    let hdr = archive.read_sdnb_header("model_0.sdnb").expect("SDNB header");
    assert_eq!(hdr.version, 1);
    assert_eq!(hdr.metadata_offset, 32);

    let mut read_w1 = vec![0u8; w1.len() * 4];
    archive
        .read_stored_range("model_0.sdnb", offsets[0], &mut read_w1)
        .expect("stream w1 slice");
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&read_w1), &w1[..]);

    let mut read_w2 = vec![0u8; w2.len() * 4];
    archive
        .read_stored_range("model_0.sdnb", offsets[1], &mut read_w2)
        .expect("stream w2 slice");
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&read_w2), &w2[..]);
}

#[test]
fn test_sdwp_plan_binary_roundtrip() {
    let plan = WebPlan {
        flags: 0,
        buffers: vec![
            WebBufferDesc {
                id: 0,
                kind: WebBufferKind::ExternalInput,
                dtype: WebDType::Float32,
                color_id: SDWP_NO_COLOR,
                byte_size: 16,
                name: "x".into(),
                shape: vec![4],
            },
            WebBufferDesc {
                id: 1,
                kind: WebBufferKind::ExternalOutput,
                dtype: WebDType::Float32,
                color_id: SDWP_NO_COLOR,
                byte_size: 8,
                name: "y".into(),
                shape: vec![2],
            },
        ],
        weights: vec![WebWeightDesc {
            target_buffer_id: 0,
            target_offset: 0,
            byte_length: 16,
            dtype: WebDType::Float32,
            storage_kind: WebWeightStorage::SdzEntryRange,
            sdz_entry_name: "model_0.sdnb".into(),
            sdz_entry_offset: 256,
            inline_bytes: vec![],
            name: "W".into(),
        }],
        shaders: vec![WebShaderDesc {
            id: 0,
            format: WebShaderFormat::Spirv,
            workgroup_size: [64, 1, 1],
            entry_point: "main".into(),
            artifact_path: "artifacts/webgpu/linear.spv".into(),
            bindings: vec![WebShaderBindingDesc {
                binding: 0,
                kind: WebShaderBindingKind::StorageReadOnly,
            }],
        }],
        steps: vec![WebStepDesc::GpuDispatch {
            shader_id: 0,
            workgroups: [1, 1, 1],
            bindings: vec![WebDispatchBinding {
                binding: 0,
                buffer_id: 0,
                offset: 0,
                size: 16,
            }],
            shape_table_binding: 4,
            shape_words: vec![4, 2, 1, 0],
        }],
    };

    let bytes = plan.serialize();
    assert_eq!(&bytes[0..4], b"SDWP");
    let decoded = WebPlan::deserialize(&bytes).expect("deserialize SDWP");
    assert_eq!(plan, decoded);
}

#[test]
fn test_spirv_to_wgsl_translation_and_validation() {
    let spv_bytes = wgsl_to_spirv_bytes(LINEAR_RELU_WGSL);
    let compiled = compile_spirv_to_wgsl(&spv_bytes, false, false).expect("SPIR-V -> WGSL");
    assert!(compiled.wgsl.contains("@compute"));
    assert_eq!(compiled.entry_points, vec!["main".to_string()]);
    assert_eq!(compiled.workgroup_sizes, vec![[64, 1, 1]]);
}

#[test]
fn test_end_to_end_sdz_webgpu_mlp_execution_parity() {
    let _ = env_logger::builder().is_test(true).try_init();
    // 2-layer MLP:
    //   x: [4] -> h = ReLU(W1 * x + b1) [6] -> y = W2 * h + b2 [3]
    // Weights stored inside STORED `model_0.sdnb` shard; shader stored as binary SPIR-V `.spv`
    // and compiled through Naga -> WGSL -> wgpu ComputePipeline -> executed on real GPU!
    let in_dim = 4usize;
    let hidden_dim = 6usize;
    let out_dim = 3usize;

    let w1: Vec<f32> = (0..(hidden_dim * in_dim))
        .map(|i| ((i as f32) * 0.37 - 4.0) * 0.25)
        .collect();
    let b1: Vec<f32> = vec![0.1, -0.5, 0.25, -1.0, 0.75, -0.2];
    let w2: Vec<f32> = (0..(out_dim * hidden_dim))
        .map(|i| ((i as f32) * 0.53 - 3.5) * 0.2)
        .collect();
    let b2: Vec<f32> = vec![0.3, -0.4, 0.15];

    let (sdnb_bytes, sdnb_offsets) = build_sdnb_shard(&[
        bytemuck::cast_slice(&w1),
        bytemuck::cast_slice(&b1),
        bytemuck::cast_slice(&w2),
        bytemuck::cast_slice(&b2),
    ]);

    // Pack all 4 weights into ONE WebGPU WeightSlab buffer at 256-byte aligned offsets
    // (demonstrating slabbing + binding sub-ranges inside a single WeightSlab GPUBuffer).
    let off_w1 = 0u64;
    let off_b1 = 256u64;
    let off_w2 = 512u64;
    let off_b2 = 768u64;
    let slab_size = 1024u64;

    let spv_bytes = wgsl_to_spirv_bytes(LINEAR_RELU_WGSL);

    let plan = WebPlan {
        flags: 0,
        buffers: vec![
            WebBufferDesc {
                id: 0,
                kind: WebBufferKind::ExternalInput,
                dtype: WebDType::Float32,
                color_id: SDWP_NO_COLOR,
                byte_size: (in_dim * 4) as u64,
                name: "x".into(),
                shape: vec![in_dim as i64],
            },
            WebBufferDesc {
                id: 1,
                kind: WebBufferKind::WeightSlab,
                dtype: WebDType::Float32,
                color_id: SDWP_NO_COLOR,
                byte_size: slab_size,
                name: "weights_slab_0".into(),
                shape: vec![(slab_size / 4) as i64],
            },
            // Colored intermediate arena (color_id = 0)
            WebBufferDesc {
                id: 2,
                kind: WebBufferKind::IntermediateArena,
                dtype: WebDType::Float32,
                color_id: 0,
                byte_size: (hidden_dim * 4) as u64,
                name: "h".into(),
                shape: vec![hidden_dim as i64],
            },
            // Second logical intermediate sharing color_id = 0 (proves buffer coloring collapses it)
            WebBufferDesc {
                id: 3,
                kind: WebBufferKind::IntermediateArena,
                dtype: WebDType::Float32,
                color_id: 0,
                byte_size: 16,
                name: "h_alias_colored".into(),
                shape: vec![4],
            },
            WebBufferDesc {
                id: 4,
                kind: WebBufferKind::ExternalOutput,
                dtype: WebDType::Float32,
                color_id: SDWP_NO_COLOR,
                byte_size: (out_dim * 4) as u64,
                name: "y".into(),
                shape: vec![out_dim as i64],
            },
        ],
        weights: vec![
            WebWeightDesc {
                target_buffer_id: 1,
                target_offset: off_w1,
                byte_length: (w1.len() * 4) as u64,
                dtype: WebDType::Float32,
                storage_kind: WebWeightStorage::SdzEntryRange,
                sdz_entry_name: "model_0.sdnb".into(),
                sdz_entry_offset: sdnb_offsets[0],
                inline_bytes: vec![],
                name: "W1".into(),
            },
            WebWeightDesc {
                target_buffer_id: 1,
                target_offset: off_b1,
                byte_length: (b1.len() * 4) as u64,
                dtype: WebDType::Float32,
                storage_kind: WebWeightStorage::SdzEntryRange,
                sdz_entry_name: "model_0.sdnb".into(),
                sdz_entry_offset: sdnb_offsets[1],
                inline_bytes: vec![],
                name: "b1".into(),
            },
            WebWeightDesc {
                target_buffer_id: 1,
                target_offset: off_w2,
                byte_length: (w2.len() * 4) as u64,
                dtype: WebDType::Float32,
                storage_kind: WebWeightStorage::SdzEntryRange,
                sdz_entry_name: "model_0.sdnb".into(),
                sdz_entry_offset: sdnb_offsets[2],
                inline_bytes: vec![],
                name: "W2".into(),
            },
            WebWeightDesc {
                target_buffer_id: 1,
                target_offset: off_b2,
                byte_length: (b2.len() * 4) as u64,
                dtype: WebDType::Float32,
                storage_kind: WebWeightStorage::SdzEntryRange,
                sdz_entry_name: "model_0.sdnb".into(),
                sdz_entry_offset: sdnb_offsets[3],
                inline_bytes: vec![],
                name: "b2".into(),
            },
        ],
        shaders: vec![WebShaderDesc {
            id: 0,
            format: WebShaderFormat::Spirv,
            workgroup_size: [64, 1, 1],
            entry_point: "main".into(),
            artifact_path: "artifacts/webgpu/linear_relu.spv".into(),
            bindings: vec![
                WebShaderBindingDesc {
                    binding: 0,
                    kind: WebShaderBindingKind::StorageReadOnly,
                },
                WebShaderBindingDesc {
                    binding: 1,
                    kind: WebShaderBindingKind::StorageReadOnly,
                },
                WebShaderBindingDesc {
                    binding: 2,
                    kind: WebShaderBindingKind::StorageReadOnly,
                },
                WebShaderBindingDesc {
                    binding: 3,
                    kind: WebShaderBindingKind::StorageReadWrite,
                },
                WebShaderBindingDesc {
                    binding: 4,
                    kind: WebShaderBindingKind::Uniform,
                },
            ],
        }],
        steps: vec![
            // Layer 1: h = ReLU(W1 * x + b1)
            // Note: buffer 2 (`h`) is written as StorageReadWrite here...
            WebStepDesc::GpuDispatch {
                shader_id: 0,
                workgroups: [1, 1, 1],
                bindings: vec![
                    WebDispatchBinding { binding: 0, buffer_id: 0, offset: 0, size: (in_dim * 4) as u64 },
                    WebDispatchBinding { binding: 1, buffer_id: 1, offset: off_w1, size: (w1.len() * 4) as u64 },
                    WebDispatchBinding { binding: 2, buffer_id: 1, offset: off_b1, size: (b1.len() * 4) as u64 },
                    WebDispatchBinding { binding: 3, buffer_id: 2, offset: 0, size: (hidden_dim * 4) as u64 },
                ],
                shape_table_binding: 4,
                shape_words: vec![in_dim as u32, hidden_dim as u32, 1, 0],
            },
            // Layer 2: y = W2 * h + b2
            // ...and read as StorageReadOnly here! Executor must split the compute pass cleanly.
            WebStepDesc::GpuDispatch {
                shader_id: 0,
                workgroups: [1, 1, 1],
                bindings: vec![
                    WebDispatchBinding { binding: 0, buffer_id: 2, offset: 0, size: (hidden_dim * 4) as u64 },
                    WebDispatchBinding { binding: 1, buffer_id: 1, offset: off_w2, size: (w2.len() * 4) as u64 },
                    WebDispatchBinding { binding: 2, buffer_id: 1, offset: off_b2, size: (b2.len() * 4) as u64 },
                    WebDispatchBinding { binding: 3, buffer_id: 4, offset: 0, size: (out_dim * 4) as u64 },
                ],
                shape_table_binding: 4,
                shape_words: vec![hidden_dim as u32, out_dim as u32, 0, 0],
            },
        ],
    };

    let mut writer = SdzWriter::new();
    writer.add_stored("model_0.sdnb", &sdnb_bytes);
    writer.add_stored("plan.bin", &plan.serialize());
    writer.add_stored("artifacts/webgpu/linear_relu.spv", &spv_bytes);
    let sdz_bytes = writer.finish();

    pollster::block_on(async {
        let executor = WebGpuExecutor::from_sdz(Arc::new(InMemorySdzSource::new(sdz_bytes)), "plan.bin")
            .await
            .expect("create WebGpuExecutor from SDZ");

        // Test steady-state replay across 2 different inputs without recreating executor!
        let test_inputs: [Vec<f32>; 2] = [
            vec![1.0, -2.0, 0.5, 3.0],
            vec![-0.75, 1.25, -3.5, 0.4],
        ];

        for x in &test_inputs {
            // CPU ground truth
            let mut h = vec![0.0f32; hidden_dim];
            for o in 0..hidden_dim {
                let mut acc = b1[o];
                for i in 0..in_dim {
                    acc += x[i] * w1[o * in_dim + i];
                }
                h[o] = acc.max(0.0);
            }
            let mut expected_y = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let mut acc = b2[o];
                for i in 0..hidden_dim {
                    acc += h[i] * w2[o * hidden_dim + i];
                }
                expected_y[o] = acc;
            }

            executor
                .write_input_bytes("x", bytemuck::cast_slice(x))
                .expect("write input");
            let report = executor.run().await.expect("run GPU plan");
            assert_eq!(report.num_gpu_dispatches, 2);
            // Buffer 2 transitions RW -> RO between Layer 1 and Layer 2, so 2 compute passes in 1 submit.
            assert_eq!(report.num_compute_passes, 2);
            // 5 logical buffers collapsed into 4 physical buffers via color_id = 0.
            assert_eq!(report.num_physical_buffers, 4);
            assert_eq!(
                report.total_weight_bytes_streamed,
                ((w1.len() + b1.len() + w2.len() + b2.len()) * 4) as u64
            );

            let out_bytes = executor.read_output_bytes("y").await.expect("read output");
            let actual_y: &[f32] = bytemuck::cast_slice(&out_bytes);
            assert_eq!(actual_y.len(), out_dim);
            for o in 0..out_dim {
                let diff = (actual_y[o] - expected_y[o]).abs();
                assert!(
                    diff < 1e-5,
                    "output[{o}] mismatch: gpu={} cpu={} diff={diff}",
                    actual_y[o],
                    expected_y[o]
                );
            }
        }
    });
}
