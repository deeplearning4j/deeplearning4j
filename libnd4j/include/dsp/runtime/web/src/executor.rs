/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! Production WebGPU executor for SDX `.sdz` + `SDWP` plans.
//!
//! Runs identically on:
//! - Native headless GPU (`wgpu` over Vulkan/Metal/D3D12) for CLI & CI parity verification
//! - Browser WebAssembly (`wasm32-unknown-unknown` + `navigator.gpu` WebGPU)
//!
//! Key guarantees:
//! - Streams raw `.sdnb` weight slices in chunks (<= 16 MiB) straight into `GPUBuffer` slabs
//!   without ever duplicating the model in WASM/host RAM.
//! - Honors `DspBufferColorMap` buffer colors (multiple intermediates sharing one colored arena).
//! - Encodes all GPU steps in a single `CommandEncoder` -> single `queue.submit()`, automatically
//!   handling WebGPU's per-pass usage-scope rule (splitting compute passes only when the same
//!   physical `GPUBuffer` switches between `read-only-storage` and `read-write-storage`).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use thiserror::Error;

use crate::f16_gemv_fusion::{
    hoist_weight_invariant_steps, F16GemvFusionStats, TranslatedShader,
};
use crate::plan::{
    WebBufferKind, WebPlan, WebShaderBindingKind, WebShaderFormat, WebStepDesc, WebWeightStorage,
    FLAG_REQUIRES_SHADER_F16, FLAG_REQUIRES_SUBGROUPS, SDWP_NO_BINDING,
};
use crate::sdz::{
    AsyncByteRangeSource, AsyncSdzArchive, BufferedAsyncRangeReader, ByteRangeSource, SdzArchive,
    SdzError,
};
use crate::spirv_to_wgsl::{
    compile_spirv_to_wgsl, sanitize_wgsl_for_webgpu, validate_wgsl, ShaderCompileError,
};

const WEIGHT_STREAM_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MiB peak staging RAM
const WEIGHT_QUEUE_FLUSH_BYTES: u64 = 64 * 1024 * 1024; // Flush Dawn GPU IPC staging every 64 MiB
const MAX_DISPATCHES_PER_SUBMIT: usize = 64; // Pipelined GPU/CPU overlap (73 vs 62.5 tok/s) + AMD APU TDR safety
const MAX_HOISTED_INIT_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB VRAM budget for one-time hoisted weight-invariant intermediates

async fn yield_to_host() {
    #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
    {
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            let global = js_sys::global();
            if let Ok(st) =
                js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("setTimeout"))
            {
                if let Ok(func) = wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(st) {
                    let _ = func.call2(&global, &resolve, &wasm_bindgen::JsValue::from_f64(0.0));
                    return;
                }
            }
            let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
        });
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }
}

struct AllocatedBuffers {
    physical_buffers: Vec<wgpu::Buffer>,
    logical_to_physical: Vec<usize>,
    input_ids: HashMap<String, u32>,
    output_ids: HashMap<String, u32>,
    total_allocated_bytes: u64,
}

fn format_adapter_diag(
    info: &wgpu::AdapterInfo,
    limits: &wgpu::Limits,
    allocated_bytes: u64,
) -> String {
    let name = if info.name.is_empty() {
        "WebGPU adapter"
    } else {
        info.name.as_str()
    };
    format!(
        "{name} ({:?}/{:?}, maxBuf={} MiB, maxStorageBind={} MiB, maxWgDim={}, alloc={} MiB)",
        info.backend,
        info.device_type,
        limits.max_buffer_size / (1024 * 1024),
        limits.max_storage_buffer_binding_size as u64 / (1024 * 1024),
        limits.max_compute_workgroups_per_dimension,
        allocated_bytes / (1024 * 1024),
    )
}

fn install_device_error_hooks(device: &wgpu::Device) -> Arc<std::sync::Mutex<Vec<String>>> {
    let gpu_errors: Arc<std::sync::Mutex<Vec<String>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    {
        let sink = Arc::clone(&gpu_errors);
        device.on_uncaptured_error(Box::new(move |err| {
            if let Ok(mut guard) = sink.lock() {
                if guard.len() < 16 {
                    guard.push(format!("{err}"));
                }
            }
        }));
    }
    // Note: wgpu 24.0.5's wasm32 `set_device_lost_callback` drops its `Closure::once`
    // without `.forget()`, which throws a wasm-bindgen dropped-closure error if the
    // device is later lost. On wasm32 we rely on explicit `push_error_scope` /
    // `pop_error_scope` (Validation + OutOfMemory + Internal) plus `on_uncaptured_error`.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sink = Arc::clone(&gpu_errors);
        device.set_device_lost_callback(move |reason, msg| {
            if let Ok(mut guard) = sink.lock() {
                if guard.len() < 16 {
                    guard.push(format!("WebGPU device lost ({reason:?}): {msg}"));
                }
            }
        });
    }
    gpu_errors
}

fn push_gpu_error_scopes(device: &wgpu::Device) {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Internal);
}

async fn pop_gpu_error_scopes(
    device: &wgpu::Device,
    gpu_errors: &Arc<std::sync::Mutex<Vec<String>>>,
    adapter_diag: &str,
    context: &str,
) -> Result<(), ExecutorError> {
    // Pop in reverse push order: Internal, OutOfMemory, Validation.
    let e_internal = device.pop_error_scope().await;
    let e_oom = device.pop_error_scope().await;
    let e_validation = device.pop_error_scope().await;
    let mut found: Vec<String> = Vec::new();
    if let Some(e) = e_validation {
        found.push(format!("Validation: {e}"));
    }
    if let Some(e) = e_oom {
        found.push(format!("OutOfMemory: {e}"));
    }
    if let Some(e) = e_internal {
        found.push(format!("Internal: {e}"));
    }
    if let Ok(guard) = gpu_errors.lock() {
        for msg in guard.iter() {
            if !found.contains(msg) {
                found.push(msg.clone());
            }
        }
    }
    if !found.is_empty() {
        return Err(ExecutorError::Runtime(format!(
            "{context} failed [{adapter_diag}]: {}",
            found.join(" | ")
        )));
    }
    Ok(())
}

fn check_gpu_error_sink(
    gpu_errors: &Arc<std::sync::Mutex<Vec<String>>>,
    context: &str,
) -> Result<(), ExecutorError> {
    let errs: Vec<String> = gpu_errors.lock().map(|g| g.clone()).unwrap_or_default();
    if !errs.is_empty() {
        return Err(ExecutorError::Runtime(format!(
            "{context}: WebGPU reported {} error(s): {}",
            errs.len(),
            errs.join(" | ")
        )));
    }
    Ok(())
}

/// Allocate physical `GPUBuffer`s for a `WebPlan`, applying exact linear-scan interval coloring
/// across `IntermediateArena` buffers (reclaiming gigabytes of transient weight-cast/activation
/// storage while respecting every step's `[first_use, last_use]` lifetime) and validating every
/// buffer and storage binding against the active WebGPU device limits.
fn allocate_plan_buffers(
    device: &wgpu::Device,
    plan: &WebPlan,
    init_steps: &[WebStepDesc],
    persistent_hoisted_ids: &HashSet<u32>,
    limits: &wgpu::Limits,
    adapter_info: &wgpu::AdapterInfo,
) -> Result<AllocatedBuffers, ExecutorError> {
    let max_buf_size = limits.max_buffer_size;
    let max_storage_binding = limits.max_storage_buffer_binding_size as u64;

    // Buffers initialized by `plan.weights` or one-time hoisted `init_steps` must keep dedicated
    // physical storage across all steady-state `run()` calls.
    let mut dedicated_ids: HashSet<u32> = plan.weights.iter().map(|w| w.target_buffer_id).collect();
    dedicated_ids.extend(persistent_hoisted_ids.iter().copied());

    // Compute exact [first_use, last_use] step intervals across steady-state `plan.steps`.
    let mut first_use: Vec<usize> = vec![usize::MAX; plan.buffers.len()];
    let mut last_use: Vec<usize> = vec![0; plan.buffers.len()];
    let touch = |id: u32, step_i: usize, fu: &mut [usize], lu: &mut [usize]| {
        let idx = id as usize;
        if idx < fu.len() {
            fu[idx] = fu[idx].min(step_i);
            lu[idx] = lu[idx].max(step_i);
        }
    };
    for (si, st) in plan.steps.iter().enumerate() {
        match st {
            WebStepDesc::GpuDispatch { bindings, .. } => {
                for db in bindings {
                    touch(db.buffer_id, si, &mut first_use, &mut last_use);
                }
            }
            WebStepDesc::CopyBuffer {
                src_buffer_id,
                dst_buffer_id,
                ..
            } => {
                touch(*src_buffer_id, si, &mut first_use, &mut last_use);
                touch(*dst_buffer_id, si, &mut first_use, &mut last_use);
            }
            WebStepDesc::WriteUniform { dst_buffer_id, .. } => {
                touch(*dst_buffer_id, si, &mut first_use, &mut last_use);
            }
            WebStepDesc::WasmKernel { arg_buffers, .. } => {
                for &bid in arg_buffers {
                    touch(bid, si, &mut first_use, &mut last_use);
                }
            }
        }
    }

    // Best-fit linear-scan interval coloring for eligible IntermediateArena buffers.
    let mut arena_intervals: Vec<(usize, usize, u64, usize)> = plan
        .buffers
        .iter()
        .enumerate()
        .filter(|(i, b)| {
            b.kind == WebBufferKind::IntermediateArena
                && !dedicated_ids.contains(&b.id)
                && first_use[*i] != usize::MAX
        })
        .map(|(i, b)| (first_use[i], last_use[i], b.byte_size, i))
        .collect();
    arena_intervals.sort_by_key(|&(s, _, sz, _)| (s, std::cmp::Reverse(sz)));

    let mut pool_slots: Vec<(usize, u64)> = Vec::new(); // (last_used_step, max_byte_size)
    let mut arena_to_pool: Vec<Option<usize>> = vec![None; plan.buffers.len()];
    for (s, e, sz, buf_idx) in arena_intervals {
        let mut best: Option<usize> = None;
        for (pi, &(free_at, psz)) in pool_slots.iter().enumerate() {
            if free_at < s {
                match best {
                    None => best = Some(pi),
                    Some(bi) => {
                        let bsz = pool_slots[bi].1;
                        let cur_fits = psz >= sz;
                        let best_fits = bsz >= sz;
                        if (cur_fits && !best_fits)
                            || (cur_fits && best_fits && psz < bsz)
                            || (!cur_fits && !best_fits && psz > bsz)
                        {
                            best = Some(pi);
                        }
                    }
                }
            }
        }
        let chosen = if let Some(bi) = best {
            pool_slots[bi].0 = e;
            pool_slots[bi].1 = pool_slots[bi].1.max(sz);
            bi
        } else {
            let pi = pool_slots.len();
            pool_slots.push((e, sz));
            pi
        };
        arena_to_pool[buf_idx] = Some(chosen);
    }

    let check_buffer_size = |label: &str, alloc_size: u64| -> Result<(), ExecutorError> {
        if alloc_size > max_buf_size {
            return Err(ExecutorError::Runtime(format!(
                "buffer '{label}' requires {:.1} MiB ({alloc_size} B), which exceeds WebGPU adapter '{}' ({:?}) maxBufferSize of {:.1} MiB ({max_buf_size} B)",
                alloc_size as f64 / (1024.0 * 1024.0),
                adapter_info.name,
                adapter_info.backend,
                max_buf_size as f64 / (1024.0 * 1024.0),
            )));
        }
        Ok(())
    };

    let mut physical_buffers: Vec<wgpu::Buffer> = Vec::new();
    let mut logical_to_physical = vec![0usize; plan.buffers.len()];
    let mut input_ids = HashMap::new();
    let mut output_ids = HashMap::new();
    let mut total_allocated_bytes = 0u64;

    // Create the pooled physical arena buffers first.
    let mut pool_to_physical: Vec<usize> = Vec::with_capacity(pool_slots.len());
    for (pi, &(_, max_sz)) in pool_slots.iter().enumerate() {
        let alloc_size = align_up(max_sz.max(4), 4);
        let label = format!("arena_pool_{pi}");
        check_buffer_size(&label, alloc_size)?;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&label),
            size: alloc_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        total_allocated_bytes += alloc_size;
        let phys_idx = physical_buffers.len();
        physical_buffers.push(buf);
        pool_to_physical.push(phys_idx);
    }

    // Shared 4-byte placeholder for completely unreferenced IntermediateArena buffers.
    let mut unused_arena_physical: Option<usize> = None;

    for (idx, b) in plan.buffers.iter().enumerate() {
        if b.id as usize != idx {
            return Err(ExecutorError::Runtime(format!(
                "buffer IDs must be dense (expected {idx}, got {})",
                b.id
            )));
        }
        if b.kind == WebBufferKind::ExternalInput && !b.name.is_empty() {
            input_ids.insert(b.name.clone(), b.id);
        } else if b.kind == WebBufferKind::ExternalOutput && !b.name.is_empty() {
            output_ids.insert(b.name.clone(), b.id);
        }

        if let Some(pool_idx) = arena_to_pool[idx] {
            logical_to_physical[idx] = pool_to_physical[pool_idx];
            continue;
        }

        if b.kind == WebBufferKind::IntermediateArena
            && !dedicated_ids.contains(&b.id)
            && first_use[idx] == usize::MAX
        {
            let phys_idx = match unused_arena_physical {
                Some(p) => p,
                None => {
                    let buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("arena_unused_placeholder"),
                        size: 4,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    total_allocated_bytes += 4;
                    let p = physical_buffers.len();
                    physical_buffers.push(buf);
                    unused_arena_physical = Some(p);
                    p
                }
            };
            logical_to_physical[idx] = phys_idx;
            continue;
        }

        let (usage, min_align) = match b.kind {
            WebBufferKind::ExternalInput => (
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                4u64,
            ),
            WebBufferKind::ExternalOutput => (
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                4u64,
            ),
            WebBufferKind::WeightSlab => (
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                4u64,
            ),
            WebBufferKind::IntermediateArena
            | WebBufferKind::KvState
            | WebBufferKind::RecurrentState => (
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                4u64,
            ),
            WebBufferKind::Uniform => (
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                16u64,
            ),
        };
        let alloc_size = align_up(b.byte_size.max(min_align), min_align);
        let label = if b.name.is_empty() { "buf" } else { &b.name };
        check_buffer_size(label, alloc_size)?;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: alloc_size,
            usage,
            mapped_at_creation: false,
        });
        total_allocated_bytes += alloc_size;
        let phys_idx = physical_buffers.len();
        physical_buffers.push(buf);
        logical_to_physical[idx] = phys_idx;
    }

    // Validate every storage buffer binding size, offset alignment, binding count, and workgroup
    // dispatch count against the active WebGPU adapter limits up front so any limit violation
    // produces an exact diagnostic instead of failing later as an opaque map_async error.
    let min_storage_align = limits.min_storage_buffer_offset_alignment.max(4) as u64;
    let max_wg_dim = limits.max_compute_workgroups_per_dimension;
    let max_storage_per_stage = limits.max_storage_buffers_per_shader_stage as usize;
    for (step_idx, st) in init_steps.iter().chain(plan.steps.iter()).enumerate() {
        if let WebStepDesc::GpuDispatch {
            workgroups,
            bindings,
            ..
        } = st
        {
            if workgroups[0] > max_wg_dim || workgroups[1] > max_wg_dim || workgroups[2] > max_wg_dim
            {
                return Err(ExecutorError::Runtime(format!(
                    "step {step_idx} dispatches workgroups {:?}, exceeding WebGPU adapter '{}' ({:?}) maxComputeWorkgroupsPerDimension ({max_wg_dim})",
                    workgroups, adapter_info.name, adapter_info.backend
                )));
            }
            let mut storage_count = 0usize;
            for db in bindings {
                let b = match plan.buffers.get(db.buffer_id as usize) {
                    Some(b) => b,
                    None => continue,
                };
                if b.kind == WebBufferKind::Uniform {
                    continue;
                }
                storage_count += 1;
                if db.offset % min_storage_align != 0 {
                    return Err(ExecutorError::Runtime(format!(
                        "step {step_idx} binding {} ('{}') offset {} is not aligned to minStorageBufferOffsetAlignment ({min_storage_align})",
                        db.binding, b.name, db.offset
                    )));
                }
                let eff_size = if db.size > 0 {
                    db.size
                } else if b.byte_size > db.offset {
                    align_up((b.byte_size - db.offset).max(4), 4)
                } else {
                    4
                };
                if eff_size > max_storage_binding {
                    return Err(ExecutorError::Runtime(format!(
                        "step {step_idx} binding {} ('{}') requires {:.1} MiB ({eff_size} B), which exceeds WebGPU adapter '{}' ({:?}) maxStorageBufferBindingSize of {:.1} MiB ({max_storage_binding} B)",
                        db.binding,
                        b.name,
                        eff_size as f64 / (1024.0 * 1024.0),
                        adapter_info.name,
                        adapter_info.backend,
                        max_storage_binding as f64 / (1024.0 * 1024.0),
                    )));
                }
            }
            if storage_count > max_storage_per_stage {
                return Err(ExecutorError::Runtime(format!(
                    "step {step_idx} binds {storage_count} storage buffers, exceeding WebGPU adapter '{}' ({:?}) maxStorageBuffersPerShaderStage ({max_storage_per_stage})",
                    adapter_info.name, adapter_info.backend
                )));
            }
        }
    }

    Ok(AllocatedBuffers {
        physical_buffers,
        logical_to_physical,
        input_ids,
        output_ids,
        total_allocated_bytes,
    })
}

#[derive(Debug, Error)]
pub enum ExecutorError {
    #[error("no compatible WebGPU adapter found")]
    NoAdapter,
    #[error("WebGPU device creation failed: {0}")]
    DeviceError(String),
    #[error("SDZ archive error: {0}")]
    Sdz(#[from] SdzError),
    #[error("plan format error: {0}")]
    Plan(#[from] crate::plan::PlanError),
    #[error("shader compilation error: {0}")]
    Shader(#[from] ShaderCompileError),
    #[error("execution error: {0}")]
    Runtime(String),
}

#[derive(Debug, Clone)]
pub struct ExecutionReport {
    pub num_gpu_dispatches: usize,
    pub num_compute_passes: usize,
    pub num_buffer_copies: usize,
    pub total_weight_bytes_streamed: u64,
    pub num_physical_buffers: usize,
    pub num_unique_bind_groups: usize,
}

struct CompiledPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    binding_kinds: HashMap<u32, WebShaderBindingKind>,
}

struct PreparedDispatch {
    shader_id: u32,
    workgroups: [u32; 3],
    bind_group_idx: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BindGroupEntryKey {
    binding: u32,
    /// 0 = physical_buffers[index], 1 = alias_scratch_buffers[index], 2 = shape_table_buffers[step_idx]
    kind: u8,
    index: usize,
    offset: u64,
    size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BindGroupCacheKey {
    shader_id: u32,
    entries: Vec<BindGroupEntryKey>,
}

enum PreparedOp {
    ComputePass(Vec<PreparedDispatch>),
    CopyBuffer {
        src_phys_idx: usize,
        src_offset: u64,
        dst_phys_idx: usize,
        dst_offset: u64,
        byte_length: u64,
    },
    CopyToScratch {
        src_phys_idx: usize,
        src_offset: u64,
        scratch_slot: usize,
        byte_length: u64,
    },
    WriteUniform {
        dst_phys_idx: usize,
        dst_offset: u64,
        data: Vec<u8>,
    },
    WasmKernel {
        export_name: String,
        arg_buffers: Vec<u32>,
    },
}

struct PreparedBatch {
    last_step_idx: usize,
    ops: Vec<PreparedOp>,
}

struct PreparedExecution {
    batches: Vec<PreparedBatch>,
    bind_groups: Vec<wgpu::BindGroup>,
    alias_scratch_buffers: Vec<wgpu::Buffer>,
    num_gpu_dispatches: usize,
    num_compute_passes: usize,
    num_buffer_copies: usize,
}

/// Pre-build all static `wgpu::BindGroup`s, persistent RO/RW alias scratch buffers, and compute-pass
/// batch schedules ONCE at model initialization time so steady-state `run()` performs zero per-step
/// bind-group creations or host allocations.
fn prepare_execution(
    device: &wgpu::Device,
    plan: &WebPlan,
    steps: &[WebStepDesc],
    logical_to_physical: &[usize],
    physical_buffers: &[wgpu::Buffer],
    pipelines: &HashMap<u32, CompiledPipeline>,
    shape_table_buffers: &HashMap<usize, wgpu::Buffer>,
) -> Result<PreparedExecution, ExecutorError> {
    struct ResolvedBinding {
        binding: u32,
        phys_idx: usize,
        offset: u64,
        size: Option<std::num::NonZeroU64>,
        eff_len: u64,
        kind: Option<WebShaderBindingKind>,
    }

    let resolve_step_bindings = |bindings: &[crate::plan::WebDispatchBinding],
                                 compiled: &CompiledPipeline|
     -> (Vec<ResolvedBinding>, Vec<usize>) {
        let mut resolved = Vec::with_capacity(bindings.len());
        for db in bindings {
            let logical_buf = &plan.buffers[db.buffer_id as usize];
            let phys_idx = logical_to_physical[db.buffer_id as usize];
            let phys = &physical_buffers[phys_idx];
            let min_align = if logical_buf.kind == WebBufferKind::Uniform {
                16
            } else {
                4
            };
            let bind_size = if db.size > 0 {
                std::num::NonZeroU64::new(db.size)
            } else if logical_buf.byte_size > db.offset {
                let rem = align_up((logical_buf.byte_size - db.offset).max(min_align), min_align)
                    .min(phys.size().saturating_sub(db.offset));
                std::num::NonZeroU64::new(rem)
            } else {
                None
            };
            let eff_len = bind_size
                .map(|n| n.get())
                .unwrap_or_else(|| phys.size().saturating_sub(db.offset));
            resolved.push(ResolvedBinding {
                binding: db.binding,
                phys_idx,
                offset: db.offset,
                size: bind_size,
                eff_len,
                kind: compiled.binding_kinds.get(&db.binding).copied(),
            });
        }
        let mut aliased_ro_indices = Vec::new();
        for (ri, r) in resolved.iter().enumerate() {
            if r.kind != Some(WebShaderBindingKind::StorageReadOnly) {
                continue;
            }
            let r_end = r.offset.saturating_add(r.eff_len);
            let aliases_rw = resolved.iter().enumerate().any(|(wi, w)| {
                wi != ri
                    && w.kind == Some(WebShaderBindingKind::StorageReadWrite)
                    && w.phys_idx == r.phys_idx
                    && r.offset < w.offset.saturating_add(w.eff_len)
                    && w.offset < r_end
            });
            if aliases_rw {
                aliased_ro_indices.push(ri);
            }
        }
        (resolved, aliased_ro_indices)
    };

    // Pass 1: determine exact max size needed for each persistent alias scratch slot.
    let mut max_scratch_sizes: Vec<u64> = Vec::new();
    for step in steps {
        if let WebStepDesc::GpuDispatch {
            shader_id,
            bindings,
            ..
        } = step
        {
            let compiled = pipelines.get(shader_id).ok_or_else(|| {
                ExecutorError::Runtime(format!("missing compiled shader {shader_id}"))
            })?;
            let (resolved, aliased) = resolve_step_bindings(bindings, compiled);
            for (slot, ri) in aliased.into_iter().enumerate() {
                let copy_len = align_up(resolved[ri].eff_len.max(4), 4);
                if slot >= max_scratch_sizes.len() {
                    max_scratch_sizes.push(copy_len);
                } else {
                    max_scratch_sizes[slot] = max_scratch_sizes[slot].max(copy_len);
                }
            }
        }
    }

    let mut alias_scratch_buffers = Vec::with_capacity(max_scratch_sizes.len());
    for (slot, sz) in max_scratch_sizes.into_iter().enumerate() {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("alias_scratch_pool_{slot}")),
            size: sz,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        alias_scratch_buffers.push(buf);
    }

    // Pass 2: pre-build and deduplicate BindGroups (TVM PR #20428) and split compute passes & submit batches.
    let mut batches: Vec<PreparedBatch> = Vec::new();
    let mut bind_groups: Vec<wgpu::BindGroup> = Vec::new();
    let mut bind_group_cache: HashMap<BindGroupCacheKey, usize> = HashMap::new();
    let mut current_ops: Vec<PreparedOp> = Vec::new();
    let mut pending_dispatches: Vec<PreparedDispatch> = Vec::new();
    let mut pass_ro_buffers: HashSet<usize> = HashSet::new();
    let mut pass_rw_buffers: HashSet<usize> = HashSet::new();
    let mut dispatches_in_submit = 0usize;
    let mut num_gpu_dispatches = 0usize;
    let mut num_compute_passes = 0usize;
    let mut num_buffer_copies = 0usize;

    let flush_pass = |ops: &mut Vec<PreparedOp>,
                      pending: &mut Vec<PreparedDispatch>,
                      pass_count: &mut usize,
                      ro: &mut HashSet<usize>,
                      rw: &mut HashSet<usize>| {
        if !pending.is_empty() {
            ops.push(PreparedOp::ComputePass(std::mem::take(pending)));
            *pass_count += 1;
            ro.clear();
            rw.clear();
        }
    };

    for (step_idx, step) in steps.iter().enumerate() {
        match step {
            WebStepDesc::GpuDispatch {
                shader_id,
                workgroups,
                bindings,
                shape_table_binding,
                ..
            } => {
                let compiled = pipelines.get(shader_id).ok_or_else(|| {
                    ExecutorError::Runtime(format!("missing compiled shader {shader_id}"))
                })?;
                let (resolved, aliased_ro_indices) = resolve_step_bindings(bindings, compiled);

                let mut scratch_overrides: HashMap<usize, usize> = HashMap::new();
                if !aliased_ro_indices.is_empty() {
                    flush_pass(
                        &mut current_ops,
                        &mut pending_dispatches,
                        &mut num_compute_passes,
                        &mut pass_ro_buffers,
                        &mut pass_rw_buffers,
                    );
                    for (slot, ri) in aliased_ro_indices.into_iter().enumerate() {
                        let r = &resolved[ri];
                        let copy_len = align_up(r.eff_len.max(4), 4);
                        current_ops.push(PreparedOp::CopyToScratch {
                            src_phys_idx: r.phys_idx,
                            src_offset: r.offset,
                            scratch_slot: slot,
                            byte_length: copy_len,
                        });
                        num_buffer_copies += 1;
                        scratch_overrides.insert(ri, slot);
                    }
                }

                let mut conflict = false;
                let mut step_ro = Vec::new();
                let mut step_rw = Vec::new();
                for (ri, r) in resolved.iter().enumerate() {
                    if scratch_overrides.contains_key(&ri) {
                        continue;
                    }
                    match r.kind {
                        Some(WebShaderBindingKind::StorageReadOnly) => {
                            if pass_rw_buffers.contains(&r.phys_idx) {
                                conflict = true;
                            }
                            step_ro.push(r.phys_idx);
                        }
                        Some(WebShaderBindingKind::StorageReadWrite) => {
                            if pass_ro_buffers.contains(&r.phys_idx)
                                || pass_rw_buffers.contains(&r.phys_idx)
                            {
                                conflict = true;
                            }
                            step_rw.push(r.phys_idx);
                        }
                        _ => {}
                    }
                }
                if conflict {
                    flush_pass(
                        &mut current_ops,
                        &mut pending_dispatches,
                        &mut num_compute_passes,
                        &mut pass_ro_buffers,
                        &mut pass_rw_buffers,
                    );
                }
                for id in step_ro {
                    pass_ro_buffers.insert(id);
                }
                for id in step_rw {
                    pass_rw_buffers.insert(id);
                }

                let mut bg_entries: Vec<wgpu::BindGroupEntry<'_>> =
                    Vec::with_capacity(resolved.len() + 1);
                let mut cache_entries = Vec::with_capacity(resolved.len() + 1);
                for (ri, r) in resolved.iter().enumerate() {
                    if let Some(&slot) = scratch_overrides.get(&ri) {
                        cache_entries.push(BindGroupEntryKey {
                            binding: r.binding,
                            kind: 1,
                            index: slot,
                            offset: 0,
                            size: r.size.map(|s| s.get()),
                        });
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: r.binding,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &alias_scratch_buffers[slot],
                                offset: 0,
                                size: r.size,
                            }),
                        });
                    } else {
                        cache_entries.push(BindGroupEntryKey {
                            binding: r.binding,
                            kind: 0,
                            index: r.phys_idx,
                            offset: r.offset,
                            size: r.size.map(|s| s.get()),
                        });
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: r.binding,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &physical_buffers[r.phys_idx],
                                offset: r.offset,
                                size: r.size,
                            }),
                        });
                    }
                }
                if *shape_table_binding != SDWP_NO_BINDING {
                    if let Some(st_buf) = shape_table_buffers.get(&step_idx) {
                        cache_entries.push(BindGroupEntryKey {
                            binding: *shape_table_binding,
                            kind: 2,
                            index: step_idx,
                            offset: 0,
                            size: None,
                        });
                        bg_entries.push(wgpu::BindGroupEntry {
                            binding: *shape_table_binding,
                            resource: st_buf.as_entire_binding(),
                        });
                    }
                }

                let cache_key = BindGroupCacheKey {
                    shader_id: *shader_id,
                    entries: cache_entries,
                };
                let bind_group_idx = if let Some(&existing_idx) = bind_group_cache.get(&cache_key) {
                    existing_idx
                } else {
                    let idx = bind_groups.len();
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(&format!("bg_cached_{idx}")),
                        layout: &compiled.bind_group_layout,
                        entries: &bg_entries,
                    });
                    bind_groups.push(bind_group);
                    bind_group_cache.insert(cache_key, idx);
                    idx
                };
                pending_dispatches.push(PreparedDispatch {
                    shader_id: *shader_id,
                    workgroups: *workgroups,
                    bind_group_idx,
                });
                num_gpu_dispatches += 1;
                dispatches_in_submit += 1;
                if dispatches_in_submit >= MAX_DISPATCHES_PER_SUBMIT {
                    flush_pass(
                        &mut current_ops,
                        &mut pending_dispatches,
                        &mut num_compute_passes,
                        &mut pass_ro_buffers,
                        &mut pass_rw_buffers,
                    );
                    batches.push(PreparedBatch {
                        last_step_idx: step_idx,
                        ops: std::mem::take(&mut current_ops),
                    });
                    dispatches_in_submit = 0;
                }
            }
            WebStepDesc::CopyBuffer {
                src_buffer_id,
                src_offset,
                dst_buffer_id,
                dst_offset,
                byte_length,
            } => {
                flush_pass(
                    &mut current_ops,
                    &mut pending_dispatches,
                    &mut num_compute_passes,
                    &mut pass_ro_buffers,
                    &mut pass_rw_buffers,
                );
                current_ops.push(PreparedOp::CopyBuffer {
                    src_phys_idx: logical_to_physical[*src_buffer_id as usize],
                    src_offset: *src_offset,
                    dst_phys_idx: logical_to_physical[*dst_buffer_id as usize],
                    dst_offset: *dst_offset,
                    byte_length: *byte_length,
                });
                num_buffer_copies += 1;
            }
            WebStepDesc::WriteUniform {
                dst_buffer_id,
                dst_offset,
                data,
            } => {
                current_ops.push(PreparedOp::WriteUniform {
                    dst_phys_idx: logical_to_physical[*dst_buffer_id as usize],
                    dst_offset: *dst_offset,
                    data: pad_to_4(data),
                });
            }
            WebStepDesc::WasmKernel {
                export_name,
                arg_buffers,
            } => {
                flush_pass(
                    &mut current_ops,
                    &mut pending_dispatches,
                    &mut num_compute_passes,
                    &mut pass_ro_buffers,
                    &mut pass_rw_buffers,
                );
                current_ops.push(PreparedOp::WasmKernel {
                    export_name: export_name.clone(),
                    arg_buffers: arg_buffers.clone(),
                });
                batches.push(PreparedBatch {
                    last_step_idx: step_idx,
                    ops: std::mem::take(&mut current_ops),
                });
                dispatches_in_submit = 0;
            }
        }
    }

    flush_pass(
        &mut current_ops,
        &mut pending_dispatches,
        &mut num_compute_passes,
        &mut pass_ro_buffers,
        &mut pass_rw_buffers,
    );
    if !current_ops.is_empty() || batches.is_empty() {
        batches.push(PreparedBatch {
            last_step_idx: steps.len().saturating_sub(1),
            ops: current_ops,
        });
    }

    Ok(PreparedExecution {
        batches,
        bind_groups,
        alias_scratch_buffers,
        num_gpu_dispatches,
        num_compute_passes,
        num_buffer_copies,
    })
}

fn upload_shape_tables(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    steps: &[WebStepDesc],
    label_prefix: &str,
) -> HashMap<usize, wgpu::Buffer> {
    let mut shape_table_buffers = HashMap::new();
    for (step_idx, st) in steps.iter().enumerate() {
        if let WebStepDesc::GpuDispatch {
            shape_table_binding,
            shape_words,
            ..
        } = st
        {
            if *shape_table_binding != SDWP_NO_BINDING && !shape_words.is_empty() {
                let raw_bytes: &[u8] = bytemuck::cast_slice(shape_words);
                let alloc_size = align_up(raw_bytes.len() as u64, 16);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{label_prefix}_{step_idx}")),
                    size: alloc_size,
                    usage: wgpu::BufferUsages::UNIFORM
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buf, 0, raw_bytes);
                shape_table_buffers.insert(step_idx, buf);
            }
        }
    }
    shape_table_buffers
}

/// Execute hoisted weight-invariant initialization steps ONCE after weights are uploaded.
fn run_hoisted_init_steps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    plan: &WebPlan,
    init_steps: &[WebStepDesc],
    logical_to_physical: &[usize],
    physical_buffers: &[wgpu::Buffer],
    pipelines: &HashMap<u32, CompiledPipeline>,
) -> Result<(), ExecutorError> {
    if init_steps.is_empty() {
        return Ok(());
    }
    let init_shape_tables = upload_shape_tables(device, queue, init_steps, "init_shape_table");
    let init_prepared = prepare_execution(
        device,
        plan,
        init_steps,
        logical_to_physical,
        physical_buffers,
        pipelines,
        &init_shape_tables,
    )?;
    for batch in &init_prepared.batches {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdx_hoisted_init_batch"),
        });
        for op in &batch.ops {
            match op {
                PreparedOp::ComputePass(dispatches) => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sdx_hoisted_init_pass"),
                        timestamp_writes: None,
                    });
                    let mut last_shader_id: Option<u32> = None;
                    let mut last_bind_group_idx: Option<usize> = None;
                    for d in dispatches {
                        if last_shader_id != Some(d.shader_id) {
                            let compiled = &pipelines[&d.shader_id];
                            pass.set_pipeline(&compiled.pipeline);
                            last_shader_id = Some(d.shader_id);
                            last_bind_group_idx = None;
                        }
                        if last_bind_group_idx != Some(d.bind_group_idx) {
                            pass.set_bind_group(0, &init_prepared.bind_groups[d.bind_group_idx], &[]);
                            last_bind_group_idx = Some(d.bind_group_idx);
                        }
                        pass.dispatch_workgroups(
                            d.workgroups[0],
                            d.workgroups[1],
                            d.workgroups[2],
                        );
                    }
                }
                PreparedOp::CopyToScratch {
                    src_phys_idx,
                    src_offset,
                    scratch_slot,
                    byte_length,
                } => {
                    encoder.copy_buffer_to_buffer(
                        &physical_buffers[*src_phys_idx],
                        *src_offset,
                        &init_prepared.alias_scratch_buffers[*scratch_slot],
                        0,
                        *byte_length,
                    );
                }
                PreparedOp::CopyBuffer {
                    src_phys_idx,
                    src_offset,
                    dst_phys_idx,
                    dst_offset,
                    byte_length,
                } => {
                    encoder.copy_buffer_to_buffer(
                        &physical_buffers[*src_phys_idx],
                        *src_offset,
                        &physical_buffers[*dst_phys_idx],
                        *dst_offset,
                        *byte_length,
                    );
                }
                PreparedOp::WriteUniform {
                    dst_phys_idx,
                    dst_offset,
                    data,
                } => {
                    queue.write_buffer(&physical_buffers[*dst_phys_idx], *dst_offset, data);
                }
                PreparedOp::WasmKernel { .. } => {}
            }
        }
        queue.submit(std::iter::once(encoder.finish()));
    }
    Ok(())
}

enum ArchiveStore {
    Backing(SdzArchive),
    Preloaded {
        names: Vec<String>,
        entries: HashMap<String, Vec<u8>>,
    },
}

impl ArchiveStore {
    fn entry_names(&self) -> Vec<String> {
        match self {
            ArchiveStore::Backing(a) => a.entry_names().into_iter().map(|s| s.to_string()).collect(),
            ArchiveStore::Preloaded { names, .. } => names.clone(),
        }
    }

    fn read_entry_all(&self, entry_name: &str) -> Result<Vec<u8>, SdzError> {
        match self {
            ArchiveStore::Backing(a) => a.read_entry_all(entry_name),
            ArchiveStore::Preloaded { entries, .. } => entries
                .get(entry_name)
                .cloned()
                .ok_or_else(|| SdzError::EntryNotFound(entry_name.to_string())),
        }
    }
}

pub struct WebGpuExecutor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    archive: ArchiveStore,
    plan: WebPlan,
    /// Maps logical buffer_id -> index into `physical_buffers`.
    logical_to_physical: Vec<usize>,
    physical_buffers: Vec<wgpu::Buffer>,
    /// Named external inputs / outputs.
    input_ids: HashMap<String, u32>,
    output_ids: HashMap<String, u32>,
    pipelines: HashMap<u32, CompiledPipeline>,
    /// Scratch uniform buffers created for inline `RuntimeShapeTable` words per dispatch step.
    shape_table_buffers: HashMap<usize, wgpu::Buffer>,
    /// Preloaded `.wasm` kernel binaries referenced by `WebStepDesc::WasmKernel` steps.
    wasm_modules: HashMap<String, Vec<u8>>,
    total_weight_bytes_streamed: u64,
    /// Pre-built static BindGroups, alias scratch buffers, and compute-pass batch schedule.
    prepared: PreparedExecution,
    /// Uncaptured WebGPU validation / OOM / device-lost errors collected from the device.
    gpu_errors: Arc<std::sync::Mutex<Vec<String>>>,
    /// Human-readable adapter + limits diagnostic string attached to GPU errors.
    adapter_diag: String,
    /// Total GPU buffer bytes allocated for this plan (after arena pooling + fusion).
    total_allocated_bytes: u64,
    /// Plan-level F16->F32 GEMV fusion statistics applied at load time.
    fusion_stats: F16GemvFusionStats,
    /// On-GPU state loopback copies `(src_phys_idx, dst_phys_idx, aligned_len)` encoded at the end
    /// of each `run()` (eliminates GPU->CPU->GPU `map_async` round-trips for conv/recurrent states).
    state_loopbacks: std::sync::Mutex<Vec<(usize, usize, u64)>>,
    /// Reusable `MAP_READ | COPY_DST` staging buffer for output readbacks (0 per-token churn).
    readback_staging: std::sync::Mutex<Option<wgpu::Buffer>>,
    /// 4-byte `COPY_SRC` dummy buffer used by `sync_gpu()` to create a cross-browser queue fence.
    sync_fence_src: wgpu::Buffer,
    /// Reusable 4-byte `MAP_READ | COPY_DST` staging buffer for `sync_gpu()` queue drains.
    sync_fence_staging: std::sync::Mutex<Option<wgpu::Buffer>>,
    /// First `run()` validates every submit batch with explicit WebGPU error scopes.
    verified_first_run: AtomicBool,
    /// Last-written uniform bytes keyed by `(dst_phys_idx, dst_offset)` to skip unchanged
    /// `queue.write_buffer` uploads across repeated steps/runs (TVM PR #20429).
    uniform_cache: std::sync::Mutex<HashMap<(usize, u64), Vec<u8>>>,
}

fn translate_shader_source(
    s: &crate::plan::WebShaderDesc,
    raw: &[u8],
    allow_f16: bool,
    allow_subgroups: bool,
) -> Result<TranslatedShader, ExecutorError> {
    let (wgsl_src, reflected_bindings, reflected_entry_point) = match s.format {
        WebShaderFormat::Wgsl => {
            let raw_text = String::from_utf8(raw.to_vec()).map_err(|e| {
                ExecutorError::Runtime(format!("WGSL '{}' is not UTF-8: {e}", s.artifact_path))
            })?;
            let text = sanitize_wgsl_for_webgpu(&raw_text);
            validate_wgsl(&text, allow_f16, allow_subgroups)?;
            (text, None, None)
        }
        WebShaderFormat::Spirv => {
            let compiled = compile_spirv_to_wgsl(raw, allow_f16, allow_subgroups)?;
            let ep = compiled.entry_points.first().cloned();
            (compiled.wgsl, Some(compiled.bindings), ep)
        }
    };
    let effective_bindings = reflected_bindings
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| s.bindings.clone());
    let effective_entry_point = reflected_entry_point
        .filter(|ep| !ep.is_empty())
        .unwrap_or_else(|| s.entry_point.clone());
    Ok(TranslatedShader {
        id: s.id,
        artifact_path: s.artifact_path.clone(),
        wgsl: wgsl_src,
        entry_point: effective_entry_point,
        bindings: effective_bindings,
    })
}

fn compile_translated_pipeline(
    device: &wgpu::Device,
    ts: &TranslatedShader,
) -> CompiledPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&ts.artifact_path),
        source: wgpu::ShaderSource::Wgsl(ts.wgsl.as_str().into()),
    });
    let mut layout_entries = Vec::with_capacity(ts.bindings.len());
    let mut binding_kinds = HashMap::with_capacity(ts.bindings.len());
    for sb in &ts.bindings {
        let ty = match sb.kind {
            WebShaderBindingKind::StorageReadOnly => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            WebShaderBindingKind::StorageReadWrite => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            WebShaderBindingKind::Uniform => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        };
        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: sb.binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        });
        binding_kinds.insert(sb.binding, sb.kind);
    }
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("bgl_{}", ts.id)),
        entries: &layout_entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("pl_{}", ts.id)),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&ts.artifact_path),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some(&ts.entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    CompiledPipeline {
        pipeline,
        bind_group_layout,
        binding_kinds,
    }
}

impl WebGpuExecutor {
    /// Load and initialize an executable WebGPU session directly from an `.sdz` archive.
    pub async fn from_sdz(
        source: Arc<dyn ByteRangeSource>,
        plan_entry: &str,
    ) -> Result<Self, ExecutorError> {
        let archive = SdzArchive::open(source)?;
        let plan_bytes = archive.read_entry_all(plan_entry)?;
        let mut plan = WebPlan::deserialize(&plan_bytes)?;

        let allow_f16 = (plan.flags & FLAG_REQUIRES_SHADER_F16) != 0;
        let allow_subgroups = (plan.flags & FLAG_REQUIRES_SUBGROUPS) != 0;

        // 0. Translate shaders (.spv -> WGSL) and apply F16->F32 GEMV fusion BEFORE GPU buffer
        //    allocation so eliminated weight-cast IntermediateArena buffers never consume VRAM.
        let mut translated_shaders: HashMap<u32, TranslatedShader> =
            HashMap::with_capacity(plan.shaders.len());
        for s in &plan.shaders {
            let raw = archive.read_entry_all(&s.artifact_path)?;
            let ts = translate_shader_source(s, &raw, allow_f16, allow_subgroups)?;
            translated_shaders.insert(s.id, ts);
        }
        let mut fusion_stats = F16GemvFusionStats::default();
        let hoisted = hoist_weight_invariant_steps(&mut plan, &translated_shaders, MAX_HOISTED_INIT_BYTES);
        fusion_stats.hoisted_init_steps = hoisted.init_steps.len();
        fusion_stats.hoisted_persistent_bytes = hoisted.total_persistent_bytes;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::empty(),
            ..Default::default()
        });
        let mut adapter = None;
        for opts in [
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            },
        ] {
            if let Some(found) = instance.request_adapter(&opts).await {
                adapter = Some(found);
                break;
            }
        }
        let adapter = adapter.ok_or(ExecutorError::NoAdapter)?;

        let mut required_features = wgpu::Features::empty();
        if allow_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if allow_subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sdx-web-runtime"),
                    required_features,
                    required_limits: adapter_limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| ExecutorError::DeviceError(e.to_string()))?;
        let gpu_errors = install_device_error_hooks(&device);

        // 1. Allocate physical GPUBuffers using exact linear-scan IntermediateArena pooling.
        push_gpu_error_scopes(&device);
        let AllocatedBuffers {
            physical_buffers,
            logical_to_physical,
            input_ids,
            output_ids,
            total_allocated_bytes,
        } = allocate_plan_buffers(
            &device,
            &plan,
            &hoisted.init_steps,
            &hoisted.persistent_buffer_ids,
            &adapter_limits,
            &adapter_info,
        )?;
        let adapter_diag = format_adapter_diag(&adapter_info, &adapter_limits, total_allocated_bytes);
        pop_gpu_error_scopes(&device, &gpu_errors, &adapter_diag, "GPU buffer allocation").await?;

        // 2. Stream weights directly from STORED .sdnb shards into GPUBuffer slabs in bounded chunks.
        let mut total_weight_bytes_streamed = 0u64;
        let mut bytes_since_flush = 0u64;
        let mut chunk_buf: Vec<u8> = Vec::new();
        for w in &plan.weights {
            let phys_idx = *logical_to_physical
                .get(w.target_buffer_id as usize)
                .ok_or_else(|| {
                    ExecutorError::Runtime(format!(
                        "weight '{}' references invalid buffer {}",
                        w.name, w.target_buffer_id
                    ))
                })?;
            let target_gpu = &physical_buffers[phys_idx];
            match w.storage_kind {
                WebWeightStorage::InlineBytes => {
                    if !w.inline_bytes.is_empty() {
                        let aligned = pad_to_4(&w.inline_bytes);
                        queue.write_buffer(target_gpu, w.target_offset, &aligned);
                        total_weight_bytes_streamed += w.inline_bytes.len() as u64;
                        bytes_since_flush += aligned.len() as u64;
                    }
                }
                WebWeightStorage::SdzEntryRange => {
                    let mut remaining = w.byte_length;
                    let mut done = 0u64;
                    while remaining > 0 {
                        let step = (remaining as usize).min(WEIGHT_STREAM_CHUNK_BYTES);
                        let aligned_step = align_up(step as u64, 4) as usize;
                        chunk_buf.resize(aligned_step, 0);
                        archive.read_stored_range(
                            &w.sdz_entry_name,
                            w.sdz_entry_offset + done,
                            &mut chunk_buf[..step],
                        )?;
                        for b in &mut chunk_buf[step..aligned_step] {
                            *b = 0;
                        }
                        queue.write_buffer(target_gpu, w.target_offset + done, &chunk_buf[..aligned_step]);
                        done += step as u64;
                        remaining -= step as u64;
                        bytes_since_flush += aligned_step as u64;
                        if bytes_since_flush >= WEIGHT_QUEUE_FLUSH_BYTES {
                            queue.submit(std::iter::empty());
                            bytes_since_flush = 0;
                        }
                    }
                    total_weight_bytes_streamed += w.byte_length;
                }
            }
        }
        if bytes_since_flush > 0 {
            queue.submit(std::iter::empty());
        }

        // 3. Compile active translated shaders into wgpu::ComputePipelines.
        let mut pipelines = HashMap::with_capacity(plan.shaders.len());
        for s in &plan.shaders {
            let ts = translated_shaders.get(&s.id).ok_or_else(|| {
                ExecutorError::Runtime(format!("missing translated shader {}", s.id))
            })?;
            pipelines.insert(s.id, compile_translated_pipeline(&device, ts));
        }

        // 4. Execute hoisted weight-invariant initialization steps ONCE now that weights are uploaded.
        run_hoisted_init_steps(
            &device,
            &queue,
            &plan,
            &hoisted.init_steps,
            &logical_to_physical,
            &physical_buffers,
            &pipelines,
        )?;

        // 5. Pre-allocate RuntimeShapeTable buffers for steady-state dispatch steps.
        let shape_table_buffers = upload_shape_tables(&device, &queue, &plan.steps, "shape_table_step");

        // 6. Preload any `.wasm` AOT kernel modules referenced by `WasmKernel` steps.
        //    Convention: `export_name` may be `"path/to/mod.wasm::fn_name"`, or a bare export
        //    symbol resolved against `web/wasm/<export_name>.wasm` or `web/kernels.wasm`.
        let mut wasm_modules = HashMap::new();
        for st in &plan.steps {
            if let WebStepDesc::WasmKernel { export_name, .. } = st {
                let (mod_path, _) = resolve_wasm_target(export_name, &archive);
                if !wasm_modules.contains_key(&mod_path) {
                    let bytes = archive.read_entry_all(&mod_path)?;
                    wasm_modules.insert(mod_path, bytes);
                }
            }
        }

        let prepared = prepare_execution(
            &device,
            &plan,
            &plan.steps,
            &logical_to_physical,
            &physical_buffers,
            &pipelines,
            &shape_table_buffers,
        )?;
        let sync_fence_src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdx_sync_fence_src"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        check_gpu_error_sink(&gpu_errors, "model initialization")?;

        Ok(Self {
            device,
            queue,
            archive: ArchiveStore::Backing(archive),
            plan,
            logical_to_physical,
            physical_buffers,
            input_ids,
            output_ids,
            pipelines,
            shape_table_buffers,
            wasm_modules,
            total_weight_bytes_streamed,
            prepared,
            gpu_errors,
            adapter_diag,
            total_allocated_bytes,
            fusion_stats,
            state_loopbacks: std::sync::Mutex::new(Vec::new()),
            readback_staging: std::sync::Mutex::new(None),
            sync_fence_src,
            sync_fence_staging: std::sync::Mutex::new(None),
            verified_first_run: AtomicBool::new(false),
            uniform_cache: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// Load and initialize an executable WebGPU session by streaming an `.sdz` archive over an
    /// [`AsyncByteRangeSource`] (e.g. HTTP `Range: bytes=...` or browser `File.slice()`).
    /// Peak host/WASM staging memory stays bounded at ~16–32 MiB regardless of multi-GB model size.
    pub async fn from_sdz_async<F>(
        source: &dyn AsyncByteRangeSource,
        plan_entry: &str,
        mut on_progress: F,
    ) -> Result<Self, ExecutorError>
    where
        F: FnMut(u32, &str),
    {
        on_progress(2, "Reading .sdz archive directory…");
        let mut reader = BufferedAsyncRangeReader::new(source, WEIGHT_STREAM_CHUNK_BYTES);
        let mut archive = AsyncSdzArchive::open(&mut reader).await?;

        on_progress(5, "Loading WebGPU plan.bin…");
        let plan_bytes = archive.read_entry_all(&mut reader, plan_entry).await?;
        let mut plan = WebPlan::deserialize(&plan_bytes)?;

        let allow_f16 = (plan.flags & FLAG_REQUIRES_SHADER_F16) != 0;
        let allow_subgroups = (plan.flags & FLAG_REQUIRES_SUBGROUPS) != 0;

        // Translate shaders while the archive tail is already hot in the 16 MiB sliding window,
        // then fuse F16->F32 weight-cast + GEMV pairs BEFORE allocating GPU buffers so eliminated
        // 48–512 MiB IntermediateArena cast buffers never consume VRAM.
        on_progress(6, &format!("Translating {} WebGPU shaders…", plan.shaders.len()));
        let mut translated_shaders: HashMap<u32, TranslatedShader> =
            HashMap::with_capacity(plan.shaders.len());
        for (s_idx, s) in plan.shaders.iter().enumerate() {
            let raw = archive.read_entry_all(&mut reader, &s.artifact_path).await?;
            let ts = translate_shader_source(s, &raw, allow_f16, allow_subgroups)?;
            translated_shaders.insert(s.id, ts);
            if (s_idx + 1) % 8 == 0 {
                yield_to_host().await;
            }
        }
        let mut fusion_stats = F16GemvFusionStats::default();
        let hoisted = hoist_weight_invariant_steps(&mut plan, &translated_shaders, MAX_HOISTED_INIT_BYTES);
        fusion_stats.hoisted_init_steps = hoisted.init_steps.len();
        fusion_stats.hoisted_persistent_bytes = hoisted.total_persistent_bytes;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::empty(),
            ..Default::default()
        });
        let mut adapter = None;
        for opts in [
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            },
        ] {
            if let Some(found) = instance.request_adapter(&opts).await {
                adapter = Some(found);
                break;
            }
        }
        let adapter = adapter.ok_or(ExecutorError::NoAdapter)?;

        let mut required_features = wgpu::Features::empty();
        if allow_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if allow_subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sdx-web-runtime"),
                    required_features,
                    required_limits: adapter_limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| ExecutorError::DeviceError(e.to_string()))?;
        let gpu_errors = install_device_error_hooks(&device);

        // 1. Allocate physical GPUBuffers using exact linear-scan IntermediateArena pooling
        //    (after F16->F32 GEMV fusion has already removed the large cast buffers).
        push_gpu_error_scopes(&device);
        let AllocatedBuffers {
            physical_buffers,
            logical_to_physical,
            input_ids,
            output_ids,
            total_allocated_bytes,
        } = allocate_plan_buffers(
            &device,
            &plan,
            &hoisted.init_steps,
            &hoisted.persistent_buffer_ids,
            &adapter_limits,
            &adapter_info,
        )?;
        let adapter_diag = format_adapter_diag(&adapter_info, &adapter_limits, total_allocated_bytes);
        on_progress(
            8,
            &format!(
                "Allocated {} GPU buffers ({} MiB VRAM, {} fused F16 GEMVs)…",
                physical_buffers.len(),
                total_allocated_bytes / (1024 * 1024),
                fusion_stats.fused_pairs,
            ),
        );
        yield_to_host().await;
        pop_gpu_error_scopes(&device, &gpu_errors, &adapter_diag, "GPU buffer allocation").await?;

        // 2. Compile active translated shaders into WebGPU pipelines.
        push_gpu_error_scopes(&device);
        on_progress(10, &format!("Compiling {} WebGPU shaders…", plan.shaders.len()));
        let mut pipelines = HashMap::with_capacity(plan.shaders.len());
        let total_shaders = plan.shaders.len().max(1);
        for (s_idx, s) in plan.shaders.iter().enumerate() {
            let ts = translated_shaders.get(&s.id).ok_or_else(|| {
                ExecutorError::Runtime(format!("missing translated shader {}", s.id))
            })?;
            pipelines.insert(s.id, compile_translated_pipeline(&device, ts));
            if s_idx + 1 == total_shaders || (s_idx + 1) % 2 == 0 {
                let pct = 10 + (((s_idx + 1) * 15) / total_shaders) as u32;
                on_progress(
                    pct,
                    &format!("Compiling WebGPU shaders ({}/{})…", s_idx + 1, total_shaders),
                );
                // Yield to the browser event loop so shader compilation never freezes the tab.
                yield_to_host().await;
            }
        }
        pop_gpu_error_scopes(&device, &gpu_errors, &adapter_diag, "shader pipeline compilation")
            .await?;

        // Preload small companion metadata entries (tokenizer.json, config.json, etc.) so
        // synchronous `read_entry_text()` works without retaining the multi-GB archive.
        let all_entry_names = archive.entry_names();
        let mut preloaded_entries: HashMap<String, Vec<u8>> = HashMap::new();
        for name in &all_entry_names {
            let is_companion = matches!(
                name.as_str(),
                "tokenizer.json"
                    | "tokenizer_config.json"
                    | "config.json"
                    | "generation_config.json"
                    | "special_tokens_map.json"
                    | "chat_template.jinja"
                    | "manifest.json"
            );
            if is_companion {
                if let Some(meta) = archive.entry(name) {
                    if meta.uncompressed_size <= 32 * 1024 * 1024 {
                        if let Ok(bytes) = archive.read_entry_all(&mut reader, name).await {
                            preloaded_entries.insert(name.clone(), bytes);
                        }
                    }
                }
            }
        }

        // 3. Preload any `.wasm` AOT kernel modules referenced by `WasmKernel` steps.
        let mut wasm_modules = HashMap::new();
        for st in &plan.steps {
            if let WebStepDesc::WasmKernel { export_name, .. } = st {
                let (mod_path, _) = resolve_wasm_target_async(export_name, &archive);
                if !wasm_modules.contains_key(&mod_path) {
                    let bytes = archive.read_entry_all(&mut reader, &mod_path).await?;
                    wasm_modules.insert(mod_path, bytes);
                }
            }
        }

        // 4. Stream weights strictly sequentially by (sdz_entry_name, sdz_entry_offset) in
        //    <= 16 MiB chunks straight into GPUBuffer slabs.
        let total_weight_bytes: u64 = plan
            .weights
            .iter()
            .map(|w| match w.storage_kind {
                WebWeightStorage::InlineBytes => w.inline_bytes.len() as u64,
                WebWeightStorage::SdzEntryRange => w.byte_length,
            })
            .sum();

        let mut ordered_indices: Vec<usize> = (0..plan.weights.len()).collect();
        ordered_indices.sort_by(|&a, &b| {
            let wa = &plan.weights[a];
            let wb = &plan.weights[b];
            wa.sdz_entry_name
                .cmp(&wb.sdz_entry_name)
                .then_with(|| wa.sdz_entry_offset.cmp(&wb.sdz_entry_offset))
        });

        let mut total_weight_bytes_streamed = 0u64;
        let mut bytes_since_flush = 0u64;
        let mut last_reported_pct = 25u32;
        on_progress(
            25,
            &format!(
                "Streaming weights to WebGPU (0 / {} MB)…",
                total_weight_bytes / (1024 * 1024)
            ),
        );

        push_gpu_error_scopes(&device);
        for wi in ordered_indices {
            let w = &plan.weights[wi];
            let phys_idx = *logical_to_physical
                .get(w.target_buffer_id as usize)
                .ok_or_else(|| {
                    ExecutorError::Runtime(format!(
                        "weight '{}' references invalid buffer {}",
                        w.name, w.target_buffer_id
                    ))
                })?;
            let target_gpu = &physical_buffers[phys_idx];
            match w.storage_kind {
                WebWeightStorage::InlineBytes => {
                    if !w.inline_bytes.is_empty() {
                        let aligned = pad_to_4(&w.inline_bytes);
                        queue.write_buffer(target_gpu, w.target_offset, &aligned);
                        total_weight_bytes_streamed += w.inline_bytes.len() as u64;
                        bytes_since_flush += aligned.len() as u64;
                    }
                }
                WebWeightStorage::SdzEntryRange => {
                    let mut remaining = w.byte_length;
                    let mut done = 0u64;
                    while remaining > 0 {
                        let step = (remaining as usize).min(WEIGHT_STREAM_CHUNK_BYTES);
                        let mut chunk = archive
                            .read_stored_range(
                                &mut reader,
                                &w.sdz_entry_name,
                                w.sdz_entry_offset + done,
                                step,
                            )
                            .await?;
                        let aligned_step = align_up(step as u64, 4) as usize;
                        if chunk.len() < aligned_step {
                            chunk.resize(aligned_step, 0);
                        }
                        queue.write_buffer(target_gpu, w.target_offset + done, &chunk[..aligned_step]);
                        done += step as u64;
                        remaining -= step as u64;
                        total_weight_bytes_streamed += step as u64;
                        bytes_since_flush += aligned_step as u64;
                        if bytes_since_flush >= WEIGHT_QUEUE_FLUSH_BYTES {
                            // Flush Chrome/Dawn IPC staging buffers to GPU VRAM and yield to UI.
                            queue.submit(std::iter::empty());
                            bytes_since_flush = 0;
                            yield_to_host().await;
                            check_gpu_error_sink(&gpu_errors, "weight streaming")?;
                        }
                        if total_weight_bytes > 0 {
                            let pct = 25 + ((total_weight_bytes_streamed * 70) / total_weight_bytes) as u32;
                            if pct > last_reported_pct {
                                last_reported_pct = pct;
                                on_progress(
                                    pct.min(95),
                                    &format!(
                                        "Streaming weights to WebGPU ({} / {} MB)…",
                                        total_weight_bytes_streamed / (1024 * 1024),
                                        total_weight_bytes / (1024 * 1024)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        if bytes_since_flush > 0 {
            queue.submit(std::iter::empty());
            yield_to_host().await;
        }

        // 5. Execute hoisted weight-invariant initialization steps ONCE now that weights are uploaded.
        run_hoisted_init_steps(
            &device,
            &queue,
            &plan,
            &hoisted.init_steps,
            &logical_to_physical,
            &physical_buffers,
            &pipelines,
        )?;

        // 6. Upload per-step RuntimeShapeTable uniform buffers for steady-state steps.
        let shape_table_buffers = upload_shape_tables(&device, &queue, &plan.steps, "shape_table_step");
        let prepared = prepare_execution(
            &device,
            &plan,
            &plan.steps,
            &logical_to_physical,
            &physical_buffers,
            &pipelines,
            &shape_table_buffers,
        )?;
        let sync_fence_src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdx_sync_fence_src"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.submit(std::iter::empty());
        yield_to_host().await;
        pop_gpu_error_scopes(&device, &gpu_errors, &adapter_diag, "weight upload and shape table init")
            .await?;

        Ok(Self {
            device,
            queue,
            archive: ArchiveStore::Preloaded {
                names: all_entry_names,
                entries: preloaded_entries,
            },
            plan,
            logical_to_physical,
            physical_buffers,
            input_ids,
            output_ids,
            pipelines,
            shape_table_buffers,
            wasm_modules,
            total_weight_bytes_streamed,
            prepared,
            gpu_errors,
            adapter_diag,
            total_allocated_bytes,
            fusion_stats,
            state_loopbacks: std::sync::Mutex::new(Vec::new()),
            readback_staging: std::sync::Mutex::new(None),
            sync_fence_src,
            sync_fence_staging: std::sync::Mutex::new(None),
            verified_first_run: AtomicBool::new(false),
            uniform_cache: std::sync::Mutex::new(HashMap::new()),
        })
    }

    pub fn plan(&self) -> &WebPlan {
        &self.plan
    }

    pub fn fusion_stats(&self) -> &F16GemvFusionStats {
        &self.fusion_stats
    }

    pub fn allocated_gpu_bytes(&self) -> u64 {
        self.total_allocated_bytes
    }

    pub fn adapter_diag(&self) -> &str {
        &self.adapter_diag
    }

    pub fn entry_names(&self) -> Vec<String> {
        self.archive.entry_names()
    }

    pub fn read_entry_bytes(&self, entry_name: &str) -> Result<Vec<u8>, ExecutorError> {
        Ok(self.archive.read_entry_all(entry_name)?)
    }

    pub fn output_names(&self) -> Vec<String> {
        self.plan
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalOutput && !b.name.is_empty())
            .map(|b| b.name.clone())
            .collect()
    }

    /// Upload external input bytes by name into the corresponding GPUBuffer.
    pub fn write_input_bytes(&self, name: &str, bytes: &[u8]) -> Result<(), ExecutorError> {
        let &buf_id = self
            .input_ids
            .get(name)
            .ok_or_else(|| ExecutorError::Runtime(format!("unknown external input '{name}'")))?;
        self.write_buffer_bytes(buf_id, bytes)
    }

    /// Upload bytes into any logical buffer by id.
    pub fn write_buffer_bytes(&self, buf_id: u32, bytes: &[u8]) -> Result<(), ExecutorError> {
        let phys_idx = *self
            .logical_to_physical
            .get(buf_id as usize)
            .ok_or_else(|| ExecutorError::Runtime(format!("invalid buffer id {buf_id}")))?;
        let phys = &self.physical_buffers[phys_idx];
        let aligned = pad_to_4(bytes);
        if let Ok(mut cache) = self.uniform_cache.lock() {
            cache.retain(|&(p, _), _| p != phys_idx);
        }
        self.queue.write_buffer(phys, 0, &aligned);
        Ok(())
    }

    /// Register on-GPU state loopback copies `(output_buf_id, input_buf_id)` to be executed via
    /// `encoder.copy_buffer_to_buffer` at the end of every `run()` call, eliminating expensive
    /// GPU->CPU->GPU `map_async` round-trips for recurrent/conv states.
    pub fn set_state_loopbacks(&self, pairs: &[(u32, u32)]) -> Result<(), ExecutorError> {
        let mut resolved = Vec::with_capacity(pairs.len());
        for &(out_id, in_id) in pairs {
            let out_buf = self
                .plan
                .buffers
                .get(out_id as usize)
                .ok_or_else(|| ExecutorError::Runtime(format!("invalid loopback output id {out_id}")))?;
            let in_buf = self
                .plan
                .buffers
                .get(in_id as usize)
                .ok_or_else(|| ExecutorError::Runtime(format!("invalid loopback input id {in_id}")))?;
            let src_phys = self.logical_to_physical[out_id as usize];
            let dst_phys = self.logical_to_physical[in_id as usize];
            if src_phys == dst_phys {
                continue;
            }
            let copy_len = align_up(out_buf.byte_size.min(in_buf.byte_size).max(4), 4);
            resolved.push((src_phys, dst_phys, copy_len));
        }
        if let Ok(mut guard) = self.state_loopbacks.lock() {
            *guard = resolved;
        }
        Ok(())
    }

    /// Execute all pre-built GPU batches in bounded command submissions (zero per-step bind-group
    /// allocations, on-GPU state loopback copies, full error-scope verification on first run).
    pub async fn run(&self) -> Result<ExecutionReport, ExecutorError> {
        check_gpu_error_sink(&self.gpu_errors, "before plan execution")?;

        let validate_first = !self.verified_first_run.load(Ordering::Relaxed);
        let loopbacks: Vec<(usize, usize, u64)> = self
            .state_loopbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let num_batches = self.prepared.batches.len();
        for (batch_idx, batch) in self.prepared.batches.iter().enumerate() {
            if validate_first {
                push_gpu_error_scopes(&self.device);
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sdx_plan_exec"),
                });
            let mut deferred_wasm: Option<(&str, &[u32])> = None;

            for op in &batch.ops {
                match op {
                    PreparedOp::ComputePass(dispatches) => {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("sdx_compute_pass"),
                            timestamp_writes: None,
                        });
                        let mut last_shader_id: Option<u32> = None;
                        let mut last_bind_group_idx: Option<usize> = None;
                        for d in dispatches {
                            if last_shader_id != Some(d.shader_id) {
                                let compiled = &self.pipelines[&d.shader_id];
                                cpass.set_pipeline(&compiled.pipeline);
                                last_shader_id = Some(d.shader_id);
                                last_bind_group_idx = None;
                            }
                            if last_bind_group_idx != Some(d.bind_group_idx) {
                                cpass.set_bind_group(
                                    0,
                                    &self.prepared.bind_groups[d.bind_group_idx],
                                    &[],
                                );
                                last_bind_group_idx = Some(d.bind_group_idx);
                            }
                            cpass.dispatch_workgroups(
                                d.workgroups[0],
                                d.workgroups[1],
                                d.workgroups[2],
                            );
                        }
                    }
                    PreparedOp::CopyToScratch {
                        src_phys_idx,
                        src_offset,
                        scratch_slot,
                        byte_length,
                    } => {
                        encoder.copy_buffer_to_buffer(
                            &self.physical_buffers[*src_phys_idx],
                            *src_offset,
                            &self.prepared.alias_scratch_buffers[*scratch_slot],
                            0,
                            *byte_length,
                        );
                    }
                    PreparedOp::CopyBuffer {
                        src_phys_idx,
                        src_offset,
                        dst_phys_idx,
                        dst_offset,
                        byte_length,
                    } => {
                        if let Ok(mut cache) = self.uniform_cache.lock() {
                            cache.retain(|&(p, _), _| p != *dst_phys_idx);
                        }
                        encoder.copy_buffer_to_buffer(
                            &self.physical_buffers[*src_phys_idx],
                            *src_offset,
                            &self.physical_buffers[*dst_phys_idx],
                            *dst_offset,
                            *byte_length,
                        );
                    }
                    PreparedOp::WriteUniform {
                        dst_phys_idx,
                        dst_offset,
                        data,
                    } => {
                        let skip = if let Ok(mut cache) = self.uniform_cache.lock() {
                            let key = (*dst_phys_idx, *dst_offset);
                            if cache.get(&key).map(|v| v.as_slice()) == Some(data.as_slice()) {
                                true
                            } else {
                                cache.insert(key, data.clone());
                                false
                            }
                        } else {
                            false
                        };
                        if !skip {
                            self.queue.write_buffer(
                                &self.physical_buffers[*dst_phys_idx],
                                *dst_offset,
                                data,
                            );
                        }
                    }
                    PreparedOp::WasmKernel {
                        export_name,
                        arg_buffers,
                    } => {
                        deferred_wasm = Some((export_name.as_str(), arg_buffers.as_slice()));
                    }
                }
            }

            if batch_idx + 1 == num_batches && deferred_wasm.is_none() {
                for &(src_phys, dst_phys, copy_len) in &loopbacks {
                    encoder.copy_buffer_to_buffer(
                        &self.physical_buffers[src_phys],
                        0,
                        &self.physical_buffers[dst_phys],
                        0,
                        copy_len,
                    );
                }
            }

            self.queue.submit(std::iter::once(encoder.finish()));

            if let Some((export_name, arg_buffers)) = deferred_wasm {
                self.run_wasm_kernel_step(export_name, arg_buffers).await?;
                if batch_idx + 1 == num_batches && !loopbacks.is_empty() {
                    let mut lb_enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("sdx_state_loopbacks"),
                            });
                    for &(src_phys, dst_phys, copy_len) in &loopbacks {
                        lb_enc.copy_buffer_to_buffer(
                            &self.physical_buffers[src_phys],
                            0,
                            &self.physical_buffers[dst_phys],
                            0,
                            copy_len,
                        );
                    }
                    self.queue.submit(std::iter::once(lb_enc.finish()));
                }
            }

            if validate_first {
                yield_to_host().await;
                pop_gpu_error_scopes(
                    &self.device,
                    &self.gpu_errors,
                    &self.adapter_diag,
                    &format!("GPU dispatch batch through step {}", batch.last_step_idx),
                )
                .await?;
            }
        }

        if validate_first {
            self.verified_first_run.store(true, Ordering::Relaxed);
        } else {
            check_gpu_error_sink(&self.gpu_errors, "plan execution")?;
        }

        Ok(ExecutionReport {
            num_gpu_dispatches: self.prepared.num_gpu_dispatches,
            num_compute_passes: self.prepared.num_compute_passes,
            num_buffer_copies: self.prepared.num_buffer_copies + loopbacks.len(),
            total_weight_bytes_streamed: self.total_weight_bytes_streamed,
            num_physical_buffers: self.physical_buffers.len(),
            num_unique_bind_groups: self.prepared.bind_groups.len(),
        })
    }

    /// Asynchronously read back an external output buffer by name (WebGPU `map_async`).
    pub async fn read_output_bytes(&self, name: &str) -> Result<Vec<u8>, ExecutorError> {
        let &buf_id = self
            .output_ids
            .get(name)
            .ok_or_else(|| ExecutorError::Runtime(format!("unknown external output '{name}'")))?;
        self.read_buffer_bytes(buf_id).await
    }

    /// Execute an AOT-compiled `WasmKernel` step (emitted by `MLIREngine` `AOTTarget::WASM32` +
    /// `CpuIRBuilder` 32-bit pointer lowering) by marshaling its argument buffers between WebGPU
    /// and the module's linear `WebAssembly.Memory`.
    async fn run_wasm_kernel_step(
        &self,
        export_spec: &str,
        arg_buffer_ids: &[u32],
    ) -> Result<(), ExecutorError> {
        let (module_path, export_name) = match export_spec.split_once("::") {
            Some((m, f)) => (m.to_string(), f.to_string()),
            None => {
                let per_kernel = format!("web/wasm/{export_spec}.wasm");
                if self.wasm_modules.contains_key(&per_kernel) {
                    (per_kernel, export_spec.to_string())
                } else {
                    ("web/kernels.wasm".to_string(), export_spec.to_string())
                }
            }
        };
        let bytes = self.wasm_modules.get(&module_path).ok_or_else(|| {
            ExecutorError::Runtime(format!(
                "WasmKernel step references missing module '{module_path}'"
            ))
        })?;
        if bytes.len() < 8 || &bytes[..4] != b"\0asm" {
            return Err(ExecutorError::Runtime(format!(
                "WasmKernel module '{module_path}' does not start with WebAssembly magic header"
            )));
        }
        for &buf_id in arg_buffer_ids {
            if (buf_id as usize) >= self.plan.buffers.len() {
                return Err(ExecutorError::Runtime(format!(
                    "WasmKernel step '{export_name}' references out-of-range buffer_id {buf_id}"
                )));
            }
        }

        #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
        {
            use wasm_bindgen::JsCast;
            use wasm_bindgen::JsValue;

            // 1. Read GPU buffers to host Vec<u8> so the WASM kernel sees up-to-date inputs.
            let mut arg_bytes: Vec<Vec<u8>> = Vec::with_capacity(arg_buffer_ids.len());
            for &buf_id in arg_buffer_ids {
                arg_bytes.push(self.read_buffer_bytes(buf_id).await?);
            }

            // 2. Instantiate the AOT `.wasm` kernel module in the browser WebAssembly engine.
            let imports = js_sys::Object::new();
            let inst_promise = js_sys::WebAssembly::instantiate_buffer(bytes.as_slice(), &imports);
            let inst_obj = wasm_bindgen_futures::JsFuture::from(inst_promise)
                .await
                .map_err(|e| {
                    ExecutorError::Runtime(format!(
                        "WebAssembly.instantiate('{module_path}') failed: {e:?}"
                    ))
                })?;
            let instance_val =
                js_sys::Reflect::get(&inst_obj, &JsValue::from_str("instance")).map_err(|e| {
                    ExecutorError::Runtime(format!(
                        "missing WebAssembly.Instance for '{module_path}': {e:?}"
                    ))
                })?;
            let instance: js_sys::WebAssembly::Instance =
                instance_val.dyn_into().map_err(|_| {
                    ExecutorError::Runtime(format!(
                        "invalid WebAssembly.Instance object for '{module_path}'"
                    ))
                })?;
            let exports = instance.exports();

            let mem_val =
                js_sys::Reflect::get(&exports, &JsValue::from_str("memory")).map_err(|e| {
                    ExecutorError::Runtime(format!(
                        "WasmKernel '{module_path}' has no exported 'memory': {e:?}"
                    ))
                })?;
            let memory: js_sys::WebAssembly::Memory = mem_val.dyn_into().map_err(|_| {
                ExecutorError::Runtime(format!(
                    "WasmKernel '{module_path}' export 'memory' is not WebAssembly.Memory"
                ))
            })?;

            let fn_val =
                js_sys::Reflect::get(&exports, &JsValue::from_str(&export_name)).map_err(|e| {
                    ExecutorError::Runtime(format!(
                        "WasmKernel '{module_path}' missing export '{export_name}': {e:?}"
                    ))
                })?;
            let func: js_sys::Function = fn_val.dyn_into().map_err(|_| {
                ExecutorError::Runtime(format!(
                    "WasmKernel '{module_path}' export '{export_name}' is not a function"
                ))
            })?;

            // 3. Place argument buffers at 16-byte aligned offsets above __heap_base (or 64 KiB).
            let mut cursor: usize = 65536;
            if let Ok(hb) = js_sys::Reflect::get(&exports, &JsValue::from_str("__heap_base")) {
                if let Some(n) = hb.as_f64() {
                    if n.is_finite() && n > 0.0 {
                        cursor = cursor.max(n as usize);
                    }
                } else if let Ok(v) = js_sys::Reflect::get(&hb, &JsValue::from_str("value")) {
                    if let Some(n) = v.as_f64() {
                        if n.is_finite() && n > 0.0 {
                            cursor = cursor.max(n as usize);
                        }
                    }
                }
            }

            let mut ptrs: Vec<usize> = Vec::with_capacity(arg_bytes.len());
            for buf in &arg_bytes {
                cursor = align_up(cursor as u64, 16) as usize;
                ptrs.push(cursor);
                cursor += buf.len().max(16);
            }

            let cur_byte_len = js_sys::Uint8Array::new(&memory.buffer()).byte_length() as usize;
            if cursor > cur_byte_len {
                let extra_bytes = cursor - cur_byte_len;
                let extra_pages = extra_bytes.div_ceil(65536) as u32;
                let prev = memory.grow(extra_pages);
                if prev == u32::MAX {
                    return Err(ExecutorError::Runtime(format!(
                        "WebAssembly.Memory.grow({extra_pages}) failed for '{module_path}'"
                    )));
                }
            }

            {
                let mem_view = js_sys::Uint8Array::new(&memory.buffer());
                for (buf, &ptr) in arg_bytes.iter().zip(ptrs.iter()) {
                    let sub = mem_view.subarray(ptr as u32, (ptr + buf.len()) as u32);
                    sub.copy_from(buf.as_slice());
                }
            }

            // 4. Invoke exported kernel(ptr0, ptr1, ...)
            let js_args = js_sys::Array::new();
            for &ptr in &ptrs {
                js_args.push(&JsValue::from(ptr as u32));
            }
            func.apply(&JsValue::UNDEFINED, &js_args).map_err(|e| {
                ExecutorError::Runtime(format!(
                    "WasmKernel '{module_path}::{export_name}' trapped: {e:?}"
                ))
            })?;

            // 5. Re-acquire memory view (kernel may have grown memory) and write back to GPU buffers.
            let mem_view = js_sys::Uint8Array::new(&memory.buffer());
            for ((&buf_id, buf), &ptr) in arg_buffer_ids
                .iter()
                .zip(arg_bytes.iter())
                .zip(ptrs.iter())
            {
                let mut updated = vec![0u8; buf.len()];
                let sub = mem_view.subarray(ptr as u32, (ptr + buf.len()) as u32);
                sub.copy_to(&mut updated);
                let phys = &self.physical_buffers[self.logical_to_physical[buf_id as usize]];
                let aligned = pad_to_4(&updated);
                self.queue.write_buffer(phys, 0, &aligned);
            }
            Ok(())
        }

        #[cfg(not(all(target_arch = "wasm32", feature = "wasm")))]
        {
            Err(ExecutorError::Runtime(format!(
                "WasmKernel step '{module_path}::{export_name}' ({} bytes, {} args) requires the wasm32 browser host (--features wasm)",
                bytes.len(),
                arg_buffer_ids.len()
            )))
        }
    }

    /// Wait for all previously submitted GPU work on the queue to complete using a tiny 4-byte
    /// fence copy + `map_async(Read)` round-trip. Works uniformly across Chrome Dawn, Firefox
    /// wgpu-core, Safari, and native wgpu (without relying on `wgpu 24.0.5`'s unimplemented
    /// wasm32 `queue.on_submitted_work_done()`).
    pub async fn sync_gpu(&self) -> Result<(), ExecutorError> {
        let mut staging_opt = self
            .sync_fence_staging
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        let staging = match staging_opt.take() {
            Some(existing) => existing,
            None => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdx_sync_fence_staging"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdx_sync_fence"),
            });
        encoder.copy_buffer_to_buffer(&self.sync_fence_src, 0, &staging, 0, 4);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(0..4);
        if let Err(e) = self.map_slice_read(slice).await {
            staging.destroy();
            return Err(self.format_map_async_error(e, "sdx_sync_fence", 4).await);
        }
        staging.unmap();
        if let Ok(mut guard) = self.sync_fence_staging.lock() {
            *guard = Some(staging);
        }
        check_gpu_error_sink(&self.gpu_errors, "GPU queue sync")?;
        Ok(())
    }

    async fn map_slice_read(&self, slice: wgpu::BufferSlice<'_>) -> Result<(), wgpu::BufferAsyncError> {
        let ready = Arc::new(std::sync::Mutex::new((
            Option::<Result<(), wgpu::BufferAsyncError>>::None,
            Option::<std::task::Waker>::None,
        )));
        let ready_cb = Arc::clone(&ready);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut guard = ready_cb.lock().unwrap();
            guard.0 = Some(res);
            if let Some(waker) = guard.1.take() {
                waker.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);

        struct MapFuture(
            Arc<std::sync::Mutex<(Option<Result<(), wgpu::BufferAsyncError>>, Option<std::task::Waker>)>>,
        );
        impl std::future::Future for MapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;
            fn poll(
                self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Self::Output> {
                let mut guard = self.0.lock().unwrap();
                if let Some(res) = guard.0.take() {
                    std::task::Poll::Ready(res)
                } else {
                    guard.1 = Some(cx.waker().clone());
                    std::task::Poll::Pending
                }
            }
        }
        MapFuture(ready).await
    }

    async fn format_map_async_error(
        &self,
        e: wgpu::BufferAsyncError,
        buf_name: &str,
        byte_size: u64,
    ) -> ExecutorError {
        yield_to_host().await;
        let mut errs: Vec<String> = self
            .gpu_errors
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        if errs.is_empty() {
            // Probe error scopes to surface Dawn/wgpu-core device-lost details when on_uncaptured_error did not fire.
            push_gpu_error_scopes(&self.device);
            let probe = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdx_err_probe"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            probe.destroy();
            if let Err(ExecutorError::Runtime(msg)) =
                pop_gpu_error_scopes(&self.device, &self.gpu_errors, &self.adapter_diag, "device probe").await
            {
                errs.push(msg);
            }
        }
        if !errs.is_empty() {
            return ExecutorError::Runtime(format!(
                "buffer map_async failed ({e:?}) for '{buf_name}' ({byte_size} B) [{}]: {}",
                self.adapter_diag,
                errs.join(" | ")
            ));
        }
        ExecutorError::Runtime(format!(
            "buffer map_async failed ({e:?}) for '{buf_name}' ({byte_size} B) [{}] — WebGPU device was likely lost/reset by GPU driver TDR timeout or VRAM pressure during compute (check chrome://gpu and DevTools console for exact Dawn message)",
            self.adapter_diag
        ))
    }

    /// Asynchronously read back any logical buffer by id (used for outputs and diagnostics).
    pub async fn read_buffer_bytes(&self, buf_id: u32) -> Result<Vec<u8>, ExecutorError> {
        let buf_name = &self.plan.buffers[buf_id as usize].name;
        let byte_size = self.plan.buffers[buf_id as usize].byte_size;
        let aligned_size = align_up(byte_size.max(4), 4);
        let src = &self.physical_buffers[self.logical_to_physical[buf_id as usize]];

        let mut staging_opt = self
            .readback_staging
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        let staging = match staging_opt.take() {
            Some(existing) if existing.size() >= aligned_size => existing,
            Some(smaller) => {
                smaller.destroy();
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sdx_readback_staging"),
                    size: aligned_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }
            None => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdx_readback_staging"),
                size: aligned_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdx_readback"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, aligned_size);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(0..aligned_size);
        if let Err(e) = self.map_slice_read(slice).await {
            staging.destroy();
            return Err(self.format_map_async_error(e, buf_name, byte_size).await);
        }

        let mapped = slice.get_mapped_range();
        let result = mapped[..byte_size as usize].to_vec();
        drop(mapped);
        staging.unmap();
        if let Ok(mut guard) = self.readback_staging.lock() {
            *guard = Some(staging);
        }
        Ok(result)
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    (value + align - 1) & !(align - 1)
}

fn pad_to_4(bytes: &[u8]) -> Vec<u8> {
    let aligned = align_up(bytes.len() as u64, 4) as usize;
    let mut out = Vec::with_capacity(aligned);
    out.extend_from_slice(bytes);
    out.resize(aligned, 0);
    out
}

fn resolve_wasm_target(export_spec: &str, archive: &SdzArchive) -> (String, String) {
    if let Some((m, f)) = export_spec.split_once("::") {
        return (m.to_string(), f.to_string());
    }
    let per_kernel = format!("web/wasm/{export_spec}.wasm");
    if archive.entry(&per_kernel).is_some() {
        (per_kernel, export_spec.to_string())
    } else {
        ("web/kernels.wasm".to_string(), export_spec.to_string())
    }
}

fn resolve_wasm_target_async(export_spec: &str, archive: &AsyncSdzArchive) -> (String, String) {
    if let Some((m, f)) = export_spec.split_once("::") {
        return (m.to_string(), f.to_string());
    }
    let per_kernel = format!("web/wasm/{export_spec}.wasm");
    if archive.entry(&per_kernel).is_some() {
        (per_kernel, export_spec.to_string())
    } else {
        ("web/kernels.wasm".to_string(), export_spec.to_string())
    }
}
