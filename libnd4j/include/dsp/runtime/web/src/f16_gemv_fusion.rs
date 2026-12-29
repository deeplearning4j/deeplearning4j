/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! Generic plan-level dataflow hoisting for WebGPU execution plans.
//!
//! All kernel fusion and direct-dequant lowering (F16 mixed-dtype GEMV, GGML Q4_0/Q8_0/Q4_K/
//! Q5_K/Q6_K direct-dequant GEMV, fused range epilogues, fused causal_conv1d) happens upstream
//! in Layer 2 (`VulkanOpLowerings` + `WebPlanExporter`). The WebGPU runtime contains zero
//! op-specific or hand-coded compute shaders: it executes the exported MLIR->SPIR-V kernels
//! directly and hoists strictly weight-invariant setup steps out of the per-token loop.

use std::collections::{HashMap, HashSet};

use crate::plan::{
    WebBufferKind, WebPlan, WebShaderBindingDesc, WebShaderBindingKind, WebStepDesc,
};

/// Pre-translated shader source + reflected bindings used during plan hoisting and pipeline
/// creation.
#[derive(Debug, Clone)]
pub struct TranslatedShader {
    pub id: u32,
    pub artifact_path: String,
    pub wgsl: String,
    pub entry_point: String,
    pub bindings: Vec<WebShaderBindingDesc>,
}

/// Summary metrics reported to plan diagnostics.
#[derive(Debug, Clone, Default)]
pub struct F16GemvFusionStats {
    pub fused_pairs: usize,
    pub eliminated_cast_steps: usize,
    pub eliminated_arena_bytes: u64,
    pub eliminated_traffic_bytes: u64,
    pub hoisted_init_steps: usize,
    pub hoisted_persistent_bytes: u64,
}

/// Result of [`hoist_weight_invariant_steps`]: steps to execute once at model initialization
/// plus the set of `IntermediateArena` buffer IDs that must remain persistently allocated
/// across all steady-state `run()` calls.
#[derive(Debug, Clone, Default)]
pub struct HoistedInitPlan {
    pub init_steps: Vec<WebStepDesc>,
    pub persistent_buffer_ids: HashSet<u32>,
    pub total_persistent_bytes: u64,
}

fn binding_kind_for(shader: &TranslatedShader, binding: u32) -> Option<WebShaderBindingKind> {
    shader
        .bindings
        .iter()
        .find(|b| b.binding == binding)
        .map(|b| b.kind)
}

/// Hoist weight-invariant steps out of `plan.steps` into a one-time initialization schedule
/// executed once after weight upload.
///
/// Only hoists steps whose inputs are strictly weight-invariant (`WeightSlab`, `Uniform`, or
/// already-hoisted buffers) and whose outputs are single-writer `IntermediateArena` buffers
/// fitting within `max_total_bytes` (default 32 MiB).
pub fn hoist_weight_invariant_steps(
    plan: &mut WebPlan,
    translated_shaders: &HashMap<u32, TranslatedShader>,
    max_total_bytes: u64,
) -> HoistedInitPlan {
    let mut result = HoistedInitPlan::default();
    if plan.steps.is_empty() || plan.buffers.is_empty() || max_total_bytes == 0 {
        return result;
    }

    let weight_target_ids: HashSet<u32> = plan.weights.iter().map(|w| w.target_buffer_id).collect();

    // Count total write sites for every buffer across the whole plan so we never hoist a buffer
    // that is written more than once or mutated by non-dispatch steps.
    let mut write_counts: HashMap<u32, usize> = HashMap::new();
    let mut non_dispatch_touched: HashSet<u32> = HashSet::new();
    for st in &plan.steps {
        match st {
            WebStepDesc::GpuDispatch {
                shader_id,
                bindings,
                ..
            } => {
                let shader = translated_shaders.get(shader_id);
                for db in bindings {
                    match shader.and_then(|s| binding_kind_for(s, db.binding)) {
                        Some(WebShaderBindingKind::StorageReadWrite) => {
                            *write_counts.entry(db.buffer_id).or_insert(0) += 1;
                        }
                        None => {
                            non_dispatch_touched.insert(db.buffer_id);
                        }
                        _ => {}
                    }
                }
            }
            WebStepDesc::CopyBuffer {
                dst_buffer_id,
                ..
            } => {
                *write_counts.entry(*dst_buffer_id).or_insert(0) += 1;
                non_dispatch_touched.insert(*dst_buffer_id);
            }
            WebStepDesc::WriteUniform { dst_buffer_id, .. } => {
                *write_counts.entry(*dst_buffer_id).or_insert(0) += 1;
                non_dispatch_touched.insert(*dst_buffer_id);
            }
            WebStepDesc::WasmKernel { arg_buffers, .. } => {
                for &bid in arg_buffers {
                    *write_counts.entry(bid).or_insert(0) += 1;
                    non_dispatch_touched.insert(bid);
                }
            }
        }
    }

    let mut invariant_bufs: HashSet<u32> = plan
        .buffers
        .iter()
        .filter(|b| matches!(b.kind, WebBufferKind::WeightSlab | WebBufferKind::Uniform))
        .map(|b| b.id)
        .collect();

    let mut hoist_flags = vec![false; plan.steps.len()];
    let mut used_bytes: u64 = 0;

    for (si, st) in plan.steps.iter().enumerate() {
        let WebStepDesc::GpuDispatch {
            shader_id,
            bindings,
            ..
        } = st
        else {
            continue;
        };
        let Some(shader) = translated_shaders.get(shader_id) else {
            continue;
        };

        let mut ro_ids: HashSet<u32> = HashSet::new();
        let mut rw_ids: Vec<u32> = Vec::new();
        let mut eligible = true;
        for db in bindings {
            match binding_kind_for(shader, db.binding) {
                Some(WebShaderBindingKind::StorageReadOnly | WebShaderBindingKind::Uniform) => {
                    if !invariant_bufs.contains(&db.buffer_id) {
                        eligible = false;
                        break;
                    }
                    ro_ids.insert(db.buffer_id);
                }
                Some(WebShaderBindingKind::StorageReadWrite) => {
                    rw_ids.push(db.buffer_id);
                }
                None => {
                    eligible = false;
                    break;
                }
            }
        }
        if !eligible || rw_ids.is_empty() {
            continue;
        }

        let mut step_out_bytes: u64 = 0;
        let mut seen_rw: HashSet<u32> = HashSet::new();
        for &rid in &rw_ids {
            if !seen_rw.insert(rid) {
                eligible = false;
                break;
            }
            if ro_ids.contains(&rid)
                || weight_target_ids.contains(&rid)
                || non_dispatch_touched.contains(&rid)
                || write_counts.get(&rid).copied().unwrap_or(0) != 1
            {
                eligible = false;
                break;
            }
            let Some(b) = plan.buffers.get(rid as usize) else {
                eligible = false;
                break;
            };
            if b.kind != WebBufferKind::IntermediateArena {
                eligible = false;
                break;
            }
            step_out_bytes = step_out_bytes.saturating_add(b.byte_size);
        }
        if !eligible || used_bytes.saturating_add(step_out_bytes) > max_total_bytes {
            continue;
        }

        hoist_flags[si] = true;
        used_bytes = used_bytes.saturating_add(step_out_bytes);
        for rid in rw_ids {
            invariant_bufs.insert(rid);
            result.persistent_buffer_ids.insert(rid);
        }
    }

    if !hoist_flags.iter().any(|&h| h) {
        return result;
    }

    let mut steady_steps = Vec::with_capacity(plan.steps.len());
    for (si, st) in plan.steps.drain(..).enumerate() {
        if hoist_flags[si] {
            result.init_steps.push(st);
        } else {
            steady_steps.push(st);
        }
    }
    plan.steps = steady_steps;
    result.total_persistent_bytes = used_bytes;
    result
}
