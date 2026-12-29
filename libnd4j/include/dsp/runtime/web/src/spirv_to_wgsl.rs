/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! SPIR-V -> WGSL compiler and static validator (including WGSL uniformity analysis)
//! powered by Naga.

use crate::plan::WebShaderBindingDesc;
#[cfg(feature = "spirv-compiler")]
use crate::plan::WebShaderBindingKind;
#[cfg(feature = "spirv-compiler")]
use naga::back::wgsl;
#[cfg(feature = "spirv-compiler")]
use naga::front::spv;
#[cfg(feature = "spirv-compiler")]
use naga::valid::{Capabilities, ValidationFlags, Validator};
#[cfg(feature = "spirv-compiler")]
use naga::{AddressSpace, StorageAccess};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ShaderCompileError {
    #[error("SPIR-V parse failed: {0}")]
    SpirvParse(String),
    #[error("WGSL parse failed: {0}")]
    WgslParse(String),
    #[error("Naga validation failed (including uniformity/capabilities): {0}")]
    Validation(String),
    #[error("WGSL emission failed: {0}")]
    WgslEmit(String),
    #[error("invalid SPIR-V byte length: {0} (must be >= 20 and multiple of 4)")]
    InvalidSpirvLength(usize),
    #[error("SPIR-V compiler feature disabled; package pre-compiled WGSL shaders for lean WASM")]
    CompilerDisabled,
}

#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    pub wgsl: String,
    pub entry_points: Vec<String>,
    pub workgroup_sizes: Vec<[u32; 3]>,
    pub bindings: Vec<WebShaderBindingDesc>,
}

#[cfg(feature = "spirv-compiler")]
fn reflect_bindings(module: &naga::Module) -> Vec<WebShaderBindingDesc> {
    let mut out = Vec::new();
    for (_handle, var) in module.global_variables.iter() {
        let Some(ref rb) = var.binding else { continue };
        if rb.group != 0 {
            continue;
        }
        let kind = match var.space {
            AddressSpace::Uniform => WebShaderBindingKind::Uniform,
            AddressSpace::Storage { access } => {
                if access.contains(StorageAccess::STORE) {
                    WebShaderBindingKind::StorageReadWrite
                } else {
                    WebShaderBindingKind::StorageReadOnly
                }
            }
            _ => continue,
        };
        out.push(WebShaderBindingDesc {
            binding: rb.binding,
            kind,
        });
    }
    out.sort_by_key(|b| b.binding);
    out
}

#[cfg(feature = "spirv-compiler")]
fn mark_readonly_storage_globals(module: &mut naga::Module) {
    use std::collections::HashSet;

    fn trace_global_root(
        expr: naga::Handle<naga::Expression>,
        arena: &naga::Arena<naga::Expression>,
    ) -> Option<naga::Handle<naga::GlobalVariable>> {
        let mut cur = expr;
        for _ in 0..64 {
            match &arena[cur] {
                naga::Expression::GlobalVariable(gv) => return Some(*gv),
                naga::Expression::Access { base, .. }
                | naga::Expression::AccessIndex { base, .. } => {
                    cur = *base;
                }
                _ => return None,
            }
        }
        None
    }

    fn scan_block(
        block: &naga::Block,
        arena: &naga::Arena<naga::Expression>,
        written: &mut HashSet<naga::Handle<naga::GlobalVariable>>,
    ) {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::Store { pointer, .. }
                | naga::Statement::Atomic { pointer, .. } => {
                    if let Some(gv) = trace_global_root(*pointer, arena) {
                        written.insert(gv);
                    }
                }
                naga::Statement::Call { arguments, .. } => {
                    // Conservatively treat any storage pointer passed into a helper call as written.
                    for &arg in arguments {
                        if let Some(gv) = trace_global_root(arg, arena) {
                            written.insert(gv);
                        }
                    }
                }
                naga::Statement::Block(b) => scan_block(b, arena, written),
                naga::Statement::If { accept, reject, .. } => {
                    scan_block(accept, arena, written);
                    scan_block(reject, arena, written);
                }
                naga::Statement::Switch { cases, .. } => {
                    for c in cases {
                        scan_block(&c.body, arena, written);
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, arena, written);
                    scan_block(continuing, arena, written);
                }
                _ => {}
            }
        }
    }

    let mut written: HashSet<naga::Handle<naga::GlobalVariable>> = HashSet::new();
    for (_h, func) in module.functions.iter() {
        scan_block(&func.body, &func.expressions, &mut written);
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function.expressions, &mut written);
    }

    for (gv_handle, var) in module.global_variables.iter_mut() {
        if let AddressSpace::Storage { access } = var.space {
            if access.contains(StorageAccess::STORE) && !written.contains(&gv_handle) {
                var.space = AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                };
            }
        }
    }
}

/// Translate SPIR-V binary bytes emitted by `WebGpuSpirvLowering` into validated WGSL.
#[cfg(feature = "spirv-compiler")]
pub fn compile_spirv_to_wgsl(
    spirv_bytes: &[u8],
    allow_f16: bool,
    allow_subgroups: bool,
) -> Result<CompiledWgsl, ShaderCompileError> {
    if spirv_bytes.len() < 20 || spirv_bytes.len() % 4 != 0 {
        return Err(ShaderCompileError::InvalidSpirvLength(spirv_bytes.len()));
    }

    let options = spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let mut module = spv::parse_u8_slice(spirv_bytes, &options)
        .map_err(|e| ShaderCompileError::SpirvParse(format!("{e:?}")))?;

    // Downgrade never-written Storage buffers from `read_write` to `read` so WebGPU allows
    // binding the same input buffer to multiple read bindings (e.g. `mul(x, x)`) and gives the
    // executor exact read-only vs read-write metadata for pass scheduling and in-place de-aliasing.
    mark_readonly_storage_globals(&mut module);

    let _ = allow_f16;
    let mut caps = Capabilities::empty();
    if allow_subgroups {
        caps |= Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER;
    }

    let mut validator = Validator::new(ValidationFlags::all(), caps);
    let info = validator
        .validate(&module)
        .map_err(|e| ShaderCompileError::Validation(e.emit_to_string("")))?;

    let raw_wgsl = wgsl::write_string(&module, &info, wgsl::WriterFlags::empty())
        .map_err(|e| ShaderCompileError::WgslEmit(format!("{e:?}")))?;
    let wgsl = sanitize_wgsl_for_webgpu(&raw_wgsl);

    let entry_points = module.entry_points.iter().map(|ep| ep.name.clone()).collect();
    let workgroup_sizes = module
        .entry_points
        .iter()
        .map(|ep| ep.workgroup_size)
        .collect();
    let bindings = reflect_bindings(&module);

    Ok(CompiledWgsl {
        wgsl,
        entry_points,
        workgroup_sizes,
        bindings,
    })
}

fn parse_wgsl_int_literal_u32(raw: &str) -> Option<u32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r.trim_start())
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r.trim_start())
    } else {
        (false, s)
    };
    let (is_unsigned, digits) = if let Some(d) = rest.strip_suffix('u') {
        (true, d)
    } else if let Some(d) = rest.strip_suffix('i') {
        (false, d)
    } else {
        (false, rest)
    };
    if neg && is_unsigned {
        return None;
    }
    let (radix, num_str) = if let Some(h) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        (16, h)
    } else {
        (10, digits)
    };
    if num_str.is_empty() {
        return None;
    }
    let mag = u64::from_str_radix(num_str, radix).ok()?;
    if neg {
        let signed = -(mag as i64);
        if signed < i32::MIN as i64 || signed > i32::MAX as i64 {
            return None;
        }
        Some((signed as i32) as u32)
    } else if mag <= u32::MAX as u64 {
        Some(mag as u32)
    } else {
        None
    }
}

fn is_nonfinite_f32_bits(bits: u32) -> bool {
    (bits & 0x7F80_0000) == 0x7F80_0000
}

fn is_nonfinite_vec2_f16_bits(bits: u32) -> bool {
    ((bits & 0x7C00) == 0x7C00) || (((bits >> 16) & 0x7C00) == 0x7C00)
}

/// Rewrite WGSL const-eval `bitcast<f32>(<non-finite int literal>)` (and `bitcast<vec2<f16>>(...)`)
/// through a non-const helper function.
///
/// Per W3C WGSL §14.7.1, Chrome's Tint parser evaluates `bitcast<f32>(2147483647u)` /
/// `bitcast<f32>(2139095040u)` at compile time and rejects NaN / ±Inf const-expressions
/// (`error: value nan/inf cannot be represented as 'f32'`). Routing the bit pattern through a
/// tiny user-defined function makes the bitcast a runtime expression (preserving exact IEEE-754
/// bits and WGSL uniformity) so Tint accepts every shader cleanly.
pub fn sanitize_wgsl_for_webgpu(wgsl: &str) -> String {
    let mut out = String::with_capacity(wgsl.len() + 128);
    let mut needs_f32_helper = false;
    let mut needs_vec2_f16_helper = false;
    let bytes = wgsl.as_bytes();
    let mut pos = 0usize;

    while pos < wgsl.len() {
        let rem = &wgsl[pos..];
        let next_f32 = rem.find("bitcast<f32>(");
        let next_f16 = rem.find("bitcast<vec2<f16>>(");
        let (rel_idx, prefix_len, is_f16) = match (next_f32, next_f16) {
            (Some(a), Some(b)) if a <= b => (a, "bitcast<f32>(".len(), false),
            (Some(_), Some(b)) => (b, "bitcast<vec2<f16>>(".len(), true),
            (Some(a), None) => (a, "bitcast<f32>(".len(), false),
            (None, Some(b)) => (b, "bitcast<vec2<f16>>(".len(), true),
            (None, None) => {
                out.push_str(rem);
                break;
            }
        };

        let start = pos + rel_idx;
        // Guard against matching a suffix of an identifier (e.g. `my_bitcast<f32>(`).
        if start > 0 {
            let prev = bytes[start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                out.push_str(&wgsl[pos..start + prefix_len]);
                pos = start + prefix_len;
                continue;
            }
        }

        let arg_start = start + prefix_len;
        let mut depth = 1usize;
        let mut scan = arg_start;
        while scan < bytes.len() && depth > 0 {
            match bytes[scan] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            if depth > 0 {
                scan += 1;
            }
        }
        if depth != 0 {
            out.push_str(&wgsl[pos..]);
            break;
        }
        let arg_str = &wgsl[arg_start..scan];
        let replaced = if let Some(bits) = parse_wgsl_int_literal_u32(arg_str) {
            if !is_f16 && is_nonfinite_f32_bits(bits) {
                needs_f32_helper = true;
                Some(format!("_sdx_f32_from_bits({bits}u)"))
            } else if is_f16 && is_nonfinite_vec2_f16_bits(bits) {
                needs_vec2_f16_helper = true;
                Some(format!("_sdx_vec2_f16_from_bits({bits}u)"))
            } else {
                None
            }
        } else {
            None
        };

        if let Some(repl) = replaced {
            out.push_str(&wgsl[pos..start]);
            out.push_str(&repl);
            pos = scan + 1;
        } else {
            out.push_str(&wgsl[pos..start + prefix_len]);
            pos = start + prefix_len;
        }
    }

    if !needs_f32_helper && !needs_vec2_f16_helper {
        return wgsl.to_string();
    }

    let mut helper = String::new();
    if needs_f32_helper {
        helper.push_str("fn _sdx_f32_from_bits(bits: u32) -> f32 {\n    return bitcast<f32>(bits);\n}\n\n");
    }
    if needs_vec2_f16_helper {
        helper.push_str(
            "fn _sdx_vec2_f16_from_bits(bits: u32) -> vec2<f16> {\n    return bitcast<vec2<f16>>(bits);\n}\n\n",
        );
    }

    // Insert helpers immediately after any leading WGSL directives (`enable`, `requires`, `diagnostic`).
    let mut insert_at = 0usize;
    for line in out.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("enable ")
            || trimmed.starts_with("requires ")
            || trimmed.starts_with("diagnostic(")
        {
            insert_at += line.len();
        } else {
            break;
        }
    }
    let mut final_wgsl = String::with_capacity(out.len() + helper.len());
    final_wgsl.push_str(&out[..insert_at]);
    final_wgsl.push_str(&helper);
    final_wgsl.push_str(&out[insert_at..]);
    final_wgsl
}

#[cfg(not(feature = "spirv-compiler"))]
pub fn compile_spirv_to_wgsl(
    _spirv_bytes: &[u8],
    _allow_f16: bool,
    _allow_subgroups: bool,
) -> Result<CompiledWgsl, ShaderCompileError> {
    Err(ShaderCompileError::CompilerDisabled)
}

/// Validate an existing WGSL shader string against WebGPU rules & uniformity.
#[cfg(feature = "spirv-compiler")]
pub fn validate_wgsl(
    wgsl_source: &str,
    allow_f16: bool,
    allow_subgroups: bool,
) -> Result<(), ShaderCompileError> {
    let module = naga::front::wgsl::parse_str(wgsl_source)
        .map_err(|e| ShaderCompileError::WgslParse(e.emit_to_string(wgsl_source)))?;
    let _ = allow_f16;
    let mut caps = Capabilities::empty();
    if allow_subgroups {
        caps |= Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER;
    }
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .map_err(|e| ShaderCompileError::Validation(e.emit_to_string(wgsl_source)))?;
    Ok(())
}

#[cfg(not(feature = "spirv-compiler"))]
pub fn validate_wgsl(
    _wgsl_source: &str,
    _allow_f16: bool,
    _allow_subgroups: bool,
) -> Result<(), ShaderCompileError> {
    // Lean browser WASM delegates WGSL validation directly to navigator.gpu.createShaderModule.
    Ok(())
}

#[cfg(all(test, feature = "spirv-compiler"))]
mod tests {
    use super::*;

    #[test]
    fn rewrites_nonfinite_const_f32_bitcasts_and_validates() {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    let a = bitcast<f32>(2147483647u);
    let b = bitcast<f32>(2139095040u);
    let c = bitcast<f32>(2147475456u);
    let d = bitcast<f32>(4286578688u);
    let e = bitcast<f32>(-8388608i);
    let finite = bitcast<f32>(1065353216u);
    out_buf[0] = select(a, b, c < d) + e + finite;
}
"#;
        let sanitized = sanitize_wgsl_for_webgpu(src);
        assert!(sanitized.contains("fn _sdx_f32_from_bits(bits: u32) -> f32"));
        assert!(sanitized.contains("_sdx_f32_from_bits(2147483647u)"));
        assert!(sanitized.contains("_sdx_f32_from_bits(2139095040u)"));
        assert!(sanitized.contains("_sdx_f32_from_bits(2147475456u)"));
        assert!(sanitized.contains("_sdx_f32_from_bits(4286578688u)"));
        assert!(sanitized.contains("_sdx_f32_from_bits(4286578688u)")); // -8388608i == 0xff800000u
        assert!(sanitized.contains("bitcast<f32>(1065353216u)")); // finite 1.0f untouched
        validate_wgsl(&sanitized, false, false).expect("sanitized WGSL must validate");
    }
}
