/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! `sdx-web` CLI:
//!   sdx-web compile-spirv <in.spv> <out.wgsl> [--f16] [--subgroups]
//!   sdx-web validate-wgsl <in.wgsl> [--f16] [--subgroups]
//!   sdx-web package-sdz <export-dir> <out.sdz> [--source-sdz <in.sdz>]
//!   sdx-web inspect-sdz <model.sdz>
//!   sdx-web run <model.sdz> [--plan plan.bin]
//!   sdx-web build-web-bundle [--wasm <in.wasm>] [--out-dir <www/pkg>] [--sync-www <dir> ...]
//!   sdx-web serve <model.sdz> [--host 127.0.0.1] [--port 8080] [--assets-dir <dir>] [--open]

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::Arc;
use std::thread;

use sdx_web_runtime::executor::WebGpuExecutor;
use sdx_web_runtime::plan::{
    WebPlan, WebShaderFormat, FLAG_REQUIRES_SHADER_F16, FLAG_REQUIRES_SUBGROUPS,
};
use sdx_web_runtime::sdz::{FileSdzSource, SdzArchive, SdzWriter};
use sdx_web_runtime::spirv_to_wgsl::{compile_spirv_to_wgsl, validate_wgsl};

include!(concat!(env!("OUT_DIR"), "/embedded_web_assets.rs"));

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(2);
    }

    let result = match args[1].as_str() {
        "compile-spirv" => cmd_compile_spirv(&args[2..]),
        "validate-wgsl" => cmd_validate_wgsl(&args[2..]),
        "package-sdz" => cmd_package_sdz(&args[2..]),
        "inspect-sdz" => cmd_inspect_sdz(&args[2..]),
        "dump-wgsl" => cmd_dump_wgsl(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "build-web-bundle" => cmd_build_web_bundle(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        _ => {
            print_usage();
            process::exit(2);
        }
    };

    if let Err(err) = result {
        eprintln!("sdx-web error: {err}");
        process::exit(1);
    }
}

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  sdx-web compile-spirv <in.spv> <out.wgsl> [--f16] [--subgroups]");
    eprintln!("  sdx-web validate-wgsl <in.wgsl> [--f16] [--subgroups]");
    eprintln!("  sdx-web package-sdz <export-dir> <out.sdz> [--source-sdz <in.sdz>]");
    eprintln!("  sdx-web inspect-sdz <model.sdz>");
    eprintln!("  sdx-web run <model.sdz> [--plan plan.bin] [--input name=path ...] [--output name=path ...]");
    eprintln!("  sdx-web build-web-bundle [--wasm <path>] [--out-dir <www/pkg>] [--sync-www <dir> ...]");
    eprintln!("  sdx-web serve <model.sdz> [--host 127.0.0.1] [--port 8080] [--assets-dir <dir>] [--open]");
}

fn cmd_package_sdz(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("expected <export-dir> <out.sdz> [--source-sdz <in.sdz>]".into());
    }
    let export_dir = Path::new(&args[0]);
    let out_sdz = Path::new(&args[1]);
    let source_sdz = args
        .windows(2)
        .find(|w| w[0] == "--source-sdz")
        .map(|w| Path::new(&w[1]));

    let plan_bytes = fs::read(export_dir.join("plan.bin"))
        .map_err(|e| format!("failed to read plan.bin in '{}': {e}", export_dir.display()))?;
    let mut plan = WebPlan::deserialize(&plan_bytes).map_err(|e| e.to_string())?;
    let allow_f16 = (plan.flags & FLAG_REQUIRES_SHADER_F16) != 0;
    let allow_subgroups = (plan.flags & FLAG_REQUIRES_SUBGROUPS) != 0;

    let mut writer = SdzWriter::new();

    // Copy STORED .sdnb shards from source .sdz if supplied.
    if let Some(src_path) = source_sdz {
        let src = Arc::new(FileSdzSource::open(src_path).map_err(|e| e.to_string())?);
        let archive = SdzArchive::open(src).map_err(|e| e.to_string())?;
        for name in archive.entry_names() {
            if archive.is_sdnb_entry(name) {
                let data = archive.read_entry_all(name).map_err(|e| e.to_string())?;
                writer.add_stored(name, &data);
            }
        }
    }

    // Translate all SPIR-V shaders to validated WGSL so the packaged .sdz runs on lean browser WASM.
    let mut translated_count = 0usize;
    for shader in &mut plan.shaders {
        let abs_path = export_dir.join(&shader.artifact_path);
        let raw = fs::read(&abs_path)
            .map_err(|e| format!("failed to read shader '{}': {e}", abs_path.display()))?;
        match shader.format {
            WebShaderFormat::Spirv => {
                let compiled = compile_spirv_to_wgsl(&raw, allow_f16, allow_subgroups)
                    .map_err(|e| format!("shader '{}': {e}", shader.artifact_path))?;
                let wgsl_rel = if shader.artifact_path.ends_with(".spv") {
                    format!("{}.wgsl", &shader.artifact_path[..shader.artifact_path.len() - 4])
                } else {
                    format!("{}.wgsl", shader.artifact_path)
                };
                if let Some(ep) = compiled.entry_points.first() {
                    shader.entry_point = ep.clone();
                }
                if let Some(&wg) = compiled.workgroup_sizes.first() {
                    shader.workgroup_size = wg;
                }
                if !compiled.bindings.is_empty() {
                    shader.bindings = compiled.bindings;
                }
                shader.format = WebShaderFormat::Wgsl;
                shader.artifact_path = wgsl_rel.clone();
                writer.add_stored(&wgsl_rel, compiled.wgsl.as_bytes());
                translated_count += 1;
            }
            WebShaderFormat::Wgsl => {
                let text = String::from_utf8(raw)
                    .map_err(|e| format!("shader '{}' invalid UTF-8: {e}", shader.artifact_path))?;
                validate_wgsl(&text, allow_f16, allow_subgroups)
                    .map_err(|e| format!("shader '{}': {e}", shader.artifact_path))?;
                writer.add_stored(&shader.artifact_path, text.as_bytes());
            }
        }
    }

    let manifest = format!(
        "{{\n  \"target\": \"web-wasm-webgpu\",\n  \"plan\": \"plan.bin\",\n  \"shaders\": {},\n  \"steps\": {}\n}}\n",
        plan.shaders.len(),
        plan.steps.len()
    );
    writer.add_stored("manifest.json", manifest.as_bytes());
    writer.add_stored("plan.bin", &plan.serialize());

    let archive_bytes = writer.finish();
    fs::write(out_sdz, &archive_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", out_sdz.display()))?;
    println!(
        "packaged '{}' ({} bytes, {} shaders translated SPIR-V->WGSL, {} steps)",
        out_sdz.display(),
        archive_bytes.len(),
        translated_count,
        plan.steps.len()
    );
    Ok(())
}

fn cmd_compile_spirv(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("expected <in.spv> <out.wgsl>".into());
    }
    let allow_f16 = args.iter().any(|a| a == "--f16");
    let allow_subgroups = args.iter().any(|a| a == "--subgroups");
    let spirv = fs::read(&args[0]).map_err(|e| format!("failed to read '{}': {e}", args[0]))?;
    let compiled = compile_spirv_to_wgsl(&spirv, allow_f16, allow_subgroups)
        .map_err(|e| e.to_string())?;
    fs::write(&args[1], &compiled.wgsl)
        .map_err(|e| format!("failed to write '{}': {e}", args[1]))?;
    println!(
        "compiled '{}' -> '{}' ({} bytes WGSL, entry_points={:?}, workgroup_sizes={:?})",
        args[0],
        args[1],
        compiled.wgsl.len(),
        compiled.entry_points,
        compiled.workgroup_sizes
    );
    Ok(())
}

fn cmd_validate_wgsl(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("expected <in.wgsl>".into());
    }
    let allow_f16 = args.iter().any(|a| a == "--f16");
    let allow_subgroups = args.iter().any(|a| a == "--subgroups");
    let src = fs::read_to_string(&args[0]).map_err(|e| format!("failed to read '{}': {e}", args[0]))?;
    validate_wgsl(&src, allow_f16, allow_subgroups).map_err(|e| e.to_string())?;
    println!("validated WGSL '{}': OK", args[0]);
    Ok(())
}

fn cmd_inspect_sdz(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("expected <model.sdz>".into());
    }
    let src = Arc::new(FileSdzSource::open(&args[0]).map_err(|e| e.to_string())?);
    let archive = SdzArchive::open(src).map_err(|e| e.to_string())?;
    for name in archive.entry_names() {
        let meta = archive.entry(name).unwrap();
        let method = if meta.compression == 0 { "STORED" } else { "DEFLATE" };
        println!(
            "  {:<40} {:<7} {:>12} B (offset {})",
            name, method, meta.uncompressed_size, meta.data_offset
        );
        if name.ends_with(".sdnb") && meta.compression == 0 {
            if let Ok(hdr) = archive.read_sdnb_header(name) {
                println!(
                    "    SDNB v{} metadataOffset={} manifestOffset={} manifestLen={}",
                    hdr.version, hdr.metadata_offset, hdr.manifest_offset, hdr.manifest_length
                );
            }
        }
    }
    if archive.entry("plan.bin").is_some() {
        let plan_bytes = archive.read_entry_all("plan.bin").map_err(|e| e.to_string())?;
        let plan = WebPlan::deserialize(&plan_bytes).map_err(|e| e.to_string())?;
        let total_buf_bytes: u64 = plan.buffers.iter().map(|b| b.byte_size).sum();
        let mut color_max: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        let mut uncolored_arena_bytes = 0u64;
        let mut uncolored_arena_count = 0usize;
        let mut weight_slab_bytes = 0u64;
        let mut weight_slab_count = 0usize;
        let mut other_bytes = 0u64;
        for b in &plan.buffers {
            match b.kind {
                sdx_web_runtime::plan::WebBufferKind::IntermediateArena => {
                    if b.color_id != sdx_web_runtime::plan::SDWP_NO_COLOR {
                        let e = color_max.entry(b.color_id).or_insert(0);
                        *e = (*e).max(b.byte_size);
                    } else {
                        uncolored_arena_bytes += b.byte_size;
                        uncolored_arena_count += 1;
                    }
                }
                sdx_web_runtime::plan::WebBufferKind::WeightSlab => {
                    weight_slab_bytes += b.byte_size;
                    weight_slab_count += 1;
                }
                _ => other_bytes += b.byte_size,
            }
        }
        let colored_arena_bytes: u64 = color_max.values().sum();
        let phys_bytes = weight_slab_bytes + colored_arena_bytes + uncolored_arena_bytes + other_bytes;

        // Compute true linear-scan live intervals over plan.steps for IntermediateArena buffers.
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
                sdx_web_runtime::plan::WebStepDesc::GpuDispatch { bindings, .. } => {
                    for b in bindings {
                        touch(b.buffer_id, si, &mut first_use, &mut last_use);
                    }
                }
                sdx_web_runtime::plan::WebStepDesc::CopyBuffer { src_buffer_id, dst_buffer_id, .. } => {
                    touch(*src_buffer_id, si, &mut first_use, &mut last_use);
                    touch(*dst_buffer_id, si, &mut first_use, &mut last_use);
                }
                sdx_web_runtime::plan::WebStepDesc::WriteUniform { dst_buffer_id, .. } => {
                    touch(*dst_buffer_id, si, &mut first_use, &mut last_use);
                }
                sdx_web_runtime::plan::WebStepDesc::WasmKernel { arg_buffers, .. } => {
                    for &bid in arg_buffers {
                        touch(bid, si, &mut first_use, &mut last_use);
                    }
                }
            }
        }
        let mut arena_intervals: Vec<(usize, usize, u64, usize)> = plan
            .buffers
            .iter()
            .enumerate()
            .filter(|(i, b)| b.kind == sdx_web_runtime::plan::WebBufferKind::IntermediateArena && first_use[*i] != usize::MAX)
            .map(|(i, b)| (first_use[i], last_use[i], b.byte_size, i))
            .collect();
        arena_intervals.sort_by_key(|&(s, _, sz, _)| (s, std::cmp::Reverse(sz)));
        let mut pool_free_at: Vec<(usize, u64)> = Vec::new(); // (last_used_step, size)
        for (s, e, sz, _) in arena_intervals {
            // Pick smallest reusable pool slot with last_used < s (prefer already >= sz, else grow smallest).
            let mut best: Option<usize> = None;
            for (pi, &(free_at, psz)) in pool_free_at.iter().enumerate() {
                if free_at < s {
                    match best {
                        None => best = Some(pi),
                        Some(bi) => {
                            let bsz = pool_free_at[bi].1;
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
            if let Some(bi) = best {
                pool_free_at[bi].0 = e;
                pool_free_at[bi].1 = pool_free_at[bi].1.max(sz);
            } else {
                pool_free_at.push((e, sz));
            }
        }
        let liveness_arena_bytes: u64 = pool_free_at.iter().map(|&(_, sz)| sz).sum();
        println!(
            "  TRUE linear-scan IntermediateArena pool: {} buffers, {:.1} MiB (down from {:.1} MiB — saves {:.1} MiB!)",
            pool_free_at.len(),
            liveness_arena_bytes as f64 / (1024.0 * 1024.0),
            (colored_arena_bytes + uncolored_arena_bytes) as f64 / (1024.0 * 1024.0),
            ((colored_arena_bytes + uncolored_arena_bytes).saturating_sub(liveness_arena_bytes)) as f64 / (1024.0 * 1024.0)
        );
        let max_buf = plan.buffers.iter().max_by_key(|b| b.byte_size);
        println!(
            "SDWP plan.bin: version={} flags=0x{:x} buffers={} (logical {:.1} MiB, PHYSICAL {:.1} MiB: weights={} {:.1} MiB, colored_arenas={} {:.1} MiB, uncolored_arenas={} {:.1} MiB, other {:.1} MiB) weights={} shaders={} steps={}",
            sdx_web_runtime::plan::SDWP_VERSION,
            plan.flags,
            plan.buffers.len(),
            total_buf_bytes as f64 / (1024.0 * 1024.0),
            phys_bytes as f64 / (1024.0 * 1024.0),
            weight_slab_count,
            weight_slab_bytes as f64 / (1024.0 * 1024.0),
            color_max.len(),
            colored_arena_bytes as f64 / (1024.0 * 1024.0),
            uncolored_arena_count,
            uncolored_arena_bytes as f64 / (1024.0 * 1024.0),
            other_bytes as f64 / (1024.0 * 1024.0),
            plan.weights.len(),
            plan.shaders.len(),
            plan.steps.len()
        );
        if let Some(mb) = max_buf {
            println!(
                "  largest buffer: id={} name='{}' kind={:?} bytes={} ({:.1} MiB)",
                mb.id,
                mb.name,
                mb.kind,
                mb.byte_size,
                mb.byte_size as f64 / (1024.0 * 1024.0)
            );
        }
        let mut by_size: Vec<_> = plan.buffers.iter().collect();
        by_size.sort_by(|a, b| b.byte_size.cmp(&a.byte_size));
        for b in by_size.iter().take(20) {
            println!(
                "  top buf: id={} name='{}' kind={:?} color={} dtype={:?} bytes={} ({:.1} MiB) shape={:?} steps={}..{}",
                b.id, b.name, b.kind, b.color_id, b.dtype, b.byte_size, b.byte_size as f64 / (1024.0 * 1024.0), b.shape,
                first_use[b.id as usize], last_use[b.id as usize]
            );
        }
        // Analyze weight-invariant steps (steps that only depend on WeightSlabs + Uniforms, never ExternalInputs).
        let allow_f16 = (plan.flags & FLAG_REQUIRES_SHADER_F16) != 0;
        let allow_subgroups = (plan.flags & FLAG_REQUIRES_SUBGROUPS) != 0;
        let mut shader_kinds: std::collections::HashMap<u32, std::collections::HashMap<u32, sdx_web_runtime::plan::WebShaderBindingKind>> = std::collections::HashMap::new();
        for s in &plan.shaders {
            let mut m = std::collections::HashMap::new();
            if s.format == WebShaderFormat::Spirv {
                if let Ok(raw) = archive.read_entry_all(&s.artifact_path) {
                    if let Ok(c) = compile_spirv_to_wgsl(&raw, allow_f16, allow_subgroups) {
                        for b in c.bindings {
                            m.insert(b.binding, b.kind);
                        }
                    }
                }
            }
            shader_kinds.insert(s.id, m);
        }
        let mut dynamic_buf = vec![false; plan.buffers.len()];
        for b in &plan.buffers {
            if matches!(
                b.kind,
                sdx_web_runtime::plan::WebBufferKind::ExternalInput
                    | sdx_web_runtime::plan::WebBufferKind::KvState
                    | sdx_web_runtime::plan::WebBufferKind::RecurrentState
            ) {
                dynamic_buf[b.id as usize] = true;
            }
        }
        let mut inv_steps = 0usize;
        let mut dyn_steps = 0usize;
        let mut inv_traffic_bytes = 0u64;
        let mut dyn_traffic_bytes = 0u64;
        let mut inv_output_bytes = 0u64;
        for (si, st) in plan.steps.iter().enumerate() {
            if let sdx_web_runtime::plan::WebStepDesc::GpuDispatch { shader_id, bindings, .. } = st {
                let km = shader_kinds.get(shader_id);
                let mut reads_dynamic = false;
                let mut step_bytes = 0u64;
                let mut rw_ids = Vec::new();
                for db in bindings {
                    let b = &plan.buffers[db.buffer_id as usize];
                    let sz = if db.size > 0 { db.size } else { b.byte_size.saturating_sub(db.offset) };
                    step_bytes += sz;
                    let kind = km.and_then(|m| m.get(&db.binding).copied());
                    match kind {
                        Some(sdx_web_runtime::plan::WebShaderBindingKind::StorageReadWrite) => {
                            rw_ids.push((db.buffer_id as usize, sz));
                            if dynamic_buf[db.buffer_id as usize] {
                                reads_dynamic = true;
                            }
                        }
                        _ => {
                            if dynamic_buf[db.buffer_id as usize] {
                                reads_dynamic = true;
                            }
                        }
                    }
                }
                if reads_dynamic {
                    dyn_steps += 1;
                    dyn_traffic_bytes += step_bytes;
                    for (rid, _) in rw_ids {
                        dynamic_buf[rid] = true;
                    }
                } else {
                    inv_steps += 1;
                    inv_traffic_bytes += step_bytes;
                    for (rid, sz) in &rw_ids {
                        inv_output_bytes += *sz;
                        if *sz >= 4 * 1024 * 1024 {
                            println!(
                                "  WEIGHT-INVARIANT BIG STEP {}: shader={} writes buf={} '{}' ({:.1} MiB, shape={:?})",
                                si, shader_id, rid, plan.buffers[*rid].name, *sz as f64 / (1024.0 * 1024.0), plan.buffers[*rid].shape
                            );
                        }
                    }
                }
            }
        }
        println!(
            "  TRAFFIC ANALYSIS: weight-invariant steps={} (traffic {:.1} MiB, output {:.1} MiB) | dynamic steps={} (traffic {:.1} MiB)",
            inv_steps,
            inv_traffic_bytes as f64 / (1024.0 * 1024.0),
            inv_output_bytes as f64 / (1024.0 * 1024.0),
            dyn_steps,
            dyn_traffic_bytes as f64 / (1024.0 * 1024.0)
        );
        // Simulate the runtime F16->F32 GEMV fusion pass on a cloned plan to report exact savings.
        let mut sim_plan = plan.clone();
        let mut sim_shaders = std::collections::HashMap::new();
        for s in &sim_plan.shaders {
            if let Ok(raw) = archive.read_entry_all(&s.artifact_path) {
                if s.format == WebShaderFormat::Spirv {
                    if let Ok(c) = compile_spirv_to_wgsl(&raw, allow_f16, allow_subgroups) {
                        let ep = c.entry_points.first().cloned().unwrap_or_else(|| s.entry_point.clone());
                        let bindings = if c.bindings.is_empty() { s.bindings.clone() } else { c.bindings };
                        sim_shaders.insert(
                            s.id,
                            sdx_web_runtime::f16_gemv_fusion::TranslatedShader {
                                id: s.id,
                                artifact_path: s.artifact_path.clone(),
                                wgsl: c.wgsl,
                                entry_point: ep,
                                bindings,
                            },
                        );
                    }
                }
            }
        }
        let hoisted = sdx_web_runtime::f16_gemv_fusion::hoist_weight_invariant_steps(
            &mut sim_plan,
            &sim_shaders,
            32 * 1024 * 1024,
        );
        println!(
            "  INIT HOIST: hoisted_init_steps={} (persistent {:.2} MiB) remaining_steps={} remaining_shaders={}",
            hoisted.init_steps.len(),
            hoisted.total_persistent_bytes as f64 / (1024.0 * 1024.0),
            sim_plan.steps.len(),
            sim_plan.shaders.len(),
        );
        for b in plan.buffers.iter().filter(|b| b.kind == sdx_web_runtime::plan::WebBufferKind::ExternalInput || b.kind == sdx_web_runtime::plan::WebBufferKind::ExternalOutput) {
            println!("  io: {:?} id={} name='{}' dtype={:?} bytes={} shape={:?}", b.kind, b.id, b.name, b.dtype, b.byte_size, b.shape);
        }
    }
    Ok(())
}

fn cmd_dump_wgsl(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("expected <model.sdz> <out-dir>".into());
    }
    let src = Arc::new(FileSdzSource::open(&args[0]).map_err(|e| e.to_string())?);
    let archive = SdzArchive::open(src).map_err(|e| e.to_string())?;
    let plan_bytes = archive.read_entry_all("plan.bin").map_err(|e| e.to_string())?;
    let plan = WebPlan::deserialize(&plan_bytes).map_err(|e| e.to_string())?;
    let allow_f16 = (plan.flags & FLAG_REQUIRES_SHADER_F16) != 0;
    let allow_subgroups = (plan.flags & FLAG_REQUIRES_SUBGROUPS) != 0;
    let out_dir = Path::new(&args[1]);
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut rewritten = 0usize;
    for s in &plan.shaders {
        let raw = archive.read_entry_all(&s.artifact_path).map_err(|e| e.to_string())?;
        let wgsl = match s.format {
            WebShaderFormat::Spirv => compile_spirv_to_wgsl(&raw, allow_f16, allow_subgroups)
                .map_err(|e| format!("{}: {e}", s.artifact_path))?
                .wgsl,
            WebShaderFormat::Wgsl => String::from_utf8(raw).map_err(|e| e.to_string())?,
        };
        validate_wgsl(&wgsl, allow_f16, allow_subgroups)
            .map_err(|e| format!("re-validate {}: {e}", s.artifact_path))?;
        if wgsl.contains("_sdx_f32_from_bits") || wgsl.contains("_sdx_vec2_f16_from_bits") {
            rewritten += 1;
        }
        let stem = Path::new(&s.artifact_path)
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("shader");
        fs::write(out_dir.join(format!("{stem}.wgsl")), &wgsl).map_err(|e| e.to_string())?;
    }
    println!(
        "dumped and re-validated {} WGSL shaders into '{}' ({} sanitized for non-finite const bitcasts)",
        plan.shaders.len(),
        out_dir.display(),
        rewritten
    );
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("expected <model.sdz>".into());
    }
    let mut plan_entry = "plan.bin";
    let mut inputs: Vec<(String, String)> = Vec::new();
    let mut outputs: Vec<(String, String)> = Vec::new();
    let mut output_indices: Vec<(usize, String)> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--plan" if i + 1 < args.len() => {
                plan_entry = &args[i + 1];
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                let spec = &args[i + 1];
                let (name, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--input expects name=path, got '{spec}'"))?;
                inputs.push((name.to_string(), path.to_string()));
                i += 2;
            }
            "--output" if i + 1 < args.len() => {
                let spec = &args[i + 1];
                let (name, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--output expects name=path, got '{spec}'"))?;
                outputs.push((name.to_string(), path.to_string()));
                i += 2;
            }
            "--output-index" if i + 1 < args.len() => {
                let spec = &args[i + 1];
                let (idx_s, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("--output-index expects idx=path, got '{spec}'"))?;
                let idx: usize = idx_s
                    .parse()
                    .map_err(|_| format!("invalid --output-index '{idx_s}'"))?;
                output_indices.push((idx, path.to_string()));
                i += 2;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    let src = Arc::new(FileSdzSource::open(&args[0]).map_err(|e| e.to_string())?);
    let src_clone = Arc::clone(&src);
    pollster::block_on(async {
        let executor = WebGpuExecutor::from_sdz(src, plan_entry)
            .await
            .map_err(|e| e.to_string())?;
        for (name, path) in &inputs {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read input '{name}' from '{path}': {e}"))?;
            executor
                .write_input_bytes(name, &bytes)
                .map_err(|e| e.to_string())?;
        }
        let report = executor.run().await.map_err(|e| e.to_string())?;
        if std::env::var("SDX_WEB_TRACE").is_ok() {
            let p = executor.plan();
            for (si, st) in p.steps.iter().enumerate() {
                eprintln!("step[{si}]: {st:?}");
            }
            let _ = src_clone;
        }
        for (name, path) in &outputs {
            let bytes = executor
                .read_output_bytes(name)
                .await
                .map_err(|e| e.to_string())?;
            fs::write(path, &bytes)
                .map_err(|e| format!("failed to write output '{name}' to '{path}': {e}"))?;
        }
        let out_names = executor.output_names();
        for (idx, path) in &output_indices {
            let name = out_names.get(*idx).ok_or_else(|| {
                format!("--output-index {idx} out of range (outputs={out_names:?})")
            })?;
            let bytes = executor
                .read_output_bytes(name)
                .await
                .map_err(|e| e.to_string())?;
            fs::write(path, &bytes)
                .map_err(|e| format!("failed to write output[{idx}] ('{name}') to '{path}': {e}"))?;
        }
        println!("executed '{}': {:?}", args[0], report);
        Ok(())
    })
}

fn cmd_build_web_bundle(args: &[String]) -> Result<(), String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut wasm_path = manifest_dir
        .join("target")
        .join("wasm32-unknown-unknown")
        .join("release")
        .join("sdx_web_runtime.wasm");
    let mut out_dir = manifest_dir.join("www").join("pkg");
    let mut sync_targets: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wasm" if i + 1 < args.len() => {
                wasm_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--sync-www" if i + 1 < args.len() => {
                sync_targets.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }

    if !wasm_path.is_file() {
        return Err(format!(
            "compiled wasm binary not found at '{}'; build it first with:\n  cargo build --manifest-path {}/Cargo.toml --target wasm32-unknown-unknown --no-default-features --features wasm,spirv-compiler --release",
            wasm_path.display(),
            manifest_dir.display()
        ));
    }

    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create '{}': {e}", out_dir.display()))?;

    let mut bindgen = wasm_bindgen_cli_support::Bindgen::new();
    bindgen
        .input_path(&wasm_path)
        .web(true)
        .map_err(|e| format!("wasm-bindgen web target setup failed: {e}"))?
        .typescript(false);
    bindgen
        .generate(&out_dir)
        .map_err(|e| format!("wasm-bindgen generate failed: {e}"))?;

    let js_path = out_dir.join("sdx_web_runtime.js");
    let bg_wasm_path = out_dir.join("sdx_web_runtime_bg.wasm");
    let js_len = fs::metadata(&js_path).map(|m| m.len()).unwrap_or(0);
    let wasm_len = fs::metadata(&bg_wasm_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "generated browser WASM bundle in '{}' (js={} B, wasm={} B)",
        out_dir.display(),
        js_len,
        wasm_len
    );

    let www_dir = manifest_dir.join("www");
    for target in sync_targets {
        let target_pkg = target.join("pkg");
        fs::create_dir_all(&target_pkg)
            .map_err(|e| format!("failed to create '{}': {e}", target_pkg.display()))?;
        for (src, dst) in [
            (www_dir.join("index.html"), target.join("index.html")),
            (www_dir.join("sdx-web-host.js"), target.join("sdx-web-host.js")),
            (js_path.clone(), target_pkg.join("sdx_web_runtime.js")),
            (bg_wasm_path.clone(), target_pkg.join("sdx_web_runtime_bg.wasm")),
        ] {
            fs::copy(&src, &dst).map_err(|e| {
                format!("failed to copy '{}' -> '{}': {e}", src.display(), dst.display())
            })?;
        }
        println!("synced browser runner assets to '{}'", target.display());
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("expected <model.sdz> [--host 127.0.0.1] [--port 8080] [--assets-dir <dir>] [--open]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    if !model_path.is_file() {
        return Err(format!("model archive not found: '{}'", model_path.display()));
    }

    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut assets_dir: Option<PathBuf> = env::var_os("SDX_WEB_ASSETS_DIR").map(PathBuf::from);
    let mut open_browser = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1]
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port '{}'", args[i + 1]))?;
                i += 2;
            }
            "--assets-dir" if i + 1 < args.len() => {
                assets_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--open" => {
                open_browser = true;
                i += 1;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }

    if assets_dir.is_none() && !has_embedded_wasm_bundle() {
        assets_dir = discover_web_assets_dir();
    }
    if assets_dir.is_none() && !has_embedded_wasm_bundle() {
        return Err(
            "browser WASM bundle not embedded and not found on disk; run 'sdx-web build-web-bundle' or set --assets-dir"
                .into(),
        );
    }

    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("failed to bind {host}:{port}: {e}"))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
    let url = format!("http://{}/", local_addr);
    println!("SDX WebGPU runner serving '{}' at {}", model_path.display(), url);
    println!("Press Ctrl+C to stop.");

    if open_browser {
        let _ = try_open_browser(&url);
    }

    let model_path = Arc::new(model_path);
    let assets_dir = Arc::new(assets_dir);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let mp = Arc::clone(&model_path);
                let ad = Arc::clone(&assets_dir);
                thread::spawn(move || {
                    let _ = handle_http_connection(stream, &mp, ad.as_deref());
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

fn has_embedded_wasm_bundle() -> bool {
    EMBEDDED_WEB_ASSETS
        .iter()
        .any(|(route, _, _)| *route == "/pkg/sdx_web_runtime_bg.wasm")
}

fn discover_web_assets_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("sdx-web"));
            candidates.push(dir.join("../share/sdx-web"));
            candidates.push(dir.join("www"));
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("www"));
    candidates.into_iter().find(|d| {
        d.join("index.html").is_file()
            && d.join("pkg").join("sdx_web_runtime_bg.wasm").is_file()
    })
}

fn try_open_browser(url: &str) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        Command::new("open").arg(url).spawn()?;
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd").args(["/C", "start", "", url]).spawn()?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open").arg(url).spawn()?;
    }
    Ok(())
}

fn handle_http_connection(
    mut stream: TcpStream,
    model_path: &Path,
    assets_dir: Option<&Path>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/");

    let mut range_header: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("range") {
                range_header = Some(v.trim().to_string());
            }
        }
    }

    if method != "GET" && method != "HEAD" {
        return write_http_response(&mut stream, "405 Method Not Allowed", "text/plain", b"Method Not Allowed", method == "HEAD");
    }

    if path == "/health" {
        return write_http_response(&mut stream, "200 OK", "application/json", br#"{"status":"ok"}"#, method == "HEAD");
    }

    if path == "/model.sdz" {
        return serve_file_with_range(&mut stream, model_path, "application/octet-stream", range_header.as_deref(), method == "HEAD");
    }

    // Prefer explicit assets_dir if provided, otherwise embedded assets.
    let normalized = if path == "/" { "/index.html" } else { path };
    if let Some(dir) = assets_dir {
        if let Some((rel, mime)) = match normalized {
            "/index.html" => Some(("index.html", "text/html; charset=utf-8")),
            "/sdx-web-host.js" => Some(("sdx-web-host.js", "application/javascript; charset=utf-8")),
            "/pkg/sdx_web_runtime.js" => Some(("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8")),
            "/pkg/sdx_web_runtime_bg.wasm" => Some(("pkg/sdx_web_runtime_bg.wasm", "application/wasm")),
            _ => None,
        } {
            let file_path = dir.join(rel);
            if file_path.is_file() {
                let bytes = fs::read(&file_path)?;
                return write_http_response(&mut stream, "200 OK", mime, &bytes, method == "HEAD");
            }
        }
    }

    for &(route, mime, bytes) in EMBEDDED_WEB_ASSETS {
        if route == normalized {
            return write_http_response(&mut stream, "200 OK", mime, bytes, method == "HEAD");
        }
    }

    write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Not Found", method == "HEAD")
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn serve_file_with_range(
    stream: &mut TcpStream,
    path: &Path,
    content_type: &str,
    range_header: Option<&str>,
    head_only: bool,
) -> std::io::Result<()> {
    let mut file = File::open(path)?;
    let total_len = file.metadata()?.len();

    if let Some(hdr) = range_header {
        if let Some(spec) = hdr.strip_prefix("bytes=") {
            if let Some((start_s, end_s)) = spec.split_once('-') {
                let start = start_s.trim().parse::<u64>().unwrap_or(0);
                let end = if end_s.trim().is_empty() {
                    total_len.saturating_sub(1)
                } else {
                    end_s.trim().parse::<u64>().unwrap_or(total_len.saturating_sub(1)).min(total_len.saturating_sub(1))
                };
                if start <= end && start < total_len {
                    let len = end - start + 1;
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         Content-Type: {content_type}\r\n\
                         Content-Length: {len}\r\n\
                         Content-Range: bytes {start}-{end}/{total_len}\r\n\
                         Accept-Ranges: bytes\r\n\
                         Cache-Control: no-store\r\n\
                         Cross-Origin-Opener-Policy: same-origin\r\n\
                         Cross-Origin-Embedder-Policy: require-corp\r\n\
                         Connection: close\r\n\r\n"
                    );
                    stream.write_all(header.as_bytes())?;
                    if !head_only {
                        file.seek(SeekFrom::Start(start))?;
                        let mut limited = file.take(len);
                        std::io::copy(&mut limited, stream)?;
                    }
                    return stream.flush();
                }
            }
        }
    }

    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {total_len}\r\n\
         Accept-Ranges: bytes\r\n\
         Cache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(header.as_bytes())?;
    if !head_only {
        std::io::copy(&mut file, stream)?;
    }
    stream.flush()
}
