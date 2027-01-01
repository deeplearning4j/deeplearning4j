/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! Browser WebAssembly (`wasm32-unknown-unknown`) bindings for `WebGpuExecutor`.

use std::sync::Arc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

use crate::executor::WebGpuExecutor;
use crate::plan::WebBufferKind;
use crate::sdz::{AsyncByteRangeSource, InMemorySdzSource, RangeFuture, SdzError};
use crate::tokenizer::{extract_last_position_logits, sample_next_token, ChatMessage, WebTokenizer};

struct JsRangeSource {
    total_len: u64,
    read_fn: js_sys::Function,
}

impl AsyncByteRangeSource for JsRangeSource {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range<'a>(&'a self, offset: u64, len: usize) -> RangeFuture<'a> {
        let read_fn = self.read_fn.clone();
        Box::pin(async move {
            let promise_val = read_fn
                .call2(
                    &JsValue::NULL,
                    &JsValue::from_f64(offset as f64),
                    &JsValue::from_f64(len as f64),
                )
                .map_err(|e| SdzError::Io(format!("JS range reader threw: {e:?}")))?;
            let promise: js_sys::Promise = promise_val
                .dyn_into()
                .map_err(|_| SdzError::Io("JS range reader must return a Promise<Uint8Array>".into()))?;
            let resolved = JsFuture::from(promise)
                .await
                .map_err(|e| SdzError::Io(format!("JS range read rejected: {e:?}")))?;
            let arr = js_sys::Uint8Array::new(&resolved);
            let mut out = vec![0u8; arr.length() as usize];
            arr.copy_to(&mut out);
            Ok(out)
        })
    }
}

#[wasm_bindgen]
pub struct SdxWebRunner {
    executor: WebGpuExecutor,
}

#[wasm_bindgen]
impl SdxWebRunner {
    /// Instantiate a WebGPU session from an `.sdz` archive byte buffer (suitable for small models).
    pub async fn from_sdz_bytes(sdz_bytes: Vec<u8>, plan_entry: String) -> Result<SdxWebRunner, JsValue> {
        let source = Arc::new(InMemorySdzSource::new(sdz_bytes));
        let executor = WebGpuExecutor::from_sdz(source, &plan_entry)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { executor })
    }

    /// Instantiate a WebGPU session by streaming an `.sdz` archive via an async byte-range callback
    /// `(offset: number, length: number) => Promise<Uint8Array>`.
    /// Supports multi-GB models (2.6 GB+ LLMs) without allocating a single monolithic ArrayBuffer
    /// or exceeding 32-bit WASM linear memory.
    pub async fn from_sdz_range_reader(
        total_len: f64,
        read_range_fn: js_sys::Function,
        plan_entry: String,
        progress_cb: Option<js_sys::Function>,
    ) -> Result<SdxWebRunner, JsValue> {
        if !total_len.is_finite() || total_len < 22.0 {
            return Err(JsValue::from_str("invalid .sdz total byte length"));
        }
        let source = JsRangeSource {
            total_len: total_len as u64,
            read_fn: read_range_fn,
        };
        let executor = WebGpuExecutor::from_sdz_async(&source, &plan_entry, |pct, msg| {
            if let Some(cb) = &progress_cb {
                let _ = cb.call2(
                    &JsValue::NULL,
                    &JsValue::from_f64(pct as f64),
                    &JsValue::from_str(msg),
                );
            }
        })
        .await
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { executor })
    }

    /// JSON metadata describing inputs, outputs, shaders, weights, and steps in the loaded SDWP plan.
    pub fn plan_summary_json(&self) -> String {
        let p = self.executor.plan();
        let inputs: Vec<serde_json::Value> = p
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalInput)
            .map(|b| {
                serde_json::json!({
                    "id": b.id,
                    "name": b.name,
                    "dtype": format!("{:?}", b.dtype),
                    "byteSize": b.byte_size,
                    "shape": b.shape,
                })
            })
            .collect();
        let outputs: Vec<serde_json::Value> = p
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalOutput)
            .map(|b| {
                serde_json::json!({
                    "id": b.id,
                    "name": b.name,
                    "dtype": format!("{:?}", b.dtype),
                    "byteSize": b.byte_size,
                    "shape": b.shape,
                })
            })
            .collect();
        let fusion = self.executor.fusion_stats();
        serde_json::json!({
            "version": crate::plan::SDWP_VERSION,
            "flags": p.flags,
            "numBuffers": p.buffers.len(),
            "numWeights": p.weights.len(),
            "numShaders": p.shaders.len(),
            "numSteps": p.steps.len(),
            "allocatedGpuBytes": self.executor.allocated_gpu_bytes(),
            "adapterDiag": self.executor.adapter_diag(),
            "fusedF16GemvSteps": fusion.fused_pairs,
            "eliminatedCastSteps": fusion.eliminated_cast_steps,
            "eliminatedArenaBytes": fusion.eliminated_arena_bytes,
            "eliminatedTrafficBytes": fusion.eliminated_traffic_bytes,
            "hoistedInitSteps": fusion.hoisted_init_steps,
            "hoistedPersistentBytes": fusion.hoisted_persistent_bytes,
            "inputs": inputs,
            "outputs": outputs,
        })
        .to_string()
    }

    pub fn write_input_bytes(&self, name: String, data: &[u8]) -> Result<(), JsValue> {
        self.executor
            .write_input_bytes(&name, data)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn write_input_f32(&self, name: String, data: &[f32]) -> Result<(), JsValue> {
        self.executor
            .write_input_bytes(&name, bytemuck::cast_slice(data))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn write_input_by_index_bytes(&self, index: usize, data: &[u8]) -> Result<(), JsValue> {
        let input_buf = self
            .executor
            .plan()
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalInput)
            .nth(index)
            .ok_or_else(|| JsValue::from_str(&format!("external input index {index} out of range")))?;
        self.executor
            .write_buffer_bytes(input_buf.id, data)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn write_input_by_index_f32(&self, index: usize, data: &[f32]) -> Result<(), JsValue> {
        self.write_input_by_index_bytes(index, bytemuck::cast_slice(data))
    }

    /// Register on-GPU state loopback copies `(output_index, input_index)` (indices into
    /// `ExternalOutput` and `ExternalInput` lists from `plan_summary_json()`). Each `run()` will
    /// encode GPU-to-GPU `copy_buffer_to_buffer` directly at the end of the final command encoder
    /// instead of stalling on `map_async` CPU readbacks.
    pub fn set_state_loopbacks(
        &self,
        output_indices: &[u32],
        input_indices: &[u32],
    ) -> Result<(), JsValue> {
        if output_indices.len() != input_indices.len() {
            return Err(JsValue::from_str(
                "set_state_loopbacks: output_indices and input_indices must have equal length",
            ));
        }
        let outputs: Vec<u32> = self
            .executor
            .plan()
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalOutput)
            .map(|b| b.id)
            .collect();
        let inputs: Vec<u32> = self
            .executor
            .plan()
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalInput)
            .map(|b| b.id)
            .collect();
        let mut pairs = Vec::with_capacity(output_indices.len());
        for (&oi, &ii) in output_indices.iter().zip(input_indices.iter()) {
            let out_id = *outputs.get(oi as usize).ok_or_else(|| {
                JsValue::from_str(&format!("external output index {oi} out of range"))
            })?;
            let in_id = *inputs.get(ii as usize).ok_or_else(|| {
                JsValue::from_str(&format!("external input index {ii} out of range"))
            })?;
            pairs.push((out_id, in_id));
        }
        self.executor
            .set_state_loopbacks(&pairs)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn run(&self) -> Result<String, JsValue> {
        let rep = self
            .executor
            .run()
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(serde_json::json!({
            "numGpuDispatches": rep.num_gpu_dispatches,
            "numComputePasses": rep.num_compute_passes,
            "numBufferCopies": rep.num_buffer_copies,
            "totalWeightBytesStreamed": rep.total_weight_bytes_streamed,
            "numPhysicalBuffers": rep.num_physical_buffers,
        })
        .to_string())
    }

    /// Wait for all previously submitted GPU work on the WebGPU queue to finish.
    /// Used to pace long prefill sequences so command buffers drain periodically
    /// without tripping Windows D3D12 TDR or browser GPU queue watchdogs.
    pub async fn sync_gpu(&self) -> Result<(), JsValue> {
        self.executor
            .sync_gpu()
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn read_output_bytes(&self, name: String) -> Result<Vec<u8>, JsValue> {
        self.executor
            .read_output_bytes(&name)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn read_output_f32(&self, name: String) -> Result<Vec<f32>, JsValue> {
        let bytes = self
            .executor
            .read_output_bytes(&name)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
    }

    pub async fn read_output_by_index_bytes(&self, index: usize) -> Result<Vec<u8>, JsValue> {
        let out_buf = self
            .executor
            .plan()
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalOutput)
            .nth(index)
            .ok_or_else(|| JsValue::from_str(&format!("external output index {index} out of range")))?;
        self.executor
            .read_buffer_bytes(out_buf.id)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn read_output_by_index_f32(&self, index: usize) -> Result<Vec<f32>, JsValue> {
        let bytes = self.read_output_by_index_bytes(index).await?;
        Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
    }

    /// List all ZIP entry names present in the loaded `.sdz` archive as a JSON string array.
    pub fn list_entries_json(&self) -> String {
        serde_json::to_string(&self.executor.entry_names()).unwrap_or_else(|_| "[]".into())
    }

    /// Read a UTF-8 text entry (e.g. `tokenizer.json`, `tokenizer_config.json`, `config.json`)
    /// directly from the loaded `.sdz` archive.
    pub fn read_entry_text(&self, entry_name: String) -> Result<String, JsValue> {
        let bytes = self
            .executor
            .read_entry_bytes(&entry_name)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn write_input_i32(&self, name: String, data: &[i32]) -> Result<(), JsValue> {
        self.executor
            .write_input_bytes(&name, bytemuck::cast_slice(data))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Convert a JS `Int32Array` to little-endian `INT64` words and upload to an `I64` input.
    pub fn write_input_i64_from_i32(&self, name: String, data: &[i32]) -> Result<(), JsValue> {
        let wide: Vec<i64> = data.iter().map(|&v| v as i64).collect();
        self.executor
            .write_input_bytes(&name, bytemuck::cast_slice(&wide))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn write_input_by_index_i32(&self, index: usize, data: &[i32]) -> Result<(), JsValue> {
        self.write_input_by_index_bytes(index, bytemuck::cast_slice(data))
    }

    pub fn write_input_by_index_i64_from_i32(&self, index: usize, data: &[i32]) -> Result<(), JsValue> {
        let wide: Vec<i64> = data.iter().map(|&v| v as i64).collect();
        self.write_input_by_index_bytes(index, bytemuck::cast_slice(&wide))
    }

    /// Read the final vocabulary slice of an F32 logits output and sample the next token ID
    /// directly inside WebAssembly (avoiding large vocab Float32Array marshalling to JS).
    pub async fn sample_logits_by_index_f32(
        &self,
        index: usize,
        vocab_size: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u32,
    ) -> Result<i32, JsValue> {
        let out_buf = self
            .executor
            .plan()
            .buffers
            .iter()
            .filter(|b| b.kind == WebBufferKind::ExternalOutput)
            .nth(index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("external output index {index} out of range"))
            })?;
        let out_id = out_buf.id;
        let out_shape = out_buf.shape.clone();
        let bytes = self
            .executor
            .read_buffer_bytes(out_id)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let floats = bytemuck::cast_slice::<u8, f32>(&bytes);
        if floats.is_empty() {
            return Err(JsValue::from_str("empty logits output buffer"));
        }
        let slice = extract_last_position_logits(floats, &out_shape, vocab_size);
        Ok(sample_next_token(slice, temperature, top_k, top_p, seed))
    }
}

#[wasm_bindgen]
pub struct SdxWebTokenizer {
    inner: WebTokenizer,
}

#[wasm_bindgen]
impl SdxWebTokenizer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        tokenizer_json: String,
        tokenizer_config_json: Option<String>,
        generation_config_json: Option<String>,
    ) -> Result<SdxWebTokenizer, JsValue> {
        let inner = WebTokenizer::from_json(
            &tokenizer_json,
            tokenizer_config_json.as_deref(),
            generation_config_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { inner })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn eos_ids(&self) -> Vec<i32> {
        self.inner.eos_ids().to_vec()
    }

    pub fn format_chat(&self, messages_json: String) -> Result<String, JsValue> {
        let msgs: Vec<ChatMessage> = serde_json::from_str(&messages_json)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(self.inner.format_chat(&msgs))
    }

    pub fn encode(&self, text: String, add_special_tokens: bool) -> Vec<i32> {
        self.inner.encode(&text, add_special_tokens)
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        self.inner.decode(ids, skip_special_tokens)
    }
}
