/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_WEB_PLAN_FORMAT_H
#define LIBND4J_WEB_PLAN_FORMAT_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * SDWP (SameDiff Web Plan) v1 — Compact, little-endian frozen execution plan
 * packaged inside an `.sdz` (ZIP64) bundle alongside standard `.sdnb` weight shards
 * and compiled `.wgsl` / `.spv` / `.wasm` kernel artifacts.
 *
 * Byte-for-byte shared with the Rust/WASM `sdx-web-runtime` executor
 * (`libnd4j/include/dsp/runtime/web/src/plan.rs`).
 *
 * Design goals:
 *   1. Zero FlatBuffers dependency in the browser/WASM client runtime.
 *   2. Pre-indexed Weight Table referencing exact byte slices inside STORED `.sdnb`
 *      shards so browsers stream multi-GB weights straight to `GPUBuffer` slabs
 *      via HTTP Range / OPFS `File.slice()` with ~64 MiB peak JS/WASM RAM.
 *   3. Carries `DspBufferColorMap` lifetime colors for zero-allocation colored arenas.
 *   4. Carries `RuntimeShapeTable` INT32 word payloads (ADR-0194) and optional
 *      `WasmKernel` steps for `SHAPE_EVAL` / CPU fallback / scalar ops.
 */
constexpr uint8_t kSdwpMagic[4] = {'S', 'D', 'W', 'P'};
constexpr uint32_t kSdwpVersion = 1;
constexpr uint32_t kSdwpNoColor = 0xFFFFFFFFu;
constexpr uint32_t kSdwpNoBinding = 0xFFFFFFFFu;

enum class WebPlanFlag : uint32_t {
  NONE = 0,
  REQUIRES_SHADER_F16 = 1u << 0,
  REQUIRES_SUBGROUPS = 1u << 1,
};

enum class WebBufferKind : uint8_t {
  EXTERNAL_INPUT = 0,
  EXTERNAL_OUTPUT = 1,
  WEIGHT_SLAB = 2,
  INTERMEDIATE_ARENA = 3,
  UNIFORM = 4,
  KV_STATE = 5,
  RECURRENT_STATE = 6,
};

enum class WebDType : uint8_t {
  UNKNOWN = 0,
  BOOL = 1,
  FLOAT16 = 2,
  BFLOAT16 = 3,
  FLOAT32 = 4,
  DOUBLE = 5,
  INT8 = 6,
  INT16 = 7,
  INT32 = 8,
  INT64 = 9,
  UINT8 = 10,
  UINT16 = 11,
  UINT32 = 12,
  UINT64 = 13,
  FLOAT8 = 14,
  FLOAT8_E5M2 = 15,
};

enum class WebWeightStorage : uint8_t {
  SDZ_ENTRY_RANGE = 0,
  INLINE_BYTES = 1,
};

enum class WebShaderFormat : uint8_t {
  WGSL = 0,
  SPIRV = 1,
};

enum class WebShaderBindingKind : uint8_t {
  STORAGE_READ_ONLY = 0,
  STORAGE_READ_WRITE = 1,
  UNIFORM = 2,
};

enum class WebStepKind : uint8_t {
  GPU_DISPATCH = 0,
  COPY_BUFFER = 1,
  WRITE_UNIFORM = 2,
  WASM_KERNEL = 3,
};

struct WebBufferDesc {
  uint32_t id = 0;
  WebBufferKind kind = WebBufferKind::INTERMEDIATE_ARENA;
  WebDType dtype = WebDType::FLOAT32;
  uint32_t colorId = kSdwpNoColor;
  uint64_t byteSize = 0;
  std::string name;
  std::vector<int64_t> shape;
};

struct WebWeightDesc {
  uint32_t targetBufferId = 0;
  uint64_t targetOffset = 0;
  uint64_t byteLength = 0;
  WebDType dtype = WebDType::FLOAT32;
  WebWeightStorage storageKind = WebWeightStorage::SDZ_ENTRY_RANGE;
  std::string sdzEntryName;
  uint64_t sdzEntryOffset = 0;
  std::vector<uint8_t> inlineBytes;
  std::string name;
};

struct WebShaderBindingDesc {
  uint32_t binding = 0;
  WebShaderBindingKind kind = WebShaderBindingKind::STORAGE_READ_WRITE;
};

struct WebShaderDesc {
  uint32_t id = 0;
  WebShaderFormat format = WebShaderFormat::WGSL;
  uint32_t workgroupSize[3] = {1, 1, 1};
  std::string entryPoint;
  std::string artifactPath;
  std::vector<WebShaderBindingDesc> bindings;
};

struct WebDispatchBinding {
  uint32_t binding = 0;
  uint32_t bufferId = 0;
  uint64_t offset = 0;
  uint64_t size = 0;  // 0 = full buffer from offset
};

struct WebStepDesc {
  WebStepKind kind = WebStepKind::GPU_DISPATCH;

  // GPU_DISPATCH fields
  uint32_t shaderId = 0;
  uint32_t workgroups[3] = {1, 1, 1};
  std::vector<WebDispatchBinding> bindings;
  uint32_t shapeTableBinding = kSdwpNoBinding;
  std::vector<uint32_t> shapeWords;

  // COPY_BUFFER fields
  uint32_t srcBufferId = 0;
  uint64_t srcOffset = 0;
  uint32_t dstBufferId = 0;
  uint64_t dstOffset = 0;
  uint64_t copyByteLength = 0;

  // WRITE_UNIFORM fields
  std::vector<uint8_t> uniformBytes;

  // WASM_KERNEL fields
  std::string wasmExportName;
  std::vector<uint32_t> wasmArgBuffers;
};

struct WebPlan {
  uint32_t flags = 0;
  std::vector<WebBufferDesc> buffers;
  std::vector<WebWeightDesc> weights;
  std::vector<WebShaderDesc> shaders;
  std::vector<WebStepDesc> steps;
};

SD_LIB_EXPORT std::vector<uint8_t> serializeWebPlan(const WebPlan& plan);
SD_LIB_EXPORT bool deserializeWebPlan(const uint8_t* data, size_t size, WebPlan& out,
                                      std::string* errorOut = nullptr);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_WEB_PLAN_FORMAT_H
