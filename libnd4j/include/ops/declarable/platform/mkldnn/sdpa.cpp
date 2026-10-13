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

//
// Optimized OneDNN Scaled Dot Product Attention (SDPA) implementation
// Features:
// - 3D and 4D tensor support
// - Thread-local stream caching for reduced overhead
// - Compiled partition caching with shape-based lookup
// - Direct buffer access - no memory copies
//

#include <helpers/MKLDNNStream.h>
#include <helpers/logger.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/common.h>
#include <system/platform_boilerplate.h>
#include <system/openmp_pragmas.h>
#include <math/templatemath.h>

#include <oneapi/dnnl/dnnl_graph.hpp>
#include <dnnl.hpp>
#include <dnnl.h>

#ifdef HAVE_MKL
#include <mkl.h>
#endif

#include <unordered_map>
#include <mutex>
#include <thread>
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
#include <string>

#include "mkldnnUtils.h"
#include <helpers/FlashAttentionHelper.h>
#include <graph/DspDiagnostics.h>
#include <ops/declarable/helpers/kv_scatter.h>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// Namespace aliases to avoid collision with sd::graph
namespace dg = dnnl::graph;

//////////////////////////////////////////////////////////////////////////
// Thread-local stream for reduced allocation overhead
static thread_local std::unique_ptr<dnnl::stream> tls_stream;

static dnnl::stream& getThreadStream(dnnl::engine& eng) {
  if (!tls_stream) {
    tls_stream = std::make_unique<dnnl::stream>(eng);
  }
  return *tls_stream;
}

//////////////////////////////////////////////////////////////////////////
// Enhanced cache for compiled SDPA partitions - supports 3D and 4D
struct SDPACache {
  struct Key {
    int64_t batch, seqQ, seqKV, numHeads, headDim;
    int dtype;   // 0=f32, 1=f16, 2=bf16
    bool is4D;   // true for 4D [batch, seq, heads, dim], false for 3D [batch, seq, dim]

    bool operator==(const Key& o) const {
      return batch == o.batch && seqQ == o.seqQ && seqKV == o.seqKV &&
             numHeads == o.numHeads && headDim == o.headDim &&
             dtype == o.dtype && is4D == o.is4D;
    }
  };

  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = std::hash<int64_t>()(k.batch);
      h ^= std::hash<int64_t>()(k.seqQ) << 1;
      h ^= std::hash<int64_t>()(k.seqKV) << 2;
      h ^= std::hash<int64_t>()(k.numHeads) << 3;
      h ^= std::hash<int64_t>()(k.headDim) << 4;
      h ^= std::hash<int>()(k.dtype) << 5;
      h ^= std::hash<bool>()(k.is4D) << 6;
      return h;
    }
  };

  struct Entry {
    dg::compiled_partition cp;
    bool valid = false;
    // Why compilation failed (valid == false). Compilation is a pure function of the key, so a
    // failed entry is cached too: callers fall back or report this cause without recompiling.
    std::string failure;
  };

  std::unordered_map<Key, Entry, KeyHash> cache;
  std::mutex mtx;
  dnnl::engine eng{dnnl::engine::kind::cpu, 0};

  static SDPACache& instance() {
    static SDPACache inst;
    return inst;
  }
};

//////////////////////////////////////////////////////////////////////////
// Build and compile 3D SDPA graph: [batch, seq, dim]
static SDPACache::Entry buildSDPAGraph3D(int64_t batch, int64_t seqQ, int64_t seqKV,
                                          int64_t dim, dg::logical_tensor::data_type dtype,
                                          dnnl::engine& eng) {
  SDPACache::Entry entry;
  size_t id = 0;

  // Shapes for 3D: [batch, seqQ/seqKV, dim]
  std::vector<int64_t> q_shape = {batch, seqQ, dim};
  std::vector<int64_t> k_shape = {batch, seqKV, dim};
  std::vector<int64_t> v_shape = {batch, seqKV, dim};
  std::vector<int64_t> score_shape = {batch, seqQ, seqKV};
  std::vector<int64_t> out_shape = {batch, seqQ, dim};

  // Create logical tensors
  auto query_lt = dg::logical_tensor(id++, dtype, q_shape, dg::logical_tensor::layout_type::strided);
  auto key_lt = dg::logical_tensor(id++, dtype, k_shape, dg::logical_tensor::layout_type::strided);
  auto value_lt = dg::logical_tensor(id++, dtype, v_shape, dg::logical_tensor::layout_type::strided);
  auto score_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, score_shape,
                                      dg::logical_tensor::layout_type::strided);
  auto scale_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, {1},
                                      dg::logical_tensor::layout_type::strided);
  auto scaled_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, score_shape,
                                       dg::logical_tensor::layout_type::strided);
  auto probs_lt = dg::logical_tensor(id++, dtype, score_shape, dg::logical_tensor::layout_type::strided);
  auto output_lt = dg::logical_tensor(id++, dtype, out_shape, dg::logical_tensor::layout_type::strided);

  // Build ops: Q @ K^T -> scale -> softmax -> @ V
  dg::op bmm1(id++, dg::op::kind::MatMul, "bmm1");
  bmm1.set_attr<bool>(dg::op::attr::transpose_b, true);
  bmm1.add_inputs({query_lt, key_lt});
  bmm1.add_outputs({score_lt});

  dg::op scale_op(id++, dg::op::kind::Multiply, "scale");
  scale_op.add_inputs({score_lt, scale_lt});
  scale_op.add_outputs({scaled_lt});

  dg::op softmax_op(id++, dg::op::kind::SoftMax, "softmax");
  softmax_op.set_attr<int64_t>(dg::op::attr::axis, -1);
  softmax_op.add_inputs({scaled_lt});
  softmax_op.add_outputs({probs_lt});

  dg::op bmm2(id++, dg::op::kind::MatMul, "bmm2");
  bmm2.add_inputs({probs_lt, value_lt});
  bmm2.add_outputs({output_lt});

  // Build and finalize graph
  dg::graph g(dnnl::engine::kind::cpu);
  g.add_op(bmm1);
  g.add_op(scale_op);
  g.add_op(softmax_op);
  g.add_op(bmm2);
  g.finalize();

  // The compile below binds every graph input/output to one partition: a graph oneDNN splits
  // (or cannot fuse at all) is not this fused SDPA.
  auto partitions = g.get_partitions();
  if (partitions.size() != 1) {
    entry.failure = "oneDNN Graph produced " + std::to_string(partitions.size()) + " partitions, expected 1";
    entry.valid = false;
    return entry;
  }

  // Compile: inputs=[Q, K, scale, V], outputs=[out]
  std::vector<dg::logical_tensor> inputs = {query_lt, key_lt, scale_lt, value_lt};
  std::vector<dg::logical_tensor> outputs = {output_lt};

  try {
    entry.cp = partitions[0].compile(inputs, outputs, eng);
    entry.valid = true;
  } catch (const std::exception& e) {
    // Recoverable here: the caller falls back or throws with this cause. Setting the thread
    // error reference would fail a call whose fallback succeeds.
    entry.failure = e.what();
    entry.valid = false;
  } catch (...) {
    entry.failure = "unknown exception";
    entry.valid = false;
  }

  return entry;
}

//////////////////////////////////////////////////////////////////////////
// Build and compile 4D SDPA graph: [batch, heads, seqQ, headDim]
// Uses true 4D tensors with strided layout for zero-copy execution
static SDPACache::Entry buildSDPAGraph4D(int64_t batch, int64_t seqQ, int64_t seqKV,
                                          int64_t numHeads, int64_t headDim,
                                          dg::logical_tensor::data_type dtype,
                                          dnnl::engine& eng) {
  SDPACache::Entry entry;
  size_t id = 0;

  // Use true 4D shape: [batch, heads, seq, headDim]
  // This allows strided access to [batch, seq, heads, headDim] input data
  std::vector<int64_t> q_shape = {batch, numHeads, seqQ, headDim};
  std::vector<int64_t> k_shape = {batch, numHeads, seqKV, headDim};
  std::vector<int64_t> v_shape = {batch, numHeads, seqKV, headDim};
  std::vector<int64_t> score_shape = {batch, numHeads, seqQ, seqKV};
  std::vector<int64_t> out_shape = {batch, numHeads, seqQ, headDim};

  // Create logical tensors with strided layout (strides provided at execution)
  auto query_lt = dg::logical_tensor(id++, dtype, q_shape, dg::logical_tensor::layout_type::strided);
  auto key_lt = dg::logical_tensor(id++, dtype, k_shape, dg::logical_tensor::layout_type::strided);
  auto value_lt = dg::logical_tensor(id++, dtype, v_shape, dg::logical_tensor::layout_type::strided);
  auto score_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, score_shape,
                                      dg::logical_tensor::layout_type::strided);
  auto scale_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, {1},
                                      dg::logical_tensor::layout_type::strided);
  auto scaled_lt = dg::logical_tensor(id++, dg::logical_tensor::data_type::f32, score_shape,
                                       dg::logical_tensor::layout_type::strided);
  auto probs_lt = dg::logical_tensor(id++, dtype, score_shape, dg::logical_tensor::layout_type::strided);
  auto output_lt = dg::logical_tensor(id++, dtype, out_shape, dg::logical_tensor::layout_type::strided);

  // Build 4D batched attention: Q @ K^T -> scale -> softmax -> @ V
  // MatMul operates on last two dims, batch dims are [batch, heads]
  dg::op bmm1(id++, dg::op::kind::MatMul, "bmm1");
  bmm1.set_attr<bool>(dg::op::attr::transpose_b, true);
  bmm1.add_inputs({query_lt, key_lt});
  bmm1.add_outputs({score_lt});

  dg::op scale_op(id++, dg::op::kind::Multiply, "scale");
  scale_op.add_inputs({score_lt, scale_lt});
  scale_op.add_outputs({scaled_lt});

  dg::op softmax_op(id++, dg::op::kind::SoftMax, "softmax");
  softmax_op.set_attr<int64_t>(dg::op::attr::axis, -1);
  softmax_op.add_inputs({scaled_lt});
  softmax_op.add_outputs({probs_lt});

  dg::op bmm2(id++, dg::op::kind::MatMul, "bmm2");
  bmm2.add_inputs({probs_lt, value_lt});
  bmm2.add_outputs({output_lt});

  dg::graph g(dnnl::engine::kind::cpu);
  g.add_op(bmm1);
  g.add_op(scale_op);
  g.add_op(softmax_op);
  g.add_op(bmm2);
  g.finalize();

  // The compile below binds every graph input/output to one partition: a graph oneDNN splits
  // (or cannot fuse at all) is not this fused SDPA.
  auto partitions = g.get_partitions();
  if (partitions.size() != 1) {
    entry.failure = "oneDNN Graph produced " + std::to_string(partitions.size()) + " partitions, expected 1";
    entry.valid = false;
    return entry;
  }

  std::vector<dg::logical_tensor> inputs = {query_lt, key_lt, scale_lt, value_lt};
  std::vector<dg::logical_tensor> outputs = {output_lt};

  try {
    entry.cp = partitions[0].compile(inputs, outputs, eng);
    entry.valid = true;
  } catch (const std::exception& e) {
    // Recoverable here: the caller falls back or throws with this cause. Setting the thread
    // error reference would fail a call whose fallback succeeds.
    entry.failure = e.what();
    entry.valid = false;
  } catch (...) {
    entry.failure = "unknown exception";
    entry.valid = false;
  }

  return entry;
}

//////////////////////////////////////////////////////////////////////////
// Get or create compiled SDPA partition
static SDPACache::Entry& getSDPA(int64_t batch, int64_t seqQ, int64_t seqKV,
                                  int64_t numHeads, int64_t headDim, int dtype,
                                  bool is4D) {
  auto& cache = SDPACache::instance();
  SDPACache::Key key{batch, seqQ, seqKV, numHeads, headDim, dtype, is4D};

  std::lock_guard<std::mutex> lock(cache.mtx);

  // Valid or failed, an entry is final for its key (element references stay valid across
  // insertions, so callers may use the returned entry after the lock is released).
  auto it = cache.cache.find(key);
  if (it != cache.cache.end()) {
    return it->second;
  }

  // Build new entry
  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  if (is4D) {
    cache.cache[key] = buildSDPAGraph4D(batch, seqQ, seqKV, numHeads, headDim, dt, cache.eng);
  } else {
    // For 3D, headDim is the full dimension, numHeads=1
    cache.cache[key] = buildSDPAGraph3D(batch, seqQ, seqKV, headDim, dt, cache.eng);
  }
  return cache.cache[key];
}

//////////////////////////////////////////////////////////////////////////
// Execute 3D SDPA - minimal overhead path
// Returns true on success, false if the OneDNN graph compilation failed
// (caller should fall back to FlashAttentionHelper).
static bool executeSDPA3D(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                          float scale, LaunchContext* context) {
  const auto batch = query->sizeAt(0);
  const auto seqQ = query->sizeAt(1);
  const auto seqKV = key->sizeAt(1);
  const auto dim = query->sizeAt(2);

  int dtype = 0;
  if (query->dataType() == DataType::HALF) dtype = 1;
  else if (query->dataType() == DataType::BFLOAT16) dtype = 2;

  auto& entry = getSDPA(batch, seqQ, seqKV, 1, dim, dtype, false);
  if (!entry.valid) {
    sd_debug("OneDNN SDPA 3D graph unavailable (%s); using the MKL/FlashAttention route\n", entry.failure.c_str());
    return false;
  }

  auto& cache = SDPACache::instance();
  auto& strm = getThreadStream(cache.eng);

  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  // Create logical tensors with actual strides.
  // IDs MUST match those assigned in buildSDPAGraph3D:
  //   query=0, key=1, value=2, score=3, scale=4, scaled=5, probs=6, output=7
  // The compile() call used inputs {query(0), key(1), scale(4), value(2)} and output {output(7)}.
  // execute() tensors are matched by logical_tensor ID, not by vector position,
  // so using wrong IDs here causes the output to be unwritten (all-zeros).
  std::vector<int64_t> q_shape = {batch, seqQ, dim};
  std::vector<int64_t> k_shape = {batch, seqKV, dim};
  std::vector<int64_t> v_shape = {batch, seqKV, dim};
  std::vector<int64_t> out_shape = {batch, seqQ, dim};

  std::vector<int64_t> q_strides = {query->strideAt(0), query->strideAt(1), query->strideAt(2)};
  std::vector<int64_t> k_strides = {key->strideAt(0), key->strideAt(1), key->strideAt(2)};
  std::vector<int64_t> v_strides = {value->strideAt(0), value->strideAt(1), value->strideAt(2)};
  std::vector<int64_t> out_strides = {output->strideAt(0), output->strideAt(1), output->strideAt(2)};

  auto query_lt = dg::logical_tensor(0, dt, q_shape, q_strides);   // id=0 matches build
  auto key_lt   = dg::logical_tensor(1, dt, k_shape, k_strides);   // id=1 matches build
  auto value_lt = dg::logical_tensor(2, dt, v_shape, v_strides);   // id=2 matches build
  auto scale_lt = dg::logical_tensor(4, dg::logical_tensor::data_type::f32, {1}, {1}); // id=4 matches build
  auto output_lt = dg::logical_tensor(7, dt, out_shape, out_strides); // id=7 matches build

  // Create tensors with direct buffer pointers
  dg::tensor t_query(query_lt, cache.eng, query->buffer());
  dg::tensor t_key(key_lt, cache.eng, key->buffer());
  dg::tensor t_scale(scale_lt, cache.eng, &scale);
  dg::tensor t_value(value_lt, cache.eng, value->buffer());
  dg::tensor t_output(output_lt, cache.eng, output->buffer());

  entry.cp.execute(strm, {t_query, t_key, t_scale, t_value}, {t_output});
  strm.wait();
  return true;
}

//////////////////////////////////////////////////////////////////////////
// Helper to get OneDNN data type for reorder operations
static dnnl::memory::data_type getDnnlDataType(DataType dt) {
  switch (dt) {
    case DataType::FLOAT32: return dnnl::memory::data_type::f32;
    case DataType::BFLOAT16: return dnnl::memory::data_type::bf16;
    case DataType::HALF: return dnnl::memory::data_type::f16;
    case DataType::DOUBLE: return dnnl::memory::data_type::f64;
    default: return dnnl::memory::data_type::f32;
  }
}

//////////////////////////////////////////////////////////////////////////
// Thread-local buffer pool for 4D SDPA to avoid repeated allocations
// Uses char vectors to support all data types (float32, bf16, fp16, fp64)
struct SDPA4DBufferPool {
  std::vector<char> q_buffer;
  std::vector<char> k_buffer;
  std::vector<char> v_buffer;
  std::vector<char> out_buffer;
  size_t q_capacity = 0;
  size_t kv_capacity = 0;
  size_t out_capacity = 0;

  static SDPA4DBufferPool& instance() {
    thread_local SDPA4DBufferPool pool;
    return pool;
  }

  void ensureCapacity(size_t qBytes, size_t kvBytes, size_t outBytes) {
    // Allocate each buffer independently with 2x over-allocation
    if (q_capacity < qBytes) {
      q_capacity = qBytes * 2;
      q_buffer.resize(q_capacity);
    }
    if (kv_capacity < kvBytes) {
      kv_capacity = kvBytes * 2;
      k_buffer.resize(kv_capacity);
      v_buffer.resize(kv_capacity);
    }
    if (out_capacity < outBytes) {
      out_capacity = outBytes * 2;
      out_buffer.resize(out_capacity);
    }
  }
};

//////////////////////////////////////////////////////////////////////////
// Fast permute using OneDNN reorder: [B,S,H,D] -> [B,H,S,D] with buffer
// Supports both contiguous and strided source arrays
static void fastPermute_BSHD_to_BHSD(NDArray* src, void* dstBuffer, dnnl::engine& eng,
                                      dnnl::stream& strm) {
  const auto B = src->sizeAt(0);
  const auto S = src->sizeAt(1);
  const auto H = src->sizeAt(2);
  const auto D = src->sizeAt(3);

  auto dnnlType = getDnnlDataType(src->dataType());

  // Destination shape [B,H,S,D] with contiguous strides
  dnnl::memory::dims dstDims = {B, H, S, D};
  dnnl::memory::dims dstStrides = {H*S*D, S*D, D, 1};

  // Get actual source strides from the NDArray (handles non-contiguous data)
  // Permutation [0,2,1,3] maps [B,S,H,D] -> [B,H,S,D]
  // So for destination dim order [B,H,S,D], we need strides from source dims [0,2,1,3]
  dnnl::memory::dims srcViewStrides = {
    src->strideAt(0),  // B stride
    src->strideAt(2),  // H stride (was dim 2 in source)
    src->strideAt(1),  // S stride (was dim 1 in source)
    src->strideAt(3)   // D stride
  };

  dnnl::memory::desc src_md(dstDims, dnnlType, srcViewStrides);
  dnnl::memory::desc dst_md(dstDims, dnnlType, dstStrides);

  dnnl::memory src_mem(src_md, eng, src->buffer());
  dnnl::memory dst_mem(dst_md, eng, dstBuffer);

  dnnl::reorder reorder_prim(src_mem, dst_mem);
  reorder_prim.execute(strm, src_mem, dst_mem);
}

//////////////////////////////////////////////////////////////////////////
// Fast permute using OneDNN reorder: [B,H,S,D] -> [B,S,H,D] with buffer
// Source is always contiguous (from buffer pool), destination may be strided
static void fastPermute_BHSD_to_BSHD(void* srcBuffer, NDArray* dst, int64_t B, int64_t H,
                                      int64_t S, int64_t D, dnnl::engine& eng,
                                      dnnl::stream& strm) {
  auto dnnlType = getDnnlDataType(dst->dataType());

  // Destination shape [B,S,H,D]
  dnnl::memory::dims dstDims = {B, S, H, D};

  // Source is in [B,H,S,D] contiguous layout, we create a [B,S,H,D] view of it
  // Permutation [0,2,1,3] maps [B,H,S,D] -> [B,S,H,D]
  // Source strides for [B,H,S,D] contiguous: {H*S*D, S*D, D, 1}
  // View strides for [B,S,H,D]: permute as [0,2,1,3] -> {H*S*D, D, S*D, 1}
  dnnl::memory::dims srcViewStrides = {H*S*D, D, S*D, 1};

  // Get actual destination strides from NDArray (handles non-contiguous output)
  dnnl::memory::dims dstStrides = {
    dst->strideAt(0),
    dst->strideAt(1),
    dst->strideAt(2),
    dst->strideAt(3)
  };

  dnnl::memory::desc src_md(dstDims, dnnlType, srcViewStrides);
  dnnl::memory::desc dst_md(dstDims, dnnlType, dstStrides);

  dnnl::memory src_mem(src_md, eng, srcBuffer);
  dnnl::memory dst_mem(dst_md, eng, dst->buffer());

  dnnl::reorder reorder_prim(src_mem, dst_mem);
  reorder_prim.execute(strm, src_mem, dst_mem);
}

#ifdef HAVE_MKL
//////////////////////////////////////////////////////////////////////////
// Thread-local score buffer for MKL SDPA
struct MKLSDPABuffer {
  std::vector<float> scores;
  size_t capacity = 0;

  static MKLSDPABuffer& instance() {
    thread_local MKLSDPABuffer buf;
    return buf;
  }

  float* ensureCapacity(size_t needed) {
    if (capacity < needed) {
      capacity = needed * 2;
      scores.resize(capacity);
    }
    return scores.data();
  }
};

//////////////////////////////////////////////////////////////////////////
// MKL's single-precision VML/BLAS ABI receives binary-scaled exponential weights.
// Normalize the PV result once, not each weight before GEMM; the exact binary scale
// also bounds the intermediate numerator for finite values near the storage limit.
static void mklAttentionWeightsInPlace(float* data, MKL_INT rows, MKL_INT cols, float scale,
                                       float* rowScales) {
  int numeratorExponent = 0;
  std::frexp(static_cast<float>(cols), &numeratorExponent);
  const float numeratorScale = std::ldexp(1.0f, -numeratorExponent);
  for (MKL_INT r = 0; r < rows; r++) {
    float* row = data + r * cols;

    // Scale and find max in single pass
    float maxVal = -std::numeric_limits<float>::infinity();
    PRAGMA_OMP_SIMD_ARGS(reduction(max:maxVal))
    for (MKL_INT c = 0; c < cols; c++) {
      row[c] *= scale;
      if (row[c] > maxVal) maxVal = row[c];
    }

    // Every key excluded (-inf from the causal mask or the bias): zero weights, the CUDA
    // kernels' fully-masked result, instead of exp(-inf - -inf) = NaN. A partly excluded row
    // needs no special case: exp(-inf - finite max) is exactly 0.
    if (maxVal == -std::numeric_limits<float>::infinity()) {
      PRAGMA_OMP_SIMD
      for (MKL_INT c = 0; c < cols; c++) row[c] = 0.0f;
      rowScales[r] = 0.0f;
      continue;
    }

    // Subtract max
    PRAGMA_OMP_SIMD
    for (MKL_INT c = 0; c < cols; c++) row[c] -= maxVal;

    // Vectorized exp
    vsExp(cols, row, row);

    // Sum and normalize with SIMD instead of per-row cblas_sasum/cblas_sscal. Those were
    // two tiny level-1 BLAS calls PER ROW (thousands per attention op) whose call +
    // OpenBLAS threading overhead dominated the length-`cols` work. After vsExp all values
    // are >= 0, so a plain sum equals cblas_sasum.
    float sum = 0.0f;
    PRAGMA_OMP_SIMD_ARGS(reduction(+:sum))
    for (MKL_INT c = 0; c < cols; c++) sum += row[c];
    rowScales[r] = sum > 0.0f ? std::ldexp(1.0f / sum, numeratorExponent) : 0.0f;
    PRAGMA_OMP_SIMD
    for (MKL_INT c = 0; c < cols; c++) row[c] *= numeratorScale;
  }
}

//////////////////////////////////////////////////////////////////////////
// Execute 4D SDPA using MKL strided batch GEMM (prefill) or GEMV (decode).
//
// Input layout: [batch, seq, heads, headDim] (BSHD).
// For seqQ=1 (decode), uses cblas_sgemv per head — avoids GEMM dispatch overhead
// and uses the dedicated dot-product path in OpenBLAS/MKL for M=1.
// For seqQ>1 (prefill), uses cblas_sgemm_batch_strided over all heads at once.
//
// GQA: handled via stride_b=0 trick — no K/V tiling needed.
//
// scoresOut / logitsOut (optional, FLOAT32 [batch, numHeads, seqQ, seqKV], any strides) receive the
// softmax weights and the pre-softmax logits (scale * q.k + bias, -inf where the causal mask
// excludes the key) - the generic op's values: an excluded key has the -inf logit and score 0,
// and a fully excluded row has zero scores. Both are row copies of buffers this route already
// materialises, so a call that does not request them pays nothing.
static void executeSDPA4D_MKL(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                               float scale, LaunchContext* context,
                               NDArray* attentionBias = nullptr, bool isCausal = false,
                               NDArray* scoresOut = nullptr, NDArray* logitsOut = nullptr) {
  const MKL_INT batch = query->sizeAt(0);
  const MKL_INT seqQ = query->sizeAt(1);
  const MKL_INT seqKV = key->sizeAt(1);
  const MKL_INT numHeads = query->sizeAt(2);
  const MKL_INT numKVHeads = key->sizeAt(2);
  const MKL_INT headDim = query->sizeAt(3);

  float* qPtr = query->bufferAsT<float>();
  float* kPtr = key->bufferAsT<float>();
  float* vPtr = value->bufferAsT<float>();
  float* outPtr = output->bufferAsT<float>();

  // Input: [B, S, H, D] — strides index as [0,1,2,3]
  const MKL_INT qBatchStride = query->strideAt(0);  // S*H*D
  const MKL_INT qSeqStride   = query->strideAt(1);  // H*D  (= leading dim for GEMM rows)
  const MKL_INT qHeadStride  = query->strideAt(2);  // D    (batch stride between Q heads)

  const MKL_INT kBatchStride = key->strideAt(0);
  const MKL_INT kSeqStride   = key->strideAt(1);    // leading dim of K rows
  const MKL_INT kHeadStride  = key->strideAt(2);    // batch stride between KV heads

  const MKL_INT vBatchStride = value->strideAt(0);
  const MKL_INT vSeqStride   = value->strideAt(1);
  const MKL_INT vHeadStride  = value->strideAt(2);

  const MKL_INT outBatchStride = output->strideAt(0);
  const MKL_INT outSeqStride   = output->strideAt(1);
  const MKL_INT outHeadStride  = output->strideAt(2);

  const MKL_INT scoreSize = seqQ * seqKV;
  const bool isGqa = (numKVHeads != numHeads);
  const MKL_INT headsPerGroup = isGqa ? (numHeads / numKVHeads) : 1;

  // Attention bias, read exactly like fusedGQADecodeCuda: logical [batch, head, query, key]
  // strides (rank 4 [b,h,q,k], rank 3 [b,q,k], rank 2 [q,k], rank 1 [k]) with stride zero on
  // size-1 dims, so per-batch / per-head / per-row biases are honoured and a broadcast bias
  // never reads past its storage. The key dim covers seqKV (the op slices wider biases).
  float* biasPtr = nullptr;
  NDArray* biasF32 = nullptr;
  bool ownsBiasLocal = false;
  sd::LongType biasS0 = 0, biasS1 = 0, biasS2 = 0, biasS3 = 0;
  if (attentionBias != nullptr && !attentionBias->isEmpty()) {
    if (attentionBias->dataType() != DataType::FLOAT32) {
      biasF32 = attentionBias->cast(DataType::FLOAT32);
      ownsBiasLocal = true;
    } else {
      biasF32 = attentionBias;
    }
    biasPtr = biasF32->bufferAsT<float>();
    auto strideIfWide = [&](int dim) -> sd::LongType {
      return biasF32->sizeAt(dim) > 1 ? biasF32->strideAt(dim) : 0;
    };
    const int biasRank = biasF32->rankOf();
    if (biasRank == 4) {
      biasS0 = strideIfWide(0); biasS1 = strideIfWide(1); biasS2 = strideIfWide(2); biasS3 = strideIfWide(3);
    } else if (biasRank == 3) {
      biasS0 = strideIfWide(0); biasS2 = strideIfWide(1); biasS3 = strideIfWide(2);
    } else if (biasRank == 2) {
      biasS2 = strideIfWide(0); biasS3 = strideIfWide(1);
    } else if (biasRank == 1) {
      biasS3 = strideIfWide(0);
    }
  }

  auto& scratch = MKLSDPABuffer::instance();
  const size_t scoreElements = static_cast<size_t>(numHeads) * seqQ * seqKV;
  float* allScores = scratch.ensureCapacity(scoreElements + static_cast<size_t>(numHeads) * seqQ);
  float* rowScales = allScores + scoreElements;
  DSP_DIAG(BACKEND, "CPU_ATTENTION_PATH engine=ONEDNN_MKL storage=%d queries=%d keys=%d scores=%d logits=%d",
           static_cast<int>(query->dataType()), static_cast<int>(seqQ), static_cast<int>(seqKV),
           scoresOut != nullptr ? 1 : 0, logitsOut != nullptr ? 1 : 0);

  float* scoresPtr = scoresOut != nullptr ? scoresOut->bufferAsT<float>() : nullptr;
  float* logitsPtr = logitsOut != nullptr ? logitsOut->bufferAsT<float>() : nullptr;
  const sd::LongType sS0 = scoresPtr != nullptr ? scoresOut->strideAt(0) : 0;
  const sd::LongType sS1 = scoresPtr != nullptr ? scoresOut->strideAt(1) : 0;
  const sd::LongType sS2 = scoresPtr != nullptr ? scoresOut->strideAt(2) : 0;
  const sd::LongType sS3 = scoresPtr != nullptr ? scoresOut->strideAt(3) : 0;
  const sd::LongType lS0 = logitsPtr != nullptr ? logitsOut->strideAt(0) : 0;
  const sd::LongType lS1 = logitsPtr != nullptr ? logitsOut->strideAt(1) : 0;
  const sd::LongType lS2 = logitsPtr != nullptr ? logitsOut->strideAt(2) : 0;
  const sd::LongType lS3 = logitsPtr != nullptr ? logitsOut->strideAt(3) : 0;
  // Copies one [seqKV] row of the score scratch into an aux output row.
  auto copyRow = [seqKV](float* dst, sd::LongType dstStride, const float* src, float normalization = 1.0f) {
    if (dstStride == 1) {
      PRAGMA_OMP_SIMD
      for (MKL_INT j = 0; j < seqKV; j++) dst[j] = src[j] * normalization;
    } else {
      for (MKL_INT j = 0; j < seqKV; j++) dst[j * dstStride] = src[j] * normalization;
    }
  };

  // -------------------------------------------------------------------------
  // Decode path: seqQ == 1
  // Use cblas_sgemv per head instead of cblas_sgemm_batch_strided.
  // For M=1, sgemv is faster: no GEMM packing overhead, direct dot-product path.
  // K layout for sgemv: K is [seqKV, headDim] with leading dim kSeqStride.
  //   sgemv(CblasNoTrans) computes y = K * x where x=[headDim] (the query vector),
  //   giving y[j] = sum_d K[j,d]*q[d] for j in [0,seqKV].
  //   This equals q @ K^T element-wise, which is what we want for scores.
  // V layout for sgemv: V is [seqKV, headDim] with leading dim vSeqStride.
  //   sgemv(CblasTrans) computes out = V^T * attn where attn=[seqKV],
  //   giving out[d] = sum_j V[j,d]*attn[j] — correct attention-weighted sum.
  // -------------------------------------------------------------------------
  if (seqQ == 1) {
    for (MKL_INT b = 0; b < batch; b++) {
      float* Q = qPtr  + b * qBatchStride;
      float* K = kPtr  + b * kBatchStride;
      float* V = vPtr  + b * vBatchStride;
      float* O = outPtr + b * outBatchStride;

      for (MKL_INT h = 0; h < numHeads; h++) {
        // GQA: map query head h to KV head g = h / headsPerGroup
        const MKL_INT g = isGqa ? (h / headsPerGroup) : h;

        float* qHead = Q + h * qHeadStride;  // [headDim] — the query vector for this head
        float* kHead = K + g * kHeadStride;  // [seqKV, headDim] — keys for this KV head
        float* vHead = V + g * vHeadStride;  // [seqKV, headDim] — values for this KV head
        float* sHead = allScores + h * seqKV; // [seqKV] — score scratch for this head
        float* oHead = O + h * outHeadStride; // [headDim] — output for this head

        // scores[j] = scale * sum_d K[j,d] * q[d]  for j in [0, seqKV)
        // K is row-major [seqKV, headDim]: CblasNoTrans with lda=kSeqStride
        cblas_sgemv(CblasRowMajor, CblasNoTrans,
                    seqKV, headDim,
                    scale,
                    kHead, kSeqStride,
                    qHead, 1,
                    0.0f, sHead, 1);

        // Add attention bias before softmax: scores[j] += bias[b, h, 0, j] (broadcast strides).
        if (biasPtr != nullptr) {
          const float* biasRow = biasPtr + b * biasS0 + h * biasS1;
          for (MKL_INT j = 0; j < seqKV; j++) sHead[j] += biasRow[j * biasS3];
        }

        // A single decode row sits at the end of the cache, so the causal mask keeps every key:
        // the logits are the biased scores as they stand.
        if (logitsPtr != nullptr) copyRow(logitsPtr + b * lS0 + h * lS1, lS3, sHead);

        // The dot products are already scaled; preserve a binary-scaled numerator for PV.
        mklAttentionWeightsInPlace(sHead, 1, seqKV, 1.0f, rowScales + h);
        if (scoresPtr != nullptr) copyRow(scoresPtr + b * sS0 + h * sS1, sS3, sHead, rowScales[h]);

        // out[d] = sum_j attn[j] * V[j,d]  for d in [0, headDim)
        // V is row-major [seqKV, headDim]: CblasTrans gives V^T * attn
        cblas_sgemv(CblasRowMajor, CblasTrans,
                    seqKV, headDim,
                    1.0f,
                    vHead, vSeqStride,
                    sHead, 1,
                    0.0f, oHead, 1);
        PRAGMA_OMP_SIMD
        for (MKL_INT d = 0; d < headDim; ++d) oHead[d] *= rowScales[h];
      }
    }
    if (ownsBiasLocal) delete biasF32;
    return;
  }

  // -------------------------------------------------------------------------
  // Prefill path: seqQ > 1
  // Per-head cblas_sgemm: the [B, S, H, D] layout interleaves heads within
  // each sequence position, so stride between heads (D) is smaller than the
  // per-head matrix size (seqQ * H*D). cblas_sgemm_batch_strided requires
  // stride >= M * lda which can't hold here. Loop over heads explicitly.
  // -------------------------------------------------------------------------
  for (MKL_INT b = 0; b < batch; b++) {
    float* Q = qPtr + b * qBatchStride;
    float* K = kPtr + b * kBatchStride;
    float* V = vPtr + b * vBatchStride;
    float* O = outPtr + b * outBatchStride;

    // Step 1: Q @ K^T -> scores  per head. Parallelize ACROSS heads; MKL_DYNAMIC (default)
    // keeps each nested per-head cblas_sgemm single-threaded inside this OMP region, so we get
    // head-level parallelism without BLAS-thread oversubscription on the small
    // [seqQ,headDim]@[headDim,seqKV] GEMMs. Per-head writes to allScores[h] are disjoint.
    PRAGMA_OMP_PARALLEL_FOR
    for (MKL_INT h = 0; h < numHeads; h++) {
      const MKL_INT g = isGqa ? (h / headsPerGroup) : h;
      float* qHead = Q + h * qHeadStride;    // [seqQ, headDim] with lda=qSeqStride
      float* kHead = K + g * kHeadStride;    // [seqKV, headDim] with lda=kSeqStride
      float* sHead = allScores + h * scoreSize; // [seqQ, seqKV] contiguous

      // scores = scale * Q @ K^T: [seqQ, headDim] x [headDim, seqKV] -> [seqQ, seqKV].
      // Scaled here, before the bias, as the CUDA kernels do (logit = dot * scale + bias);
      // the softmax below runs with scale 1.
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  seqQ, seqKV, headDim, scale,
                  qHead, qSeqStride,
                  kHead, kSeqStride,
                  0.0f, sHead, seqKV);
    }

    // Step 1.5: add the attention bias between Q@K^T and softmax, element [b, h, q, j] through
    // the broadcast strides above (no BLAS level-1 calls: seqQ*numHeads tiny saxpy calls per op
    // cost more in call + OpenBLAS threading overhead than the length-seqKV work).
    if (biasPtr != nullptr) {
      for (MKL_INT h = 0; h < numHeads; h++) {
        float* sHead = allScores + h * scoreSize;  // [seqQ, seqKV] contiguous
        for (MKL_INT q = 0; q < seqQ; q++) {
          const float* biasRow = biasPtr + b * biasS0 + h * biasS1 + q * biasS2;
          float* sRow = sHead + q * seqKV;
          if (biasS3 == 1) {
            PRAGMA_OMP_SIMD
            for (MKL_INT j = 0; j < seqKV; j++) sRow[j] += biasRow[j];
          } else {
            for (MKL_INT j = 0; j < seqKV; j++) sRow[j] += biasRow[j * biasS3];
          }
        }
      }
    }


    // Step 1.75: Apply causal mask — exclude scores[i][j] where j > i + causalOffset with -inf
    // (never a finite -1e9 stand-in, which a -inf bias row would turn into a uniform average).
    if (isCausal) {
      const MKL_INT causalOffset = (seqKV > seqQ) ? (seqKV - seqQ) : 0;
      const float excluded = -std::numeric_limits<float>::infinity();
      for (MKL_INT h = 0; h < numHeads; h++) {
        float* sHead = allScores + h * scoreSize;
        for (MKL_INT i = 0; i < seqQ; i++) {
          for (MKL_INT j = i + causalOffset + 1; j < seqKV; j++) {
            sHead[i * seqKV + j] = excluded;
          }
        }
      }
    }

    // Requested logits: the scaled, biased, causally masked rows before the softmax.
    if (logitsPtr != nullptr) {
      PRAGMA_OMP_PARALLEL_FOR
      for (MKL_INT h = 0; h < numHeads; h++) {
        for (MKL_INT q = 0; q < seqQ; q++) {
          copyRow(logitsPtr + b * lS0 + h * lS1 + q * lS2, lS3, allScores + h * scoreSize + q * seqKV);
        }
      }
    }

    // Step 2: softmax (scores are already scaled) — independent per head, parallel across heads.
    // Requested scores are copied out by the same head task right after its softmax.
    PRAGMA_OMP_PARALLEL_FOR
    for (MKL_INT h = 0; h < numHeads; h++) {
      mklAttentionWeightsInPlace(allScores + h * scoreSize, seqQ, seqKV, 1.0f, rowScales + h * seqQ);
      if (scoresPtr != nullptr) {
        for (MKL_INT q = 0; q < seqQ; q++) {
          copyRow(scoresPtr + b * sS0 + h * sS1 + q * sS2, sS3,
                  allScores + h * scoreSize + q * seqKV, rowScales[h * seqQ + q]);
        }
      }
    }

    // Step 3: scores @ V -> output  per head (parallel across heads; see Step 1 note)
    PRAGMA_OMP_PARALLEL_FOR
    for (MKL_INT h = 0; h < numHeads; h++) {
      const MKL_INT g = isGqa ? (h / headsPerGroup) : h;
      float* sHead = allScores + h * scoreSize; // [seqQ, seqKV] contiguous
      float* vHead = V + g * vHeadStride;    // [seqKV, headDim] with lda=vSeqStride
      float* oHead = O + h * outHeadStride;  // [seqQ, headDim] with lda=outSeqStride

      // output = scores @ V: [seqQ, seqKV] x [seqKV, headDim] -> [seqQ, headDim]
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  seqQ, headDim, seqKV, 1.0f,
                  sHead, seqKV,
                  vHead, vSeqStride,
                  0.0f, oHead, outSeqStride);
      for (MKL_INT q = 0; q < seqQ; ++q) {
        float* outRow = oHead + q * outSeqStride;
        const float normalization = rowScales[h * seqQ + q];
        PRAGMA_OMP_SIMD
        for (MKL_INT d = 0; d < headDim; ++d) outRow[d] *= normalization;
      }
    }
  }
  if (ownsBiasLocal) delete biasF32;
}

// src with a unit axis inserted at `axis`, as a view of src's storage; nullptr when the reshape
// would have to copy (an output written through a copy would be lost).
static NDArray* unitAxisViewOrNull(NDArray* src, int axis) {
  std::vector<sd::LongType> shape(src->shapeOf(), src->shapeOf() + src->rankOf());
  shape.insert(shape.begin() + axis, 1);
  NDArray* view = src->reshape(src->ordering(), shape, false);
  if (view->getDataBuffer() != src->getDataBuffer()) {
    delete view;
    return nullptr;
  }
  return view;
}
#endif

//////////////////////////////////////////////////////////////////////////
// Execute 4D SDPA with [batch, seq, heads, dim] layout
//
// scoresOut / logitsOut: optional [batch, numHeads, seqQ, seqKV] outputs in the query dtype (null =
// not requested). Every sub-route below produces them: the MKL route directly, the FP16/BF16
// promotions through FP32 copies, and the oneDNN graph (output only) defers a call that requests
// them to the MKL route (promoting) or, without MKL, to FlashAttentionHelper.
static void executeSDPA4D(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                          float scale, LaunchContext* context,
                          NDArray* attentionBias = nullptr, bool isCausal = false,
                          NDArray* scoresOut = nullptr, NDArray* logitsOut = nullptr) {
  const bool auxRequested = scoresOut != nullptr || logitsOut != nullptr;
  // FP32 run of a FP16/BF16 call: inputs, output and any requested aux output go through FP32
  // copies (CPU work is synchronous, so call-local temporaries are safe here).
  auto runPromoted = [&]() {
    auto q32 = query->cast(DataType::FLOAT32);
    auto k32 = key->cast(DataType::FLOAT32);
    auto v32 = value->cast(DataType::FLOAT32);
    auto outShapePtr = output->getShapeAsVector();
    NDArray out32('c', *outShapePtr, DataType::FLOAT32, context);
    delete outShapePtr;
    std::unique_ptr<NDArray> scores32;
    std::unique_ptr<NDArray> logits32;
    if (scoresOut != nullptr) {
      std::vector<sd::LongType> s(scoresOut->shapeOf(), scoresOut->shapeOf() + scoresOut->rankOf());
      scores32.reset(new NDArray('c', s, DataType::FLOAT32, context));
    }
    if (logitsOut != nullptr) {
      std::vector<sd::LongType> s(logitsOut->shapeOf(), logitsOut->shapeOf() + logitsOut->rankOf());
      logits32.reset(new NDArray('c', s, DataType::FLOAT32, context));
    }
    executeSDPA4D(q32, k32, v32, &out32, scale, context, attentionBias, isCausal, scores32.get(), logits32.get());
    output->assign(&out32);
    if (scoresOut != nullptr) scoresOut->assign(scores32.get());
    if (logitsOut != nullptr) logitsOut->assign(logits32.get());
    delete q32;
    delete k32;
    delete v32;
  };
  auto runHelper = [&]() {
    FlashAttentionHelper::Config cfg;
    cfg.scale    = scale;
    cfg.isCausal = isCausal;
    cfg.dropout  = 0.0f;
    cfg.numHeads   = static_cast<int>(query->sizeAt(2));
    cfg.numKvHeads = static_cast<int>(key->sizeAt(2));
    FlashAttentionHelper::forward(query, key, value, output, cfg,
                                  nullptr, scoresOut, logitsOut, context, attentionBias);
  };
  // The BLAS calls take each row's leading dimension from the seq stride, so the head dim must be
  // unit-stride; anything else takes the stride-aware helper.
  const bool mklLayout = query->strideAt(3) == 1 && key->strideAt(3) == 1 && value->strideAt(3) == 1
                         && output->strideAt(3) == 1;
  (void)mklLayout;  // read only by the HAVE_MKL branches
  // Decode path (seqQ=1): route directly to MKL strided-batch GEMV path for FP32,
  // or promote to FP32 and use MKL for FP16/BF16.
  // Do NOT delegate to FlashAttentionHelper here — it copies and tiles K/V for GQA
  // (O(headsPerKvHead * seqKV * headDim) wasted copies per layer per token) and
  // does not use cblas_sgemv for the M=1 GEMV case.
  // The MKL path (executeSDPA4D_MKL) uses cblas_sgemm_batch_strided with stride_b=0
  // for GQA — no K/V tiling at all — and handles all heads in a single BLAS call.
  // The OneDNN graph JIT recompile concern does NOT apply to executeSDPA4D_MKL since
  // it uses cblas_sgemm_batch_strided directly, not OneDNN graph partitions.
  if (query->sizeAt(1) == 1) {
#ifdef HAVE_MKL
    if (query->dataType() == DataType::FLOAT32 && mklLayout) {
      executeSDPA4D_MKL(query, key, value, output, scale, context, attentionBias, isCausal, scoresOut, logitsOut);
      return;
    }
#endif
    // FP16/BF16 decode: promote to FP32 and use MKL path.
    // FlashAttentionHelper has unacceptable overhead for decode (see comment above).
    if (query->dataType() == DataType::HALF || query->dataType() == DataType::BFLOAT16) {
      runPromoted();
      return;
    }
    // Fallback for non-MKL CPU or unsupported types: use FlashAttentionHelper.
    runHelper();
    return;
  }

  // For FP16/BF16 on CPUs without native ISA support, promote to FP32 so we can
  // use the MKL or OneDNN FP32 path instead of failing.  The decode path (above)
  // already handles all types via FlashAttentionHelper/MmulHelper.
  bool needsPromotion = false;
#if HAVE_ONEDNN
  if (query->dataType() == DataType::HALF || query->dataType() == DataType::BFLOAT16) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    bool hasNativeHalf = (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
    bool hasNativeBf16 = (isa >= dnnl_cpu_isa_avx512_core_bf16);
    if ((query->dataType() == DataType::HALF && !hasNativeHalf) ||
        (query->dataType() == DataType::BFLOAT16 && !hasNativeBf16)) {
      needsPromotion = true;
    }
  }
#else
  if (query->dataType() != DataType::FLOAT32) {
    needsPromotion = true;
  }
#endif
#ifdef HAVE_MKL
  // The native FP16/BF16 oneDNN graph exposes only the attention output: a call that requests
  // scores/logits runs the MKL route through FP32 copies instead.
  if (auxRequested && query->dataType() != DataType::FLOAT32) needsPromotion = true;
#endif

  if (needsPromotion) {
    runPromoted();
    return;
  }

#ifdef HAVE_MKL
  if (query->dataType() == DataType::FLOAT32 && mklLayout) {
    executeSDPA4D_MKL(query, key, value, output, scale, context, attentionBias, isCausal, scoresOut, logitsOut);
    return;
  }
#endif
  // The 4D oneDNN graph below is plain softmax(Q K^T * scale) V with numHeads K/V heads: it has
  // no bias input, no causal mask, no GQA head mapping and no scores/logits outputs. Calls that
  // need any of those take the helper, which applies them as the CUDA path does.
  const bool graphCannotExpress = (attentionBias != nullptr && !attentionBias->isEmpty())
                                  || isCausal || key->sizeAt(2) != query->sizeAt(2) || auxRequested;
  if (graphCannotExpress) {
    runHelper();
    return;
  }
  const auto batch = query->sizeAt(0);
  const auto seqQ = query->sizeAt(1);
  const auto seqKV = key->sizeAt(1);
  const auto numHeads = query->sizeAt(2);
  const auto headDim = query->sizeAt(3);

  int dtype = 0;
  if (query->dataType() == DataType::HALF) dtype = 1;
  else if (query->dataType() == DataType::BFLOAT16) dtype = 2;

  auto& entry = getSDPA(batch, seqQ, seqKV, numHeads, headDim, dtype, true);
  if (!entry.valid) {
    // Nothing has been written yet: the generic op's own FlashAttentionHelper runs the call,
    // exactly as the 3D route does when its graph is unavailable.
    sd_debug("OneDNN SDPA 4D graph unavailable (%s); using FlashAttentionHelper\n", entry.failure.c_str());
    runHelper();
    return;
  }

  auto& cache = SDPACache::instance();
  auto& strm = getThreadStream(cache.eng);

  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  // True 4D shapes: [batch, heads, seq, headDim]
  std::vector<int64_t> q_shape = {batch, numHeads, seqQ, headDim};
  std::vector<int64_t> k_shape = {batch, numHeads, seqKV, headDim};
  std::vector<int64_t> v_shape = {batch, numHeads, seqKV, headDim};
  std::vector<int64_t> out_shape = {batch, numHeads, seqQ, headDim};

  // Strides for [B,H,S,D] view of [B,S,H,D] data (permutation [0,2,1,3])
  // Input [B,S,H,D] has physical strides [S*H*D, H*D, D, 1]
  // View as [B,H,S,D] uses strides: [S*H*D, D, H*D, 1]
  std::vector<int64_t> q_strides = {
    query->strideAt(0),   // B stride from original
    query->strideAt(2),   // H stride (maps to dim 1 in view)
    query->strideAt(1),   // S stride (maps to dim 2 in view)
    query->strideAt(3)    // D stride
  };
  std::vector<int64_t> k_strides = {
    key->strideAt(0), key->strideAt(2), key->strideAt(1), key->strideAt(3)
  };
  std::vector<int64_t> v_strides = {
    value->strideAt(0), value->strideAt(2), value->strideAt(1), value->strideAt(3)
  };
  std::vector<int64_t> out_strides = {
    output->strideAt(0), output->strideAt(2), output->strideAt(1), output->strideAt(3)
  };

  // Create logical tensors with strided layouts.
  // IDs MUST match buildSDPAGraph4D: query=0, key=1, value=2, scale=4, output=7
  // (score=3, scaled=5, probs=6 are internal intermediates, not provided at execute time)
  auto query_lt  = dg::logical_tensor(0, dt,                                 q_shape,   q_strides);
  auto key_lt    = dg::logical_tensor(1, dt,                                 k_shape,   k_strides);
  auto value_lt  = dg::logical_tensor(2, dt,                                 v_shape,   v_strides);   // id=2 matches build
  auto scale_lt  = dg::logical_tensor(4, dg::logical_tensor::data_type::f32, {1},       {1});         // id=4 matches build
  auto output_lt = dg::logical_tensor(7, dt,                                 out_shape, out_strides); // id=7 matches build

  // Create tensors pointing directly to input/output buffers - ZERO COPY
  dg::tensor t_query(query_lt, cache.eng, query->buffer());
  dg::tensor t_key(key_lt, cache.eng, key->buffer());
  dg::tensor t_scale(scale_lt, cache.eng, &scale);
  dg::tensor t_value(value_lt, cache.eng, value->buffer());
  dg::tensor t_output(output_lt, cache.eng, output->buffer());

  entry.cp.execute(strm, {t_query, t_key, t_scale, t_value}, {t_output});
  strm.wait();
}

// Close the file-level backend-namespace wrap here: the op macros below open
// the backend inline namespace themselves (platform_boilerplate.h); nesting
// SD_NS inside SD_NS makes every unqualified SD_NS reference ambiguous. The
// utilities above stay backend-qualified and remain visible to the op bodies
// through inline-namespace lookup.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(dot_product_attention_v2, ENGINE_ONEDNN) {
  auto queries = INPUT_VARIABLE(0);
  auto values = INPUT_VARIABLE(1);
  auto keys = block.width() > 2 ? INPUT_VARIABLE(2) : values;

  auto output = OUTPUT_VARIABLE(0);
  auto attentionScores = OUTPUT_VARIABLE(1);
  auto attentionLogits = OUTPUT_VARIABLE(2);

  auto rank = queries->rankOf();
  REQUIRE_TRUE(rank >= 2 && rank <= 4, 0,
               "dot_product_attention_v2: rank must be 2, 3, or 4, got %i", rank);

  // Dropout keep mask (output 3, present whenever the drop probability T_ARG(1) > 0, as the
  // shape function declares). PLATFORM_CHECK routes training dropout to the generic op, so every
  // call here is inference (or p == 0): nothing is dropped and the mask is all ones, the generic
  // op's and the CUDA route's value.
  {
    const double dropoutArg = block.numT() > 1 ? T_ARG(1) : 0.0;
    const int numOutputs = block.outputWidth() > 0 ? static_cast<int>(block.outputWidth())
                                                   : (dropoutArg > 0.0 ? 4 : 3);
    if (numOutputs > 3) {
      auto dropoutMask = OUTPUT_NULLIFIED(3);
      if (dropoutMask != nullptr && !dropoutMask->isEmpty()) {
        double one = 1.0;
        dropoutMask->assign(one);
      }
    }
  }

  // Generic op contract: an absent scale is 1.0; an explicit scale <= 0 means 1/sqrt(headDim).
  auto scale = block.numT() > 0 ? T_ARG(0) : 1.0;
  if (scale <= 0) {
    scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(queries->sizeAt(-1)));
  }

  // KV cache scatter: write current K/V into cache, then use full cache as K/V
  auto kvCacheK = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  auto kvCacheV = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  auto cachePosInput = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  bool hasKvCache = (kvCacheK != nullptr && !kvCacheK->isEmpty() && kvCacheK->rankOf() >= 2) &&
                    (kvCacheV != nullptr && !kvCacheV->isEmpty() && kvCacheV->rankOf() >= 2);
  // Same in-place condition as the generic op. PLATFORM_CHECK declines every such call (the
  // generic op owns the in-place KV contract), so this branch only keeps the two consistent.
  bool useInPlaceKv = hasKvCache && cachePosInput != nullptr && !cachePosInput->isEmpty()
                      && cachePosInput->lengthOf() > 0;

  if (useInPlaceKv) {
    // Use kvInPlaceWriteBSHD which handles multi-position writes (prefill seqLen > 1)
    // and matches the generic op's behavior.
    const void* cachePosPtr = cachePosInput->buffer();
    helpers::kvInPlaceWriteBSHD(kvCacheK, keys, cachePosPtr, block.launchContext());
    helpers::kvInPlaceWriteBSHD(kvCacheV, values, cachePosPtr, block.launchContext());
    // Use full cache as K/V for attention
    keys = kvCacheK;
    values = kvCacheV;
  }

  // Detect attention bias exactly as the generic op does.
  // Input layout with KV cache: [Q, V, K, qMask, vMask, keyCache, valueCache, cachePos, bias]
  // Input layout without KV cache: [Q, V, K, qMask, vMask, bias]
  // Inputs 5/6 below rank 2 are placeholders. A non-empty input 5 without a value cache at input 6
  // is the bias when its last two dims are [Tq, Tv] or [Tv, Tq]; an in-place KV call takes input 8
  // as is; any call still without a bias takes a rank >= 2 input 8, sliced to K's sequence length
  // when it is sized for the whole cache.
  NDArray* attentionBias = nullptr;
  NDArray* slicedBiasOwner = nullptr;

  auto extraInput = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  auto extraInput2 = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  if (extraInput != nullptr && extraInput->rankOf() < 2) extraInput = nullptr;
  if (extraInput2 != nullptr && extraInput2->rankOf() < 2) extraInput2 = nullptr;
  if (extraInput != nullptr && !extraInput->isEmpty() &&
      (extraInput2 == nullptr || extraInput2->isEmpty())) {
    // The generic op's rule (FlashAttentionHelper::isAttentionBiasShape): broadcast batch/head/
    // query axes, a cache-sized key axis and the ONNX [..., Tv, Tq] ordering are all biases.
    const sd::LongType biasBatch = (rank == 2) ? 1 : queries->sizeAt(0);
    const sd::LongType biasHeads = (rank == 4) ? queries->sizeAt(2) : 1;
    const sd::LongType tq = (rank == 2) ? queries->sizeAt(0) : queries->sizeAt(1);
    const sd::LongType tv = (rank == 2) ? values->sizeAt(0) : values->sizeAt(1);
    if (FlashAttentionHelper::isAttentionBiasShape(extraInput, biasBatch, biasHeads, tq, tv)) {
      attentionBias = extraInput;
    }
  }

  if (useInPlaceKv) {
    auto kvCacheBias = block.width() > 8 ? INPUT_VARIABLE(8) : nullptr;
    if (kvCacheBias != nullptr && !kvCacheBias->isEmpty()) attentionBias = kvCacheBias;
  }

  if (attentionBias == nullptr && block.width() > 8) {
    // Prefill: KV cache placeholders are empty, but bias at input[8] has the causal mask
    auto prefillBias = INPUT_VARIABLE(8);
    if (prefillBias != nullptr && !prefillBias->isEmpty() && prefillBias->rankOf() >= 2) {
      auto biasLastDim = prefillBias->sizeAt(prefillBias->rankOf() - 1);
      auto kSeqDim = keys->rankOf() == 2 ? keys->sizeAt(0) : keys->sizeAt(1);
      if (biasLastDim == kSeqDim) {
        attentionBias = prefillBias;
      } else if (biasLastDim > kSeqDim) {
        std::vector<LongType> sliceIdx;
        for (int d = 0; d < prefillBias->rankOf() - 1; d++) {
          sliceIdx.push_back(0);
          sliceIdx.push_back(prefillBias->sizeAt(d));
        }
        sliceIdx.push_back(0);
        sliceIdx.push_back(kSeqDim);
        // Keep the batch/head/query axes (including a [1, 1, 1, maxKvLen] decode bias).
        auto* slicedView = (*prefillBias)(sliceIdx, true);
        // dup() already returns an owned, populated NDArray*; take it directly. Wrapping
        // it in `new NDArray(...)` would allocate independent uninitialized storage
        // instead of the contiguous copy, feeding the attention bias zeros.
        slicedBiasOwner = slicedView->dup();
        attentionBias = slicedBiasOwner;
        delete slicedView;
      }
    }
  }

  bool hasAttentionBias = (attentionBias != nullptr && !attentionBias->isEmpty());

  bool useCausalMask = block.numB() > 0 ? B_ARG(0) : false;

  // In-place KV calls never reach this IMPL: PLATFORM_CHECK hands them to the generic op, whose
  // per-row helper reads the current K/V window and bounds attention by cache_position exactly as
  // the CUDA direct kernels do (the former cache-prefix slice here read the current row back from
  // the cache in the cache dtype and had no multi-row form).

  NDArray* keysForAttention = keys;
  NDArray* valuesForAttention = values;
  NDArray* keysCastOwner = nullptr;
  NDArray* valuesCastOwner = nullptr;

  if (keysForAttention->dataType() != queries->dataType()) {
    keysCastOwner = keysForAttention->cast(queries->dataType());
    keysForAttention = keysCastOwner;
  }
  if (values == keys) {
    valuesForAttention = keysForAttention;
  } else if (valuesForAttention->dataType() != queries->dataType()) {
    valuesCastOwner = valuesForAttention->cast(queries->dataType());
    valuesForAttention = valuesCastOwner;
  }

  auto cleanupAttentionInputs = [&]() {
    if (keysCastOwner != nullptr) delete keysCastOwner;
    if (valuesCastOwner != nullptr) delete valuesCastOwner;
    if (slicedBiasOwner != nullptr) delete slicedBiasOwner;
  };

  // Scores (output 1) and logits (output 2): an executor that does not consume an aux output hands
  // it in EMPTY, so a non-empty one is read by the caller and every route below writes it - the
  // softmax weights and the masked pre-softmax logits (-inf for an excluded key, score 0, a fully
  // excluded row all zeros), exactly the generic op's values. Rank 2 outputs are [seqQ, seqKV];
  // their [1, seqQ, seqKV] views join the rank-3 routes.
  NDArray* scoresRequested = attentionScores != nullptr && !attentionScores->isEmpty() ? attentionScores : nullptr;
  NDArray* logitsRequested = attentionLogits != nullptr && !attentionLogits->isEmpty() ? attentionLogits : nullptr;
  std::unique_ptr<NDArray> scores3dOwner;
  std::unique_ptr<NDArray> logits3dOwner;
  NDArray* scores3d = scoresRequested;
  NDArray* logits3d = logitsRequested;
  if (rank == 2) {
    if (scoresRequested != nullptr) {
      std::vector<sd::LongType> s = {1, scoresRequested->sizeAt(0), scoresRequested->sizeAt(1)};
      scores3dOwner.reset(scoresRequested->reshape('c', s, false));
      scores3d = scores3dOwner.get();
    }
    if (logitsRequested != nullptr) {
      std::vector<sd::LongType> s = {1, logitsRequested->sizeAt(0), logitsRequested->sizeAt(1)};
      logits3dOwner.reset(logitsRequested->reshape('c', s, false));
      logits3d = logits3dOwner.get();
    }
    REQUIRE_TRUE((scores3d == nullptr || scores3d->getDataBuffer() == scoresRequested->getDataBuffer())
                     && (logits3d == nullptr || logits3d->getDataBuffer() == logitsRequested->getDataBuffer()),
                 0, "dot_product_attention_v2 (oneDNN): rank-2 scores/logits outputs must be reshapeable in place");
  }

  // 4D path: route to executeSDPA4D which handles bias, GQA, causal mask, and all dtypes via MKL GEMV.
  // This avoids FlashAttentionHelper's O(headsPerKvHead * seqKV * headDim) K/V tiling.
  if (rank == 4) {
    // Bias as the generic op feeds it to the kernels: ONNX [..., seqKV, seqQ] ordering normalized
    // to [..., seqQ, seqKV] (a strided view; executeSDPA4D_MKL reads it through strides) and the
    // values rounded to the query dtype first, as the generic op's bias cast does.
    NDArray* biasFor4D = hasAttentionBias ? attentionBias : nullptr;
    std::unique_ptr<NDArray> biasPermutedOwner;
    std::unique_ptr<NDArray> biasCastOwner;
    if (biasFor4D != nullptr) {
      const LongType seqQ = queries->sizeAt(1);
      const LongType seqKV = keysForAttention->sizeAt(1);
      const int biasRank = biasFor4D->rankOf();
      if (seqQ != seqKV && biasRank >= 2 && biasFor4D->sizeAt(biasRank - 2) == seqKV
          && biasFor4D->sizeAt(biasRank - 1) == seqQ) {
        std::vector<LongType> perm(static_cast<size_t>(biasRank));
        for (int i = 0; i < biasRank; i++) perm[static_cast<size_t>(i)] = i;
        std::swap(perm[perm.size() - 2], perm[perm.size() - 1]);
        biasPermutedOwner.reset(biasFor4D->permute(perm, false, false));
        biasFor4D = biasPermutedOwner.get();
      }
      if (biasFor4D->dataType() != queries->dataType()) {
        biasCastOwner.reset(biasFor4D->cast(queries->dataType()));
        biasFor4D = biasCastOwner.get();
      }
    }
    executeSDPA4D(queries, keysForAttention, valuesForAttention, output, static_cast<float>(scale),
                  block.launchContext(), biasFor4D, useCausalMask, scoresRequested, logitsRequested);
    cleanupAttentionInputs();
    return sd::Status::OK;
  }

  // Rank 2/3 with bias: delegate to FlashAttentionHelper.
  if (hasAttentionBias) {
    NDArray* q = queries;
    NDArray* k = keysForAttention;
    NDArray* v = valuesForAttention;
    NDArray* out = output;
    bool reshapedQ = false;

    if (rank == 2) {
      reshapedQ = true;
      std::vector<sd::LongType> qShape = {1, queries->sizeAt(0), queries->sizeAt(1)};
      std::vector<sd::LongType> vShape = {1, valuesForAttention->sizeAt(0), valuesForAttention->sizeAt(1)};
      q = queries->reshape('c', qShape);
      v = valuesForAttention->reshape('c', vShape);
      if (keysForAttention != valuesForAttention) {
        std::vector<sd::LongType> kShape = {1, keysForAttention->sizeAt(0), keysForAttention->sizeAt(1)};
        k = keysForAttention->reshape('c', kShape);
      } else {
        k = v;
      }
      std::vector<sd::LongType> outShape = {1, output->sizeAt(0), output->sizeAt(1)};
      out = output->reshape('c', outShape);
    }

    NDArray* biasCast = nullptr;
    NDArray* biasForHelper = attentionBias;
    if (attentionBias->dataType() != q->dataType()) {
      biasCast = attentionBias->cast(q->dataType());
      biasForHelper = biasCast;
    }

    FlashAttentionHelper::Config config;
    config.scale = static_cast<float>(scale);
    config.isCausal = block.numB() > 0 ? B_ARG(0) : false;
    config.dropout = 0.0f;
    config.numHeads = 1;
    config.numKvHeads = 1;

    FlashAttentionHelper::forward(q, k, v, out, config,
                                  nullptr, scores3d, logits3d,
                                  block.launchContext(), biasForHelper);

    if (biasCast != nullptr) delete biasCast;
    if (reshapedQ) {
      delete q;
      delete v;
      if (keysForAttention != valuesForAttention) delete k;
      delete out;
    }

    cleanupAttentionInputs();
    return sd::Status::OK;
  }

  // No bias, rank 2/3: try OneDNN 3D graph path, fall back to FlashAttentionHelper
  {
    NDArray *q3d = nullptr, *k3d = nullptr, *v3d = nullptr, *out3d = nullptr;
    bool needReshape = (rank == 2);

    if (needReshape) {
      std::vector<sd::LongType> shape3d_q = {1, queries->sizeAt(0), queries->sizeAt(1)};
      std::vector<sd::LongType> shape3d_k = {1, keysForAttention->sizeAt(0), keysForAttention->sizeAt(1)};
      std::vector<sd::LongType> shape3d_v = {1, valuesForAttention->sizeAt(0), valuesForAttention->sizeAt(1)};
      std::vector<sd::LongType> shape3d_out = {1, output->sizeAt(0), output->sizeAt(1)};
      q3d = queries->reshape('c', shape3d_q);
      k3d = keysForAttention->reshape('c', shape3d_k);
      v3d = valuesForAttention->reshape('c', shape3d_v);
      out3d = output->reshape('c', shape3d_out);
    } else {
      q3d = queries;
      k3d = keysForAttention;
      v3d = valuesForAttention;
      out3d = output;
    }

    // The 3D oneDNN graph is plain softmax(Q K^T * scale) V: no causal mask and no scores/logits.
    // It runs only calls that need neither; the rest take the single-head MKL route on
    // [batch, seq, 1, dim] views (FP32), or FlashAttentionHelper.
    const bool graphExpresses = !useCausalMask && scores3d == nullptr && logits3d == nullptr;
    bool done = graphExpresses
        && executeSDPA3D(q3d, k3d, v3d, out3d, static_cast<float>(scale), block.launchContext());

#ifdef HAVE_MKL
    if (!done && q3d->dataType() == DataType::FLOAT32 && q3d->strideAt(2) == 1 && k3d->strideAt(2) == 1
        && v3d->strideAt(2) == 1 && out3d->strideAt(2) == 1) {
      std::unique_ptr<NDArray> q4(unitAxisViewOrNull(q3d, 2));
      std::unique_ptr<NDArray> k4(unitAxisViewOrNull(k3d, 2));
      std::unique_ptr<NDArray> v4(unitAxisViewOrNull(v3d, 2));
      std::unique_ptr<NDArray> out4(unitAxisViewOrNull(out3d, 2));
      std::unique_ptr<NDArray> scores4(scores3d != nullptr ? unitAxisViewOrNull(scores3d, 1) : nullptr);
      std::unique_ptr<NDArray> logits4(logits3d != nullptr ? unitAxisViewOrNull(logits3d, 1) : nullptr);
      const bool viewsOk = q4 != nullptr && k4 != nullptr && v4 != nullptr && out4 != nullptr
                           && (scores3d == nullptr || scores4 != nullptr)
                           && (logits3d == nullptr || logits4 != nullptr);
      if (viewsOk) {
        executeSDPA4D_MKL(q4.get(), k4.get(), v4.get(), out4.get(), static_cast<float>(scale),
                          block.launchContext(), nullptr, useCausalMask, scores4.get(), logits4.get());
        done = true;
      }
    }
#endif

    if (!done) {
      // Causal / aux-consuming calls without the MKL route, or a failed oneDNN graph compile.
      FlashAttentionHelper::Config config;
      config.scale = static_cast<float>(scale);
      config.isCausal = useCausalMask;
      config.dropout = 0.0f;
      config.numHeads = 1;
      config.numKvHeads = 1;

      FlashAttentionHelper::forward(q3d, k3d, v3d, out3d, config,
                                    nullptr, scores3d, logits3d,
                                    block.launchContext(), nullptr);
    }

    if (needReshape) {
      delete q3d;
      delete k3d;
      delete v3d;
      delete out3d;
    }
  }

  cleanupAttentionInputs();
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(dot_product_attention_v2, ENGINE_ONEDNN) {
  auto query = INPUT_VARIABLE(0);
  auto value = INPUT_VARIABLE(1);

  auto dropout = block.numT() > 1 ? T_ARG(1) : 0.0;
  // T_ARG(1) is the DROP probability p. Dropout only applies in training (B_ARG(1)) with p > 0;
  // that call (random keep mask, kept weights scaled by 1/(1-p)) belongs to the generic op's
  // FlashAttentionHelper::forwardMasked. Inference, or p == 0, is plain attention, which every
  // route here computes; the IMPL writes the all-ones keep mask (output 3). An out-of-range p
  // goes to the generic op, which rejects it.
  const bool training = block.numB() > 1 ? B_ARG(1) : false;
  const bool dropoutInRange = dropout >= 0.0 && dropout <= 1.0;
  const bool trainingDropout = training && dropout > 0.0;

  // Masks: the generic op ignores only empty and rank-0 placeholders; a rank-1 mask ([seqQ] /
  // [seqKV]) broadcasts and is applied. No route here applies query/value masks.
  auto qMask = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  auto vMask = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;
  bool hasMasks = (qMask != nullptr && !qMask->isEmpty() && qMask->rankOf() >= 1) ||
                  (vMask != nullptr && !vMask->isEmpty() && vMask->rankOf() >= 1);

  const auto qType = query->dataType();
  // Accept FP32, FP16, and BF16 unconditionally.  The decode path (seqQ=1) uses
  // FlashAttentionHelper → MmulHelper which handles all float types via MKL.
  // The prefill path (seqQ>1) uses OneDNN Graph which JIT-compiles for the type,
  // and executeSDPA4D auto-casts to FP32 if the ISA doesn't support the type natively.
  bool isSupportedType = (qType == DataType::FLOAT32 || qType == DataType::HALF
                          || qType == DataType::BFLOAT16);

  // GQA (mismatched Q/K head counts) only supported for FP32 via MKL batch GEMM path
  auto keys = block.width() > 2 ? INPUT_VARIABLE(2) : value;
  bool isGqa = (query->rankOf() == 4 && keys->rankOf() == 4 &&
                query->sizeAt(2) != keys->sizeAt(2));
  bool gqaUnsupported = isGqa && qType != DataType::FLOAT32;

  // An INT8 key cache is the quantised-KV contract (quantise-on-write plus the dequantising
  // decode read), which only the generic op implements; this helper's float cache write cannot.
  auto keyCache = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;
  bool quantisedKvCache = keyCache != nullptr && !keyCache->isEmpty() && keyCache->rankOf() >= 2
                          && keyCache->dataType() == DataType::INT8;

  // In-place KV cache (inputs 5/6 caches plus a non-empty cache_position at input 7, the generic
  // op's useInPlaceKv condition): the CUDA contract reads rows [cache_position,
  // cache_position + currentSeq) from the current K/V window in the query dtype, bounds attention
  // to the written prefix per query row (cache_position + qi + 1 when causal), and keeps a
  // multi-row window bit-identical to the chained single-token decode. The MKL GEMV/GEMM and
  // oneDNN graph paths here cannot read a window or vary the bound per row, so the generic op's
  // per-row helper (FlashAttentionHelper cpuDecode4D_) runs every in-place call, decode and prefill.
  auto valueCache = block.width() > 6 ? INPUT_VARIABLE(6) : nullptr;
  auto cachePosition = block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;
  bool inPlaceKvCache = keyCache != nullptr && !keyCache->isEmpty() && keyCache->rankOf() >= 2
                        && valueCache != nullptr && !valueCache->isEmpty() && valueCache->rankOf() >= 2
                        && cachePosition != nullptr && !cachePosition->isEmpty()
                        && cachePosition->lengthOf() > 0;

  const auto rank = query->rankOf();

  // Operand layout the routes assume: K and V share one shape of the query's rank (the generic op
  // auto-promotes flat rank-3 K/V of a rank-4 query, and rejects non-real K/V), K's feature/head
  // dim equals the query's, the batch matches, and query heads divide evenly into KV-head groups.
  bool operandsSupported = rank >= 2 && keys->rankOf() == rank && value->rankOf() == rank && keys->isR() && value->isR()
                           && keys->isSameShape(value) && keys->sizeAt(-1) == query->sizeAt(-1);
  if (operandsSupported && rank >= 3) operandsSupported = keys->sizeAt(0) == query->sizeAt(0);
  if (operandsSupported && rank == 4)
    operandsSupported = keys->sizeAt(2) > 0 && query->sizeAt(2) % keys->sizeAt(2) == 0;

  // Every route writes output 0 in the query dtype.
  auto output = OUTPUT_VARIABLE(0);
  const bool outputTypeMatches = output != nullptr && output->dataType() == qType;

  // Attention scores (output 1) and logits (output 2): a non-empty aux output is one the caller
  // reads, and every route of this helper writes it (the MKL route straight from its score
  // scratch, FP16/BF16 through FP32 copies, the oneDNN graph deferring such calls to the MKL route
  // or FlashAttentionHelper). The routes write the query dtype, which the op's shape function
  // allocates; a caller-supplied aux array of another dtype goes to the generic op.
  auto scoresOut = OUTPUT_VARIABLE(1);
  auto logitsOut = OUTPUT_VARIABLE(2);
  bool auxTypeMismatch = (scoresOut != nullptr && !scoresOut->isEmpty() && scoresOut->dataType() != qType)
                         || (logitsOut != nullptr && !logitsOut->isEmpty() && logitsOut->dataType() != qType);

  Requirements req("ONEDNN GRAPH SDPA");
  req.expectFalse(makeInfoVariable(query->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(value->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE) &&
      req.expectTrue(makeInfoVariable(isSupportedType, TYPE_MSG_INPUT), "Must be FLOAT32, HALF, or BFLOAT16") &&
      req.expectTrue(makeInfoVariable(outputTypeMatches, TYPE_MSG_OUTPUT0), "Output must be in the query dtype") &&
      req.expectGreaterEq(makeInfoVariable(rank, RANK_MSG_INPUT0), 2) &&
      req.expectLessEq(makeInfoVariable(rank, RANK_MSG_INPUT0), 4) &&
      req.expectTrue(makeInfoVariable(operandsSupported, "QKV_LAYOUT"),
                     "K/V must be real, share one shape of the query rank and match its batch, head dim and head grouping") &&
      req.expectFalse(makeInfoVariable(hasMasks, "HAS_MASKS"), "Custom masks not supported") &&
      req.expectFalse(makeInfoVariable(gqaUnsupported, "IS_GQA_NON_FP32"), "GQA only supported for FP32 (MKL path)") &&
      req.expectFalse(makeInfoVariable(quantisedKvCache, "INT8_KV_CACHE"), "INT8 KV cache runs the generic quantised path") &&
      req.expectFalse(makeInfoVariable(inPlaceKvCache, "IN_PLACE_KV_CACHE"), "In-place KV cache runs the generic current-window path") &&
      req.expectFalse(makeInfoVariable(auxTypeMismatch, "AUX_OUTPUT_DTYPE"), "Attention scores/logits must be in the query dtype") &&
      req.expectTrue(makeInfoVariable(dropoutInRange, "DROPOUT_IN_RANGE"), "Dropout probability must be in [0, 1]") &&
      req.expectFalse(makeInfoVariable(trainingDropout, "TRAINING_DROPOUT"), "Training dropout runs the generic forwardMasked path");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
