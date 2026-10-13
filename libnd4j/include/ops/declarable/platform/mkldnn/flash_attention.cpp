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
// OneDNN Flash Attention implementation
// Uses OneDNN Graph API for fused SDPA with compiled partition caching
// Supports both 3D [batch, seq, dim] and 4D [batch, seq, heads, dim] inputs
//

#include <helpers/FlashAttentionHelper.h>
#include <helpers/MKLDNNStream.h>
#include <helpers/logger.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/common.h>
#include <system/platform_boilerplate.h>
#include <math/templatemath.h>

#include <oneapi/dnnl/dnnl_graph.hpp>

#include <unordered_map>
#include <mutex>
#include <string>

#include "mkldnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

namespace dg = dnnl::graph;

//////////////////////////////////////////////////////////////////////////
// Cache for compiled Flash Attention partitions
struct FlashAttentionCache {
  struct Key {
    int64_t batch, seqQ, seqKV, numHeads, headDim;
    int dtype;  // 0=f32, 1=f16, 2=bf16
    bool isCausal;
    bool is3D;

    bool operator==(const Key& o) const {
      return batch == o.batch && seqQ == o.seqQ && seqKV == o.seqKV &&
             numHeads == o.numHeads && headDim == o.headDim &&
             dtype == o.dtype && isCausal == o.isCausal && is3D == o.is3D;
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
      h ^= std::hash<bool>()(k.isCausal) << 6;
      h ^= std::hash<bool>()(k.is3D) << 7;
      return h;
    }
  };

  struct Entry {
    dg::compiled_partition cp;
    bool valid = false;
    // Why compilation failed (valid == false). Compilation is a pure function of the key, so a
    // failed entry is cached too and the caller falls back without recompiling.
    std::string failure;
  };

  std::unordered_map<Key, Entry, KeyHash> cache;
  std::mutex mtx;
  dnnl::engine eng{dnnl::engine::kind::cpu, 0};

  static FlashAttentionCache& instance() {
    static FlashAttentionCache inst;
    return inst;
  }
};

//////////////////////////////////////////////////////////////////////////
// Build and compile Flash Attention graph for 3D inputs
static FlashAttentionCache::Entry buildFlashAttention3D(
    int64_t batch, int64_t seqQ, int64_t seqKV, int64_t dim,
    dg::logical_tensor::data_type dtype, bool isCausal,
    dnnl::engine& eng) {
  FlashAttentionCache::Entry entry;

  size_t id = 0;

  // Shapes: [batch, seqQ/seqKV, dim] for Q,K,V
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

  // Build ops: BMM1 (Q @ K^T), Scale, Softmax, BMM2 (probs @ V)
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

  // Get partitions and compile
  auto partitions = g.get_partitions();
  // The compile below binds every graph input/output to one partition.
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
    // Recoverable: the caller falls back to FlashAttentionHelper. Setting the thread error
    // reference would fail a call whose fallback succeeds.
    entry.failure = e.what();
    entry.valid = false;
  } catch (...) {
    entry.failure = "unknown exception";
    entry.valid = false;
  }

  return entry;
}

//////////////////////////////////////////////////////////////////////////
// Build and compile Flash Attention graph for 4D inputs
static FlashAttentionCache::Entry buildFlashAttention4D(
    int64_t batch, int64_t seqQ, int64_t seqKV, int64_t numHeads, int64_t headDim,
    dg::logical_tensor::data_type dtype, bool isCausal,
    dnnl::engine& eng) {
  FlashAttentionCache::Entry entry;

  size_t id = 0;

  // For 4D, we reshape to [batch * numHeads, seq, headDim] internally
  int64_t batchHeads = batch * numHeads;
  std::vector<int64_t> q_shape = {batchHeads, seqQ, headDim};
  std::vector<int64_t> k_shape = {batchHeads, seqKV, headDim};
  std::vector<int64_t> v_shape = {batchHeads, seqKV, headDim};
  std::vector<int64_t> score_shape = {batchHeads, seqQ, seqKV};
  std::vector<int64_t> out_shape = {batchHeads, seqQ, headDim};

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

  auto partitions = g.get_partitions();
  // The compile below binds every graph input/output to one partition.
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
    // Recoverable: the caller falls back to FlashAttentionHelper. Setting the thread error
    // reference would fail a call whose fallback succeeds.
    entry.failure = e.what();
    entry.valid = false;
  } catch (...) {
    entry.failure = "unknown exception";
    entry.valid = false;
  }

  return entry;
}

//////////////////////////////////////////////////////////////////////////
// Get or create compiled Flash Attention partition
static FlashAttentionCache::Entry& getFlashAttention(
    int64_t batch, int64_t seqQ, int64_t seqKV, int64_t numHeads, int64_t headDim,
    int dtype, bool isCausal, bool is3D) {

  auto& cache = FlashAttentionCache::instance();
  FlashAttentionCache::Key key{batch, seqQ, seqKV, numHeads, headDim, dtype, isCausal, is3D};

  std::lock_guard<std::mutex> lock(cache.mtx);

  // Valid or failed, an entry is final for its key (element references stay valid across
  // insertions, so callers may use the returned entry after the lock is released).
  auto it = cache.cache.find(key);
  if (it != cache.cache.end()) {
    return it->second;
  }

  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  if (is3D) {
    cache.cache[key] = buildFlashAttention3D(batch, seqQ, seqKV, headDim, dt, isCausal, cache.eng);
  } else {
    cache.cache[key] = buildFlashAttention4D(batch, seqQ, seqKV, numHeads, headDim, dt, isCausal, cache.eng);
  }
  return cache.cache[key];
}

//////////////////////////////////////////////////////////////////////////
// Execute Flash Attention for 3D inputs. Returns false (nothing written) when the oneDNN graph is
// unavailable for this configuration.
//
// execute() binds tensors by logical_tensor ID, so the IDs below MUST be the ones the build
// assigned: query=0, key=1, value=2, scale=4, output=7 (3/5/6 are internal intermediates).
static bool executeFlashAttention3D(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                                     float scale, bool isCausal, LaunchContext* context) {
  const auto batch = query->sizeAt(0);
  const auto seqQ = query->sizeAt(1);
  const auto seqKV = key->sizeAt(1);
  const auto dim = query->sizeAt(2);

  int dtype = 0;
  if (query->dataType() == DataType::HALF) dtype = 1;
  else if (query->dataType() == DataType::BFLOAT16) dtype = 2;

  auto& entry = getFlashAttention(batch, seqQ, seqKV, 1, dim, dtype, isCausal, true);
  if (!entry.valid) {
    sd_debug("OneDNN flash attention 3D graph unavailable (%s); using FlashAttentionHelper\n", entry.failure.c_str());
    return false;
  }

  auto& cache = FlashAttentionCache::instance();
  dnnl::stream strm(cache.eng);

  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  std::vector<int64_t> q_shape = {batch, seqQ, dim};
  std::vector<int64_t> k_shape = {batch, seqKV, dim};
  std::vector<int64_t> v_shape = {batch, seqKV, dim};
  std::vector<int64_t> out_shape = {batch, seqQ, dim};

  std::vector<int64_t> q_strides = {query->strideAt(0), query->strideAt(1), query->strideAt(2)};
  std::vector<int64_t> k_strides = {key->strideAt(0), key->strideAt(1), key->strideAt(2)};
  std::vector<int64_t> v_strides = {value->strideAt(0), value->strideAt(1), value->strideAt(2)};
  std::vector<int64_t> out_strides = {output->strideAt(0), output->strideAt(1), output->strideAt(2)};

  auto query_lt = dg::logical_tensor(0, dt, q_shape, q_strides);
  auto key_lt = dg::logical_tensor(1, dt, k_shape, k_strides);
  auto value_lt = dg::logical_tensor(2, dt, v_shape, v_strides);
  auto scale_lt = dg::logical_tensor(4, dg::logical_tensor::data_type::f32, {1}, {1});
  auto output_lt = dg::logical_tensor(7, dt, out_shape, out_strides);

  dg::tensor t_query(query_lt, cache.eng, query->buffer());
  dg::tensor t_key(key_lt, cache.eng, key->buffer());
  dg::tensor t_scale(scale_lt, cache.eng, &scale);
  dg::tensor t_value(value_lt, cache.eng, value->buffer());
  dg::tensor t_output(output_lt, cache.eng, output->buffer());

  entry.cp.execute(strm, {t_query, t_key, t_scale, t_value}, {t_output});
  // CPU engine: the output is read by the caller as soon as this returns.
  strm.wait();
  return true;
}

//////////////////////////////////////////////////////////////////////////
// Execute Flash Attention for 4D inputs. Returns false (nothing written) when the oneDNN graph is
// unavailable for this configuration. Same build-assigned IDs as the 3D route.
static bool executeFlashAttention4D(NDArray* query, NDArray* key, NDArray* value, NDArray* output,
                                     float scale, bool isCausal, LaunchContext* context) {
  const auto batch = query->sizeAt(0);
  const auto seqQ = query->sizeAt(1);
  const auto numHeads = query->sizeAt(2);
  const auto headDim = query->sizeAt(3);
  const auto seqKV = key->sizeAt(1);
  const auto numKvHeads = key->sizeAt(2);

  // For GQA support, we need to handle numHeads != numKvHeads
  // For now, only support MHA (numHeads == numKvHeads)
  if (numHeads != numKvHeads) {
    THROW_EXCEPTION("OneDNN Flash Attention: GQA (numHeads != numKvHeads) not yet supported");
  }

  int dtype = 0;
  if (query->dataType() == DataType::HALF) dtype = 1;
  else if (query->dataType() == DataType::BFLOAT16) dtype = 2;

  auto& entry = getFlashAttention(batch, seqQ, seqKV, numHeads, headDim, dtype, isCausal, false);
  if (!entry.valid) {
    sd_debug("OneDNN flash attention 4D graph unavailable (%s); using FlashAttentionHelper\n", entry.failure.c_str());
    return false;
  }

  // Permute and reshape for OneDNN: [batch, seq, heads, dim] -> [batch*heads, seq, dim]
  std::vector<LongType> permOrder = {0, 2, 1, 3};
  auto qPerm = query->permute(permOrder, false, false);
  auto kPerm = key->permute(permOrder, false, false);
  auto vPerm = value->permute(permOrder, false, false);

  int64_t batchHeads = batch * numHeads;
  std::vector<LongType> reshapeShape = {batchHeads, seqQ, headDim};
  std::vector<LongType> kvReshapeShape = {batchHeads, seqKV, headDim};

  auto qReshaped = qPerm->reshape('c', reshapeShape);
  auto kReshaped = kPerm->reshape('c', kvReshapeShape);
  auto vReshaped = vPerm->reshape('c', kvReshapeShape);

  // Create output buffer
  NDArray outReshaped('c', reshapeShape, query->dataType(), context);

  auto& cache = FlashAttentionCache::instance();
  dnnl::stream strm(cache.eng);

  dg::logical_tensor::data_type dt = dg::logical_tensor::data_type::f32;
  if (dtype == 1) dt = dg::logical_tensor::data_type::f16;
  else if (dtype == 2) dt = dg::logical_tensor::data_type::bf16;

  std::vector<int64_t> q_shape = {batchHeads, seqQ, headDim};
  std::vector<int64_t> k_shape = {batchHeads, seqKV, headDim};
  std::vector<int64_t> v_shape = {batchHeads, seqKV, headDim};
  std::vector<int64_t> out_shape = {batchHeads, seqQ, headDim};

  std::vector<int64_t> q_strides = {qReshaped->strideAt(0), qReshaped->strideAt(1), qReshaped->strideAt(2)};
  std::vector<int64_t> k_strides = {kReshaped->strideAt(0), kReshaped->strideAt(1), kReshaped->strideAt(2)};
  std::vector<int64_t> v_strides = {vReshaped->strideAt(0), vReshaped->strideAt(1), vReshaped->strideAt(2)};
  std::vector<int64_t> out_strides = {outReshaped.strideAt(0), outReshaped.strideAt(1), outReshaped.strideAt(2)};

  auto query_lt = dg::logical_tensor(0, dt, q_shape, q_strides);
  auto key_lt = dg::logical_tensor(1, dt, k_shape, k_strides);
  auto value_lt = dg::logical_tensor(2, dt, v_shape, v_strides);
  auto scale_lt = dg::logical_tensor(4, dg::logical_tensor::data_type::f32, {1}, {1});
  auto output_lt = dg::logical_tensor(7, dt, out_shape, out_strides);

  dg::tensor t_query(query_lt, cache.eng, qReshaped->buffer());
  dg::tensor t_key(key_lt, cache.eng, kReshaped->buffer());
  dg::tensor t_scale(scale_lt, cache.eng, &scale);
  dg::tensor t_value(value_lt, cache.eng, vReshaped->buffer());
  dg::tensor t_output(output_lt, cache.eng, outReshaped.buffer());

  entry.cp.execute(strm, {t_query, t_key, t_scale, t_value}, {t_output});
  strm.wait();

  // Reshape and permute back: [batch*heads, seq, dim] -> [batch, heads, seq, dim] -> [batch, seq, heads, dim]
  std::vector<LongType> outPermShape = {batch, numHeads, seqQ, headDim};
  auto outPerm = outReshaped.reshape('c', outPermShape);
  std::vector<LongType> permBack = {0, 2, 1, 3};
  auto outFinal = outPerm->permute(permBack, false, false);
  output->assign(outFinal);

  // Cleanup
  delete qPerm;
  delete kPerm;
  delete vPerm;
  delete qReshaped;
  delete kReshaped;
  delete vReshaped;
  delete outPerm;
  delete outFinal;
  return true;
}

// Close the file-level backend-namespace wrap here: the op macros below open
// the backend inline namespace themselves (platform_boilerplate.h); nesting
// SD_NS inside SD_NS makes every unqualified SD_NS reference ambiguous. The
// utilities above stay backend-qualified and remain visible to the op bodies
// through inline-namespace lookup.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(flash_attention, ENGINE_ONEDNN) {
  auto query = INPUT_VARIABLE(0);
  auto key = INPUT_VARIABLE(1);
  auto value = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);

  auto rank = query->rankOf();
  REQUIRE_TRUE(rank == 3 || rank == 4, 0,
               "flash_attention: Input rank must be 3 or 4, got %i", rank);

  // The generic op's scale rule (FlashAttentionHelper): the T_ARG as a float config.scale when it
  // is > 0, else 1/sqrt(headDim) in double. A NaN or non-positive T_ARG takes the default.
  const float configScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 0.0f;
  const double scale = configScale > 0.0f
      ? static_cast<double>(configScale)
      : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(query->sizeAt(rank == 3 ? 2 : 3)));

  // Generic op contract: causal unless B_ARG(0) says otherwise. The graph has no causal mask, so
  // PLATFORM_CHECK admits only non-causal calls.
  auto isCausal = block.numB() > 0 ? B_ARG(0) : true;

  const bool done = rank == 3
      ? executeFlashAttention3D(query, key, value, output, static_cast<float>(scale), isCausal, block.launchContext())
      : executeFlashAttention4D(query, key, value, output, static_cast<float>(scale), isCausal, block.launchContext());
  if (!done) {
    // The generic op's own engine, with the generic op's configuration.
    FlashAttentionHelper::Config config;
    config.scale = configScale;
    config.isCausal = isCausal;
    config.numHeads = rank == 4 ? static_cast<int>(query->sizeAt(2)) : 1;
    config.numKvHeads = rank == 4 ? static_cast<int>(key->sizeAt(2)) : 1;
    FlashAttentionHelper::forward(query, key, value, output, config, nullptr, nullptr, nullptr, block.launchContext());
  }

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(flash_attention, ENGINE_ONEDNN) {
  auto query = INPUT_VARIABLE(0);
  auto key = INPUT_VARIABLE(1);
  auto value = INPUT_VARIABLE(2);

  const auto qType = query->dataType();
  // Runtime ISA detection: BF16 requires AVX512_CORE_BF16, HALF requires AVX512_CORE_AMX_FP16
  bool isSupportedType = (qType == DataType::FLOAT32);
  if (!isSupportedType && qType == DataType::BFLOAT16) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    isSupportedType = (isa >= dnnl_cpu_isa_avx512_core_bf16);
  }
  if (!isSupportedType && qType == DataType::HALF) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    isSupportedType = (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
  }
  const bool isSupportedRank = (query->rankOf() == 3 || query->rankOf() == 4);

  // For 4D, check if GQA is used (currently not supported)
  bool isGqa = false;
  if (query->rankOf() == 4 && key->rankOf() == 4) {
    isGqa = query->sizeAt(2) != key->sizeAt(2);
  }

  // The compiled graph is plain softmax(scale * Q K^T) V with no causal mask; the generic op is
  // causal unless B_ARG(0) is false.
  const bool isCausal = block.numB() > 0 ? B_ARG(0) : true;

  // One graph dtype binds Q, K, V and the output; K and V share one shape of the query's rank,
  // with the query's batch and feature/head dim.
  auto output = OUTPUT_VARIABLE(0);
  const bool typesMatch = key->dataType() == qType && value->dataType() == qType
                          && output != nullptr && output->dataType() == qType;
  bool layoutSupported = isSupportedRank && key->rankOf() == query->rankOf() && key->isSameShape(value)
                         && key->sizeAt(0) == query->sizeAt(0) && key->sizeAt(-1) == query->sizeAt(-1);
  if (layoutSupported && output != nullptr) layoutSupported = output->isSameShape(query);

  Requirements req("ONEDNN FLASH ATTENTION");
  req.expectFalse(makeInfoVariable(query->isEmpty(), IS_EMPTY_MSG_INPUT0), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(key->isEmpty(), IS_EMPTY_MSG_INPUT1), EXPECTED_FALSE) &&
      req.expectFalse(makeInfoVariable(value->isEmpty(), IS_EMPTY_MSG_INPUT2), EXPECTED_FALSE) &&
      req.expectTrue(makeInfoVariable(isSupportedType, TYPE_MSG_INPUT), "Must be FLOAT32, HALF, or BFLOAT16") &&
      req.expectTrue(makeInfoVariable(isSupportedRank, RANK_MSG_INPUT0), "Must be rank 3 or 4") &&
      req.expectFalse(makeInfoVariable(isGqa, "IS_GQA"), "GQA not supported in OneDNN path") &&
      req.expectFalse(makeInfoVariable(isCausal, "IS_CAUSAL"), "The oneDNN graph has no causal mask") &&
      req.expectTrue(makeInfoVariable(typesMatch, TYPE_MSG_INPUT), "Key, value and output must be in the query dtype") &&
      req.expectTrue(makeInfoVariable(layoutSupported, "QKV_LAYOUT"),
                     "K/V must share one shape of the query rank, batch and head dim; output must match the query");

  req.logTheSuccess();
  return req;
}

// No flash_attention_bp helper: oneDNN Graph has no fused SDPA backward, and a registration that
// can never be admitted only adds a dispatch probe in front of the generic backward.

}  // namespace platforms
}  // namespace ops
}  // namespace sd
