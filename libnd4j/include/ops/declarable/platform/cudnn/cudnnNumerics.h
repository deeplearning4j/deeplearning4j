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

#ifndef SD_CUDNNNUMERICS_H
#define SD_CUDNNNUMERICS_H

#include <cudnn.h>
#include <system/BackendNamespace.h>
#include <system/common.h>

#include <cstdint>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// cuDNN's ONE numerics policy (ADR-0184 decision 5: a translation sets every numeric knob its vendor exposes). Every
// cuDNN descriptor this tree builds takes its math type from cudnnStrictMathType(), every legacy convolution algorithm
// candidate is admitted by cudnnConvAlgoAcceptable(), and every backend-API engine config is admitted by
// cudnnEngineConfigNumericsAcceptable(). A cuDNN call that sets a math type, or admits an algorithm or an engine, any
// other way is a defect (OneDnnVendorNumericsSourceTest enforces it).
//
// The knobs cuDNN 9.10 exposes, and the value this policy gives each (cudnn_graph.h, cudnn_ops.h, cudnn_cnn.h):
//   accumulator width  cudnnComputeType(storage) (cudnnUtils.cu) on every convolution, RNN, reduction, op-tensor,
//                      resample and matmul descriptor: FLOAT for HALF / BFLOAT16 / FLOAT data, DOUBLE for DOUBLE data.
//   math type          cudnnStrictMathType() below.
//   determinism        a legacy algorithm candidate is used only with perf.determinism == CUDNN_DETERMINISTIC; a
//                      backend engine only without CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC.
//   down-conversion    a backend engine carrying CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS (it narrows a wider operand
//                      before the multiply: FLOAT -> TF32 / FP16 / BF16) or CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_
//                      REDUCTION (it accumulates narrower than the compute type) is never used.
// Left to cuDNN on purpose: tensor-core engines whose only note is CUDNN_NUMERICAL_NOTE_TENSOR_CORE (HALF / BFLOAT16
// operands with a FLOAT accumulator, the ruling's "tensor cores with >= FP32 accumulator"), and the transform engines
// (FFT, Winograd), which change the algorithm but not the accumulator width or the run-to-run result.
//
// No user opt-in to TF32 is wired to cuDNN in this tree; opting in means returning another math type here AND keying
// every cuDNN artifact cache on it (the artifact caches are keyed on the call fingerprint, not on a process flag).
//
// Residual, by design of the legacy API: cudnnFind*Algorithm benchmarks, so WHICH deterministic algorithm wins can
// differ between processes (each choice is cached per process and per descriptor set, cudnnUtils.cu), and two
// deterministic algorithms need not round alike. Within a process every repeated call is bit-identical.

// The math type of every cuDNN convolution and RNN descriptor. CUDNN_FMA_MATH (cuDNN 8+) restricts the kernels to FMA
// math, so no algorithm down-converts a FLOAT operand to TF32 / FP16 tensor-core inputs. CUDNN_DEFAULT_MATH is not that
// choice on Ampere and later (it permits TF32), and CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION permits an explicit
// FLOAT -> FP16 conversion; neither is used. A cuDNN 7 build has no FMA enumerator and takes CUDNN_DEFAULT_MATH, which
// there runs no tensor-core math without CUDNN_TENSOR_OP_MATH.
SD_INLINE cudnnMathType_t cudnnStrictMathType() {
#if CUDNN_VERSION >= 8000
  return CUDNN_FMA_MATH;
#else
  return CUDNN_DEFAULT_MATH;
#endif
}

// True when a legacy-API algorithm candidate (cudnnConvolution{Fwd,BwdData,BwdFilter}AlgoPerf_t, from Find or from
// Get_v7) may serve a descriptor whose math type is `mathType`: the candidate ran, runs with that math type (never
// switching the call to tensor-op / TF32 math), and is deterministic (the same bits on every run: a backward algorithm
// that accumulates through atomics reports CUDNN_NON_DETERMINISTIC).
template <typename Perf>
SD_INLINE bool cudnnConvAlgoAcceptable(const Perf& perf, cudnnMathType_t mathType) {
  return perf.status == CUDNN_STATUS_SUCCESS && perf.mathType == mathType && perf.determinism == CUDNN_DETERMINISTIC;
}

// True when a backend engine carrying `note` may be used (the policy's down-conversion and determinism rows above).
SD_INLINE bool cudnnNumericalNoteAcceptable(cudnnBackendNumericalNote_t note) {
  switch (note) {
    case CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC:
    case CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS:
    case CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION:
      return false;
    default:
      return true;
  }
}

// True when the engine behind the backend ENGINECFG descriptor `engineConfig` reports only numerical notes the policy
// accepts. Non-throwing, no execution, no stream operation: it reads descriptor attributes only (the engine
// descriptor ENGINECFG_ENGINE returns, then the engine's ENGINE_NUMERICAL_NOTE array), so a capability() probe may call
// it. Fails closed: an engine whose notes cannot be read is not accepted.
SD_INLINE bool cudnnEngineConfigNumericsAcceptable(cudnnBackendDescriptor_t engineConfig) {
  cudnnBackendDescriptor_t engine = nullptr;
  if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine) != CUDNN_STATUS_SUCCESS) return false;
  bool acceptable = false;
  int64_t engineCount = 0;
  int64_t noteCount = 0;
  cudnnBackendNumericalNote_t notes[CUDNN_NUMERICAL_NOTE_TYPE_COUNT];
  if (cudnnBackendGetAttribute(engineConfig, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &engineCount, &engine) == CUDNN_STATUS_SUCCESS &&
      engineCount == 1 &&
      cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE,
                               CUDNN_NUMERICAL_NOTE_TYPE_COUNT, &noteCount, notes) == CUDNN_STATUS_SUCCESS) {
    acceptable = true;
    for (int64_t i = 0; i < noteCount && i < CUDNN_NUMERICAL_NOTE_TYPE_COUNT && acceptable; ++i)
      acceptable = cudnnNumericalNoteAcceptable(notes[i]);
  }
  cudnnBackendDestroyDescriptor(engine);
  return acceptable;
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNNNUMERICS_H
