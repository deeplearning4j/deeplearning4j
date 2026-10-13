/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

// Created by Abdelrauf 2020

#ifndef DEV_TESTSARMCOMPUTEUTILS_H
#define DEV_TESTSARMCOMPUTEUTILS_H

#include <arm_compute/core/Helpers.h>
#include <arm_compute/core/ITensor.h>
#include <arm_compute/core/Strides.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/core/Types.h>
#include <arm_compute/core/Validate.h>
#include <arm_compute/core/Window.h>
#include <arm_compute/runtime/NEON/NEFunctions.h>
#include <arm_compute/runtime/Tensor.h>
#include <arm_compute/runtime/TensorAllocator.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "ArmComputeVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyArmVersion(
    sd::ops::platforms::HelperNames::ARM_COMPUTE,
    sd::ops::platforms::armcompute::ArmComputeVersionProvider::getInfo);

#include <iostream>

using namespace samediff;

#if 0
#define internal_printf(FORMAT, ...) sd_printf(FORMAT, __VA_ARGS__)
#define internal_print_arm_array(a, b) print_tensor(a, b)
#define internal_print_nd_array(a, b) ((a).printIndexedBuffer(b))
#define internal_print_nd_shape(a, b) ((a).printShapeInfo(b))
#else
#define internal_printf(FORMAT, ...)
#define internal_print_arm_array(a, b)
#define internal_print_nd_array(a, b)
#define internal_print_nd_shape(a, b)
#endif

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

using Arm_DataType = arm_compute::DataType;
using Arm_Tensor = arm_compute::Tensor;
using Arm_ITensor = arm_compute::ITensor;
using Arm_TensorInfo = arm_compute::TensorInfo;
using Arm_TensorShape = arm_compute::TensorShape;
using Arm_Strides = arm_compute::Strides;
using Arm_WeightsInfo = arm_compute::WeightsInfo;
using Arm_PermutationVector = arm_compute::PermutationVector;
using Arm_DataLayout = arm_compute::DataLayout;

// Minimum element count at which a typed legacy transform helper (Exp, Log, GELU, Swish) may preempt the native
// transform. A legacy helper replaces native whenever its CHECK passes, so it must be faster, not just exact. Per
// call the ACL route pays ArmFunction::configure + import_memory (kernel configuration, tensor-info setup and the
// scheduler fork/join, tens of microseconds) and the legacyedges::fixupEdges pass (one more parallel read of x).
// Native runs the same transform on the same thread count (parallel_do, max(1, min(n / 1024, maxMasterThreads)))
// with scalar libm, so per element ACL saves only the libm-vs-NEON difference divided by the thread count (a few
// tenths of a nanosecond per element on an 8-core part). Fixed cost / saving puts break-even near 1e5 elements;
// 1 << 17 keeps every admitted call on the winning side. Memory-bound one-pass ops (Abs, Neg, Floor, Rint,
// Reciprocal, Sqrt, RSqrt) and the multi-pass ACL compositions (Expm1, Log1p, LogSigmoid, selu) never win and have
// no helper. The elu and softplus custom-op helpers pay the same configure/import plus fixupEdges pass (their naive
// exp(x) - 1 / log(1 + exp(x)) forms are recomputed natively where they cancel against the true expm1/log1p of the
// native functors), so they use the same threshold. PlatformLegacyHelperPerfTests measures every remaining legacy
// helper against native on an ARM build.
static constexpr sd::LongType kArmLegacyTranscendentalMinLength = sd::LongType{1} << 17;

// Op macros open SD_NS themselves (platform_boilerplate.h) — the DECLARE list
// must sit outside the file-level wrap or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

/**
 * Here we actually declare our platform helpers
 */
DECLARE_PLATFORM(maxpool2d, ENGINE_ARM);

DECLARE_PLATFORM(avgpool2d, ENGINE_ARM);

DECLARE_PLATFORM(conv2d, ENGINE_ARM);

DECLARE_PLATFORM(deconv2d, ENGINE_ARM);

// Depthwise convolution
DECLARE_PLATFORM(depthwise_conv2d, ENGINE_ARM);

// Activation functions
DECLARE_PLATFORM(relu, ENGINE_ARM);
DECLARE_PLATFORM(sigmoid, ENGINE_ARM);
DECLARE_PLATFORM(tanh, ENGINE_ARM);
DECLARE_PLATFORM(softmax, ENGINE_ARM);
DECLARE_PLATFORM(elu, ENGINE_ARM);
DECLARE_PLATFORM(lrelu, ENGINE_ARM);
DECLARE_PLATFORM(relu6, ENGINE_ARM);
DECLARE_PLATFORM(softplus, ENGINE_ARM);
DECLARE_PLATFORM(hardsigmoid, ENGINE_ARM);
DECLARE_PLATFORM(prelu, ENGINE_ARM);
DECLARE_PLATFORM(log_softmax, ENGINE_ARM);

// Normalization
DECLARE_PLATFORM(batchnorm, ENGINE_ARM);
DECLARE_PLATFORM(lrn, ENGINE_ARM);

// Fully connected / Linear
DECLARE_PLATFORM(xw_plus_b, ENGINE_ARM);

// Matrix operations
DECLARE_PLATFORM(matmul, ENGINE_ARM);

// Concatenation
DECLARE_PLATFORM(concat, ENGINE_ARM);

// Reduce operations
DECLARE_PLATFORM(reduce_mean, ENGINE_ARM);
DECLARE_PLATFORM(reduce_sum, ENGINE_ARM);

// Transpose/Permute
DECLARE_PLATFORM(transpose, ENGINE_ARM);

// Elementwise operations
DECLARE_PLATFORM(add, ENGINE_ARM);
DECLARE_PLATFORM(subtract, ENGINE_ARM);
DECLARE_PLATFORM(multiply, ENGINE_ARM);
DECLARE_PLATFORM(divide, ENGINE_ARM);
DECLARE_PLATFORM(maximum, ENGINE_ARM);
DECLARE_PLATFORM(minimum, ENGINE_ARM);

// Typed legacy transforms: compute-bound NEON kernels with a native edge fix-up (legacy_transform_edges.h), admitted
// only from kArmLegacyTranscendentalMinLength elements. No legacy helper exists for Abs, Neg, Sqrt, RSqrt, Floor,
// Rint or Reciprocal (one memory-bound pass that the native loop already runs at bandwidth, so the per-call ACL setup
// can only lose) or for Expm1, Log1p and LogSigmoid (two ACL passes plus the fix-up pass against one native pass).
DECLARE_PLATFORM_TRANSFORM_STRICT(Exp, ENGINE_ARM);
DECLARE_PLATFORM_TRANSFORM_STRICT(Log, ENGINE_ARM);
DECLARE_PLATFORM_TRANSFORM_STRICT(Swish, ENGINE_ARM);
DECLARE_PLATFORM_TRANSFORM_STRICT(GELU, ENGINE_ARM);

// Argmax/Argmin
DECLARE_PLATFORM(argmax, ENGINE_ARM);
DECLARE_PLATFORM(argmin, ENGINE_ARM);

// Pad
DECLARE_PLATFORM(pad, ENGINE_ARM);

// Split
DECLARE_PLATFORM(split, ENGINE_ARM);

// Tile
DECLARE_PLATFORM(tile, ENGINE_ARM);

// Gather
DECLARE_PLATFORM(gather, ENGINE_ARM);

// Squeeze/Reshape
DECLARE_PLATFORM(squeeze, ENGINE_ARM);

// Stack
DECLARE_PLATFORM(stack, ENGINE_ARM);

// Reverse
DECLARE_PLATFORM(reverse, ENGINE_ARM);

// Additional reduction operations
DECLARE_PLATFORM(reduce_max, ENGINE_ARM);
DECLARE_PLATFORM(reduce_min, ENGINE_ARM);
DECLARE_PLATFORM(reduce_prod, ENGINE_ARM);

// Power operations
// Binary declarable Pow; lowercase pow is the unrelated legacy scalar op.
DECLARE_PLATFORM(Pow, ENGINE_ARM);
DECLARE_PLATFORM(square, ENGINE_ARM);

// Comparison operations
DECLARE_PLATFORM(greater, ENGINE_ARM);
DECLARE_PLATFORM(less, ENGINE_ARM);
DECLARE_PLATFORM(equals, ENGINE_ARM);
DECLARE_PLATFORM(greater_equal, ENGINE_ARM);
DECLARE_PLATFORM(less_equal, ENGINE_ARM);
DECLARE_PLATFORM(not_equals, ENGINE_ARM);

// Shape operations
DECLARE_PLATFORM(reshape, ENGINE_ARM);
DECLARE_PLATFORM(flatten, ENGINE_ARM);
DECLARE_PLATFORM(slice, ENGINE_ARM);
DECLARE_PLATFORM(expand_dims, ENGINE_ARM);

// Clip operation
DECLARE_PLATFORM(clipbyvalue, ENGINE_ARM);

// Trigonometric operations: no Sin / Cosine helper. ACL's SIN (NESinLayer) is a degree-9 Taylor
// polynomial after a float-pi range reduction: ~3.6e-6 relative error near pi/2, unbounded relative
// error next to every multiple of pi, and sin(+0) = -0; ACL has no COS (the former helper computed
// sin(x + pi/2), adding the rounding of the shift: 3.6e-6 relative error already at x = 0). The
// trusted domain is |x| < 1.2 for Sin and empty in practice for Cosine, so a native fix-up would
// recompute most elements of typical inputs and run slower than the native transform alone.
//
// Other legacy transforms without an ARM helper (a usable helper always preempts the native op, so
// it must be exact AND faster):
//   Ceiling (SAME): ACL has no ceil. The former body was ceil(x) = -floor(-x) as NENeg -> NEFloor
//     -> NENeg, plus the Floor edge fix-up pass: four full passes over a memory-bound op the
//     native transform does in one (sd_ceil -> ceilf, a single vectorized frintp).
//   Sign (SAME), Mish (STRICT): ACL has neither kernel; the former bodies were host scalar loops
//     identical to the native functor, i.e. no vendor kernel to restore.
// The former leaky_relu/mean/dense/gemm bodies are the lrelu (LEAKY_RELU, alpha T_ARG(0) else
// 0.01), reduce_mean (NEReduceMean, axes + keepDims), xw_plus_b (NEFullyConnectedLayer, bT honored)
// and matmul (NEGEMM, transposes/beta rejected) helpers below; a second registration would collide
// on the same descriptor hash. gemm is DECLARE_SYN(gemm, matmul), linear is
// DECLARE_SYN(linear, identity) (one input -- an FC body would read a missing weight), dequantize
// is DECLARE_SYN(dequantize, ggml_dequantize) (GGML block decode, not per-tensor affine uint8).
// No declarable op exists under any spelling of deconv1d, maxpool1d/avgpool1d, quantize, scaleadd,
// shuffle (random_shuffle is a row permutation), hard_swish or instance_norm (group_norm has no
// affine and computes a two-pass variance; NEInstanceNormalizationLayer is one-pass).

// Normalization
DECLARE_PLATFORM(l2_normalize, ENGINE_ARM);

// copy is a native alias of assign; helpers register the canonical descriptor.
DECLARE_PLATFORM(assign, ENGINE_ARM);

// Modern activations
DECLARE_PLATFORM(silu, ENGINE_ARM);

// Resize/Scale
DECLARE_PLATFORM(resize_bilinear, ENGINE_ARM);
DECLARE_PLATFORM(resize_nearest_neighbor, ENGINE_ARM);
DECLARE_PLATFORM(crop_and_resize, ENGINE_ARM);

// Logical operations
DECLARE_PLATFORM(boolean_and, ENGINE_ARM);
DECLARE_PLATFORM(boolean_or, ENGINE_ARM);
DECLARE_PLATFORM(boolean_not, ENGINE_ARM);

// Depth/Space operations
DECLARE_PLATFORM(depth_to_space, ENGINE_ARM);
DECLARE_PLATFORM(space_to_depth, ENGINE_ARM);
DECLARE_PLATFORM(batch_to_space, ENGINE_ARM);
DECLARE_PLATFORM(space_to_batch, ENGINE_ARM);

// Shape operations
DECLARE_PLATFORM(unstack, ENGINE_ARM);
DECLARE_PLATFORM(strided_slice, ENGINE_ARM);

// Utility operations
DECLARE_PLATFORM(fill, ENGINE_ARM);

// Statistical operations
DECLARE_PLATFORM(moments, ENGINE_ARM);
// No top_k helper: ARM Compute Library has no top-k-values kernel (NETopKV is the in_top_k
// predicate), so top_k always runs the generic helper with the shared topKRanksBefore contract.

// Layer normalization
DECLARE_PLATFORM(layer_norm, ENGINE_ARM);

// More activations
// No selu helper: native is L * (A * sd_expm1(x)) with the true expm1. ACL has no SELU; the former
// body was ELU(A) into a temporary, a host loop filling a full-size scale tensor and
// NEPixelWiseMultiplication -- three passes plus a scale buffer against one native pass -- and its
// naive exp(x) - 1 cancels near 0 (1.9e-6 relative at x = -1/16), so matching native would add a
// fourth (fix-up) pass. It could neither match nor beat native and was removed.
DECLARE_PLATFORM(thresholdedrelu, ENGINE_ARM);

// Data operations
DECLARE_PLATFORM(onehot, ENGINE_ARM);
DECLARE_PLATFORM(select, ENGINE_ARM);
DECLARE_PLATFORM(broadcast_to, ENGINE_ARM);
DECLARE_PLATFORM(embedding_lookup, ENGINE_ARM);

// Identity/Copy operations
DECLARE_PLATFORM(identity, ENGINE_ARM);

// 1D Convolution
DECLARE_PLATFORM(conv1d, ENGINE_ARM);

// Additional activations
DECLARE_PLATFORM(hardtanh, ENGINE_ARM);

// Cumulative operations
DECLARE_PLATFORM(cumsum, ENGINE_ARM);
DECLARE_PLATFORM(cumprod, ENGINE_ARM);

// GatherNd
DECLARE_PLATFORM(gather_nd, ENGINE_ARM);

// Bias add
DECLARE_PLATFORM(biasadd, ENGINE_ARM);

// Scatter operations
DECLARE_PLATFORM(scatter_upd, ENGINE_ARM);
DECLARE_PLATFORM(scatter_add, ENGINE_ARM);
DECLARE_PLATFORM(scatter_mul, ENGINE_ARM);
DECLARE_PLATFORM(scatter_sub, ENGINE_ARM);

// Linear algebra
DECLARE_PLATFORM(standardize, ENGINE_ARM);

// Image operations
DECLARE_PLATFORM(reverse_sequence, ENGINE_ARM);
DECLARE_PLATFORM(mirror_pad, ENGINE_ARM);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// utils
Arm_DataType getArmType(const sd::DataType& dType);

Arm_TensorInfo getArmTensorInfo(int rank, sd::LongType* bases, sd::DataType ndArrayType,
                                Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

Arm_TensorInfo getArmTensorInfo(NDArray& arr, Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

Arm_Tensor getArmTensor(NDArray& arr, Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

void copyFromTensor(const Arm_Tensor& inTensor, NDArray& output);
void copyToTensor(NDArray& input, Arm_Tensor& outTensor);
void print_tensor(Arm_ITensor& tensor, const char* msg);
bool isArmcomputeFriendly(NDArray& arr);

template <typename F>
class ArmFunction {
 public:
  template <typename... Args>
  void configure(NDArray* input, NDArray* output, Arm_DataLayout layout, Args&&... args) {
    bool inputHasPaddedBuffer = input->hasPaddedBuffer();
    bool outputHasPaddedBuffer = output->hasPaddedBuffer();
    if (inputHasPaddedBuffer) {
      in = getArmTensor(*input, layout);
      internal_printf("input is a padded buffer %d\n", 0);
    } else {
      auto inInfo = getArmTensorInfo(*input, layout);
      in.allocator()->init(inInfo);
    }
    if (outputHasPaddedBuffer) {
      out = getArmTensor(*output, layout);
      internal_printf("output is a padded buffer %d\n", 0);
    } else {
      auto outInfo = getArmTensorInfo(*output, layout);
      out.allocator()->init(outInfo);
    }
    armFunction.configure(&in, &out, std::forward<Args>(args)...);
    if (!inputHasPaddedBuffer) {
      if (in.info()->has_padding()) {
        // allocate and copy
        in.allocator()->allocate();
        inputNd = input;
      } else {
        // import only for ews()==1
        in.allocator()->import_memory(input->buffer());
        internal_printf("input import %d\n", 0);
      }
    }
    if (!outputHasPaddedBuffer) {
      if (out.info()->has_padding()) {
        // store pointer to our array to copy after run
        out.allocator()->allocate();
        outNd = output;
      } else {
        // import only for ews()==1
        out.allocator()->import_memory(output->buffer());
      }
    }
  }
  void run() {
    if (inputNd) {
      // copy
      copyToTensor(*inputNd, in);
    }
    armFunction.run();
    if (outNd) {
      copyFromTensor(out, *outNd);
      internal_printf("output copy %d\n", 0);
      internal_print_arm_array(out, "out");
    }
  }

 private:
  Arm_Tensor in;
  Arm_Tensor out;
  NDArray* inputNd = nullptr;
  NDArray* outNd = nullptr;
  F armFunction{};
};

template <typename F>
class ArmFunctionWeighted {
 public:
  template <typename... Args>
  void configure(NDArray* input, NDArray* weights, NDArray* biases, NDArray* output, Arm_DataLayout layout,
                 arm_compute::PermutationVector permuteVector, Args&&... args) {
    bool inputHasPaddedBuffer = input->hasPaddedBuffer();
    bool weightsHasPaddedBuffer = weights->hasPaddedBuffer();
    bool outputHasPaddedBuffer = output->hasPaddedBuffer();
    bool biasesHasPaddedBuffer = false;
    if (inputHasPaddedBuffer) {
      in = getArmTensor(*input, layout);
    } else {
      in.allocator()->init(getArmTensorInfo(*input, layout));
    }
    if (weightsHasPaddedBuffer) {
      w = getArmTensor(*weights, layout);
    } else {
      w.allocator()->init(getArmTensorInfo(*weights, layout));
    }
    if (outputHasPaddedBuffer) {
      out = getArmTensor(*output, layout);
    } else {
      out.allocator()->init(getArmTensorInfo(*output, layout));
    }
    Arm_Tensor* bias_ptr = nullptr;
    if (biases) {
      biasesHasPaddedBuffer = biases->hasPaddedBuffer();
      if (biasesHasPaddedBuffer) {
        b = getArmTensor(*biases, layout);
      } else {
        b.allocator()->init(getArmTensorInfo(*biases, layout));
      }
      bias_ptr = &b;
    }
    if (permuteVector.num_dimensions() == 0) {
      armFunction.configure(&in, &w, bias_ptr, &out, std::forward<Args>(args)...);
    } else {
      // configure with permute kernel
      Arm_TensorShape shape;
      int rank = permuteVector.num_dimensions();
      shape.set_num_dimensions(rank);
      auto wInfoPtr = w.info();
      for (int i = 0; i < rank; i++) {
        shape[i] = wInfoPtr->dimension(permuteVector[i]);
      }
      for (int i = rank; i < arm_compute::MAX_DIMS; i++) {
        shape[i] = 1;
      }
      Arm_TensorInfo wPermInfo(shape, 1, wInfoPtr->data_type(), layout);
      wPerm.allocator()->init(wPermInfo);
      permuter.configure(&w, &wPerm, permuteVector);
      armFunction.configure(&in, &wPerm, bias_ptr, &out, std::forward<Args>(args)...);
      wPerm.allocator()->allocate();
      runPerm = true;
    }
    // import buffer
    if (!inputHasPaddedBuffer) {
      if (in.info()->has_padding()) {
        // allocate and copy
        in.allocator()->allocate();
        inputNd = input;
      } else {
        // import buffer
        in.allocator()->import_memory(input->buffer());
      }
    }
    if (!weightsHasPaddedBuffer) {
      if (w.info()->has_padding()) {
        // store pointer to our array to copy after run
        w.allocator()->allocate();
        wNd = weights;
      } else {
        // import
        w.allocator()->import_memory(weights->buffer());
      }
    }
    if (biases && !biasesHasPaddedBuffer) {
      if (b.info()->has_padding()) {
        // store pointer to our array to copy after run
        b.allocator()->allocate();
        bNd = biases;
      } else {
        // import
        b.allocator()->import_memory(biases->buffer());
      }
    }
    if (!outputHasPaddedBuffer) {
      if (out.info()->has_padding()) {
        // store pointer to our array to copy after run
        out.allocator()->allocate();
        outNd = output;
      } else {
        // import
        out.allocator()->import_memory(output->buffer());
      }
    }
  }
  void run() {
    if (inputNd) {
      // copy
      copyToTensor(*inputNd, in);
    }
    if (bNd) {
      // copy
      copyToTensor(*bNd, b);
    }
    if (wNd) {
      // copy
      copyToTensor(*wNd, w);
    }
    if (runPerm) {
      permuter.run();
    }
    armFunction.run();
    if (outNd) {
      copyFromTensor(out, *outNd);
    }
  }

 private:
  bool runPerm = false;
  Arm_Tensor in;
  Arm_Tensor b;
  Arm_Tensor w;
  Arm_Tensor wPerm;
  Arm_Tensor out;
  NDArray* inputNd = nullptr;
  NDArray* wNd = nullptr;
  NDArray* bNd = nullptr;
  NDArray* outNd = nullptr;
  arm_compute::NEPermute permuter;
  F armFunction{};
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // DEV_TESTSARMCOMPUTEUTILS_H
