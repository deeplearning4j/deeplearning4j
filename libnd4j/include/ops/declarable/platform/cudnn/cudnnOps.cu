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
// ADR-0159: the cuDNN composed delegation backend (DelegationBackend.h,
// Section 3a). This file carries ONLY the device profile and the flat
// DelegatedOp list -- no hand-written PLATFORM_IMPL/PLATFORM_CHECK. Vendor-call
// bodies live in cudnnPrimitives.h/.cu and the per-family primitive files
// (lstmLayer.cu/gru.cu/static_dynamic_rnn.cu DENSE_RECURRENCE,
// lrn.cu NORM/1 LOCAL_RESPONSE_BP, spatial_transformer.cu SPATIAL_TRANSFORM).
// No hand helper is left in this directory. identity (a pure copy) and sconv2d
// (a depthwise stage followed by a pointwise conv2d stage: two cuDNN ops, not
// one) have none either.
//
// Regions covered here: ELEMENTWISE/1 (relu/sigmoid/tanh/silu forward),
// ELEMENTWISE_BINARY/1 BINARY_OP (add/subtract/multiply/biasadd) and
// ACTIVATION_GRADIENT (elu_bp -- replaces the deleted hand-written
// PLATFORM_IMPL/PLATFORM_CHECK(elu_bp, ENGINE_CUDA)), REDUCE/1 (reduce_sum/
// mean/prod/max/min/norm1/norm2/norm_max), NORM/1 (batchnorm forward,
// softmax_bp), POOL/1 (max/avg pooling 2d/3d, forward and backward),
// CONVOLUTION/1 forward and backward (conv2d/conv3dnew/depthwise_conv2d/
// depthwise_conv3dnew and their _bp counterparts, through the SAME
// CudnnConvolutionPrimitive -- depthwise differs only in its grouped
// denseWeights binding, see cudnnDepthwiseConvolutionRows() below), CONTRACT/1
// (plain matmul, through cudnn_graph.h's backend descriptor graph API --
// CudnnMatmulPrimitive, cudnnPrimitives.h/.cu -- the one row family here
// that is not built on the legacy per-call cudnnXDescriptor family).
//
// NOT covered: cuDNN batchnorm_bp (no helper exists today -- see
// CudnnNormPrimitive's own comment).
//
// Convolution with a bias operand (conv2d / conv3dnew forward, every CudnnFamily::CONVOLUTION storage type: HALF,
// BFLOAT16, FLOAT32, DOUBLE) is ONE cudnnConvolutionBiasActivationForward with CUDNN_ACTIVATION_IDENTITY (alpha1 = 1,
// alpha2 = 0, z = y): the "cudnn_conv2d_bias" / "cudnn_conv3d_bias" rows of cudnnConvolutionRows(). IDENTITY is legal
// only with IMPLICIT_PRECOMP_GEMM, which CudnnConvolutionPrimitive pins and probes. The other biased forms run natively:
//   - depthwise / grouped convolution: oneDNN's NVIDIA backend declines the fused call there ("cuDNN has a
//     correctness issue for fusion of group conv"), so no depthwise bias row exists.
//   - deconvolution: cudnnConvolutionBackwardData has no bias operand, so conv-transpose plus bias is
//     cudnnAddTensor, a second vendor call for one op (ADR-0184: a row is one vendor op), and cuDNN has no fused
//     deconvolution call.
// A biased depthwise / deconvolution call therefore resolves no row at all (a mapping binds every operand exactly
// once, so the bias-free rows never match it): the catalog's registration gate (DerivedDelegationHelper.cpp
// checkRegistrationSamples) probes every convolution row's optional-bias variant, and reports exactly those rows as
// DELEGATION_ROW_SAMPLE_DECLINED until the gate's owner decides how a vendor with no single op for the optional
// operand is to be recorded.
//
// ctc_loss and ctc_loss_grad are not listed either: cudnnCTCLoss_v8 applies a softmax to its input
// (CUDNN_LOSS_NORMALIZATION_SOFTMAX) where the op uses its logits as log-probabilities, and the only road to the
// op's result was a native kernel editing the vendor's loss and gradient after the call. A vendor result is never
// edited by native code (ADR-0184), so cuDNN lists no CTC op and the native op runs.
//

#include "cudnnDenseRecurrencePrimitives.h"
#include "cudnnLrnPrimitives.h"
#include "cudnnPrimitives.h"
#include "cudnnSpatialTransformPrimitives.h"

#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RowDispatch.h>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
namespace {

CudnnActivationPrimitive& cudnnActivationPrimitive() {
  static CudnnActivationPrimitive primitive;
  return primitive;
}
CudnnActivationGradientPrimitive& cudnnActivationGradientPrimitive() {
  static CudnnActivationGradientPrimitive primitive;
  return primitive;
}
CudnnOpTensorPrimitive& cudnnOpTensorPrimitive() {
  static CudnnOpTensorPrimitive primitive;
  return primitive;
}
CudnnReducePrimitive& cudnnReducePrimitive() {
  static CudnnReducePrimitive primitive;
  return primitive;
}
CudnnIndexReducePrimitive& cudnnIndexReducePrimitive() {
  static CudnnIndexReducePrimitive primitive;
  return primitive;
}
CudnnNormPrimitive& cudnnNormPrimitive() {
  static CudnnNormPrimitive primitive;
  return primitive;
}
CudnnLrnPrimitive& cudnnLrnPrimitive() {
  static CudnnLrnPrimitive primitive;
  return primitive;
}
CudnnPoolingPrimitive& cudnnPoolingPrimitive() {
  static CudnnPoolingPrimitive primitive;
  return primitive;
}
CudnnConvolutionPrimitive& cudnnConvolutionPrimitive() {
  static CudnnConvolutionPrimitive primitive;
  return primitive;
}
CudnnMatmulPrimitive& cudnnMatmulPrimitive() {
  static CudnnMatmulPrimitive primitive;
  return primitive;
}

// ELEMENTWISE/1: relu and a zero-floor clamp (CUDNN_ACTIVATION_CLIPPED_RELU) plus sigmoid/tanh/silu/swish
// (approximate-transcendental, a report fact), one row per CudnnFamily::ACTIVATION storage type.
std::vector<kernelspec::DelegatedOp> cudnnElementwiseRows() {
  using kernelspec::delegate;
  using kernelspec::elementwiseRegionMapping;
  using kernelspec::EpilogueActivation;
  auto& primitive = cudnnActivationPrimitive();
  struct Activation {
    const char* entry;
    EpilogueActivation activation;
    bool approximateTranscendental;
  };
  const std::vector<Activation> activations = {
      {"cudnn_activation_relu", EpilogueActivation::RELU, false},
      // CUDNN_ACTIVATION_CLIPPED_RELU: min(max(x, 0), coef), the vendor's lower bound hardwired at 0
      // (CudnnActivationPrimitive::capability checks offered.clampLow == 0).
      {"cudnn_activation_clipped_relu", EpilogueActivation::CLAMP, false},
      {"cudnn_activation_sigmoid", EpilogueActivation::SIGMOID, true},
      {"cudnn_activation_tanh", EpilogueActivation::TANH, true},
#if CUDNN_VERSION >= 8000
      // silu(x) = x * sigmoid(x) via CUDNN_ACTIVATION_SWISH (beta=1).
      {"cudnn_activation_silu", EpilogueActivation::SILU, true},
      // swish(beta, x) = x * sigmoid(beta * x), generic runtime beta (ADR-0159 G18 part 3):
      // the central, parameterized EpilogueActivation::SWISH, reaching the SAME
      // activationSwishCUDNN as SILU above (SILU is this at a fixed beta=1.0) with beta read from
      // offered.activationAlpha.
      {"cudnn_activation_swish", EpilogueActivation::SWISH, true},
#endif
  };
  std::vector<kernelspec::DelegatedOp> rows;
  for (const Activation& row : activations)
    for (DataType storage : cudnnFamilyStorage(CudnnFamily::ACTIVATION))
      rows.push_back(delegate(elementwiseRegionMapping("cudnn.elementwise", row.entry, 1, storage, row.activation,
                                                      row.approximateTranscendental),
                              primitive));
  return rows;
}

// ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT): elu_bp, relu_bp, relu6_bp, sigmoid_bp, tanh_bp. elu_bp replaces the
// deleted hand-written PLATFORM_IMPL/PLATFORM_CHECK(elu_bp, ENGINE_CUDA); alpha is passed to the vendor.
//
// Every row is EXACT. activationBpCUDNN recomputes y with cuDNN's own exp / tanh, so cudnnActivationBackward's
// gradO * (y + alpha) (elu, x <= 0), gradO * y * (1 - y) (sigmoid) and gradO * (1 - y * y) (tanh) are not
// native's; CudnnActivationGradientPrimitive::run's device fix-up (clamp_vendor_fixup.h,
// activationGradientVendorFixup) keeps the vendor only where it returns gradO itself and recomputes every other
// cell with native's own gradient.
std::vector<kernelspec::DelegatedOp> cudnnActivationGradientRows() {
  using kernelspec::activationGradientMapping;
  using kernelspec::delegate;
  using kernelspec::EpilogueActivation;
  auto& primitive = cudnnActivationGradientPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  struct Gradient {
    const char* entry;
    EpilogueActivation activation;
    bool approximateTranscendental;
  };
  // relu_bp, relu6_bp (zero-floor CLAMP -> CUDNN_ACTIVATION_CLIPPED_RELU), sigmoid_bp and tanh_bp through the same
  // cudnnActivationBackward call as elu_bp (activationBpCUDNN).
  const std::vector<Gradient> gradients = {
      {"cudnn_elu_bp", EpilogueActivation::ELU, false},
      {"cudnn_relu_bp", EpilogueActivation::RELU, false},
      {"cudnn_clipped_relu_bp", EpilogueActivation::CLAMP, false},
      {"cudnn_sigmoid_bp", EpilogueActivation::SIGMOID, false},
      {"cudnn_tanh_bp", EpilogueActivation::TANH, false},
  };
  for (const Gradient& gradient : gradients)
    for (DataType storage : cudnnFamilyStorage(CudnnFamily::ACTIVATION_GRADIENT))
      rows.push_back(delegate(activationGradientMapping("cudnn.activation_gradient", gradient.entry, 1, storage,
                                                        gradient.activation, gradient.approximateTranscendental),
                              primitive));
  return rows;
}

// REDUCE/1: reduce_sum / reduce_mean / reduce_prod / reduce_norm1 /
// reduce_norm2 / reduce_norm_max. reduce_norm1/reduce_norm2 replace the
// deleted hand-written PLATFORM_IMPL/PLATFORM_CHECK(reduce_norm1/reduce_norm2,
// ENGINE_CUDA) (reduce_norms.cu, now removed) -- ADR-0159 Section 5 G16.
// reduceRegionMapping's own doc explains why it could never cover them (its
// row is always bare-map); reducePreMapRegionMapping was built for exactly
// this gap: reduce_norm1 is SUM/ABS-premap/IDENTITY-finalize,
// reduce_norm2 is SUM/SQUARE-premap/SQRT-finalize (both verified against
// KernelSpecPilots.cpp's own authored reduce_norm1/reduce_norm2 rows and
// RowDispatch.cpp's classifyReducePreMap/reduceFinalizeShapeOf). Every entry is
// registered for each CudnnFamily::REDUCE storage type, HALF included: native
// accumulates HALF reduces in float (ops/op_macros_reduce.h:42-45,61, InterType) and
// CudnnReducePrimitive drives every entry through reduceTensorCUDNN, whose compute
// type for HALF data is FLOAT (cudnnComputeType), so each row's accumulator is
// floatAccumulatorOf(storage, WIDEN_HALF_BF16).
// reduce_norm_max (ADR-0159 Section 5 G16, the central-core LRN/
// index-reduce/idiom mandate): MAX monoid, ABS premap, IDENTITY finalize --
// KernelSpecPilots.cpp's own authored row folds sdMax(abs(input(1)), input(0)),
// which decodeCombineMonoid (ReduceContract.cpp) extracts to monoid=MAX over
// the isolated map abs(x); classifyReducePreMap operates on that isolated
// map only (independent of which monoid wraps it), so it recognises the bare
// ABS exactly as it does for reduce_norm1 above. CudnnReducePrimitive::run
// maps the (MAX, ABS, IDENTITY) triple to CUDNN_REDUCE_TENSOR_AMAX (max of
// absolute values, the same semantic as reduce_norm_max.cpp's
// reduceAlongDimension(reduce::NormMax, ...)). No prior hand file existed
// for this op on cuDNN; this is new coverage, not a conversion.
std::vector<kernelspec::DelegatedOp> cudnnReduceRows() {
  using kernelspec::delegate;
  using kernelspec::reduceRegionMapping;
  using kernelspec::reducePreMapRegionMapping;
  using kernelspec::ReduceFinalizeShape;
  using kernelspec::ReduceMonoid;
  using kernelspec::ReducePreMap;
  auto& primitive = cudnnReducePrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  // Entry-major, one row per CudnnFamily::REDUCE storage type. The accumulator is the central reduction
  // policy's (WIDEN_HALF_BF16: HALF folds in FLOAT32), the one native's reduce kernels use.
  const auto accumulatorOf = [](DataType storage) {
    return kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  };
  const std::vector<DataType>& storages = cudnnFamilyStorage(CudnnFamily::REDUCE);
  const auto addBare = [&](const char* entry, ReduceMonoid monoid, ReduceFinalizeShape finalize) {
    for (DataType storage : storages)
      rows.push_back(delegate(
          reduceRegionMapping("cudnn.reduce", entry, 1, storage, accumulatorOf(storage), monoid, finalize),
          primitive));
  };
  const auto addPreMap = [&](const char* entry, ReduceMonoid monoid, ReducePreMap premap,
                             ReduceFinalizeShape finalize) {
    for (DataType storage : storages)
      rows.push_back(delegate(reducePreMapRegionMapping("cudnn.reduce", entry, 1, storage, accumulatorOf(storage),
                                                        monoid, premap, finalize),
                              primitive));
  };
  addBare("reduce_tensor_add", ReduceMonoid::SUM, ReduceFinalizeShape::IDENTITY);
  addBare("reduce_tensor_avg", ReduceMonoid::SUM, ReduceFinalizeShape::DIVIDE_BY_COUNT);
  addBare("reduce_tensor_mul", ReduceMonoid::PROD, ReduceFinalizeShape::IDENTITY);
  addPreMap("reduce_tensor_norm1", ReduceMonoid::SUM, ReducePreMap::ABS, ReduceFinalizeShape::IDENTITY);
  addPreMap("reduce_tensor_norm2", ReduceMonoid::SUM, ReducePreMap::SQUARE, ReduceFinalizeShape::SQRT);
  // reduce_norm_max (ADR-0159 Section 5 G16): MAX monoid, ABS
  // premap, IDENTITY finalize -- reduce_norm_max.cpp's own
  // reduceAlongDimension(reduce::NormMax, ...), max of absolute values.
  // CudnnReducePrimitive::run maps this triple to CUDNN_REDUCE_TENSOR_AMAX.
  addPreMap("reduce_tensor_norm_max", ReduceMonoid::MAX, ReducePreMap::ABS, ReduceFinalizeShape::IDENTITY);
  // reduce_tensor_max / reduce_tensor_min (ADR-0159 Section 5 G16): bare MAX/MIN
  // monoid, no premap -- reduce_max.cpp / reduce_min.cpp's own reduceAlongDimension. Distinct
  // from reduce_tensor_norm_max above by reduce_premap alone (NONE here, ABS there);
  // CudnnReducePrimitive::run reads that same central attribute to tell them apart.
  addBare("reduce_tensor_max", ReduceMonoid::MAX, ReduceFinalizeShape::IDENTITY);
  addBare("reduce_tensor_min", ReduceMonoid::MIN, ReduceFinalizeShape::IDENTITY);
  return rows;
}

// REDUCE/1 index-output (ARGMAX/ARGMIN), ADR-0159 Section 5 G16.
// One row per (value storage, declared index type): argmax/argmin declare
// INT64 by default and INT32 through their dtype dArg, and the region pins
// output_storage_0 to exactly one of them. cuDNN itself writes only 32-bit
// indices, so the result slot binds kernelspec::denseAs(INT32): the core
// presents a dense INT32 tensor to the primitive and widens it into the op's
// declared index type on commit -- the primitive never sees the op's dtype.
// See CudnnIndexReducePrimitive's own doc (cudnnPrimitives.h/.cu) for the
// single-reduced-axis scoping and the tie/NaN fact its capability() decides.
std::vector<kernelspec::DelegatedOp> cudnnIndexReduceRows() {
  using kernelspec::delegate;
  using kernelspec::indexReduceRegionMapping;
  using kernelspec::ReduceMonoid;
  auto& primitive = cudnnIndexReducePrimitive();
  const std::vector<kernelspec::OperandBinding> indexResult = {{kernelspec::denseAs(DataType::INT32)}};
  std::vector<kernelspec::DelegatedOp> ops;
  for (DataType indexType : {DataType::INT64, DataType::INT32}) {
    for (DataType storage : cudnnFamilyStorage(CudnnFamily::INDEX_REDUCE)) {
      ops.push_back(delegate(indexReduceRegionMapping("cudnn.reduce", "argmax", 1, storage, ReduceMonoid::ARGMAX,
                                                      indexType),
                             primitive, {}, indexResult));
      ops.push_back(delegate(indexReduceRegionMapping("cudnn.reduce", "argmin", 1, storage, ReduceMonoid::ARGMIN,
                                                      indexType),
                             primitive, {}, indexResult));
    }
  }
  return ops;
}

// ELEMENTWISE_BINARY/1 (BINARY_OP): add / subtract / multiply (FULL x FULL)
// and biasadd (FULL x BROADCAST).
std::vector<kernelspec::DelegatedOp> cudnnElementwiseBinaryRows() {
  using kernelspec::binaryElementwiseMapping;
  using kernelspec::delegate;
  using kernelspec::ElementwisePlacement;
  using kernelspec::ElementwisePlacements;
  using kernelspec::ExprOp;
  auto& primitive = cudnnOpTensorPrimitive();
  const ElementwisePlacements full{ElementwisePlacement::FULL, ElementwisePlacement::FULL};
  const ElementwisePlacements biasBroadcast{ElementwisePlacement::FULL, ElementwisePlacement::BROADCAST};
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::OP_TENSOR)) {
    rows.push_back(delegate(
        binaryElementwiseMapping("cudnn.op_tensor", "cudnn_op_tensor_add", 1, ExprOp::ADD, storage, storage, storage,
                                 full),
        primitive));
    rows.push_back(delegate(
        binaryElementwiseMapping("cudnn.op_tensor", "cudnn_op_tensor_sub", 1, ExprOp::SUB, storage, storage, storage,
                                 full),
        primitive));
    rows.push_back(delegate(
        binaryElementwiseMapping("cudnn.op_tensor", "cudnn_op_tensor_mul", 1, ExprOp::MUL, storage, storage, storage,
                                 full),
        primitive));
    rows.push_back(delegate(binaryElementwiseMapping("cudnn.op_tensor", "cudnn_op_tensor_biasadd", 1, ExprOp::ADD,
                                                      storage, storage, storage, biasBroadcast),
                            primitive));
  }
  return rows;
}

// NORM/1: forward BATCHNORM (params 2: mean, variance; params 3: mean, variance and exactly one of gamma / beta,
// the call's affine_terms naming which (BatchnormAffineTerms.h); params 4: mean, variance, gamma, beta), SOFTMAX_BP (params 2: gradO, s), and SOFTMAX / LOG_SOFTMAX forward (params 0:
// cudnnSoftmaxForward ACCURATE / LOG; its non-finite-row difference from the central softmax policy is a parity
// tolerance, never a decline).
std::vector<kernelspec::DelegatedOp> cudnnNormRows() {
  using kernelspec::delegate;
  using kernelspec::normRegionMapping;
  using kernelspec::NormRegionKind;
  auto& primitive = cudnnNormPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  // Entry-major, one row per CudnnFamily::NORM storage type; the accumulator is the central normalization-family
  // policy's (DOUBLE_OR_FLOAT32, NormContract.cpp's accumulator), the same rule as cudnnComputeType.
  const auto addNorm = [&](const char* entry, NormRegionKind kind, int params) {
    for (DataType storage : cudnnFamilyStorage(CudnnFamily::NORM))
      rows.push_back(delegate(
          normRegionMapping("cudnn.norm", entry, 1, kind, storage,
                            kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32),
                            params, /*outputs=*/1),
          primitive));
  };
  addNorm("cudnn_batchnorm", NormRegionKind::BATCHNORM, /*params=*/2);
  addNorm("cudnn_batchnorm_one_term", NormRegionKind::BATCHNORM, /*params=*/3);
  addNorm("cudnn_batchnorm_scale", NormRegionKind::BATCHNORM, /*params=*/4);
  addNorm("cudnn_softmax_bp", NormRegionKind::SOFTMAX_BP, /*params=*/2);
  addNorm("cudnn_softmax", NormRegionKind::SOFTMAX, /*params=*/0);
  addNorm("cudnn_log_softmax", NormRegionKind::LOG_SOFTMAX, /*params=*/0);
  return rows;
}

// NORM/1 LOCAL_RESPONSE (ADR-0159): forward. The backward
// (LOCAL_RESPONSE_BP) rows are lrn.cu's cudnnLrnBackwardRows(), registered
// beside these in cudnnDelegationOps(). One row per CudnnFamily::LRN storage type
// (FLOAT32/DOUBLE: the campaign's required parity scope -- depth_radius 1/2/5,
// non-multiple channel counts, fp32 -- is what the table's HALF exclusion records).
std::vector<kernelspec::DelegatedOp> cudnnLrnRows() {
  using kernelspec::delegate;
  using kernelspec::lrnRegionMapping;
  auto& primitive = cudnnLrnPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::LRN))
    rows.push_back(delegate(
        lrnRegionMapping("cudnn.lrn", "cudnn_lrn", 1, storage,
                         kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)),
        primitive));
  return rows;
}

// POOL/1: mirrors platform/mkldnn/poolDerived.cpp's WindowRegionTuple table
// shape (per-rank, per-includePad), but ALSO loops every dtype in
// CudnnFamily::POOLING (cudnnFamilyStorage), the set CudnnPoolingPrimitive admits.
// BFLOAT16 is in it because CudnnPoolingPrimitive runs on the backend graph
// API's CUDNN_BACKEND_RESAMPLE_DESCRIPTOR family (the legacy cudnnPoolingForward/
// Backward has no capture-safe, dtype-bearing admission probe at all), whose
// finalize+heuristics sequence capability() probes per combination -- see that
// primitive's own capability()/run() doc comments in cudnnPrimitives.cu.
//
// `rank` is ALWAYS pinned (never 0/unpinned) for every row below, including
// MAX_POOL/MAX_POOL_BP: windowRegionMapping only pins `dilations` to all-1
// when `tuple.rank > 0` (RowDispatch.cpp's windowRegionMapping), and
// CudnnPoolingPrimitive's RESAMPLE descriptor build has no dilation
// parameter at all (cudnn_graph.h's CUDNN_ATTR_RESAMPLE_* attribute set) --
// cuDNN pooling is unconditionally dilation=1. Leaving MAX_POOL's rank
// unpinned (the pre-existing code before this fix) would have silently
// ignored a real dilation!=1 native pooling call; pinning rank for every
// (spatial, dtype) entry makes the mapping itself decline any dilation!=1
// call instead, which is the safe failure (native runs) rather than a
// silent wrong result.
//
// A pool tuple's `compute` is not read: windowRegionMapping derives it from
// `storage` (PoolingProgram::accumulateType(): AccT for every backward and
// average, the storage type for a max forward; RowDispatch.h's
// WindowRegionTuple comment), so there is no separate accumulator dtype to
// state for a pool row the way a convolution or reduce row has one.
// (cuDNN's own RESAMPLE_COMP_TYPE vendor-internal accumulation precision is a
// separate, orthogonal knob CudnnPoolingPrimitive::run() sets itself -- see
// setResampleDescriptorNoThrow's doc comment. It is cudnnComputeType(storage):
// FLOAT32 for HALF/BFLOAT16/FLOAT32 and DOUBLE for DOUBLE, i.e. exactly
// AggregateType<T>, the accumulator kWindowPoolAssociationPolicy's
// "accumulator_type_round_once/2" names. The fold order and the addend form
// inside cuDNN are vendor-internal, so the cuDNN parity test stays
// tolerance-based.)
std::vector<kernelspec::DelegatedOp> cudnnPoolRows() {
  using kernelspec::delegate;
  using kernelspec::windowRegionMapping;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = cudnnPoolingPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType dtype : cudnnFamilyStorage(CudnnFamily::POOLING)) {
    for (int rank : {2, 3}) {
      rows.push_back(delegate(
          windowRegionMapping("cudnn.pool", WindowRegionTuple{Expansion::MAX_POOL, "cudnn_pooling_max", 1, 1, true,
                                                               false, false, rank, 0, dtype, dtype}),
          primitive));
      rows.push_back(delegate(
          windowRegionMapping("cudnn.pool", WindowRegionTuple{Expansion::MAX_POOL_BP, "cudnn_pooling_max_bp", 2, 1,
                                                               true, false, true, rank, 0, dtype, dtype}),
          primitive));
      for (int includePad : {0, 1}) {
        rows.push_back(delegate(
            windowRegionMapping("cudnn.pool", WindowRegionTuple{Expansion::AVG_POOL, "cudnn_pooling_avg", 1, 1, true,
                                                                 true, false, rank, includePad, dtype, dtype}),
            primitive));
        rows.push_back(delegate(
            windowRegionMapping("cudnn.pool", WindowRegionTuple{Expansion::AVG_POOL_BP, "cudnn_pooling_avg_bp", 2, 1,
                                                                 true, true, true, rank, includePad, dtype, dtype}),
            primitive));
      }
    }
  }
  return rows;
}

// CONVOLUTION/1 (forward AND backward): conv2d/conv2d_bp, conv3dnew/conv3dnew_bp.
// depthwise_conv2d is NOT covered here (distinct weight layout / groupCount --
// see cudnnDepthwiseConvolutionRows() below). Backward entries use CONV_IM2COL_GEMM_BP + backward=true,
// mirroring platform/mkldnn/onednnConvolution.cpp's appendOneDnnConvolutionOps
// shape exactly (one entry per (bias present?) combination, since inputs/
// outputs is the exact op slot count and conv2d_bp/conv3dnew_bp bind bias as
// input slot 2 only to expose it to roles -- the bias VALUE itself is never
// read for backward, only gradO/gradI/gradW/gradB).
//
// Operand bindings (ADR-0159): slot 0 (x) through
// kernelspec::windowPadAdapter() (bakes an asymmetric-SAME trailing pad remainder into a
// zero-padded scratch copy -- DelegationBackend.h's own doc comment), slot 1 (w) through
// kernelspec::denseWeights(/*grouped=*/false) (bakes a non-canonical wFormat-0 weight layout
// into a dense scratch copy in cuDNN's own canonical order). Both let
// CudnnConvolutionPrimitive::capability() stop declining those two cases outright -- see its own
// updated comment in cudnnPrimitives.cu. Backward's gradI output (slot 0 of `outputs`) gets the
// SAME windowPadAdapter() so its enlarged vendor write crops back to the real gradI extents on
// commit; gradW is NOT bound (denseWeights() is read-only -- see its own doc comment -- so a
// backward call whose gradW also needs a layout bake still declines, unchanged).
std::vector<kernelspec::DelegatedOp> cudnnConvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::denseWeights;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = cudnnConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  const OperandBinding weightBinding = {denseWeights(/*grouped=*/false)};
  std::vector<kernelspec::DelegatedOp> rows;
  // Storage remains the input/output/weight dtype; the accumulator is kernelspec::matmulGemmAccumulator, the
  // rule native's im2col + GEMM convolution uses (FLOAT32 for HALF/BFLOAT16/FLOAT32, DOUBLE for DOUBLE). Each
  // CudnnFamily::CONVOLUTION storage type is its own central contract tuple, not an overlapping copy
  // of a default FLOAT32 mapping. BFLOAT16 is registered independent of the current device and is
  // admitted by the primitive only on devices whose shared SM capability profile supports it.
  const auto appendType = [&](DataType storage, DataType compute) {
    // These two forward rows bind no bias operand and run cudnnConvolutionForward alone. A mapping binds every
    // operand of the region exactly once, so a conv2d / conv3dnew call that carries a bias never resolves them; it
    // resolves the "_bias" rows registered after this loop.
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "cudnn_conv2d", 2, 1, false, false,
                                                false, 2, 0, storage, compute}),
                          primitive, {padBinding, weightBinding}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "cudnn_conv3d", 2, 1, false, false,
                                                false, 3, 0, storage, compute}),
                          primitive, {padBinding, weightBinding}));
    // conv2d_bp: 3 inputs (x, w, gradO) / 2 outputs (gradI, gradW) without bias;
    // 4 inputs (x, w, bias, gradO) / 3 outputs (gradI, gradW, gradB) with bias.
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP, "cudnn_conv2d_bp", 3, 2, false,
                                                false, true, 2, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP, "cudnn_conv2d_bp_bias", 4, 3, false,
                                                false, true, 2, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}, {}}, {padBinding, {}, {}}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP, "cudnn_conv3d_bp", 3, 2, false,
                                                false, true, 3, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP, "cudnn_conv3d_bp_bias", 4, 3, false,
                                                false, true, 3, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}, {}}, {padBinding, {}, {}}));
  };
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::CONVOLUTION))
    appendType(storage, kernelspec::matmulGemmAccumulator(storage, storage, storage));

  // conv2d / conv3dnew forward WITH a bias operand: one cudnnConvolutionBiasActivationForward (IDENTITY, alpha2 = 0,
  // z = y), so the bias add is part of the one vendor call and the row is admitted by that call's own contract
  // (CudnnConvolutionPrimitive::capability -> cudnnFusedConvolutionBiasRejection). The bias is operand 2 and binds
  // unadapted: the primitive requires it dense, rank 1, of the output's dtype. Its own entry per rank, as the oneDNN
  // and ACL rows do ("Conv2DForwardBias", "acl_conv2d_bias"): delegate rows that share an (api, entry) must bind the
  // same operand slots. Every storage type the plain rows above register has its biased twin: the fused call's own
  // dtype table (cudnnUtils.h) is CudnnFamily::CONVOLUTION's, so the catalog's optional-bias probe finds a row at each.
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::CONVOLUTION)) {
    const DataType compute = kernelspec::matmulGemmAccumulator(storage, storage, storage);
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "cudnn_conv2d_bias", 3, 1, false, false,
                                                false, 2, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "cudnn_conv3d_bias", 3, 1, false, false,
                                                false, 3, 0, storage, compute}),
                          primitive, {padBinding, weightBinding, {}}));
  }
  return rows;
}

// DEPTHWISE_IM2COL_GEMM(_BP) (ADR-0159 gap G19 closed): depthwise_conv2d(_bp),
// depthwise_conv3dnew(_bp) [the latter sharing CONV_IM2COL_GEMM's 3D entries -- native has no
// separate 3D depthwise op, only conv2d's]. The SAME CudnnConvolutionPrimitive serves this
// Expansion too (decodeWindowRegion's own `depthMultiplier`/`roles`/`extended` generalize
// identically); only the weight-slot binding differs: `denseWeights(/*grouped=*/true)` instead
// of `/*grouped=*/false`, so `windowWeights()` resolves the grouped [groups(=iC), mC, k...]
// permutation (RowDispatch.h's own doc comment) instead of the plain [oC,iC,k...] one.
// `CudnnConvolutionPrimitive::capability()`/`runForward`/`runBackward` read `region.depthMultiplier
// != 0` to call `cudnnSetConvolutionGroupCount` and narrow the filter descriptor's C/groups
// dimension accordingly -- see their own doc comments in cudnnPrimitives.cu. `windowPadAdapter()`
// binds identically to the plain rows above (the asymmetric-SAME-remainder bake is orthogonal to
// grouping). Only spatial rank 2 is registered (native has no depthwise op at rank 1 or 3).
std::vector<kernelspec::DelegatedOp> cudnnDepthwiseConvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::denseWeights;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = cudnnConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  const OperandBinding groupedWeightBinding = {denseWeights(/*grouped=*/true)};
  std::vector<kernelspec::DelegatedOp> rows;
  const auto appendType = [&](DataType storage, DataType compute) {
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM, "cudnn_depthwise_conv2d", 2, 1,
                                                false, false, false, 2, 0, storage, compute}),
                          primitive, {padBinding, groupedWeightBinding}));
    // depthwise_conv2d_bp: 3 inputs (x, w, gradO) / 2 outputs (gradI, gradW) without bias;
    // 4 inputs (x, w, bias, gradO) / 3 outputs (gradI, gradW, gradB) with bias.
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "cudnn_depthwise_conv2d_bp", 3,
                                                2, false, false, true, 2, 0, storage, compute}),
                          primitive, {padBinding, groupedWeightBinding, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping(
                              "cudnn.convolution",
                              WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "cudnn_depthwise_conv2d_bp_bias",
                                                4, 3, false, false, true, 2, 0, storage, compute}),
                          primitive, {padBinding, groupedWeightBinding, {}, {}}, {padBinding, {}, {}}));
  };
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::CONVOLUTION))
    appendType(storage, kernelspec::matmulGemmAccumulator(storage, storage, storage));
  return rows;
}

// DECONV_GEMM_COL2IM(_BP) (ADR-0159 gap G19): deconv2d/deconv2d_bp. cuDNN has no
// deconvolution primitive; CudnnConvolutionPrimitive::runDeconvForward/runDeconvBackward
// (cudnnPrimitives.cu) service it via cudnnConvolutionBackwardData (forward) and
// cudnnConvolutionForward + cudnnConvolutionBackwardFilter + cudnnConvolutionBackwardBias
// (backward) -- the deleted deconv2d.cu's own deconv2dCUDNN/deconv2dBpCUDNN decomposition, ported
// verbatim. Same bindings as cudnnConvolutionRows() above: `denseWeights(/*grouped=*/false)` for
// the weight input (its windowWeights() call resolves a DECONV region's own wFormat-1 convention,
// [iC, oC, k...], not regular conv's [oC, iC, k...] -- ConvolutionContract.cpp's
// convolutionWeightsToFormat1 is wFormat-driven, not channel-role-aware, so no separate adapter
// variant is needed) and `windowPadAdapter()` for the data input / backward's gradI output.
// deconv3d/deconv3d_bp register the same four entries at spatial rank 3; their hand file
// (deconv3d.cu) is retired. Looped over {HALF, BFLOAT16, FLOAT32, DOUBLE} with the SAME
// storage/accumulator pairing as cudnnConvolutionRows()/cudnnDepthwiseConvolutionRows() above
// (FLOAT32 accumulator for HALF/BFLOAT16/FLOAT32, DOUBLE for DOUBLE): previously registered with
// no dtype loop at all (FLOAT32-only by WindowRegionTuple's default), which meant a
// BFLOAT16/HALF/DOUBLE deconv call could never match a DECONV row and never reached
// CudnnConvolutionPrimitive::capability()'s own BFLOAT16 probe at all. capability() is now
// deconv-role-aware for that probe (see cudnnConvBflat16AlgoExists's call sites there), so
// widening the row here is safe -- it only makes the row MATCH; capability() still runs its own
// per-call device/algorithm gate and declines whatever that gate rejects.
std::vector<kernelspec::DelegatedOp> cudnnDeconvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::denseWeights;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = cudnnConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  const OperandBinding weightBinding = {denseWeights(/*grouped=*/false)};
  std::vector<kernelspec::DelegatedOp> rows;
  const auto appendType = [&](DataType storage, DataType compute) {
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM, "cudnn_deconv2d", 2,
                                                                    1, false, false, false, 2, 0, storage, compute}),
                            primitive, {padBinding, weightBinding}));
    // deconv2d_bp: 3 inputs (x, w, gradO) / 2 outputs (gradI, gradW) without bias;
    // 4 inputs (x, w, bias, gradO) / 3 outputs (gradI, gradW, gradB) with bias.
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "cudnn_deconv2d_bp", 3, 2, false, false, true, 2,
                                                                    0, storage, compute}),
                            primitive, {padBinding, weightBinding, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "cudnn_deconv2d_bp_bias", 4, 3, false, false, true,
                                                                    2, 0, storage, compute}),
                            primitive, {padBinding, weightBinding, {}, {}}, {padBinding, {}, {}}));
    // deconv3d / deconv3d_bp: the same entries at spatial rank 3 (runDeconvForward/runDeconvBackward build
    // spatial + 2 descriptors; the rank-2 scoping in capability() is gone).
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM, "cudnn_deconv3d", 2,
                                                                    1, false, false, false, 3, 0, storage, compute}),
                            primitive, {padBinding, weightBinding}));
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "cudnn_deconv3d_bp", 3, 2, false, false, true, 3,
                                                                    0, storage, compute}),
                            primitive, {padBinding, weightBinding, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("cudnn.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "cudnn_deconv3d_bp_bias", 4, 3, false, false, true,
                                                                    3, 0, storage, compute}),
                            primitive, {padBinding, weightBinding, {}, {}}, {padBinding, {}, {}}));
  };
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::CONVOLUTION))
    appendType(storage, kernelspec::matmulGemmAccumulator(storage, storage, storage));
  return rows;
}

kernelspec::DeviceProfile cudnnDelegationDevice() {
  kernelspec::DeviceProfile device;
  device.engine = "cudnn_delegation_eager";
  device.deviceId = "cuda";
  device.ordinal = 0;
  device.apis = {{"cudnn.elementwise", 1},  {"cudnn.activation_gradient", 1}, {"cudnn.reduce", 1},
                 {"cudnn.op_tensor", 1},     {"cudnn.norm", 1},                {"cudnn.pool", 1},
                 {"cudnn.convolution", 1},  {"cudnn.lrn", 1},                 {"cudnn.dense_recurrence", 1},
                 {"cudnn.spatial_transform", 1},                              {"cudnn.matmul", 1}};
  return device;
}

// DENSE_RECURRENCE/1: lstmLayer, gru and the Elman static_rnn / dynamic_rnn (cudnnDenseRecurrencePrimitives.h;
// lstmLayer.cu / gru.cu / static_dynamic_rnn.cu). One row per CudnnFamily::DENSE_RECURRENCE storage type; HALF data
// computes in FLOAT32 (the contract's accumulator and cuDNN's pseudo-half math precision alike). No operand
// bindings: every role is read through decodeDenseRecurrenceRegion and each primitive's capability() checks its own
// layout requirements.
std::vector<kernelspec::DelegatedOp> cudnnDenseRecurrenceRows() {
  using kernelspec::DenseRecurrenceOpKind;
  using kernelspec::delegate;
  using kernelspec::denseRecurrenceRegionMapping;
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::DENSE_RECURRENCE)) {
    // DenseRecurrenceContract.cpp's resolveAccumulatorType is DOUBLE when an operand is DOUBLE, FLOAT32 otherwise:
    // the central DOUBLE_OR_FLOAT32 policy, and the rule cudnnComputeType maps to the RNN math precision.
    const DataType compute =
        kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
    rows.push_back(delegate(denseRecurrenceRegionMapping("cudnn.dense_recurrence", "cudnn_lstm_layer", 1, storage,
                                                         compute, DenseRecurrenceOpKind::LSTM_LAYER),
                            cudnnLstmLayerPrimitive()));
    rows.push_back(delegate(denseRecurrenceRegionMapping("cudnn.dense_recurrence", "cudnn_gru", 1, storage, compute,
                                                         DenseRecurrenceOpKind::GRU),
                            cudnnGruPrimitive()));
    rows.push_back(delegate(denseRecurrenceRegionMapping("cudnn.dense_recurrence", "cudnn_elman_rnn", 1, storage,
                                                         compute, DenseRecurrenceOpKind::ELMAN_RNN),
                            cudnnElmanRnnPrimitive()));
  }
  return rows;
}

// CONTRACT/1: plain matmul through the backend graph API (CudnnMatmulPrimitive, cudnnPrimitives.h/
// .cu) -- cudnn_ops.h's legacy descriptor family has no GEMM entry point, so this is the one row
// family in this file built on cudnn_graph.h's cudnnBackendCreateDescriptor family instead. One row
// per CudnnFamily::MATMUL storage type (FLOAT32 storage/compute; HALF and BFLOAT16 storage computed at
// FLOAT32, the Tensor Core pattern every cudnn_frontend matmul sample uses). HALF is registered only
// when cudnnMatmulComputesHalf() -- the one declared source of truth (CudnnVersionProvider's
// FLOAT16_COMPUTE capability), never a second independently-decided dtype list -- says this
// build/runtime computes it. The transposedLastTwo operand bindings mean
// CudnnMatmulPrimitive reads inputs[0]/inputs[1] already transposed as the call asked, exactly as
// onednnOps.cpp's matmulRows()/OneDnnMatmulPrimitive does; cudnnMatmulPrimitive() never reads a
// "transpose" attribute itself. BFLOAT16 storage computed at FLOAT32 is always registered, unlike
// HALF: HALF's gate is a library-version fact (CudnnVersionProvider), the same for every CUDA device
// in this process, so deciding it once here is correct. BFLOAT16 tensor-core matmul is a per-device
// compute-capability fact (sm_80+, Ampere) that can differ across the GPUs of one process -- gating
// registration itself on any one device's capability would silently drop the row for every OTHER
// device, including ones that do support it. CudnnMatmulPrimitive::capability() makes the real
// per-call, per-array-device decision instead (cudnnDeviceComputesBfloat16(), the same
// applyCudaSmCapabilities single-source sm derivation the Triton and NVRTC/PTX lanes use).
std::vector<kernelspec::DelegatedOp> cudnnMatmulRows() {
  using kernelspec::delegate;
  using kernelspec::eagerContractMapping;
  using kernelspec::transposedLastTwo;
  auto& primitive = cudnnMatmulPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::MATMUL)) {
    if (storage == DataType::HALF && !cudnnMatmulComputesHalf()) continue;
    // The accumulator is native's GEMM rule (kernelspec::matmulGemmAccumulator: FLOAT32 for any floating boundary,
    // HALF and BFLOAT16 included); run() builds the backend MATMUL descriptor at the compute_type this pins.
    rows.push_back(delegate(eagerContractMapping("cudnn.matmul", "MatMul", 1, storage,
                                                 kernelspec::matmulGemmAccumulator(storage, storage, storage), true),
                            primitive, {{transposedLastTwo(0)}, {transposedLastTwo(1)}}));
  }
  return rows;
}

std::vector<kernelspec::DelegatedOp> cudnnDelegationOps() {
  std::vector<kernelspec::DelegatedOp> rows = cudnnElementwiseRows();
  for (auto* part : {&cudnnActivationGradientRows, &cudnnReduceRows, &cudnnIndexReduceRows, &cudnnElementwiseBinaryRows,
                     &cudnnNormRows, &cudnnLrnRows, &cudnnLrnBackwardRows, &cudnnPoolRows, &cudnnConvolutionRows,
                     &cudnnDepthwiseConvolutionRows, &cudnnDeconvolutionRows, &cudnnDenseRecurrenceRows,
                     &cudnnSpatialTransformRows, &cudnnMatmulRows}) {
    const std::vector<kernelspec::DelegatedOp> section = (*part)();
    rows.insert(rows.end(), section.begin(), section.end());
  }
  // Every approximate row's transcendental leaves are cuDNN's own kernels (activation, softmax, LRN pow, RNN
  // gates), never the shared compositions: name the CUDNN evaluator (TranscendentalUlpBounds.h). It declares no
  // bound until the cuDNN measurement test states one, so the census prints these rows as
  // COVERAGE_DELEGATION_UNTESTED meanwhile. Exact rows (batchnorm, softmax_bp, pooling, GEMM, ...) stay EXACT.
  for (kernelspec::DelegatedOp& op : rows)
    if (op.mapping.approximateTranscendental)
      op.mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::CUDNN;
  return rows;
}

// Registered from this translation unit's static initializer.
[[maybe_unused]] const bool cudnnDelegationBackendRegistered = kernelspec::registerDelegationBackendProvider(
    "cuDNN", samediff::Engine::ENGINE_CUDA, &cudnnDelegationDevice, &cudnnDelegationOps);

}  // namespace
}  // namespace platforms
}  // namespace ops
}  // namespace sd
