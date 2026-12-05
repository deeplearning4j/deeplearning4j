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

// ADR-0159 Section 3a: the ACL half of the composed delegation backend builder
// (graph/dispatch/DelegationBackend.h). One VendorPrimitive per ARM Compute
// Library function FAMILY (never per op, never per KernelSpec row); aclOps.cpp
// composes the DelegatedOp rows that bind a central ProgramApiMapping to one of
// these primitives plus the shared OperandAdapter chains declared here.
//
// Every primitive below replaces (lifts verbatim, where noted) the matching
// DelegationMappedExecutor body that used to live in aclElementwiseDerived.cpp /
// aclReduceDerived.cpp / aclNormDerived.cpp (ADR-0155 Section 9's per-family
// executor, now superseded by DelegationBackend.h's single BoundDelegationExecutor).
// No primitive here decodes an op name, an iArg or a tArg: every fact comes from
// the resolved call's attributes (RowDispatch.h / ElementwiseBinaryRegion.h /
// NormRegion.h decoders) or from a vendor literal baked into the row's mapping.

#ifndef LIBND4J_ARMCOMPUTE_ACLPRIMITIVES_H
#define LIBND4J_ARMCOMPUTE_ACLPRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/IndexReadRegionMapping.h>

#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// ── Shared ACL operand adapters ─────────────────────────────────────────────
// ONE admission rule (kernelspec::aclOperandRule + vendorOperandRejection, the
// same central ACL admission armOperandRejection itself wraps), parameterized
// only by which storage types the calling primitive computes in. Pure: admit()
// never allocates and never touches the ACL runtime; every primitive below
// still builds its own arm_compute::Tensor import/copy through ArmFunction /
// ArmFunctionWeighted or the raw Arm_Tensor pattern in run().
// The adapter that admits exactly `storage`; `storage` must be a member of an AclStorageClass
// (armcomputeUtils.h), else the call throws.
const kernelspec::OperandAdapter* aclRepresentable(DataType storage);

// ── ELEMENTWISE/1, ACTIVATION body ──────────────────────────────────────────
// relu/relu6/hardtanh/clip_by_value (CLAMP family), lrelu (LEAKY_RELU), tanh,
// exp, elu, sigmoid and softplus (ELU/SIGMOID/SOFTPLUS/TANH/EXP are all
// approximate-transcendental). Lifted verbatim from aclElementwiseDerived.cpp's
// AclElementwiseExecutor (CLAMP/LEAKY_RELU/TANH/EXP) and from the deleted
// elu.cpp/sigmoid.cpp/softplus.cpp eager helpers (ELU/SIGMOID/SOFTPLUS):
// ArmFunction<NEActivationLayer> for CLAMP/LEAKY_RELU/TANH/ELU/SIGMOID/SOFTPLUS,
// ArmFunction<NEExpLayer> for EXP. Every listed activation runs on every element at
// the vendor's accuracy (a parity-test tolerance, NumericsPermission.h); the exact
// in-place call keeps the ACL path, a partial overlap never does.
class AclActivationPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.activation"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── ELEMENTWISE/1, UNARY_MATH body ──────────────────────────────────────────
// square (MUL(x,x) idiom -> NEPixelWiseMultiplication self-multiply), log
// (LOG -> ArmFunction<NELogLayer>), lifted verbatim from
// square.cpp / log.cpp, and boolean_not (logical_not.cpp, deleted: NELogicalNot,
// BOOL storage) -- classifyUnaryMathDispatch's kDirectUnary set (RowDispatch.cpp)
// already reports logical_not's bare ExprOp::NOT body under this same
// ELEMENTWISE/1 UNARY_MATH shape (ADR-0159 Section 5 G18), so it is registered
// through this primitive rather than a new one.
class AclUnaryMathPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.unary_math"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ── ELEMENTWISE_BINARY/1, BINARY_OP body, arithmetic ────────────────────────
// add/subtract/multiply/divide/minimum/maximum/pow: NEArithmeticAddition/
// NEArithmeticSubtraction/NEPixelWiseMultiplication/NEElementwiseDivision/
// NEElementwiseMin/NEElementwiseMax/NEElementwisePower, dispatched on the
// decoded region's ExprOp. Every row requires FULL/FULL placements (exact
// shape match): none of the hand files this replaces (add.cpp, subtract.cpp,
// multiply.cpp, divide.cpp, minimum.cpp, maximum.cpp, pow.cpp) support a
// broadcast operand.
class AclArithmeticPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.arithmetic"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── ELEMENTWISE_BINARY/1, IDIOM body (ADR-0159 G18 part 2) ──────────────────
// SQUARED_DIFFERENCE: NEElementwiseSquaredDiff ((a - b) rounded to f32, then
// squared in f32 -- native's storageRound(a - b) * itself). PRELU:
// NEPReluLayer (x, alpha). FLOAT32, identically shaped (FULL/FULL) operands
// only; capability() also runs the function's own validate().
class AclIdiomPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.idiom"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── ELEMENTWISE_BINARY/1, BINARY_OP body, compare ───────────────────────────
// greater/greater_equal/less/less_equal/equals/not_equals: NEElementwiseComparison,
// dispatched on the decoded region's ExprOp (CMP_LT/LE/GT/GE/EQ/NE) ->
// arm_compute::ComparisonOperation. Lifted verbatim from greater.cpp's own U8
// output tensor construction and bool-cast copy-back (shared by every CMP_*
// row -- storage FLOAT32 in, BOOL out, FULL/FULL placements).
class AclComparisonPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.comparison"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── ELEMENTWISE_BINARY/1, BINARY_OP body, logical (TRUTH policy) ───────────
// logical_and / logical_or: NELogicalAnd / NELogicalOr over BOOL storage.
// Lifted verbatim from logical_and.cpp's manual U8 import/copy (ACL's logical
// ops take no import_memory fast path in the hand files this replaces).
class AclLogicalPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.logical"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── TERNARY_SELECT/1 ────────────────────────────────────────────────────────
// where/select: z = truth(c) ? x : y via arm_compute::NESelect(c, x, y, z).
// Exact: NESelect copies either x or y bitwise per element, never computes
// (TernarySelectRegion.h's own doc comment); the condition's native truthiness
// is decoded centrally (decodeTernarySelectRegion), never re-derived here.
class AclSelectPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.select"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ── INDEX_READ/1 ─────────────────────────────────────────────────────────────
// gather (gather.cpp, deleted) and embedding_lookup (embedding_lookup.cpp,
// deleted): both are the single-table, non-stacked, non-tuple (tupleDepth==0)
// form of the central index-read program, decoded via
// kernelspec::decodeIndexReadRegion -- the exact restriction gather.cpp's own
// armGatherProgramUsable already checked, now read from the resolved call
// instead of describeEagerIndexReadProgram(hash(), block, output). One
// NEGather call; "check_indices" (native's checked gather, throws on an
// out-of-range id) vs an unchecked zero-fill (native's gather_nd /
// embedding_lookup) is decided per call from the central "check_indices"
// attribute, matching gather.cpp's own REQUIRE_TRUE and
// embedding_lookup.cpp's own zero-fill comment exactly.
class AclIndexReadPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.index_read"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::indexReadRegionAttributes();
  }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── REDUCE/1 ─────────────────────────────────────────────────────────────────
// reduce_sum (single-axis NEReductionOperation SUM), reduce_mean (multi-axis
// NEReduceMean: every reduced axis in one call), reduce_prod (single-axis
// NEReductionOperation PROD), reduce_max and reduce_min (reduce_max.cpp/
// reduce_min.cpp, deleted -- single-axis NEReductionOperation MAX/MIN).
// NEReductionOperation folds exactly one axis per call, so capability() declines
// a multi-axis SUM/PROD/MAX/MIN instead of chaining vendor calls. Lifted from
// aclReduceDerived.cpp's AclReduceExecutor. NEReductionOperation's own doxygen block
// (NEReductionOperation.h) documents no NaN-handling parameter and no NaN
// rule for MAX/MIN, exactly the same UNPROVEN-NaN-rule situation
// cudnnPrimitives.cu's reduceTensorCUDNN resolves for cuDNN's MAX/MIN by
// picking the closer-matching vendor flag; ACL's NEReductionOperation exposes
// no such flag to pick, so this primitive runs the vendor call as published
// and records the same judgment call cuDNN's comment already makes, rather
// than leaving the row hand-written forever.
class AclReductionPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.reduce"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ── REDUCE/1 index output (ARGMAX/ARGMIN) ───────────────────────────────────
// ADR-0159 G16: the ONLY ACL argmax/argmin path (the Context-bound
// argmax.cpp/argmin.cpp and runArmIndexReduction are deleted), reached for
// eager and DSP calls alike through the derived delegation helper. Reads the
// monoid/axes/reduce/accumulator attributes off the resolved call that
// CudnnIndexReducePrimitive reads, then runs NEArgMinMaxLayer. Single reduced
// axis only (NEArgMinMaxLayer's `axis` names exactly one dimension). FLOAT32
// or INT32 values (NEArgMinMaxLayer compares S32 directly). The index result
// is bound kernelspec::denseAs(INT32) (aclOps.cpp): the core translates the
// op's declared index type. Tie rule FIRST (native's); NaN rule UNPROVEN, so a
// FLOAT32 operand is admitted only after the host NaN-free proof (see the .cpp).
class AclIndexReducePrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.index_reduce"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// ── NORM/1 ───────────────────────────────────────────────────────────────────
// softmax / log_softmax (NESoftmaxLayer / NELogSoftmaxLayer) and batchnorm
// (NEBatchNormalizationLayer, 2- or 4-parameter), one vendor call per op. layer_norm and
// l2_normalize are not rows: no single ACL function computes either (see capability()).
class AclNormPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.norm"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── NORM/1 LOCAL_RESPONSE ──────────────────────────────────────────────────
// NENormalizationLayer (CROSS_MAP), ADR-0159 (LRN-as-NORM-extension).
// lrn.cpp's PLATFORM_IMPL(lrn, ENGINE_ARM)/PLATFORM_CHECK are deleted: this
// primitive is the one composed-backend row (lrnRegionMapping/decodeNormRegion)
// and serves eager and DSP-compiled calls alike, using the cached-artifact
// pattern (DelegationArtifactCache, armPrepareCachedTensor/
// armRebindCachedTensor) AclPoolingPrimitive's runArmPool already
// established, rather than the deleted file's configure-and-import-every-call
// approach. Forward only,
// FLOAT32, rank 4, symmetric window only (NormalizationLayerInfo has no
// asymmetric form).
class AclLrnPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.lrn"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── POOL/1 ───────────────────────────────────────────────────────────────────
// avgpool2d / maxpool2d: ArmFunction<NEPoolingLayer>, geometry from
// kernelspec::decodeWindowRegion(call). Lifted verbatim from
// avgpooling2d.cpp / maxpooling2d.cpp. No activation epilogue (pooling never
// fuses one); dilation == 1 is already pinned centrally by windowRegionMapping
// for a rank-pinned tuple.
class AclPoolingPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.pool"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── CONVOLUTION/1 ────────────────────────────────────────────────────────────
// conv2d, depthwise_conv2d, conv1d (reshaped to a 2D call, same as conv2d.cpp's
// own 1x1-height trick), deconv2d. Geometry from kernelspec::decodeWindowRegion
// and kernelspec::windowWeights (weight permutation) instead of the old
// armConvolutionContract/ConvolutionUtils decode; every admission/numerics
// fact (layout, weight format, padding, dilation==1 where the hand
// PLATFORM_CHECK enforced it) is lifted from the matching hand file. No ACL
// backward hand file exists for any of these four, so none is ported here.
// The convolution region has no epilogue of its own: its bias is the vendor
// call's own operand, and a following activation is a different op, so each
// call runs exactly one convolution and applies no activation.
//
// UNVERIFIED (no ACL build on this host): the weight permutation conv2d/
// deconv2d build from windowWeights()'s own permutation vector into
// arm_compute::PermutationVector (depthwise_conv2d and conv1d never permute,
// matching their own hand code exactly, so neither does their row here). See
// aclPrimitives.cpp's own comment on armWeightPermutationVector for the index
// convention this assumes and why it could not be independently confirmed.
class AclConvolutionPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "acl.convolution"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// ── CONTRACT/1 + CONTRACT_EPILOGUE/1 ────────────────────────────────────────
// matmul: raw NEGEMM, alpha = 1, beta = 0/1, rank-2 operands -- the exact
// restriction matmul.cpp's own armPlainMatmul already enforced (untransposed).
// A CONTRACT_EPILOGUE/1 row carries its epilogue as part of the region
// (armGemmEpilogueProfile(), the row's DelegatedOp::epilogue): the fused bias is
// NEGEMM's own C operand (beta = 1) and the RELU/CLAMP/LEAKY_RELU/TANH/SIGMOID
// activation is the GEMMInfo's fused ActivationLayerInfo, so one NEGEMM call
// computes the product. NEGEMM takes no C operand and no fused activation: arm_gemm adds a C/bias operand on
// the first K pass only (ACL v25.04 arm_gemm/gemm_interleaved.hpp:896-962), so the bias is added at storage
// after the contraction (native's row-vector add), and the activation then runs in place on z through
// aclActivationFixup (RELU/CLAMP/LEAKY_RELU edges recomputed natively). TANH/LOGISTIC: delegated to ACL NEON
// by user ruling 2026-11-25. Accuracy is UNTESTED on the dev host (no ARM runner) and no NEON evaluator bound
// is declared in TranscendentalUlpBounds.h (TranscendentalEvaluator::ACL_NEON).
// xw_plus_b is this primitive's CONTRACT_EPILOGUE/1 BIAS row: NEGEMM for an untransposed
// weight, the deleted xw_plus_b.cpp's NEFullyConnectedLayer(transpose_weights) for a transposed one.
class AclGemmPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.gemm"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"transpose"};
  }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;

 private:
  // The one NEGEMM call of run(): `epilogue.members == 0` runs the plain
  // alpha=1/beta=0 GEMM; otherwise NEGEMM's own C operand (beta=1) carries the
  // region's bias and GEMMInfo's own ActivationLayerInfo carries its RELU/CLAMP/
  // LEAKY_RELU/TANH/SIGMOID activation. Caches the configured NEGEMM through
  // kernelspec::DelegationArtifactCache, keyed on `call` -- `call` is needed
  // for that cache key, not just for logging.
  static Status runGemm(const kernelspec::ResolvedProgramCall& call, NDArray* x, NDArray* y, NDArray* z,
                        const kernelspec::DelegatedEpilogue& epilogue, int& applied);
};

// The GEMM epilogue profile of AclGemmPrimitive's CONTRACT_EPILOGUE/1 rows (see
// its own comment above for the fused activations). Exposed for aclOps.cpp's
// eagerContractEpilogueMappings call and each row's DelegatedOp::epilogue.
const kernelspec::EpilogueConsumerProfile& armGemmEpilogueProfile();

// ── FILL/1 ───────────────────────────────────────────────────────────────────
// fill: NEFill with the central region's own "value" real attribute (the SAME
// fillValue fill.cpp used to resolve through the eager-only
// describeEagerLayoutContract; FILL/1's dispatchProgramMetadata projection
// already carries it as a plain scalar, so no layout-contract redecoding is
// needed here).
class AclFillPrimitive final : public kernelspec::VendorPrimitive {
 public:
  const char* name() const override { return "acl.fill"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ARMCOMPUTE_ACLPRIMITIVES_H
