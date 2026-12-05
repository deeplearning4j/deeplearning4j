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
// @author Adam Gibson
//
// Metal Performance Shaders - BLAS operations (matmul, batched_gemm) via MPSMatrixMultiplication
//
// ADR-0155 Section 9: matmul and batched_gemm are NOT convertible using
// kernelspec::denseContractMapping -- that is the GRAPH-lane-only CONTRACT/1 builder (it matches
// resolveContractRegions' left_storage/right_storage/initial presentation, which an eager
// PLATFORM_IMPL call never produces). It does NOT apply to ContractRegion.h's eagerContractMapping,
// the eager counterpart: a plain alpha=1/beta=0 GEMM (no bias, no scale) projects bare "CONTRACT/1"
// once RowDispatch.cpp's bare-input epilogue classifier (reduceGraphIsBareInput) recognises
// matmulGemmProgram's always-present one-node identity epilogue graph as carrying no real epilogue.
// matmul's bare case is therefore ported below as a DelegatedOp CONTRACT/1 row (MpsMatmulPrimitive),
// replacing the PLATFORM_IMPL/PLATFORM_CHECK pair that used to live here.
// batched_gemm's operand-list convention (alpha, beta, A_0..A_{b-1}, B_0..B_{b-1}) is ported too
// (ADR-0159 G5): RowDispatch.cpp projects it as the central CONTRACT_LIST/1 region
// (projectContractListRegion), and MpsBatchedGemmPrimitive below serves it from a mps.matmul
// "MatMulList" row; its PLATFORM_IMPL/PLATFORM_CHECK pair and declaration are deleted.
// matmul's own rank1 x rank1 / rank1 x rank2 / rank2 x rank1 cases are not in scope here either (this
// vendor never hand-wrote them -- MPS's old matmul PLATFORM_CHECK already required rank >= 2).
//
// Fused epilogue (ContractRegion.h's eagerContractEpilogueMappings): an alpha/beta-scaled matmul
// (no bias, no activation) also ports, as a CONTRACT_EPILOGUE/1 LINEAR row -- MpsMatmulPrimitive
// declares an EpilogueConsumerProfile with appliesAfterLinear = true (honest:
// MPSMatrixMultiplication's own alpha/beta parameters ARE native's GEMM linear part) and no
// bias/activation bits, so eagerContractEpilogueMappings generates exactly that one family. A biased
// or activation-fused matmul still has no vendor-table coverage here and stays native.
//
// contract_presentation: operands arrive pre-reshaped to rank 2 [rows, cols] (batch 1) or rank 3
// [b, rows, cols] (b in {1, batch}, a shared/broadcast operand reading b == 1). This primitive
// declines the asymmetric case (one operand shared, the other fully batched) in capability() rather
// than guess at MPSMatrixMultiplication's batchStart/batchSize semantics for mismatched left/right
// matrix counts -- see mpsMatmulPresentationOk's comment below. AccelerateMatmulPrimitive
// (acceleratePrimitives.cpp) admits that case instead, since cblas's explicit per-call pointers make
// the broadcast exact and verifiable on this host.
//
// batched_gemm's derived CONTRACT_LIST/1 row is pinned by platform-tests/.../mixed/
// BatchedGemmDelegationParityTest.java (MPS engine; skipped off macOS). matmul's CONTRACT/1 /
// CONTRACT_EPILOGUE/1 rows have no parity test (see AccelerateDerivedDelegationParityTest.java's
// equivalent gap note for Pow/cumulative for the same reasoning -- MPS has no Linux-host test
// execution at all, Accelerate or MPS).
//

#include <graph/kernelspec/ContractRegion.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/MatmulContract.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include <ConstMessages.h>
#include <execution/Engine.h>
#include "mpsPrimitives.h"
#include "mpsUtils.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef HAVE_MPS
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::ResolvedProgramCall;

#ifdef HAVE_MPS

// Every operand is staged through a shared MTLBuffer (copy in, copy out, synchronous wait), so the
// GPU only beats the native CPU BLAS path once the product is compute-bound. Below this many
// multiply-adds (~1024^3) the native path stays in charge.
static constexpr LongType kMpsMinGemmWork = 1LL << 30;

// Dense row-major descriptor for `matrices` packed matrices (rowBytes = cols * 4, no padding: the
// host buffers are packed, and padding would both overrun them and shift every row). Holds no
// buffer -- cheap to build, and (MpsMatmulPrimitive) cacheable independently of which MTLBuffer a
// given call's MPSMatrix wraps it around.
static MPSMatrixDescriptor* packedMatrixDescriptor(NSUInteger rows, NSUInteger cols, NSUInteger matrices) {
    const NSUInteger rowBytes = cols * sizeof(float);
    return [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                  columns:cols
                                                 matrices:matrices
                                                 rowBytes:rowBytes
                                              matrixBytes:rows * rowBytes
                                                 dataType:MPSDataTypeFloat32];
}

// Dense row-major view of `matrices` packed matrices, wrapping `buffer` with a fresh descriptor --
// MpsBatchedGemmPrimitive's convenience; MpsMatmulPrimitive below caches the descriptor and only wraps a
// fresh buffer per call (DelegationArtifactCache artifacts never hold an MTLBuffer).
static MPSMatrix* packedMatrices(id<MTLBuffer> buffer, NSUInteger rows, NSUInteger cols, NSUInteger matrices) {
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:packedMatrixDescriptor(rows, cols, matrices)];
}

static id<MTLBuffer> sharedBuffer(id<MTLDevice> device, NSUInteger bytes) {
    id<MTLBuffer> buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (buffer == nil) THROW_EXCEPTION("MPS gemm: device buffer allocation failed");
    return buffer;
}

static void encodeGemm(id<MTLDevice> device, id<MTLCommandBuffer> commandBuffer, MPSMatrix* left, bool transLeft,
                       MPSMatrix* right, bool transRight, MPSMatrix* result, NSUInteger rows, NSUInteger cols,
                       NSUInteger interior, double alpha, double beta, NSUInteger batchStart, NSUInteger batchCount) {
    MPSMatrixMultiplication* kernel = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                        transposeLeft:transLeft
                                                                       transposeRight:transRight
                                                                           resultRows:rows
                                                                        resultColumns:cols
                                                                      interiorColumns:interior
                                                                                alpha:alpha
                                                                                 beta:beta];
    kernel.batchStart = batchStart;
    kernel.batchSize = batchCount;
    [kernel encodeToCommandBuffer:commandBuffer leftMatrix:left rightMatrix:right resultMatrix:result];
}

// Metal execution contract of the MPS helpers: they are eager helpers of the host (CPU-artifact) backend. Operands
// are host NDArray buffers copied into shared MTLBuffers, and the result is copied back into the output's host
// buffer before the helper returns; the caller (and every op after it) reads that host buffer directly, with no
// Metal fence, event or stream to wait on. The blocking wait is therefore the completion point of the op, not a
// stray synchronization. The helpers never run under CUDA-graph capture or DSP replay: Apple GPU execution through
// the DSP is produced by the MLX KernelSpec lane (kEngineMlx, graph/cpu/MlxGraphBackend.cpp), which rebuilds its
// graph from live MLX arrays on every call rather than capturing a persistent replay object, and no
// MTLSharedEvent / completion-handler path exists in this codebase to hand completion to.
static void commitAndWait(id<MTLCommandBuffer> commandBuffer) {
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
        NSString* reason = commandBuffer.error != nil ? [commandBuffer.error localizedDescription] : nil;
        THROW_EXCEPTION(reason != nil ? [reason UTF8String] : "MPS gemm: command buffer did not complete");
    }
}

// ===========================================================================
// matmul (CONTRACT/1): moved to the composed delegation builder. MPSMatrixMultiplication natively
// takes transposeLeft/transposeRight flags (like cblas's CBLAS_TRANSPOSE), so MpsMatmulPrimitive
// reads the resolved call's "transpose" attribute directly instead of binding a transposedLastTwo
// view -- no OperandBinding at all, the "preferred, no copy" shape DelegationBackend.h documents.
// capability() keeps the removed PLATFORM_CHECK's admission exactly (mpsOperandRejection's dense
// C-order + FLOAT32 proof, equal rank >= 2, shape contraction, the kMpsMinGemmWork CPU-crossover
// guard); run() keeps the removed PLATFORM_IMPL's buffer staging and MPSMatrixMultiplication encode
// verbatim, with alpha/beta hardcoded to 1/0 (bare CONTRACT/1's structural guarantee -- an
// alpha/beta-scaled or biased GEMM is a CONTRACT_EPILOGUE/1 call, handled by the fused-epilogue
// row above, not here).
// ===========================================================================

// contract_presentation: the executor reshapes every contraction
// operand to rank 2 [rows, cols] (batch 1) or rank 3 [b, rows, cols] (b in {1, batch}; b == 1 marks
// an operand SHARED across the batch -- a rank-2 weight against a batched activation arrives as
// [1, K, N]). Unlike AccelerateMatmulPrimitive (acceleratePrimitives.cpp), which loops its own
// per-call cblas_sgemm pointers and can safely re-read a b == 1 operand with a zero stride, this
// primitive declines an asymmetric batch (one operand shared, the other not) in capability():
// MPSMatrixMultiplication's batchStart/batchSize encode one shared batch count across left, right
// and result, and this host has no way to verify Apple's kernel broadcasts a mismatched left/right
// matrix count rather than reading out of bounds. Per the dispatch brief ("if a vendor cannot
// handle a case, reject it in capability(); never route around it"), only batch == 1 (both
// operands rank 2) or aBatch == bBatch == cBatch (both already fully batched) are admitted; the
// shared-weight-against-batched-activation case stays native here.
static bool mpsMatmulPresentationOk(NDArray* a, NDArray* b, NDArray* c, LongType& batch) {
    const int rank = c->rankOf();
    if (rank != 2 && rank != 3) return false;
    if (a->rankOf() != rank || b->rankOf() != rank) return false;
    const LongType aBatch = rank == 3 ? a->sizeAt(0) : 1;
    const LongType bBatch = rank == 3 ? b->sizeAt(0) : 1;
    const LongType cBatch = rank == 3 ? c->sizeAt(0) : 1;
    if (aBatch != cBatch || bBatch != cBatch) return false;  // no asymmetric (shared-operand) broadcast
    batch = cBatch;
    return true;
}

// ============================================================================
// matmul (CONTRACT/1, CONTRACT_EPILOGUE/1 LINEAR): moved to the composed delegation builder.
// MPSMatrixMultiplication natively takes transposeLeft/transposeRight flags (like cblas's
// CBLAS_TRANSPOSE) AND its own alpha/beta scaling, so MpsMatmulPrimitive reads the resolved call's
// "transpose" attribute directly instead of binding a transposedLastTwo view -- no OperandBinding
// at all, the "preferred, no copy" shape DelegationBackend.h documents. capability() keeps the
// removed PLATFORM_CHECK's admission exactly (mpsOperandRejection's dense C-order + FLOAT32 proof,
// equal rank >= 2, shape contraction, the kMpsMinGemmWork CPU-crossover guard); run() keeps the
// removed PLATFORM_IMPL's buffer staging and MPSMatrixMultiplication encode verbatim. alpha/beta
// are read from decodeContractEpilogue when the call is the LINEAR CONTRACT_EPILOGUE/1 row (an
// honest family: MPSMatrixMultiplication's own alpha/beta ARE exactly native's GEMM linear part,
// EpilogueConsumerProfile::appliesAfterLinear = true), else default to the bare CONTRACT/1 row's
// structural guarantee (1, 0). The LINEAR family has no BIAS/RESIDUAL/ACTIVATION member, and each
// CONTRACT_EPILOGUE/1 row's DelegatedOp::epilogue is mpsMatmulEpilogueProfile() (mpsMatmulRows).
// ============================================================================

class MpsMatmulPrimitive final : public kernelspec::VendorPrimitive {
 public:
    const char* name() const override { return "MPS matmul"; }

    std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
        return {"transpose"};
    }

    std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                           const std::vector<NDArray*>& outputs) const override {
        if (!mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return "MPS device unavailable";
        if (inputs.size() < 2 || outputs.size() != 1) return "MPS matmul needs two operands and one result";
        NDArray* a = inputs[0];
        NDArray* b = inputs[1];
        NDArray* c = outputs[0];
        const std::string rejection = mpsUtils::mpsOperandRejection({a, b, c});
        if (!rejection.empty()) return rejection;
        LongType batch = 1;
        if (!mpsMatmulPresentationOk(a, b, c, batch))
            return "matmul needs a rank 2/3 contract presentation with a symmetric batch (no shared-operand "
                   "broadcast -- unverified MPSMatrixMultiplication batch semantics)";
        const auto& transpose = kernelspec::callInts(call, "transpose");
        const bool transA = transpose.at(0) != 0;
        const bool transB = transpose.at(1) != 0;
        const LongType M = transA ? a->sizeAt(-1) : a->sizeAt(-2);
        const LongType K = transA ? a->sizeAt(-2) : a->sizeAt(-1);
        const LongType kB = transB ? b->sizeAt(-1) : b->sizeAt(-2);
        const LongType N = transB ? b->sizeAt(-2) : b->sizeAt(-1);
        if (K != kB || c->sizeAt(-2) != M || c->sizeAt(-1) != N) return "matmul operand shapes do not contract";
        if (batch * M * N * K < kMpsMinGemmWork)
            return "below the GPU crossover; native BLAS is faster for this size";
        return "";
    }

    Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
              const std::vector<NDArray*>& outputs) override {
        NDArray* a = inputs[0];
        NDArray* b = inputs[1];
        NDArray* c = outputs[0];
        const auto& transpose = kernelspec::callInts(call, "transpose");
        const bool transA = transpose.at(0) != 0;
        const bool transB = transpose.at(1) != 0;
        double alpha = 1.0, beta = 0.0;
        kernelspec::EpilogueDescriptor epilogue;
        if (kernelspec::decodeContractEpilogue(call, epilogue)) {
            alpha = epilogue.alpha;
            beta = epilogue.hasBetaTerm ? epilogue.betaTerm : 0.0;
        }

        @autoreleasepool {
            auto& manager = mpsUtils::MPSDeviceManager::getInstance();
            id<MTLDevice> device = manager.getDevice();
            const NSUInteger M = static_cast<NSUInteger>(c->sizeAt(-2));
            const NSUInteger N = static_cast<NSUInteger>(c->sizeAt(-1));
            const NSUInteger K = static_cast<NSUInteger>(transA ? a->sizeAt(-2) : a->sizeAt(-1));
            const NSUInteger batch = static_cast<NSUInteger>(c->rankOf() == 3 ? c->sizeAt(0) : 1);

            // The built kernel object and the three (bufferless) matrix descriptors: construction
            // cost (pipeline/shader setup) is amortized across every call sharing this call's
            // fingerprint (shapes, transpose flags, alpha/beta -- the LINEAR row's own attribute
            // values are part of the resolved call, hence the fingerprint, so a different alpha/beta
            // call gets its own artifact). Never an MTLBuffer: those are allocated fresh below and
            // bound into new MPSMatrix wrappers around the cached descriptors every run.
            Artifact& artifact = _cache.getOrBuild(call, [&]() {
                Artifact built;
                built.leftDescriptor = packedMatrixDescriptor(static_cast<NSUInteger>(a->sizeAt(-2)),
                                                              static_cast<NSUInteger>(a->sizeAt(-1)), batch);
                built.rightDescriptor = packedMatrixDescriptor(static_cast<NSUInteger>(b->sizeAt(-2)),
                                                               static_cast<NSUInteger>(b->sizeAt(-1)), batch);
                built.resultDescriptor = packedMatrixDescriptor(M, N, batch);
                built.kernel = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                   transposeLeft:transA
                                                                  transposeRight:transB
                                                                      resultRows:M
                                                                   resultColumns:N
                                                                 interiorColumns:K
                                                                           alpha:alpha
                                                                            beta:beta];
                built.kernel.batchStart = 0;
                built.kernel.batchSize = batch;
                return built;
            });

            const NSUInteger aBytes = static_cast<NSUInteger>(a->lengthOf()) * sizeof(float);
            const NSUInteger bBytes = static_cast<NSUInteger>(b->lengthOf()) * sizeof(float);
            const NSUInteger cBytes = static_cast<NSUInteger>(c->lengthOf()) * sizeof(float);
            id<MTLBuffer> aBuffer = sharedBuffer(device, aBytes);
            id<MTLBuffer> bBuffer = sharedBuffer(device, bBytes);
            id<MTLBuffer> cBuffer = sharedBuffer(device, cBytes);
            std::memcpy([aBuffer contents], a->buffer(), aBytes);
            std::memcpy([bBuffer contents], b->buffer(), bBytes);
            if (beta != 0.0)
                std::memcpy([cBuffer contents], c->buffer(), cBytes);
            else
                std::memset([cBuffer contents], 0, cBytes);

            // Fresh MPSMatrix wrappers every run (cheap: just a buffer + the cached descriptor).
            MPSMatrix* left = [[MPSMatrix alloc] initWithBuffer:aBuffer descriptor:artifact.leftDescriptor];
            MPSMatrix* right = [[MPSMatrix alloc] initWithBuffer:bBuffer descriptor:artifact.rightDescriptor];
            MPSMatrix* result = [[MPSMatrix alloc] initWithBuffer:cBuffer descriptor:artifact.resultDescriptor];

            id<MTLCommandBuffer> commandBuffer = manager.createCommandBuffer();
            if (commandBuffer == nil) THROW_EXCEPTION("MPS matmul: no command buffer");
            [artifact.kernel encodeToCommandBuffer:commandBuffer leftMatrix:left rightMatrix:right resultMatrix:result];
            commitAndWait(commandBuffer);
            std::memcpy(c->buffer(), [cBuffer contents], cBytes);
        }
        return Status::OK;
    }

 private:
    // Retained under this file's existing ARC convention (every id<...> local above is an
    // ARC-managed strong reference with no manual retain/release); never an MTLBuffer.
    struct Artifact {
        MPSMatrixDescriptor* leftDescriptor = nil;
        MPSMatrixDescriptor* rightDescriptor = nil;
        MPSMatrixDescriptor* resultDescriptor = nil;
        MPSMatrixMultiplication* kernel = nil;
    };
    kernelspec::DelegationArtifactCache<Artifact> _cache;
};

kernelspec::VendorPrimitive& mpsMatmulPrimitive() {
    static MpsMatmulPrimitive primitive;
    return primitive;
}

// LINEAR only: no bias, no activation, no residual -- MPSMatrixMultiplication has no fused bias or
// activation path, only the alpha/beta scaling every GEMM call already takes. appliesAfterLinear =
// true is the honest declaration that lets eagerContractEpilogueMappings generate the LINEAR row at
// all (ContractRegion.cpp's profile-driven overload only adds EpilogueFamily::LINEAR when this bit
// is set); bias stays false and activations stays 0 (its defaults), so no BIAS/ACTIVATION family is
// ever generated for this profile.
const kernelspec::EpilogueConsumerProfile& mpsMatmulEpilogueProfile() {
    static const kernelspec::EpilogueConsumerProfile profile = [] {
        kernelspec::EpilogueConsumerProfile p;
        p.consumer = "MPS matmul";
        p.appliesAfterLinear = true;
        p.storage = mpsUtils::mpsStorage();
        return p;
    }();
    return profile;
}

// ===========================================================================
// batched_gemm (CONTRACT_LIST/1, ADR-0159 Section 5 G5). The hand PLATFORM_IMPL/CHECK pair is gone:
// the common core projects the operand-list contraction (RowDispatch.cpp's
// projectContractListRegion) and this primitive reads pairs, extents, transposes and the alpha/beta
// positions from kernelspec::decodeContractListRegion(call) -- never an iArg or the input width.
//   operands: A_0..A_{p-1}, B_0..B_{p-1}, alpha, beta (each empty, one value, or one per pair)
//   results : C_0..C_{p-1} [M, N], C_e = alpha_e * op(A_e) op(B_e) + beta_e * 0
// batched_gemm has no C input: native nullifies every output and, as reference BLAS, reads that
// zero C only when beta != 0. So the staged C is beta_e * 0 (zero, or NaN for a non-finite beta),
// never the output buffer's prior content. Every operand is its logical [rows, cols] matrix; only
// 'f'-packed operands are admitted (raw column-major reading == logical shape). A column-major
// M x N block is the row-major N x M block of C^T, and
//   C^T = alpha * op(B)^T op(A)^T + beta * C^T,
// so the kernel runs row-major with left = B's buffer (rows B.sizeAt(1), cols B.sizeAt(0),
// transposeLeft = transB) and right = A's buffer (rows A.sizeAt(1), cols A.sizeAt(0),
// transposeRight = transA), result N x M, interior K. The region guarantees every pair has the same
// shapes, so all pairs stage into one batched MPSMatrix and each run of pairs sharing (alpha,
// beta == 0) is ONE MPSMatrixMultiplication over that run's batchStart/batchSize: a beta == 0 run
// encodes kernel beta 0 (C not read, as native), any other run kernel beta 1 over the staged
// beta_e * 0. FLOAT32 only: mpsOperandRejection admits FLOAT32, and MPS does not document the
// accumulator precision of its float16 GEMM, which native fixes at FLOAT32 (AggregateType), so a HALF
// row would assert a contract this vendor cannot be shown to meet. alpha == 0 is declined (native
// forms no product; this kernel would form 0 * (A.B), NaN for non-finite A/B). An empty alpha/beta
// is the BLAS default 1 / 0 (contractListScalar).
// UNVERIFIED on this host: no Apple toolchain or compile database exists for MPS.
// ===========================================================================

// Whether the double v survives a round trip through float unchanged: the only values MPS's float alpha/beta
// carry as native applies them (native scales in promote(AccT, the scalars' dtype), so a DOUBLE scalar is
// applied in DOUBLE). NaN and +-inf narrow to themselves; a finite value outside the float range is rejected
// before any cast, which would be undefined for it.
static bool mpsBatchedGemmScalarExactInFloat(double v) {
    if (v != v || std::isinf(v)) return true;
    if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) return false;
    return static_cast<double>(static_cast<float>(v)) == v;
}

// The CONTRACT_LIST/1 region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::ContractListRegion& mpsBatchedGemmRegion(const ResolvedProgramCall& call,
                                                                  kernelspec::DelegationCallState& state) {
    return state.region<kernelspec::ContractListRegion>(
        call, [](const ResolvedProgramCall& c) { return kernelspec::decodeContractListRegion(c); });
}

class MpsBatchedGemmPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
    const char* name() const override { return "MPS batched_gemm"; }

    std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
        return kernelspec::contractListAttributeReads();
    }

    std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                           const std::vector<NDArray*>& outputs,
                           kernelspec::DelegationCallState& state) const override {
        if (!mpsUtils::MPSDeviceManager::getInstance().isAvailable()) return "MPS device unavailable";
        const kernelspec::ContractListRegion& region = mpsBatchedGemmRegion(call, state);
        if (!region.ok()) return region.reason;
        if (inputs.size() != static_cast<size_t>(2 * region.pairs + 2) ||
            outputs.size() != static_cast<size_t>(region.pairs))
            return "the operand-list call binds another operand count";
        NDArray* alphas = inputs[static_cast<size_t>(region.alphaInput)];
        NDArray* betas = inputs[static_cast<size_t>(region.betaInput)];
        std::string reason = kernelspec::contractListScalarsReason(alphas, region.pairs, "alpha");
        if (reason.empty()) reason = kernelspec::contractListScalarsReason(betas, region.pairs, "beta");
        if (!reason.empty()) return reason;
        // MPS reads float alpha/beta: a scalar float cannot hold exactly would be narrowed in run(), where
        // native applies it in its own (wider) type, so it is declined rather than narrowed.
        for (int p = 0; p < region.pairs; p++) {
            const double alphaValue = kernelspec::contractListScalar(alphas, p, 1.0);
            const double betaValue = kernelspec::contractListScalar(betas, p, 0.0);
            if (!mpsBatchedGemmScalarExactInFloat(alphaValue))
                return "an alpha value is not exactly representable in MPS's float; native applies it in its own type";
            if (!mpsBatchedGemmScalarExactInFloat(betaValue))
                return "a beta value is not exactly representable in MPS's float; native applies it in its own type";
            if (alphaValue == 0.0)
                return "alpha == 0: native forms no product (reference BLAS); MPS would form 0 * (A.B)";
        }
        if (region.m <= 0 || region.n <= 0 || region.k <= 0) return "an extent is empty";

        const std::vector<LongType> aShape = region.transposeA ? std::vector<LongType>{region.k, region.m}
                                                               : std::vector<LongType>{region.m, region.k};
        const std::vector<LongType> bShape = region.transposeB ? std::vector<LongType>{region.n, region.k}
                                                               : std::vector<LongType>{region.k, region.n};
        const std::vector<LongType> cShape = {region.m, region.n};
        const auto packedF = [](NDArray* x) { return x->ordering() == 'f' && isPackedLegacyShape(x->shapeInfo()); };
        for (int p = 0; p < region.pairs; p++) {
            NDArray* a = inputs[static_cast<size_t>(region.leftInput(p))];
            NDArray* b = inputs[static_cast<size_t>(region.rightInput(p))];
            NDArray* c = outputs[static_cast<size_t>(region.output(p))];
            // Central MPS dtype admission only (STRIDED: no layout opinion from the central rule --
            // these matrices are read packed column-major, proven by `packedF` next).
            reason = mpsUtils::mpsOperandRejection({a, b, c}, {}, kernelspec::VendorLayoutRule::STRIDED);
            if (!reason.empty()) return reason;
            if (!a->isSameShape(aShape) || !b->isSameShape(bShape) || !c->isSameShape(cShape))
                return "a pair's matrices do not have the region's [M, K] x [K, N] -> [M, N] shapes";
            if (!packedF(a) || !packedF(b) || !packedF(c)) return "MPSMatrix column-major staging needs 'f'-packed operands";
        }
        if (static_cast<LongType>(region.pairs) * region.m * region.n * region.k < kMpsMinGemmWork)
            return "below the GPU crossover; native BLAS is faster for this size";
        return "";
    }

    Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
               const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
        // The region capability() decoded for this call.
        const kernelspec::ContractListRegion& region = mpsBatchedGemmRegion(call, state);
        if (!region.ok()) THROW_EXCEPTION(("MPS batched_gemm: " + region.reason).c_str());
        const int pairs = region.pairs;
        const bool transA = region.transposeA, transB = region.transposeB;
        NDArray* alphas = inputs[static_cast<size_t>(region.alphaInput)];
        NDArray* betas = inputs[static_cast<size_t>(region.betaInput)];
        NDArray* firstA = inputs[static_cast<size_t>(region.leftInput(0))];
        NDArray* firstB = inputs[static_cast<size_t>(region.rightInput(0))];
        const NSUInteger M = static_cast<NSUInteger>(region.m);
        const NSUInteger K = static_cast<NSUInteger>(region.k);
        const NSUInteger N = static_cast<NSUInteger>(region.n);
        const NSUInteger aLength = static_cast<NSUInteger>(firstA->lengthOf());
        const NSUInteger bLength = static_cast<NSUInteger>(firstB->lengthOf());
        const NSUInteger cLength = M * N;

        std::vector<double> alpha(static_cast<size_t>(pairs));
        std::vector<float> beta(static_cast<size_t>(pairs));
        // capability() declined every alpha/beta float cannot hold exactly, so these conversions change no value
        for (int p = 0; p < pairs; p++) {
            alpha[static_cast<size_t>(p)] = static_cast<double>(
                static_cast<float>(kernelspec::contractListScalar(alphas, p, 1.0)));
            beta[static_cast<size_t>(p)] = static_cast<float>(kernelspec::contractListScalar(betas, p, 0.0));
        }

        @autoreleasepool {
            auto& manager = mpsUtils::MPSDeviceManager::getInstance();
            id<MTLDevice> device = manager.getDevice();
            const NSUInteger batch = static_cast<NSUInteger>(pairs);
            id<MTLBuffer> aBuffer = sharedBuffer(device, batch * aLength * sizeof(float));
            id<MTLBuffer> bBuffer = sharedBuffer(device, batch * bLength * sizeof(float));
            id<MTLBuffer> cBuffer = sharedBuffer(device, batch * cLength * sizeof(float));
            auto* aDevice = static_cast<float*>([aBuffer contents]);
            auto* bDevice = static_cast<float*>([bBuffer contents]);
            auto* cDevice = static_cast<float*>([cBuffer contents]);
            for (int p = 0; p < pairs; p++) {
                NDArray* pairA = inputs[static_cast<size_t>(region.leftInput(p))];
                NDArray* pairB = inputs[static_cast<size_t>(region.rightInput(p))];
                std::memcpy(aDevice + p * aLength, pairA->buffer(), aLength * sizeof(float));
                std::memcpy(bDevice + p * bLength, pairB->buffer(), bLength * sizeof(float));
                // native's C is the nullified output: beta * 0 when beta != 0, unread otherwise.
                const float b = beta[static_cast<size_t>(p)];
                float* staged = cDevice + p * cLength;
                if (b == 0.0f) {
                    std::memset(staged, 0, cLength * sizeof(float));
                } else {
                    const float zeroTerm = b * 0.0f;
                    for (NSUInteger i = 0; i < cLength; i++) staged[i] = zeroTerm;
                }
            }

            MPSMatrix* left = packedMatrices(bBuffer, static_cast<NSUInteger>(firstB->sizeAt(1)),
                                            static_cast<NSUInteger>(firstB->sizeAt(0)), batch);
            MPSMatrix* right = packedMatrices(aBuffer, static_cast<NSUInteger>(firstA->sizeAt(1)),
                                             static_cast<NSUInteger>(firstA->sizeAt(0)), batch);
            MPSMatrix* result = packedMatrices(cBuffer, N, M, batch);

            id<MTLCommandBuffer> commandBuffer = manager.createCommandBuffer();
            if (commandBuffer == nil) THROW_EXCEPTION("MPS batched_gemm: no command buffer");
            // One kernel per run of pairs sharing (alpha, beta == 0): a single run for the usual
            // scalar alpha/beta.
            for (int start = 0; start < pairs;) {
                const bool betaZero = beta[static_cast<size_t>(start)] == 0.0f;
                int end = start + 1;
                while (end < pairs && alpha[static_cast<size_t>(end)] == alpha[static_cast<size_t>(start)] &&
                       (beta[static_cast<size_t>(end)] == 0.0f) == betaZero)
                    end++;
                encodeGemm(device, commandBuffer, left, transB, right, transA, result, N, M, K,
                           alpha[static_cast<size_t>(start)], betaZero ? 0.0 : 1.0, static_cast<NSUInteger>(start),
                           static_cast<NSUInteger>(end - start));
                start = end;
            }
            commitAndWait(commandBuffer);
            for (int p = 0; p < pairs; p++)
                std::memcpy(outputs[static_cast<size_t>(region.output(p))]->buffer(), cDevice + p * cLength,
                            cLength * sizeof(float));
        }
        return Status::OK;
    }
};

kernelspec::VendorPrimitive& mpsBatchedGemmPrimitive() {
    static MpsBatchedGemmPrimitive primitive;
    return primitive;
}

namespace {
// CONTRACT_LIST/1 on the same mps.matmul API: one row per mpsUtils::mpsStorage() type, accumulated at
// the matmul GEMM accumulator (see the exclusion note on mpsStorage for why HALF is not in the table).
std::vector<kernelspec::DelegatedOp> mpsBatchedGemmRows() {
    std::vector<kernelspec::DelegatedOp> rows;
    for (DataType storage : mpsUtils::mpsStorage())
        rows.push_back(kernelspec::delegate(
            kernelspec::contractListMapping("mps.matmul", "MatMulList", 1, storage,
                                            kernelspec::matmulGemmAccumulator(storage, storage, storage)),
            mpsBatchedGemmPrimitive()));
    return rows;
}

std::vector<kernelspec::DelegatedOp> mpsMatmulRows() {
    std::vector<kernelspec::DelegatedOp> rows;
    for (DataType storage : mpsUtils::mpsStorage()) {
        const DataType accumulator = kernelspec::matmulGemmAccumulator(storage, storage, storage);
        rows.push_back(kernelspec::delegate(
            kernelspec::eagerContractMapping("mps.matmul", "MatMul", 1, storage, accumulator, true),
            mpsMatmulPrimitive()));
        // CONTRACT_EPILOGUE/1: the only family mpsMatmulEpilogueProfile() ever yields is LINEAR (bias =
        // false, activations = 0), which eagerContractEpilogueMappings projects with 2 operands (no
        // bias operand) -- the same primitive and empty bindings as the bare row above. The row's
        // DelegatedOp::epilogue is the profile the central admission checks the region's own epilogue against.
        for (auto& row : kernelspec::eagerContractEpilogueMappings("mps.matmul", "MatMulEpilogue", 1, storage,
                                                                   accumulator, true, mpsMatmulEpilogueProfile())) {
            kernelspec::DelegatedOp op = kernelspec::delegate(std::move(row), mpsMatmulPrimitive());
            op.epilogue = &mpsMatmulEpilogueProfile();
            rows.push_back(std::move(op));
        }
    }
    return rows;
}

kernelspec::DeviceProfile mpsBlasDeviceProfile() {
    kernelspec::DeviceProfile device;
    device.engine = "MPS";
    device.deviceId = "mps:0";
    device.ordinal = 0;
    device.hostMemory = true;
    device.storageTypes = mpsUtils::mpsStorage();
    device.computeTypes = mpsUtils::mpsStorage();
    device.apis = {{"mps.matmul", 1}, {"mps.conv", 1}};
    return device;
}

std::vector<kernelspec::DelegatedOp> mpsBlasOps() {
    std::vector<kernelspec::DelegatedOp> rows = mpsMatmulRows();
    for (kernelspec::DelegatedOp& row : mpsBatchedGemmRows()) rows.push_back(row);
    // mps.conv (CONVOLUTION/1): conv2d forward (mps_conv.mm's mpsConvolutionRows).
    for (kernelspec::DelegatedOp& row : mpsConvolutionRows()) rows.push_back(row);
    return rows;
}
}  // namespace

[[maybe_unused]] const bool kMpsBlasDelegationBackendRegistered = kernelspec::registerDelegationBackendProvider(
    "MPS", samediff::Engine::ENGINE_MPS, &mpsBlasDeviceProfile, &mpsBlasOps);

#endif  // HAVE_MPS

}  // namespace platforms
}  // namespace ops
}  // namespace sd
