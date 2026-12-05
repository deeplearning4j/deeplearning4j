/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership and licensing.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_HELPERS_DECODE_VERIFICATION_SCAN_H
#define LIBND4J_HELPERS_DECODE_VERIFICATION_SCAN_H

#include <system/common.h>

namespace sd {
class NDArray;
class LaunchContext;

namespace ops {
namespace helpers {

// Row validity codes for the decode verification scan. The values MIRROR the
// CUDA multi-row argmax kernel's file-local kArgmaxRowValid / kArgmaxRowNaN /
// kArgmaxRowNoCandidate (helpers/cuda/autoregressive_decode.cu) -- one contract
// per backend, the same numeric spellings.
static constexpr LongType kVerifyRowValid = 0;        // an unmasked, non-NaN maximum exists
static constexpr LongType kVerifyRowNaN = 1;          // some value of the FULL row is NaN
static constexpr LongType kVerifyRowNoCandidate = 2;  // no NaN, and every column is masked

/**
 * Greedy verification-row scan under the tokenSample argmax contract
 * (cpu/token_sample.cpp's row rule, the contract helpers::cpuArgmax and the
 * CUDA multi-row argmax kernel implement): the candidate starts at the storage
 * dtype's mask sentinel and only a strictly larger value replaces it, so ties
 * keep the FIRST vocabulary index, a masked column is never a candidate, NaN
 * never wins, and a row with no value above the sentinel yields index 0.
 *
 * `logits` carries the rows on its LAST axis (any leading shape; the first
 * `rows` last-axis rows are reported, matching the controller's pointer scan).
 * `argmaxOut` receives the per-row argmax index [0, vocab); `validityOut` the
 * per-row kVerifyRow* code above. Either output pointer may be null to skip
 * that half of the scan.
 *
 * NaN rows: the declared argmax contract is the host scan's (NaN never wins).
 * A device-backed scan computes its index with the declarable argmax op,
 * which is NaN-FIRST under ADR-0182 -- its index for a NaN row may differ from
 * the host scan's 0. That difference is unobservable: the caller's validity
 * gate fails the step on any NaN row before any row's index is read, so
 * whatever the NaN row's index spell is, nothing consumes it.
 *
 * Backend split: a device-resident array is scanned ON the device (Vulkan:
 * the declarable argmax and reduce_max rows dispatched through
 * VulkanEagerExecutor, compact [rows] readbacks only); a host-resident array
 * is scanned on the host. Neither path copies the logits to the host.
 *
 * Defined in the shared decode controller TU
 * (helpers/cpu/autoregressive_decode.cpp), which every artifact admits.
 */
void verificationRowScan(NDArray* logits, LongType rows, LongType* argmaxOut,
                         LongType* validityOut, LaunchContext* context);

#if defined(SD_VULKAN)
/**
 * The Vulkan device half of verificationRowScan: dispatches the declarable
 * argmax / reduce_max rows over the logits' last axis on the execution
 * stream and reads the compact per-row results back. `argmaxOut` receives the
 * declarable argmax's indices, `rowMaxOut` each row's maximum widened to
 * double (NaN for a NaN row under ADR-0182's NaN-first Max; the caller
 * classifies validity from these values with the tokenSample mask rule).
 * Either output pointer may be null. Fails loudly if a dispatch declines.
 *
 * Defined in helpers/vulkan/decode_verification_scan.cpp.
 */
void vulkanVerificationRowScan(NDArray* logits, LongType rows, LongType* argmaxOut,
                               double* rowMaxOut, LaunchContext* context);
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_DECODE_VERIFICATION_SCAN_H
