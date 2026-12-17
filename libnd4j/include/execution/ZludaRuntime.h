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
// ZLUDA Runtime Utilities
// Provides runtime detection and initialization for ZLUDA transpiler support
//

#ifndef SD_ZLUDA_RUNTIME_H
#define SD_ZLUDA_RUNTIME_H

#ifdef ZLUDA_USE_ONEDNN
#include <config.h>
#endif

#include <execution/Engine.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <cstring>

namespace sd {
namespace zluda {

/**
 * Check if this native artifact was built with its bundled ZLUDA runtime.
 *
 * @return true if ZLUDA runtime appears to be available
 */
inline bool isZludaRuntimeAvailable() {
#if defined(HAVE_ZLUDA)
    return true;
#else
    return false;
#endif
}

/**
 * Report whether this native artifact provides the NVIDIA cuSolver ABI.
 *
 * ZLUDA does not currently implement cuSolver. Keeping this capability at the
 * native backend boundary prevents ordinary CUDA-compatible launch contexts
 * from probing an unsupported optional library.
 */
inline bool supportsCusolver() {
#if defined(HAVE_ZLUDA)
    return false;
#else
    return true;
#endif
}

/**
 * Report whether this native artifact's cuBLAS lets a handle's atomics mode be set.
 *
 * ZLUDA's libcublas (v7-preview.8) exports cublasSetAtomicsMode, but the function returns
 * CUBLAS_STATUS_NOT_SUPPORTED without reaching rocBLAS (its whole body is `mov $0xf,%eax; ret`), so the knob
 * is not exposed there and rocBLAS keeps its own atomics default. NVIDIA's cuBLAS exposes it, and every handle
 * libnd4j creates is set to CUBLAS_ATOMICS_NOT_ALLOWED. Callers set the mode only where this reports true.
 */
inline bool supportsCublasAtomicsMode() {
#if defined(HAVE_ZLUDA)
    return false;
#else
    return true;
#endif
}

/**
 * Report whether this native artifact's cuBLASLt lets a matmul preference restrict the split-K reduction schemes.
 *
 * ZLUDA's libcublaslt (v7-preview.8) forwards only the search-mode and workspace-size preferences to hipBLASLt and
 * returns CUBLAS_STATUS_NOT_SUPPORTED for CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, so the knob is not exposed
 * there and hipBLASLt keeps its own reduction schemes. NVIDIA's cuBLASLt exposes it. Callers restrict the schemes
 * only where this reports true.
 */
constexpr bool supportsCublasLtReductionSchemeMask() {
#if defined(HAVE_ZLUDA)
    return false;
#else
    return true;
#endif
}

/**
 * Report whether this native artifact's cuBLAS accepts CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION.
 *
 * NVIDIA's cuBLAS documents the flag as OR-able onto any cublasMath_t (CUBLAS_DEFAULT_MATH, the TF32 tensor-op
 * mode and CUBLAS_PEDANTIC_MATH alike). ZLUDA's libcublas maps the math mode onto rocBLAS and does not expose
 * this flag (u-cublas-knobs F-B: PEDANTIC-mode setting already returns CUBLAS_STATUS_NOT_SUPPORTED there), so
 * rocBLAS/hipBLASLt keep their own reduction defaults and closing that gap needs ZLUDA to implement the knob.
 * Callers OR the flag only through cublasHandleMathMode, which reads this.
 */
constexpr bool supportsCublasReducedPrecisionReductionFlag() {
#if defined(HAVE_ZLUDA)
    return false;
#else
    return true;
#endif
}

/**
 * Report whether this native artifact's cuBLAS accepts CUBLAS_PEDANTIC_MATH.
 *
 * ZLUDA's cublasSetMathMode translates the mode through exactly two arms
 * (zluda_blas/src/impl.rs's FromCuda<cublasMath_t> for rocblas_math_mode: CUBLAS_DEFAULT_MATH ->
 * rocblas_default_math, CUBLAS_TF32_TENSOR_OP_MATH -> rocblas_xf32_xdl_math_op) and returns
 * CUBLAS_STATUS_NOT_SUPPORTED for every other value — CUBLAS_PEDANTIC_MATH and any flag-OR'd value
 * included. rocBLAS itself has no pedantic math mode, so there is nothing the translation could map
 * it to. Callers whose deterministic window asks for PEDANTIC state the refusal where this reports
 * false (the correctness contract behind it: this artifact's GEMM is VENDOR-ordered, ContractionUlpBounds.h
 * nativeContractionOrder, held to the worst-case contraction envelope and never assumed deterministic).
 */
constexpr bool supportsCublasPedanticMathMode() {
#if defined(HAVE_ZLUDA)
    return false;
#else
    return true;
#endif
}

/**
 * Set the rocBLAS atomics default the ZLUDA path's GEMM handles inherit, when the process carries no
 * explicit choice.
 *
 * rocBLAS runs with atomics ALLOWED by default (AMD's own statement, rocBLAS issue #1459: "Atomic
 * operations are enabled by default in current and previous releases of rocBLAS and functions using
 * atomic operations may not provide deterministic results"), so a ZLUDA GEMM is not deterministic
 * today. The documented per-process route is the ROCBLAS_DEFAULT_ATOMICS_MODE environment variable
 * (rocBLAS 5.9 env-variables page: "Sets the default atomics mode during the creation of
 * rocblas_handle"; 0 = rocblas_atomics_not_allowed). ZLUDA's cublasCreate_v2 creates its internal
 * rocblas_handle through rocblas_create_handle (zluda_blas/src/impl.rs create_v2), so the variable,
 * set before the first cublasCreate_v2, reaches every handle the ZLUDA artifact builds without
 * depending on any ZLUDA private layout — cublasSetAtomicsMode itself is the NOT_SUPPORTED stub
 * (u-cublas-knobs F-B), and rocblas_set_atomics_mode is not in ZLUDA's rocBLAS vtable.
 *
 * The variable is only ever set when the process carries none of its own (a caller's explicit
 * rocBLAS atomics choice is never clobbered). Returns 1 when this call set it to 0, 2 when the
 * process already carried a value, and 0 where the knob is not applicable (no ZLUDA, or not the AMD
 * target). Idempotent: call it at every cublas-creation site before the create.
 */
inline int configureRocblasAtomicsDefault() {
#if defined(HAVE_ZLUDA) && defined(ZLUDA_TARGET_AMD)
    const char* carried = getenv("ROCBLAS_DEFAULT_ATOMICS_MODE");
    if (carried != nullptr && carried[0] != '\0') return 2;
#if defined(_WIN32)
    return _putenv("ROCBLAS_DEFAULT_ATOMICS_MODE=0") == 0 ? 1 : 0;
#else
    return setenv("ROCBLAS_DEFAULT_ATOMICS_MODE", "0", 1) == 0 ? 1 : 0;
#endif
#else
    return 0;
#endif
}

/**
 * The math mode every cublasSetMathMode call on a handle libnd4j owns sets: the caller's base mode with
 * CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION OR'd in where the artifact exposes it
 * (supportsCublasReducedPrecisionReductionFlag; the plain base mode on ZLUDA).
 *
 * Without the flag, cuBLAS may reduce split-K partials in the OUTPUT type when it is narrower than the
 * compute type (HALF or BF16 output under CUBLAS_COMPUTE_32F) — the narrower intermediate ADR-0184 §5
 * forbids. Tensor cores stay allowed: the OR changes only where the split-K partials live, never whether
 * the tensor-op algorithms run, and TF32 remains only where the caller already opted in.
 *
 * This is the ONE place the flag is applied: every cublasSetMathMode site routes its mode argument
 * through it (the source contract test reads every site and holds each to this rule).
 */
inline cublasMath_t cublasHandleMathMode(cublasMath_t base) {
#if defined(HAVE_ZLUDA)
    return base;
#else
    return static_cast<cublasMath_t>(static_cast<unsigned int>(base)
        | static_cast<unsigned int>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
#endif
}

/**
 * Return the target encoded in this native artifact.
 *
 * @return The detected engine type, or ENGINE_CPU if ZLUDA is not available
 */
inline samediff::Engine detectZludaBackend() {
#if defined(HAVE_ZLUDA)
#if defined(ZLUDA_TARGET_AMD)
    return samediff::ENGINE_ZLUDA_AMD;
#elif defined(ZLUDA_TARGET_INTEL)
    return samediff::ENGINE_ZLUDA_INTEL;
#else
    // Default to AMD if no specific target was configured
    return samediff::ENGINE_ZLUDA_AMD;
#endif

#else
    return samediff::ENGINE_CPU;
#endif
}

/**
 * Check if a specific ZLUDA feature is supported.
 * This can be used to check for runtime feature availability.
 *
 * @param featureName The name of the feature to check
 * @return true if the feature is supported
 */
inline bool isFeatureSupported(const char* featureName) {
#if defined(HAVE_ZLUDA)
    if (featureName == nullptr) {
        return false;
    }

    // Check for MIOpen support (AMD DNN library)
    if (std::strcmp(featureName, "miopen") == 0 || std::strcmp(featureName, "MIOPEN") == 0) {
#if defined(HAVE_MIOPEN)
        return true;
#else
        return false;
#endif
    }

    // Check for oneDNN support (Intel DNN library)
    if (std::strcmp(featureName, "onednn") == 0 || std::strcmp(featureName, "ONEDNN") == 0) {
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN && defined(ZLUDA_USE_ONEDNN)
        return true;
#else
        return false;
#endif
    }

    // Check for ROCm/HIP support
    if (std::strcmp(featureName, "rocm") == 0 || std::strcmp(featureName, "hip") == 0) {
#if defined(ZLUDA_TARGET_AMD)
        return true;
#else
        return false;
#endif
    }

    // Check for Level Zero support
    if (std::strcmp(featureName, "level_zero") == 0 || std::strcmp(featureName, "levelzero") == 0) {
#if defined(ZLUDA_TARGET_INTEL)
        return true;
#else
        return false;
#endif
    }

    return false;
#else
    return false;
#endif
}

/**
 * Get the ZLUDA target backend name as a string.
 *
 * @return "AMD", "INTEL", or "NONE" if ZLUDA is not configured
 */
inline const char* getZludaTargetName() {
#if defined(HAVE_ZLUDA)
#if defined(ZLUDA_TARGET_AMD)
    return "AMD";
#elif defined(ZLUDA_TARGET_INTEL)
    return "INTEL";
#else
    return "UNKNOWN";
#endif
#else
    return "NONE";
#endif
}

/**
 * Initialize ZLUDA runtime.
 * This should be called early in application startup when using ZLUDA.
 * Currently this is a no-op but may be extended for future initialization needs.
 */
inline void initializeZludaRuntime() {
#if defined(HAVE_ZLUDA)
    // Future: Add any ZLUDA-specific initialization here
    // For now, ZLUDA initialization is handled by the library loader
#endif
}

/**
 * Get ZLUDA version information if available.
 *
 * @return Version string or "unknown" if not available
 */
inline const char* getZludaVersion() {
#if defined(HAVE_ZLUDA)
    // ZLUDA doesn't currently expose a version API
    // This could be extended to query the ZLUDA library
    return "unknown";
#else
    return "not_installed";
#endif
}

}  // namespace zluda
}  // namespace sd

#endif  // SD_ZLUDA_RUNTIME_H
