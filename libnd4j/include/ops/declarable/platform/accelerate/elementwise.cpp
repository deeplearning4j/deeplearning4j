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
// Apple Accelerate framework - Element-wise operations via vDSP
//

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/legacy_transform_edges.h>
#include <system/platform_boilerplate.h>
#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace sd {
namespace ops {
namespace platforms {

#ifdef HAVE_ACCELERATE

//////////////////////////////////////////////////////////////////////////
// Block driver for the expm1 / log1p activations (elu, selu, softplus): vendor(tmp, x + b, count) fills a stack block
// of kFusedBlock elements with a vForce result, then combine(i, tmp[i - b]) reads x[i] and writes z[i] -- each element
// of x is read before its z element is written and never again, so exact in-place calls are safe. Runs on the native
// transform's pool and thread count (Threads::parallel_for), so the single-threaded vForce calls become as parallel
// as native, and the combine re-reads the cache-resident block: one pass over memory, no heap temporaries.
template <typename T, typename Vendor, typename Combine>
static void accelerateExpm1Log1pBlocks(const T* x, LongType length, Vendor vendor, Combine combine) {
    auto func = PRAGMA_THREADS_FOR {
        T tmp[legacyedges::kFusedBlock];
        for (auto b = start; b < stop; b += legacyedges::kFusedBlock) {
            const LongType e = b + legacyedges::kFusedBlock < stop ? b + legacyedges::kFusedBlock : stop;
            vendor(tmp, x + b, static_cast<int>(e - b));
            for (auto i = b; i < e; i++) combine(i, tmp[i - b]);
        }
    };
    samediff::Threads::parallel_for(func, 0, length);
}

// Shared CHECK of elu / selu / softplus: FLOAT32 or DOUBLE, one dtype, shape and order, packed operands that are
// either disjoint or the exact same buffer (accelerateExpm1Log1pBlocks is in-place safe, nothing else is).
static bool accelerateExpm1Log1pCheck(const char* name, graph::Context& block, NDArray* input, NDArray* output) {
    Requirements req(name);
    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG) &&
        req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                       "Only float32 and float64 are supported") &&
        req.expectFalse(input->isEmpty(), "Input must not be empty") &&
        req.expectTrue(legacyedges::elementwiseOperandsUsable(input, output),
                       "Same dtype, shape and order, packed, disjoint or exactly in place");
    req.logTheSuccess();
    return req;
}

// A scalar the vendor compares against or multiplies by (relu/relu6 cutoff, lrelu alpha) is usable in
// the given storage type -- FLOAT32 or DOUBLE, the only types this Accelerate helper admits -- when it
// is not NaN and not subnormal in that type. Mirrors legacyedges::vendorScalarUsable, extended to
// DOUBLE: legacyedges::vendorScalarUsable only tests the FLOAT32-rounded value, and
// legacyedges::exactInStorage / dispatchFloatStorage throw on DOUBLE (they dispatch only the
// bf16/f16/f32 storage types the oneDNN fix-up is instantiated for).
static bool accelerateScalarUsable(DataType dt, double v) {
    if (dt == DataType::DOUBLE) {
        const double a = v < 0.0 ? -v : v;
        return v == 0.0 || a >= std::numeric_limits<double>::min();
    }
    return legacyedges::vendorScalarUsable(static_cast<float>(v));
}

// True when v (always read from T_ARG as a double) is exactly representable in the given storage
// type, so the single rounding Accelerate performs (double -> storage type, once) agrees with every
// rounding path the native op takes. DOUBLE is always exact (same type, no narrowing).
static bool accelerateExactInStorage(DataType dt, double v) {
    if (dt == DataType::DOUBLE) return true;
    return static_cast<double>(static_cast<float>(v)) == v;
}

//////////////////////////////////////////////////////////////////////////
// ReLU activation using vDSP
//////////////////////////////////////////////////////////////////////////

// relu (generic/nn/activations/relu.cpp): z = scalar::RELU(x, cutoff) = x < cutoff ? cutoff : x, with
// cutoff = T_ARG(0) (default 0) held in the input type. NaN stays NaN; -0 stays -0 at cutoff 0.
// vDSP_vthr computes D[n] = A[n] >= *B ? A[n] : *B, the same selection as native for every x that is
// neither NaN (NaN >= threshold is false, so vDSP_vthr returns the threshold, not NaN) nor subnormal
// (flush-to-zero behavior is unspecified); those elements are recomputed natively below.
template <typename T>
static void accelerateReluFixup(NDArray& x, NDArray& z, T cutoff) {
    legacyedges::fixupEdges<T>(
        x, z,
        [](T v) {
            const float f = static_cast<float>(v);
            const float a = f < 0.f ? -f : f;
            return a >= std::numeric_limits<float>::min() && a <= std::numeric_limits<float>::max();
        },
        [cutoff](T v) { return simdOps::RELU<T, T, T>::op(v, cutoff, nullptr); });
}

PLATFORM_IMPL(relu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const LongType length = input->lengthOf();
    const double cutoff = block.numT() > 0 ? T_ARG(0) : 0.0;

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();
        const float threshold = static_cast<float>(cutoff);

        // vDSP_vthr: vector threshold - clips values below threshold to threshold.
        vDSP_vthr(inBuf, 1, &threshold, outBuf, 1, static_cast<vDSP_Length>(length));
        accelerateReluFixup<float>(*input, *output, threshold);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        vDSP_vthrD(inBuf, 1, &cutoff, outBuf, 1, static_cast<vDSP_Length>(length));
        accelerateReluFixup<double>(*input, *output, cutoff);
    }

    return sd::Status::OK;
}

// fixupEdges (inside accelerateReluFixup) re-reads x after vDSP_vthr has written z over the whole
// array, so x and z must be disjoint, packed, same shape/order/dtype -- legacyedges::fixupOperandsUsable
// -- or the fix-up pass would read already-transformed data for an in-place call.
PLATFORM_CHECK(relu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE RELU OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");
    req.expectTrue(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap");
    if (input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE) {
        const double cutoff = block.numT() > 0 ? T_ARG(0) : 0.0;
        req.expectTrue(accelerateExactInStorage(input->dataType(), cutoff), "cutoffExactInStorage");
        req.expectTrue(accelerateScalarUsable(input->dataType(), cutoff), "cutoffNotNanNorSubnormal");
    }

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Tanh activation using vDSP/vForce
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(tanh, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const int length = static_cast<int>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // vvtanhf: vectorized tanh for float
        vvtanhf(outBuf, inBuf, &length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        // vvtanh: vectorized tanh for double
        vvtanh(outBuf, inBuf, &length);
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(tanh, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE TANH OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Sigmoid activation using vDSP/vForce
// sigmoid(x) = 1 / (1 + exp(-x))
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(sigmoid, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const int length = static_cast<int>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // Step 1: negate input -> -x
        float negOne = -1.0f;
        vDSP_vsmul(inBuf, 1, &negOne, outBuf, 1, static_cast<vDSP_Length>(length));

        // Step 2: exp(-x)
        vvexpf(outBuf, outBuf, &length);

        // Step 3: 1 + exp(-x)
        float one = 1.0f;
        vDSP_vsadd(outBuf, 1, &one, outBuf, 1, static_cast<vDSP_Length>(length));

        // Step 4: 1 / (1 + exp(-x))
        vvrecf(outBuf, outBuf, &length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        // Step 1: negate input -> -x
        double negOne = -1.0;
        vDSP_vsmulD(inBuf, 1, &negOne, outBuf, 1, static_cast<vDSP_Length>(length));

        // Step 2: exp(-x)
        vvexp(outBuf, outBuf, &length);

        // Step 3: 1 + exp(-x)
        double one = 1.0;
        vDSP_vsaddD(outBuf, 1, &one, outBuf, 1, static_cast<vDSP_Length>(length));

        // Step 4: 1 / (1 + exp(-x))
        vvrec(outBuf, outBuf, &length);
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(sigmoid, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE SIGMOID OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Softmax using vDSP
// softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(softmax, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Get the dimension for softmax (default is last dimension)
    int dimension = input->rankOf() - 1;
    if (block.getIArguments()->size() > 0) {
        dimension = INT_ARG(0);
        if (dimension < 0) {
            dimension += input->rankOf();
        }
    }

    // For 1D or when softmax is along the entire flattened array
    if (input->rankOf() == 1 || (input->rankOf() == 2 && dimension == 1 && input->sizeAt(0) == 1)) {
        const int length = static_cast<int>(input->lengthOf());

        if (input->dataType() == DataType::FLOAT32) {
            const float* inBuf = input->bufferAsT<float>();
            float* outBuf = output->bufferAsT<float>();

            // Step 1: Find max value for numerical stability
            float maxVal;
            vDSP_maxv(inBuf, 1, &maxVal, static_cast<vDSP_Length>(length));

            // Step 2: Subtract max from all elements (x - max)
            float negMax = -maxVal;
            vDSP_vsadd(inBuf, 1, &negMax, outBuf, 1, static_cast<vDSP_Length>(length));

            // Step 3: exp(x - max)
            vvexpf(outBuf, outBuf, &length);

            // Step 4: Sum of exp values
            float sum;
            vDSP_sve(outBuf, 1, &sum, static_cast<vDSP_Length>(length));

            // Step 5: Divide by sum
            vDSP_vsdiv(outBuf, 1, &sum, outBuf, 1, static_cast<vDSP_Length>(length));
        } else if (input->dataType() == DataType::DOUBLE) {
            const double* inBuf = input->bufferAsT<double>();
            double* outBuf = output->bufferAsT<double>();

            // Step 1: Find max value
            double maxVal;
            vDSP_maxvD(inBuf, 1, &maxVal, static_cast<vDSP_Length>(length));

            // Step 2: Subtract max
            double negMax = -maxVal;
            vDSP_vsaddD(inBuf, 1, &negMax, outBuf, 1, static_cast<vDSP_Length>(length));

            // Step 3: exp(x - max)
            vvexp(outBuf, outBuf, &length);

            // Step 4: Sum
            double sum;
            vDSP_sveD(outBuf, 1, &sum, static_cast<vDSP_Length>(length));

            // Step 5: Divide by sum
            vDSP_vsdivD(outBuf, 1, &sum, outBuf, 1, static_cast<vDSP_Length>(length));
        }
    } else {
        // For multi-dimensional softmax, fall back to row-by-row processing
        // This handles 2D case where softmax is applied along rows
        if (input->rankOf() == 2 && dimension == 1) {
            const LongType numRows = input->sizeAt(0);
            const int numCols = static_cast<int>(input->sizeAt(1));

            if (input->dataType() == DataType::FLOAT32) {
                for (LongType row = 0; row < numRows; row++) {
                    const float* inBuf = input->bufferAsT<float>() + row * numCols;
                    float* outBuf = output->bufferAsT<float>() + row * numCols;

                    float maxVal;
                    vDSP_maxv(inBuf, 1, &maxVal, static_cast<vDSP_Length>(numCols));

                    float negMax = -maxVal;
                    vDSP_vsadd(inBuf, 1, &negMax, outBuf, 1, static_cast<vDSP_Length>(numCols));

                    vvexpf(outBuf, outBuf, &numCols);

                    float sum;
                    vDSP_sve(outBuf, 1, &sum, static_cast<vDSP_Length>(numCols));

                    vDSP_vsdiv(outBuf, 1, &sum, outBuf, 1, static_cast<vDSP_Length>(numCols));
                }
            } else if (input->dataType() == DataType::DOUBLE) {
                for (LongType row = 0; row < numRows; row++) {
                    const double* inBuf = input->bufferAsT<double>() + row * numCols;
                    double* outBuf = output->bufferAsT<double>() + row * numCols;

                    double maxVal;
                    vDSP_maxvD(inBuf, 1, &maxVal, static_cast<vDSP_Length>(numCols));

                    double negMax = -maxVal;
                    vDSP_vsaddD(inBuf, 1, &negMax, outBuf, 1, static_cast<vDSP_Length>(numCols));

                    vvexp(outBuf, outBuf, &numCols);

                    double sum;
                    vDSP_sveD(outBuf, 1, &sum, static_cast<vDSP_Length>(numCols));

                    vDSP_vsdivD(outBuf, 1, &sum, outBuf, 1, static_cast<vDSP_Length>(numCols));
                }
            }
        } else {
            // For other cases, we need to fall through to the generic implementation
            return sd::Status::KERNEL_FAILURE;
        }
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(softmax, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Get the dimension for softmax
    int dimension = input->rankOf() - 1;
    if (block.getIArguments()->size() > 0) {
        dimension = INT_ARG(0);
        if (dimension < 0) {
            dimension += input->rankOf();
        }
    }

    Requirements req("ACCELERATE SOFTMAX OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    // Only support 1D arrays or 2D arrays with softmax along last dimension
    req.expectTrue(input->rankOf() <= 2, "Only 1D and 2D arrays are currently supported");
    if (input->rankOf() == 2) {
        req.expectTrue(dimension == 1, "For 2D arrays, only softmax along last dimension (dim=1) is supported");
    }

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// ReLU6 activation: min(max(cutoff, x), 6), cutoff = T_ARG(0) (native requires it, no default)
//////////////////////////////////////////////////////////////////////////

// relu6 (generic/nn/activations/relu6.cpp): z = scalar::RELU6(x, cutoff), cutoff = T_ARG(0) with no
// default -- native throws std::out_of_range if the tArg is missing, so the CHECK below requires it
// too. Clamps RELU(x, cutoff) to <= 6; NaN maps to 6 (simdOps::RELU6). Same vDSP_vthr NaN/subnormal
// caveat as relu above for step 1 (recomputed below); vDSP_vclip's documented formula (if A < B: B;
// else if A > D: D; else A) preserves NaN through the else branch for step 2, matching native's
// NaN -> 6 mapping, so only step 1's threshold needs the native fix-up.
template <typename T>
static void accelerateRelu6Fixup(NDArray& x, NDArray& z, T cutoff) {
    legacyedges::fixupEdges<T>(
        x, z,
        [](T v) {
            const float f = static_cast<float>(v);
            const float a = f < 0.f ? -f : f;
            return a >= std::numeric_limits<float>::min() && a <= std::numeric_limits<float>::max();
        },
        [cutoff](T v) { return simdOps::RELU6<T, T, T>::op(v, cutoff, nullptr); });
}

PLATFORM_IMPL(relu6, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const vDSP_Length length = static_cast<vDSP_Length>(input->lengthOf());
    const double cutoff = T_ARG(0);

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();
        const float threshold = static_cast<float>(cutoff);
        const float six = 6.0f;

        // Step 1: max(cutoff, x) using vDSP_vthr
        vDSP_vthr(inBuf, 1, &threshold, outBuf, 1, length);

        // Step 2: min(result, 6) using vDSP_vclip; the lower bound must stay at cutoff (not 0), or a
        // negative cutoff would be silently re-clamped up to 0 by this second pass.
        vDSP_vclip(outBuf, 1, &threshold, &six, outBuf, 1, length);
        accelerateRelu6Fixup<float>(*input, *output, threshold);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();
        const double six = 6.0;

        vDSP_vthrD(inBuf, 1, &cutoff, outBuf, 1, length);
        vDSP_vclipD(outBuf, 1, &cutoff, &six, outBuf, 1, length);
        accelerateRelu6Fixup<double>(*input, *output, cutoff);
    }

    return sd::Status::OK;
}

// relu6 has no default cutoff; the platform must see the same precondition native enforces before it
// commits to intercept (numT() >= 1), checked first so the unconditional T_ARG(0) reads below are
// safe. fixupOperandsUsable keeps the fix-up's re-read of x valid (disjoint from z, packed, same
// shape/order/dtype).
PLATFORM_CHECK(relu6, ENGINE_ACCELERATE) {
    if (block.numT() < 1) return false;

    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE RELU6 OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");
    req.expectTrue(legacyedges::fixupOperandsUsable(input, output), "packedSameShapeNoOverlap");
    if (input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE) {
        req.expectTrue(accelerateExactInStorage(input->dataType(), T_ARG(0)), "cutoffExactInStorage");
        req.expectTrue(accelerateScalarUsable(input->dataType(), T_ARG(0)), "cutoffNotNanNorSubnormal");
    }

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Leaky ReLU: max(alpha * x, x) where alpha is typically 0.01
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(lrelu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // Get alpha from T arguments (default 0.01)
    float alpha = block.getTArguments()->size() > 0 ? static_cast<float>(T_ARG(0)) : 0.01f;

    const vDSP_Length length = static_cast<vDSP_Length>(input->lengthOf());
    const int n = static_cast<int>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // Allocate temp buffer for alpha * x
        std::vector<float> temp(n);

        // Compute alpha * x
        vDSP_vsmul(inBuf, 1, &alpha, temp.data(), 1, length);

        // Compute max(alpha * x, x)
        vDSP_vmax(temp.data(), 1, inBuf, 1, outBuf, 1, length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();
        double alphaD = static_cast<double>(alpha);

        std::vector<double> temp(n);

        vDSP_vsmulD(inBuf, 1, &alphaD, temp.data(), 1, length);
        vDSP_vmaxD(temp.data(), 1, inBuf, 1, outBuf, 1, length);
    }

    return sd::Status::OK;
}

// max(alpha * x, x) equals native LeakyRELU (x < 0 ? alpha * x : x) only when alpha <= 1: for
// alpha > 1 (e.g. alpha = 1.5, x = -2), native gives alpha * x = -3 but max(-3, -2) = -2, the wrong
// branch. alpha > 1 is rejected below so native runs instead.
PLATFORM_CHECK(lrelu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE LRELU OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");
    if (input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE) {
        const double alpha = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.01;
        req.expectTrue(alpha <= 1.0, "alphaLessEqualOneForMaxTrick");
        req.expectTrue(accelerateExactInStorage(input->dataType(), alpha), "alphaExactInStorage");
        req.expectTrue(accelerateScalarUsable(input->dataType(), alpha), "alphaNotNanNorSubnormal");
    }

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// ELU: native (generic elu -> applyScalar(ELU, alpha)) is sd_elu = x >= 0 ? x : alpha * sd_expm1(x), alpha = T_ARG(0)
// (default 1) in the array's dtype, sd_expm1 the TRUE expm1 clamped to [-88, 88].
// vForce vvexpm1f / vvexpm1 are true expm1 (<= 1 ulp, like libm expm1f / expm1), so this computes the native formula
// with the native operation order: alpha * expm1(x) for x < 0 (both <= 1 ulp from the true expm1, <= 2.4e-7 relative
// apart in float at every |x|, including tiny ones), x itself for x >= 0 (+-0 kept), NaN propagated. The [-88, 88]
// clamp changes nothing: every x <= -88 has expm1(x) == -1 in float and double. Negative subnormals (a vector
// library may flush them, returning 0 instead of x) are recomputed with sd_elu.
// The former body (exp, then - 1) cancelled near 0 (1.19e-7 / |x| relative), ran single-threaded with three
// full-size heap temporaries, and multiplied the double path by a float-rounded alpha.
//////////////////////////////////////////////////////////////////////////

template <typename T>
static void eluAccelerate(NDArray* input, NDArray* output, T alpha,
                          void (*expm1Fn)(T*, const T*, const int*)) {
    const T* x = input->bufferAsT<T>();
    T* z = output->bufferAsT<T>();
    accelerateExpm1Log1pBlocks<T>(
        x, input->lengthOf(), [expm1Fn](T* out, const T* in, int count) { expm1Fn(out, in, &count); },
        [x, z, alpha](LongType i, T em1) {
            const T v = x[i];
            if (v >= T(0) || v != v) {
                z[i] = v >= T(0) ? v : alpha * em1;
            } else if (v > -std::numeric_limits<T>::min()) {
                z[i] = sd::math::sd_elu<T, T>(v, alpha);
            } else {
                z[i] = alpha * em1;
            }
        });
}

PLATFORM_IMPL(elu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    // alpha from T arguments (default 1), rounded to the array dtype as native applyScalar does
    const double alpha = block.numT() > 0 ? T_ARG(0) : 1.0;

    if (input->dataType() == DataType::DOUBLE)
        eluAccelerate<double>(input, output, alpha, vvexpm1);
    else
        eluAccelerate<float>(input, output, static_cast<float>(alpha), vvexpm1f);

    return sd::Status::OK;
}

PLATFORM_CHECK(elu, ENGINE_ACCELERATE) {
    return accelerateExpm1Log1pCheck("ACCELERATE ELU OP", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
// SELU: native simdOps::SELU is x > 0 ? L * x : L * (A * sd_expm1(x)), L = (X)SELU_LAMBDA, A = (X)SELU_ALPHA (ops.h)
// rounded to the array dtype. Same vForce expm1 and the same operation order as native, so the float result is
// within 2 ulp of expm1 (<= 2.4e-7) plus the shared A / L roundings of native at every x, and the double path now
// uses the double constants (the former body scaled doubles by float-rounded lambda / alpha, a 3e-8 relative error,
// on top of the cancelling exp(x) - 1). Negative subnormals are recomputed natively, NaN propagates.
//////////////////////////////////////////////////////////////////////////

template <typename T>
static void seluAccelerate(NDArray* input, NDArray* output, void (*expm1Fn)(T*, const T*, const int*)) {
    const T* x = input->bufferAsT<T>();
    T* z = output->bufferAsT<T>();
    const T lambda = static_cast<T>(SELU_LAMBDA);
    const T alpha = static_cast<T>(SELU_ALPHA);
    accelerateExpm1Log1pBlocks<T>(
        x, input->lengthOf(), [expm1Fn](T* out, const T* in, int count) { expm1Fn(out, in, &count); },
        [x, z, lambda, alpha](LongType i, T em1) {
            const T v = x[i];
            if (v > T(0)) {
                z[i] = lambda * v;
            } else if (v < T(0) && v > -std::numeric_limits<T>::min()) {
                z[i] = simdOps::SELU<T>::op(v, nullptr);
            } else {
                z[i] = lambda * (alpha * em1);
            }
        });
}

PLATFORM_IMPL(selu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    if (input->dataType() == DataType::DOUBLE)
        seluAccelerate<double>(input, output, vvexpm1);
    else
        seluAccelerate<float>(input, output, vvexpm1f);

    return sd::Status::OK;
}

PLATFORM_CHECK(selu, ENGINE_ACCELERATE) {
    return accelerateExpm1Log1pCheck("ACCELERATE SELU OP", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
// Swish: x * sigmoid(x) = x / (1 + exp(-x))
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(silu, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const vDSP_Length length = static_cast<vDSP_Length>(input->lengthOf());
    const int n = static_cast<int>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // Step 1: -x
        float negOne = -1.0f;
        vDSP_vsmul(inBuf, 1, &negOne, outBuf, 1, length);

        // Step 2: exp(-x)
        vvexpf(outBuf, outBuf, &n);

        // Step 3: 1 + exp(-x)
        float one = 1.0f;
        vDSP_vsadd(outBuf, 1, &one, outBuf, 1, length);

        // Step 4: x / (1 + exp(-x))
        vDSP_vdiv(outBuf, 1, inBuf, 1, outBuf, 1, length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        double negOne = -1.0;
        vDSP_vsmulD(inBuf, 1, &negOne, outBuf, 1, length);

        vvexp(outBuf, outBuf, &n);

        double one = 1.0;
        vDSP_vsaddD(outBuf, 1, &one, outBuf, 1, length);

        vDSP_vdivD(outBuf, 1, inBuf, 1, outBuf, 1, length);
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(silu, ENGINE_ACCELERATE) {
    if (block.width() != 1) return false;
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);
    // The temporary sigmoid is written into output before the input is consumed.
    if (input->dataType() != output->dataType() || !input->isSameShape(output) ||
        input->ordering() != output->ordering() || input->dataBuffer() == output->dataBuffer() ||
        input->buffer() == output->buffer()) return false;

    Requirements req("ACCELERATE SWISH OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Softplus: native sd_softplus = max(0, x) + sd_log1p(sd_exp(-|x|)) (true log1p; sd_exp clamps to [-88, 88]).
// Same formula here with vForce vvexpf / vvlog1pf (vvexp / vvlog1p for double), each <= 1 ulp like libm: no
// cancellation anywhere (e^-|x| is in (0, 1], log1p of it in (0, ln 2], added to max(0, x) >= 0), so the result is
// within a few ulp of native relative at every x -- including the e^x tail of negative x that the former
// log(1 + exp(x)) rounded to 0 below x ~ -16.6 (and overflowed to inf above x ~ 88.7). |x| >= 87 (where e^-|x|
// approaches FLT_MIN and the native exp clamp at 88 starts to matter), +-inf and NaN are recomputed with
// simdOps::SoftPlus, so the clamp and every edge are native's own.
//////////////////////////////////////////////////////////////////////////

template <typename T>
static void softplusAccelerate(NDArray* input, NDArray* output, void (*expFn)(T*, const T*, const int*),
                               void (*log1pFn)(T*, const T*, const int*)) {
    const T* x = input->bufferAsT<T>();
    T* z = output->bufferAsT<T>();
    accelerateExpm1Log1pBlocks<T>(
        x, input->lengthOf(),
        [expFn, log1pFn](T* out, const T* in, int count) {
            // -|x|, clamped like sd_exp; the clamped lanes are recomputed natively below anyway.
            for (int k = 0; k < count; k++) {
                const T a = in[k] < T(0) ? -in[k] : in[k];
                out[k] = a < T(88) ? -a : T(-88);
            }
            expFn(out, out, &count);
            log1pFn(out, out, &count);
        },
        [x, z](LongType i, T l1p) {
            const T v = x[i];
            const T a = v < T(0) ? -v : v;
            if (a < T(87))
                z[i] = (v > T(0) ? v : T(0)) + l1p;
            else
                z[i] = simdOps::SoftPlus<T>::op(v, nullptr);
        });
}

PLATFORM_IMPL(softplus, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    if (input->dataType() == DataType::DOUBLE)
        softplusAccelerate<double>(input, output, vvexp, vvlog1p);
    else
        softplusAccelerate<float>(input, output, vvexpf, vvlog1pf);

    return sd::Status::OK;
}

PLATFORM_CHECK(softplus, ENGINE_ACCELERATE) {
    return accelerateExpm1Log1pCheck("ACCELERATE SOFTPLUS OP", block, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0));
}

//////////////////////////////////////////////////////////////////////////
// Hard Sigmoid: min(1, max(0, 0.2 * x + 0.5))
//////////////////////////////////////////////////////////////////////////

// hardsigmoid (generic/nn/activations/hardsigmoid.cpp): z = transform::HardSigmoid(x) =
// sd_min(1, sd_max(0, static_cast<X>(0.2f) * x + static_cast<X>(0.5f))) (ops.h simdOps::HardSigmoid).
// The former body computed (x + 3) / 6 -- slope 1/6 and offset 0.5, not slope 0.2 and offset 0.5 --
// which is a different affine map entirely (e.g. at x = 0: native = 0.5, former body = 0.5 only by
// coincidence at that one point; at x = 1: native = 0.7, former body = 0.667). NaN stays NaN:
// vDSP_vclip's documented formula (if A < B: B; else if A > D: D; else A) preserves NaN through the
// else branch (both comparisons false for NaN), and the affine step propagates NaN through ordinary
// arithmetic, so no fix-up pass is needed here -- only the slope/offset constants were wrong.
// For DOUBLE arrays, native's constant is static_cast<double>(0.2f) / static_cast<double>(0.5f) --
// the float32-rounded literal widened to double, not the double literal -- so the double path below
// rounds through float first to match exactly.
PLATFORM_IMPL(hardsigmoid, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const vDSP_Length length = static_cast<vDSP_Length>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // Step 1: 0.2 * x
        float slope = 0.2f;
        vDSP_vsmul(inBuf, 1, &slope, outBuf, 1, length);

        // Step 2: 0.2 * x + 0.5
        float offset = 0.5f;
        vDSP_vsadd(outBuf, 1, &offset, outBuf, 1, length);

        // Step 3: clip to [0, 1]
        float zero = 0.0f;
        float one = 1.0f;
        vDSP_vclip(outBuf, 1, &zero, &one, outBuf, 1, length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        double slope = static_cast<double>(static_cast<float>(0.2f));
        vDSP_vsmulD(inBuf, 1, &slope, outBuf, 1, length);

        double offset = static_cast<double>(static_cast<float>(0.5f));
        vDSP_vsaddD(outBuf, 1, &offset, outBuf, 1, length);

        double zero = 0.0;
        double one = 1.0;
        vDSP_vclipD(outBuf, 1, &zero, &one, outBuf, 1, length);
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(hardsigmoid, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE HARDSIGMOID OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    req.logTheSuccess();
    return req;
}

//////////////////////////////////////////////////////////////////////////
// Softsign: x / (1 + |x|)
//////////////////////////////////////////////////////////////////////////

PLATFORM_IMPL(softsign, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    const vDSP_Length length = static_cast<vDSP_Length>(input->lengthOf());
    const int n = static_cast<int>(input->lengthOf());

    if (input->dataType() == DataType::FLOAT32) {
        const float* inBuf = input->bufferAsT<float>();
        float* outBuf = output->bufferAsT<float>();

        // Step 1: |x|
        std::vector<float> absX(n);
        vvfabsf(absX.data(), inBuf, &n);

        // Step 2: 1 + |x|
        float one = 1.0f;
        vDSP_vsadd(absX.data(), 1, &one, absX.data(), 1, length);

        // Step 3: x / (1 + |x|)
        vDSP_vdiv(absX.data(), 1, inBuf, 1, outBuf, 1, length);
    } else if (input->dataType() == DataType::DOUBLE) {
        const double* inBuf = input->bufferAsT<double>();
        double* outBuf = output->bufferAsT<double>();

        std::vector<double> absX(n);
        vvfabs(absX.data(), inBuf, &n);

        double one = 1.0;
        vDSP_vsaddD(absX.data(), 1, &one, absX.data(), 1, length);

        vDSP_vdivD(absX.data(), 1, inBuf, 1, outBuf, 1, length);
    }

    return sd::Status::OK;
}

PLATFORM_CHECK(softsign, ENGINE_ACCELERATE) {
    auto input = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);

    Requirements req("ACCELERATE SOFTSIGN OP");

    req.expectTrue(block.isUseAccelerate(), IS_USE_ACCELERATE_MSG);
    req.expectTrue(input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE,
                   "Only float32 and float64 are supported");
    req.expectTrue(accelerateUtils::isContiguous(*input), "Input must be contiguous");
    req.expectTrue(accelerateUtils::isContiguous(*output), "Output must be contiguous");
    req.expectFalse(input->isEmpty(), "Input must not be empty");

    req.logTheSuccess();
    return req;
}

#endif  // HAVE_ACCELERATE

}  // namespace platforms
}  // namespace ops
}  // namespace sd
