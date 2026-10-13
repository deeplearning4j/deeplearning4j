/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H
#define SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <system/RequirementsHelper.h>

#if defined(HAVE_MLIR) && HAVE_MLIR
#include <mlir/runtime/MLIREngine.h>
#endif

#include <vector>
#include <string>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

/// Check if MLIR JIT is available and enabled for this build
inline bool mlirEnabled() {
#if defined(HAVE_MLIR) && HAVE_MLIR
    return true;
#else
    return false;
#endif
}

/// Check if MLIR JIT engine is initialized
inline bool mlirInitialized() {
#if defined(HAVE_MLIR) && HAVE_MLIR
    return mlir_runtime::MLIREngine::getInstance().isInitialized();
#else
    return false;
#endif
}

/// Initialize MLIR JIT engine if not already done
inline bool initializeMlir() {
#if defined(HAVE_MLIR) && HAVE_MLIR
    return mlir_runtime::MLIREngine::getInstance().initialize();
#else
    return false;
#endif
}

/// Get shapes from NDArray for MLIR compilation
inline std::vector<int64_t> getShape(NDArray* arr) {
    std::vector<int64_t> shape;
    if (arr != nullptr) {
        auto shapeInfo = arr->shapeInfo();
        int rank = arr->rankOf();
        shape.reserve(rank);
        for (int i = 0; i < rank; ++i) {
            shape.push_back(arr->sizeAt(i));
        }
    }
    return shape;
}

/// Get shapes from context inputs for MLIR compilation
inline std::vector<std::vector<int64_t>> getInputShapes(graph::Context& context) {
    std::vector<std::vector<int64_t>> shapes;
    int numInputs = context.width();
    shapes.reserve(numInputs);
    for (int i = 0; i < numInputs; ++i) {
        auto* input = context.getNDArray(i);
        shapes.push_back(getShape(input));
    }
    return shapes;
}

/// Get data types from context inputs for MLIR compilation
inline std::vector<int> getInputTypes(graph::Context& context) {
    std::vector<int> types;
    int numInputs = context.width();
    types.reserve(numInputs);
    for (int i = 0; i < numInputs; ++i) {
        auto* input = context.getNDArray(i);
        if (input != nullptr) {
            types.push_back(static_cast<int>(input->dataType()));
        } else {
            types.push_back(0);
        }
    }
    return types;
}

/// Minimum tensor size threshold for MLIR JIT to be beneficial
/// Below this threshold, the JIT overhead exceeds the benefit
constexpr int64_t MLIR_MIN_TENSOR_SIZE = 1024;

/// Check if tensor size meets minimum threshold for MLIR
inline bool meetsSizeThreshold(NDArray* arr, int64_t minSize = MLIR_MIN_TENSOR_SIZE) {
    return arr != nullptr && arr->lengthOf() >= minSize;
}

/// Check if any input meets size threshold
inline bool anyInputMeetsSizeThreshold(graph::Context& context, int64_t minSize = MLIR_MIN_TENSOR_SIZE) {
    int numInputs = context.width();
    for (int i = 0; i < numInputs; ++i) {
        auto* input = context.getNDArray(i);
        if (meetsSizeThreshold(input, minSize)) {
            return true;
        }
    }
    return false;
}

/// Supported data types for MLIR operations
inline bool isSupportedMlirType(DataType dtype) {
    switch (dtype) {
        case FLOAT32:
        case DOUBLE:
        case HALF:
        case BFLOAT16:
        case INT32:
        case INT64:
            return true;
        default:
            return false;
    }
}

/// Check if all inputs have supported MLIR data types
inline bool allInputsSupportedMlirType(graph::Context& context) {
    int numInputs = context.width();
    for (int i = 0; i < numInputs; ++i) {
        auto* input = context.getNDArray(i);
        if (input != nullptr && !isSupportedMlirType(input->dataType())) {
            return false;
        }
    }
    return true;
}

/// The simple MLIR kernels bind every operand as a FLAT unit-stride view of buffer(). Elementwise
/// lowerings are therefore exact only when every operand is dense and laid out exactly like the
/// output (same shape AND strides, no broadcast), so flat index i is the same logical element in
/// every operand. `ref` is the output.
inline bool mlirDenseSameLayout(NDArray* ref, NDArray* other) {
    return ref != nullptr && other != nullptr &&
           shape::strideDescendingCAscendingF(const_cast<LongType*>(ref->shapeInfo())) &&
           shape::haveSameShapeAndStrides(ref->shapeInfo(), other->shapeInfo());
}

#if defined(HAVE_MLIR) && HAVE_MLIR

/// Establish compilation before admitting a helper (never after-start fallback): compile (or hit the
/// cache, which also memoizes failures) for exactly the operands IMPL will pass to executeMlir.
inline bool mlirKernelCompiles(const std::string& opName, const std::vector<NDArray*>& inputs) {
    auto& engine = mlir_runtime::MLIREngine::getInstance();
    if (!engine.isInitialized() && !engine.initialize()) return false;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<int> types;
    for (auto* input : inputs) {
        if (input == nullptr) return false;
        shapes.push_back(getShape(input));
        types.push_back(static_cast<int>(input->dataType()));
    }
    auto kernel = engine.getOrCompile(opName, shapes, types);
    return kernel != nullptr && kernel->isValid();
}

/// Admission for a float unary elementwise/activation kernel: FLOAT32/DOUBLE only (HALF/BFLOAT16
/// native activations compute in float and round once; the JIT would round per arithmetic op),
/// output of the input's dtype with the identical dense layout, above the JIT size threshold, and
/// the kernel compiled for exactly these operands.
inline bool mlirUnaryFloatUsable(const std::string& kernel, NDArray* input, NDArray* output) {
    if (input == nullptr || output == nullptr) return false;
    if (input->dataType() != FLOAT32 && input->dataType() != DOUBLE) return false;
    if (output->dataType() != input->dataType()) return false;
    if (input->lengthOf() < MLIR_MIN_TENSOR_SIZE) return false;
    if (!mlirDenseSameLayout(output, input)) return false;
    return mlirKernelCompiles(kernel, {input});
}

/// Execute operation via MLIR JIT (simple version for ops that don't need extra params)
/// @param opName Name of the operation
/// @param context Operation context
/// @param inputs Input NDArrays
/// @param outputs Output NDArrays
/// @return Status::OK on success
inline Status executeMlir(
    const std::string& opName,
    graph::Context& context,
    const std::vector<NDArray*>& inputs,
    const std::vector<NDArray*>& outputs) {

    auto& engine = mlir_runtime::MLIREngine::getInstance();

    if (!engine.isInitialized() && !engine.initialize()) {
        return Status::BAD_ARGUMENTS; // mlir error: "Failed to initialize MLIR engine");
    }

    // Get input shapes and types
    std::vector<std::vector<int64_t>> inputShapes;
    std::vector<int> inputTypes;
    for (auto* input : inputs) {
        inputShapes.push_back(getShape(input));
        inputTypes.push_back(static_cast<int>(input->dataType()));
    }

    // Get or compile kernel
    auto kernel = engine.getOrCompile(opName, inputShapes, inputTypes);
    if (!kernel || !kernel->isValid()) {
        return Status::BAD_ARGUMENTS; // mlir error: "Failed to compile MLIR kernel for " + opName);
    }

    // Execute kernel
    if (!kernel->execute(inputs, outputs)) {
        return Status::BAD_ARGUMENTS; // mlir error: "Failed to execute MLIR kernel for " + opName);
    }

    return Status::OK;
}

/// No MLIR declarable helper forwards a declarable op's iArgs/tArgs/bArgs to the engine's params
/// overload. The former reduce/, nn/, blas/, loss/, image/, embedding/, shape/ and rnn/ helpers did,
/// and none of them was both exact and faster than native (a usable helper always preempts native;
/// a CHECK-admitted op whose kernel fails to compile fails the op):
///   reduce_sum/mean/prod/max/min: dims and keepDims ignored -- a partial reduction wrote only out[0]
///     -- single-threaded scalar loops vs the threaded native reductions; integer max/min admitted
///     and never compiled. reduce_variance/stdev/norm2/logsumexp: no lowering at all.
///   conv2d/depthwise_conv2d/deconv2d: declarable iArgs (kH,kW,sH,sW,...) read as sH,sW,pH,pW,dH,dW,
///     no bias, no SAME/format handling; conv1d/deconv3d/maxpool2d/avgpool2d built an empty kernel
///     (output unwritten, status OK); conv3dnew/sconv2d/maxpool3dnew/avgpool3dnew never compiled.
///   batchnorm: no lowering. layer_norm: gain/bias and axes ignored. *_bp: CHECK hard-wired false.
///   matmul: transposes/alpha/beta ignored, naive loop vs BLAS. xw_plus_b: bias dropped.
///   losses, rgb_to_grs, segment_*, RNN cells: never compiled; resize/colour ops and unique: generic
///     copy of input 0; onehot: zero fill.
///   reshape/transpose/concat/slice/strided_slice/tile/split/stack/unstack: flat-copy lowerings that
///     are exact only for axis 0 / identity permutations (concat dropped its last input), where the
///     native op is a view or a threaded memcpy.
///   gather/embedding_lookup: exact, but a per-element single-threaded loop vs the native
///     parallel row memcpy.

#endif // HAVE_MLIR

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
} // namespace platforms
} // namespace ops
} // namespace sd

#endif // SD_OPS_DECLARABLE_PLATFORM_MLIR_MLIRUTILS_H
