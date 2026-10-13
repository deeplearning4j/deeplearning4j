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

//
// MLIR-accelerated activation functions.
//
// Every helper admits only what its JIT lowering reproduces exactly (MLIREngine.cpp, simple
// createModuleForOp): FLOAT32/DOUBLE, output dense with the input's exact layout, the op's
// arguments at the values the lowering hardcodes, and a kernel that compiled.
//
// No lrelu helper: "lrelu" is not an OpCategoryTable key and alpha was never passed to the
// engine, so it never compiled. No tanh helper: math.tanh has no lowering in the CPU pipeline
// (ConvertMathToLLVM covers exp/log/sin/cos/sqrt/rsqrt/floor/ceil/round/pow, not tanh), so the
// kernel never compiled either.
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace ops {
namespace platforms {

static Status mlirRunUnary(const char* kernel, graph::Context& block, NDArray* output) {
    std::vector<NDArray*> inputs = {block.array(0)};
    std::vector<NDArray*> outputs = {output};
    return executeMlir(kernel, block, inputs, outputs) == Status::OK ? Status::OK : Status::BAD_ARGUMENTS;
}

//////////////////////////////////////////////////////////////////////////
// relu: native applyScalar(RELU, cutoff = T_ARG(0) or 0); the lowering is cutoff 0.
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(relu, ENGINE_MLIR)

PLATFORM_IMPL(relu, ENGINE_MLIR) { return mlirRunUnary("relu", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(relu, ENGINE_MLIR) {
    Requirements req("MLIR RELU");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(block.numT() == 0 || T_ARG(0) == 0.0, "cutoff 0") &&
    req.expectTrue(mlirUnaryFloatUsable("relu", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

//////////////////////////////////////////////////////////////////////////
// sigmoid: native transform::Sigmoid = 1 / (1 + exp(-x)).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(sigmoid, ENGINE_MLIR)

PLATFORM_IMPL(sigmoid, ENGINE_MLIR) { return mlirRunUnary("sigmoid", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(sigmoid, ENGINE_MLIR) {
    Requirements req("MLIR SIGMOID");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(mlirUnaryFloatUsable("sigmoid", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

//////////////////////////////////////////////////////////////////////////
// softmax: the lowering normalizes over the WHOLE flattened tensor with the native VECTOR path's
// exact steps, so it is admitted only where the native op takes that path: a vector input
// (NDArray::isVector) whose softmax dimension (INT_ARG(0), default rank-1) holds every element, and
// rank 1 or that dimension longer than 1 (a rank-2 [1,1] input is written as a constant natively).
// Rank > 2 inputs go down the TAD path, whose FLOAT32 fast loop has other semantics (no Inf/NaN
// handling, a reciprocal multiply), so they are declined.
//////////////////////////////////////////////////////////////////////////

static bool softmaxTakesNativeVectorPath(graph::Context& block, NDArray* input) {
    const int rank = input->rankOf();
    if (rank < 1 || !input->isVector()) return false;
    int dim = block.numI() > 0 ? static_cast<int>(INT_ARG(0)) : rank - 1;
    if (dim < 0) dim += rank;
    if (dim < 0 || dim >= rank) return false;
    return input->sizeAt(dim) == input->lengthOf() && (rank == 1 || input->sizeAt(dim) != 1);
}

DECLARE_PLATFORM(softmax, ENGINE_MLIR)

PLATFORM_IMPL(softmax, ENGINE_MLIR) { return mlirRunUnary("softmax", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(softmax, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    Requirements req("MLIR SOFTMAX");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(softmaxTakesNativeVectorPath(block, input), "native vector path (whole-tensor softmax)") &&
    req.expectTrue(mlirUnaryFloatUsable("softmax", input, OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

//////////////////////////////////////////////////////////////////////////
// log_softmax: same whole-tensor restriction as softmax.
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(log_softmax, ENGINE_MLIR)

PLATFORM_IMPL(log_softmax, ENGINE_MLIR) { return mlirRunUnary("log_softmax", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(log_softmax, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    Requirements req("MLIR LOG_SOFTMAX");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(softmaxTakesNativeVectorPath(block, input), "native vector path (whole-tensor log_softmax)") &&
    req.expectTrue(mlirUnaryFloatUsable("log_softmax", input, OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

//////////////////////////////////////////////////////////////////////////
// silu (swish): native = sigmoid(x) stored, then x * sigmoid; the lowering does the same.
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(silu, ENGINE_MLIR)

PLATFORM_IMPL(silu, ENGINE_MLIR) { return mlirRunUnary("silu", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(silu, ENGINE_MLIR) {
    Requirements req("MLIR SILU");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(mlirUnaryFloatUsable("silu", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

//////////////////////////////////////////////////////////////////////////
// elu: native applyScalar(ELU, alpha = T_ARG(0) or 1); the lowering hardcodes alpha 1.
// Native sd_elu is x >= 0 ? x : alpha * sd_expm1(x) with the TRUE expm1; the lowering evaluates
// sd_expm1 with Kahan's expm1 (sdExpm1, MLIREngine.cpp), relative-accurate at tiny |x|, and the
// engine declines elu on Vulkan where GLSL Exp/Log cannot meet it (lowersThroughKahanExpLog).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(elu, ENGINE_MLIR)

PLATFORM_IMPL(elu, ENGINE_MLIR) { return mlirRunUnary("elu", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(elu, ENGINE_MLIR) {
    Requirements req("MLIR ELU");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(block.numT() == 0 || T_ARG(0) == 1.0, "alpha 1") &&
    req.expectTrue(mlirUnaryFloatUsable("elu", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

} // namespace platforms
} // namespace ops
} // namespace sd

#endif // HAVE_MLIR
