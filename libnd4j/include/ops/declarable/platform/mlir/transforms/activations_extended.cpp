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
// MLIR-accelerated extended activation functions.
//
// The lowerings (MLIREngine.cpp, simple createModuleForOp) reproduce the native scalar ops:
// HardSigmoid = sd_min(1, sd_max(0, 0.2x + 0.5)), SoftSign = x / (1 + |x|),
// SoftPlus = max(x, 0) + sd_log1p(sd_exp(-|x|)), RELU6 with cutoff 0, SELU = L * (A * sd_expm1(x)) for
// x <= 0 with the native constants. sd_expm1 / sd_log1p are lowered with Kahan's expm1 / log1p (sdExpm1 /
// sdLog1p in MLIREngine.cpp createModuleForOp), relative-accurate at tiny |x| like the native true
// functions -- never math.expm1 / math.log1p, which MathToLLVM / MathToSPIRV rewrite to exp(x) - 1 and
// log(1 + x). On Vulkan these ops are declined (lowersThroughKahanExpLog): GLSL Exp/Log cannot meet them.
// Admission: FLOAT32/DOUBLE, output dense with the input's exact layout, kernel compiled.
//
// Removed registrations (they never produced native results):
//  - prelu: "prelu" maps to BINARY_ELEMENTWISE, which had no prelu lowering and fell into the
//    default add (x + alpha); alpha also broadcasts, which the flat kernel cannot express.
//  - prelu_bp: its CHECK was hard-wired false (dead registration).
//  - thresholdedrelu: asked for "thresholded_relu", not an OpCategoryTable key (never compiled);
//    theta was never passed to the engine (and its assumed default 1.0 differs from native 0).
//  - log_softmax lives in activations.cpp next to softmax (same whole-tensor restriction).
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace ops {
namespace platforms {

static Status mlirRunUnaryExt(const char* kernel, graph::Context& block, NDArray* output) {
    std::vector<NDArray*> inputs = {block.array(0)};
    std::vector<NDArray*> outputs = {output};
    return executeMlir(kernel, block, inputs, outputs) == Status::OK ? Status::OK : Status::BAD_ARGUMENTS;
}

#define SD_MLIR_UNARY_ACTIVATION(OP, KERNEL)                                                    \
    DECLARE_PLATFORM(OP, ENGINE_MLIR)                                                           \
    PLATFORM_IMPL(OP, ENGINE_MLIR) { return mlirRunUnaryExt(KERNEL, block, OUTPUT_VARIABLE(0)); } \
    PLATFORM_CHECK(OP, ENGINE_MLIR) {                                                           \
        Requirements req("MLIR " #OP);                                                          \
        req.expectTrue(mlirEnabled(), "MLIR enabled") &&                                        \
        req.expectTrue(mlirUnaryFloatUsable(KERNEL, INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),     \
                       "float dense same-layout operands, kernel compiles");                    \
        return req;                                                                             \
    }

SD_MLIR_UNARY_ACTIVATION(hardsigmoid, "hardsigmoid")
SD_MLIR_UNARY_ACTIVATION(softplus, "softplus")
SD_MLIR_UNARY_ACTIVATION(softsign, "softsign")
SD_MLIR_UNARY_ACTIVATION(selu, "selu")

#undef SD_MLIR_UNARY_ACTIVATION

//////////////////////////////////////////////////////////////////////////
// relu6: native applyScalar(RELU6, cutoff = T_ARG(0)); the lowering is cutoff 0.
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(relu6, ENGINE_MLIR)

PLATFORM_IMPL(relu6, ENGINE_MLIR) { return mlirRunUnaryExt("relu6", block, OUTPUT_VARIABLE(0)); }

PLATFORM_CHECK(relu6, ENGINE_MLIR) {
    Requirements req("MLIR RELU6");
    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectTrue(block.numT() > 0 && T_ARG(0) == 0.0, "cutoff 0") &&
    req.expectTrue(mlirUnaryFloatUsable("relu6", INPUT_VARIABLE(0), OUTPUT_VARIABLE(0)),
                   "float dense same-layout operands, kernel compiles");
    return req;
}

} // namespace platforms
} // namespace ops
} // namespace sd

#endif // HAVE_MLIR
