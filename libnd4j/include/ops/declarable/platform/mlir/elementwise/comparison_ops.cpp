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
// MLIR-accelerated comparison and select operations.
//
// The comparison kernels compare two same-typed operands element by element (ordered predicates,
// UNE for not_equals, exactly the C operators the native BROADCASTABLE_BOOL_OPs use) and write the
// BOOL output as one byte per element. No broadcast: every operand must be dense with the output's
// exact shape and strides (the kernel binds flat unit-stride views).
//
// No boolean_and/or/xor/not helpers: the former registrations asked the engine for
// "logical_and/or/xor/not", which are not OpCategoryTable keys, so they never compiled; and a
// single-threaded 1-byte loop cannot beat the native threaded pairwise BOOL op.
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace ops {
namespace platforms {

// x op y -> BOOL z, all dense with identical shape/strides, x/y same exact-comparable dtype, and the
// kernel compiled before admission.
static bool mlirComparisonUsable(const char* kernel, graph::Context& block, NDArray* z) {
    if (block.width() != 2) return false;
    auto* x = block.array(0);
    auto* y = block.array(1);
    if (x == nullptr || y == nullptr || z == nullptr) return false;
    if (x->lengthOf() < MLIR_MIN_TENSOR_SIZE) return false;
    if (x->dataType() != y->dataType() || z->dataType() != BOOL) return false;
    switch (x->dataType()) {
        case FLOAT32: case DOUBLE: case HALF: case BFLOAT16: case INT32: case INT64: break;
        default: return false;
    }
    if (!mlirDenseSameLayout(z, x) || !mlirDenseSameLayout(z, y)) return false;
    return mlirKernelCompiles(kernel, {x, y});
}

static Status mlirCompare(const char* kernel, graph::Context& block, NDArray* z) {
    std::vector<NDArray*> inputs = {block.array(0), block.array(1)};
    std::vector<NDArray*> outputs = {z};
    return executeMlir(kernel, block, inputs, outputs) == Status::OK ? Status::OK : Status::BAD_ARGUMENTS;
}

#define SD_MLIR_COMPARISON(OP, KERNEL)                                                     \
    DECLARE_PLATFORM(OP, ENGINE_MLIR)                                                      \
    PLATFORM_IMPL(OP, ENGINE_MLIR) { return mlirCompare(KERNEL, block, OUTPUT_VARIABLE(0)); } \
    PLATFORM_CHECK(OP, ENGINE_MLIR) {                                                      \
        Requirements req("MLIR " #OP);                                                     \
        req.expectTrue(mlirEnabled(), "MLIR enabled") &&                                   \
        req.expectTrue(mlirComparisonUsable(KERNEL, block, OUTPUT_VARIABLE(0)),            \
                       "same-dtype dense same-layout operands, BOOL output, kernel compiles"); \
        return req;                                                                        \
    }

SD_MLIR_COMPARISON(equals, "equals")
SD_MLIR_COMPARISON(not_equals, "not_equals")
SD_MLIR_COMPARISON(greater, "greater")
SD_MLIR_COMPARISON(greater_equal, "greater_equal")
SD_MLIR_COMPARISON(less, "less")
SD_MLIR_COMPARISON(less_equal, "less_equal")

#undef SD_MLIR_COMPARISON

//////////////////////////////////////////////////////////////////////////
// where (select) MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(Where, ENGINE_MLIR)

PLATFORM_IMPL(Where, ENGINE_MLIR) {
    auto* condition = INPUT_VARIABLE(0);  // bool tensor
    auto* x = INPUT_VARIABLE(1);          // values where condition is true
    auto* y = INPUT_VARIABLE(2);          // values where condition is false
    auto* z = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {condition, x, y};
    std::vector<NDArray*> outputs = {z};

    auto status = executeMlir("Where", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_CHECK(Where, ENGINE_MLIR) {
    // This helper lowers the ternary form, not the unary coordinate-output form.
    if (block.width() != 3) return false;
    auto* condition = INPUT_VARIABLE(0);
    auto* x = INPUT_VARIABLE(1);
    auto* y = INPUT_VARIABLE(2);
    auto* z = OUTPUT_VARIABLE(0);
    if (condition->dataType() != BOOL || x->dataType() != y->dataType() ||
        x->dataType() != z->dataType()) return false;
    // Flat-view kernel: every operand dense with the output's exact shape and strides.
    if (!mlirDenseSameLayout(z, condition) || !mlirDenseSameLayout(z, x) || !mlirDenseSameLayout(z, y))
        return false;

    Requirements req("MLIR WHERE");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(x->dataType(), {FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64}) &&
    req.expectTrue(x->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(mlirKernelCompiles("Where", {condition, x, y}), "Kernel compiles");

    return req;
}

} // namespace platforms
} // namespace ops
} // namespace sd

#endif // HAVE_MLIR
