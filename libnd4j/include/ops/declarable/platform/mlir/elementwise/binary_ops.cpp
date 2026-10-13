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
// MLIR-accelerated binary/elementwise operations.
//
// The kernels apply the native pairwise op element by element over flat unit-stride views, so a
// helper is admitted only for the non-broadcast case: x, y and z share one dtype and z's exact
// dense shape/strides. Broadcasting shapes run natively. maximum/minimum lower to the native
// sd_max/sd_min ternaries (a > b ? a : b), not arith.maximumf/minimumf (NaN/-0 differ).
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace ops {
namespace platforms {

static bool mlirBinaryUsable(const char* kernel, graph::Context& block, NDArray* z,
                             std::initializer_list<DataType> dtypes) {
    if (block.width() != 2) return false;
    auto* x = block.array(0);
    auto* y = block.array(1);
    if (x == nullptr || y == nullptr || z == nullptr) return false;
    if (x->lengthOf() < MLIR_MIN_TENSOR_SIZE) return false;
    if (x->dataType() != y->dataType() || z->dataType() != x->dataType()) return false;
    bool dtypeOk = false;
    for (auto dt : dtypes) dtypeOk |= dt == x->dataType();
    if (!dtypeOk) return false;
    if (!mlirDenseSameLayout(z, x) || !mlirDenseSameLayout(z, y)) return false;
    return mlirKernelCompiles(kernel, {x, y});
}

static Status mlirRunBinary(const char* kernel, graph::Context& block, NDArray* z) {
    std::vector<NDArray*> inputs = {block.array(0), block.array(1)};
    std::vector<NDArray*> outputs = {z};
    return executeMlir(kernel, block, inputs, outputs) == Status::OK ? Status::OK : Status::BAD_ARGUMENTS;
}

#define SD_MLIR_BINARY(OP, KERNEL, ...)                                                         \
    DECLARE_PLATFORM(OP, ENGINE_MLIR)                                                           \
    PLATFORM_IMPL(OP, ENGINE_MLIR) { return mlirRunBinary(KERNEL, block, OUTPUT_VARIABLE(0)); }  \
    PLATFORM_CHECK(OP, ENGINE_MLIR) {                                                           \
        Requirements req("MLIR " #OP);                                                          \
        req.expectTrue(mlirEnabled(), "MLIR enabled") &&                                        \
        req.expectTrue(mlirBinaryUsable(KERNEL, block, OUTPUT_VARIABLE(0), {__VA_ARGS__}),      \
                       "same-dtype dense same-layout operands (no broadcast), kernel compiles"); \
        return req;                                                                             \
    }

// Single IEEE operation per element: exact for every float width and for integers.
SD_MLIR_BINARY(add, "add", FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64)
SD_MLIR_BINARY(subtract, "subtract", FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64)
SD_MLIR_BINARY(multiply, "multiply", FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64)
SD_MLIR_BINARY(divide, "divide", FLOAT32, DOUBLE, HALF, BFLOAT16)
SD_MLIR_BINARY(maximum, "maximum", FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64)
SD_MLIR_BINARY(minimum, "minimum", FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64)
// math.powf lowers to the libm pow call native sd_pow makes.
SD_MLIR_BINARY(Pow, "Pow", FLOAT32, DOUBLE)
// (x - y)^2. The former kernel name "squared_subtract" is not an OpCategoryTable key ("squaredsubtract"
// is), so this registration never compiled.
SD_MLIR_BINARY(squaredsubtract, "squaredsubtract", FLOAT32, DOUBLE)

#undef SD_MLIR_BINARY

} // namespace platforms
} // namespace ops
} // namespace sd

#endif // HAVE_MLIR
