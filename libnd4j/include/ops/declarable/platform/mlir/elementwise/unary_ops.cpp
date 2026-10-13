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
// MLIR-accelerated unary/elementwise operations
//

#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

namespace sd {
namespace ops {
namespace platforms {

// Establish compilation/capability before invocation, never after-start fallback.
// Used by the custom-op registrations (square, Floor) too: output must match the input's dtype and
// dense layout exactly (the legacy admission already guarantees that for the typed transforms).
// The legacy transform dispatcher (OpRegistrator::tryInvokeHelperLegacy) offers helpers FLOAT32 and
// DOUBLE only, so the legacy CHECKs below admit exactly those: a wider list is a contract no call
// can reach.
static bool legacyMlirUsable(const char* name, graph::Context& block, NDArray* output) {
    auto input = block.array(0);
    if (input == nullptr || input->lengthOf() < MLIR_MIN_TENSOR_SIZE) return false;
    if (output == nullptr || output->dataType() != input->dataType() || !mlirDenseSameLayout(output, input))
        return false;
    return mlirKernelCompiles(name, {input});
}

//////////////////////////////////////////////////////////////////////////
// sqrt MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_FLOAT(Sqrt, ENGINE_MLIR)

PLATFORM_TRANSFORM_FLOAT_IMPL(Sqrt, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("sqrt", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_FLOAT_CHECK(Sqrt, ENGINE_MLIR) {
    if (!legacyMlirUsable("sqrt", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR SQRT");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(OUTPUT_VARIABLE(0)->dataType() == input->dataType(), "Output dtype == input dtype") &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// rsqrt (reciprocal sqrt) MLIR implementation -- legacy TRANSFORM_FLOAT RSqrt (no custom op
// named rsqrt exists; this was a phantom registration).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_FLOAT(RSqrt, ENGINE_MLIR)

PLATFORM_TRANSFORM_FLOAT_IMPL(RSqrt, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("rsqrt", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_FLOAT_CHECK(RSqrt, ENGINE_MLIR) {
    if (!legacyMlirUsable("rsqrt", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR RSQRT");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(OUTPUT_VARIABLE(0)->dataType() == input->dataType(), "Output dtype == input dtype") &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// abs MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_SAME(Abs, ENGINE_MLIR)

PLATFORM_TRANSFORM_SAME_IMPL(Abs, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("abs", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_SAME_CHECK(Abs, ENGINE_MLIR) {
    if (!legacyMlirUsable("abs", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR ABS");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// neg MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_SAME(Neg, ENGINE_MLIR)

PLATFORM_TRANSFORM_SAME_IMPL(Neg, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("neg", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_SAME_CHECK(Neg, ENGINE_MLIR) {
    if (!legacyMlirUsable("neg", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR NEG");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// reciprocal MLIR implementation -- legacy TRANSFORM_SAME Reciprocal (1/x; no custom op named
// reciprocal exists).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_SAME(Reciprocal, ENGINE_MLIR)

PLATFORM_TRANSFORM_SAME_IMPL(Reciprocal, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    // OpCategoryTable key is "Reciprocal" (exact-case lookup): "reciprocal" never compiled.
    auto status = executeMlir("Reciprocal", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_SAME_CHECK(Reciprocal, ENGINE_MLIR) {
    if (!legacyMlirUsable("Reciprocal", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR RECIPROCAL");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// square MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(square, ENGINE_MLIR)

PLATFORM_IMPL(square, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("square", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_CHECK(square, ENGINE_MLIR) {
    if (!legacyMlirUsable("square", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR SQUARE");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE, HALF, BFLOAT16, INT32, INT64}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// sin MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_STRICT(Sin, ENGINE_MLIR)

PLATFORM_TRANSFORM_STRICT_IMPL(Sin, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("sin", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Sin, ENGINE_MLIR) {
    if (!legacyMlirUsable("sin", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR SIN");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// cos MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_STRICT(Cosine, ENGINE_MLIR)

PLATFORM_TRANSFORM_STRICT_IMPL(Cosine, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("cos", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_STRICT_CHECK(Cosine, ENGINE_MLIR) {
    if (!legacyMlirUsable("cos", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR COS");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// floor MLIR implementation
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM(Floor, ENGINE_MLIR)

PLATFORM_IMPL(Floor, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("floor", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_CHECK(Floor, ENGINE_MLIR) {
    if (!legacyMlirUsable("floor", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR FLOOR");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE, HALF, BFLOAT16}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// ceil MLIR implementation -- legacy TRANSFORM_SAME Ceiling (no custom op named ceil exists).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_SAME(Ceiling, ENGINE_MLIR)

PLATFORM_TRANSFORM_SAME_IMPL(Ceiling, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("ceil", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_SAME_CHECK(Ceiling, ENGINE_MLIR) {
    if (!legacyMlirUsable("ceil", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR CEIL");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

//////////////////////////////////////////////////////////////////////////
// round MLIR implementation -- legacy TRANSFORM_SAME Round (no custom op named Round exists).
//////////////////////////////////////////////////////////////////////////

DECLARE_PLATFORM_TRANSFORM_SAME(Round, ENGINE_MLIR)

PLATFORM_TRANSFORM_SAME_IMPL(Round, ENGINE_MLIR) {
    auto* input = INPUT_VARIABLE(0);
    auto* output = OUTPUT_VARIABLE(0);

    std::vector<NDArray*> inputs = {input};
    std::vector<NDArray*> outputs = {output};

    auto status = executeMlir("round", block, inputs, outputs);

    if (status != Status::OK) {
        return Status::BAD_ARGUMENTS;
    }

    return Status::OK;
}

PLATFORM_TRANSFORM_SAME_CHECK(Round, ENGINE_MLIR) {
    if (!legacyMlirUsable("round", block, OUTPUT_VARIABLE(0))) return false;
    auto* input = INPUT_VARIABLE(0);

    Requirements req("MLIR ROUND");

    req.expectTrue(mlirEnabled(), "MLIR enabled") &&
    req.expectIn(input->dataType(), {FLOAT32, DOUBLE}) &&
    req.expectTrue(input->lengthOf() >= MLIR_MIN_TENSOR_SIZE, "Size threshold") &&
    req.expectTrue(shape::strideDescendingCAscendingF(input->shapeInfo()), "Contiguous memory");

    return req;
}

} // namespace platforms
} // namespace ops
} // namespace sd

#endif // HAVE_MLIR
