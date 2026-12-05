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
// fused_norm_quantize - normalization followed by per-row symmetric quantization
//
// The rows of the last axis normalize, by RMSNorm (normType 0) or LayerNorm
// (normType 1), scale by gamma and shift by the optional beta. Each normalized
// row then quantizes symmetrically onto the grid of the quantized data type
// (INT8 by default; any signed integer or floating type, FP8 included):
//   scale = max|row| / qmax,  code = snap(clamp(row / scale, -qmax, qmax))
// so code * scale reconstructs the row. The op returns the codes and the
// per-row scales.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_fused_norm_quantize)
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/rms_norm.h>
#include <ops/declarable/helpers/symmetric_grid_bound.h>
#include <ops/declarable/helpers/symmetric_quant.h>
#include <ops/op_types.h>

#include <cmath>
#include <string>
#include <vector>

namespace sd {
namespace ops {

// The rows normalize in the aggregate type of the input and quantize from it,
// so each normalized value rounds once, into its code. LayerNorm centres each
// row on its mean and normalizes the centred row like RMSNorm: the mean square
// of a centred row is the row's variance. The codes use the row scales as
// rounded into the scales' data type, so the returned scales dequantize them
// exactly. The scales and the codes compute in the quantize accumulator QAccT,
// symmetricGridAccumulator's choice (symmetric_grid_bound.h): AccT itself when
// it holds the codes' qmax exactly, else DOUBLE (INT32, INT64 and DOUBLE codes
// from an input whose AccT is FLOAT32). A wider QAccT receives the normalized
// rows once, exactly, so the normalization is AccT's either way; where QAccT is
// AccT, no row is copied and every step is the one it was before the selection.
template <typename X>
static void fusedNormQuantize_(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* beta,
                               NDArray* quantized, NDArray* scales, bool layerNorm, double epsilon) {
  using AccT = typename simdOps::AggregateType<X>::type;
  const DataType accType = DataTypeUtils::fromT<AccT>();
  const int rank = input->rankOf();
  std::vector<LongType> shape(input->shapeOf(), input->shapeOf() + rank);
  std::vector<LongType> rowShape(shape.begin(), shape.end() - 1);
  rowShape.push_back(1);

  NDArray* rows = input;
  if (layerNorm || input->dataType() != accType) {
    rows = new NDArray('c', shape, accType, context);
    rows->assign(input);
  }
  if (layerNorm) {
    const std::vector<LongType> lastAxis = {rank - 1};
    auto* mean = new NDArray('c', rowShape, accType, context);
    rows->reduceAlongDimension(reduce::Mean, mean, &lastAxis, true);
    *rows -= *mean;
    MmulHelper::deleteTemporary(mean);
  }
  auto* normed = new NDArray('c', shape, accType, context);
  helpers::rmsNorm(context, rows, gamma, normed, epsilon);
  if (rows != input) MmulHelper::deleteTemporary(rows);
  if (beta != nullptr) {
    // beta stages in its own shape, then lines up with the last axis.
    std::vector<LongType> betaShape(beta->shapeOf(), beta->shapeOf() + beta->rankOf());
    std::vector<LongType> shiftShape(rank, 1);
    shiftShape.back() = shape.back();
    auto* shift = new NDArray('c', betaShape, accType, context);
    shift->assign(beta);
    shift->reshapei('c', shiftShape);
    *normed += *shift;
    MmulHelper::deleteTemporary(shift);
  }

  DataType quantAccType = DataType::UNKNOWN;
  double bound = 0.0;
  const std::string defect =
      helpers::symmetricGridAccumulator(quantized->dataType(), accType, quantAccType, bound);
  if (!defect.empty()) THROW_EXCEPTION(defect.c_str());
  NDArray* quantRows = normed;
  if (quantAccType != accType) {
    quantRows = new NDArray('c', shape, quantAccType, context);
    quantRows->assign(normed);
    MmulHelper::deleteTemporary(normed);
  }

  NDArray* rowScale = new NDArray('c', rowShape, quantAccType, context);
  helpers::symmetricRowScale(context, quantRows, quantized->dataType(), rowScale);
  if (scales->dataType() != quantAccType) {
    auto* rounded = new NDArray('c', rowShape, scales->dataType(), context);
    rounded->assign(rowScale);
    MmulHelper::deleteTemporary(rowScale);
    rowScale = rounded;
  }
  helpers::symmetricQuantize(context, quantRows, rowScale, quantized);
  scales->assign(rowScale);
  MmulHelper::deleteTemporary(rowScale);
  MmulHelper::deleteTemporary(quantRows);
}

// The type each row normalizes in: fusedNormQuantize_'s AccT, AggregateType<X> of the input.
template <typename X>
static DataType codesAccumulatorType_() {
  return DataTypeUtils::fromT<typename simdOps::AggregateType<X>::type>();
}

static DataType codesAccumulatorType(DataType input) {
  BUILD_SINGLE_SELECTOR(input, return codesAccumulatorType_, (), SD_FLOAT_TYPES);
  return DataType::UNKNOWN;
}

// "" when `codes` has a symmetric grid that an `input`-typed row can quantize onto, otherwise why not. This is
// symmetricGridAccumulator (symmetric_grid_bound.h) over the row's AccT: the one selection fusedNormQuantize_ and
// symmetricQuantize make and a RowGraph's typeMaximum binding reads, which widens the quantize accumulator to DOUBLE
// where AccT does not hold qmax exactly and refuses only a type with no symmetric grid. The shape function and the
// op both ask it, so a codes type the shape function sizes is one the op quantizes onto: no caller, and no census that
// asks the shape function, is handed an output the op then refuses.
static std::string codesGridDefect(DataType codes, DataType input) {
  try {
    DataType accumulator = DataType::UNKNOWN;
    double bound = 0.0;
    return helpers::symmetricGridAccumulator(codes, codesAccumulatorType(input), accumulator, bound);
  } catch (const std::exception& e) {
    // DataTypeUtils::max THROWs for a type with no numeric range that isZ still admits (UNKNOWN), and the selector
    // for an input type outside SD_FLOAT_TYPES, which the op's own selector below refuses alike.
    return e.what();
  }
}

CUSTOM_OP_IMPL(fused_norm_quantize, 2, 2, false, 0, 0) {
  const int width = block.width();
  REQUIRE_TRUE(width <= 3, 0, "fused_norm_quantize: expected the input, gamma and an optional beta, got %i inputs",
               width);
  REQUIRE_TRUE(block.numI() <= 1, 0,
               "fused_norm_quantize: expected the normalization type as the only integer argument, got %i; the "
               "quantized data type is the data type argument",
               static_cast<int>(block.numI()));
  auto input = INPUT_VARIABLE(0);
  auto gamma = INPUT_VARIABLE(1);
  // An empty beta input stands for an absent one.
  auto beta = width > 2 && !INPUT_VARIABLE(2)->isEmpty() ? INPUT_VARIABLE(2) : nullptr;
  auto quantized = OUTPUT_VARIABLE(0);
  auto scales = OUTPUT_VARIABLE(1);
  // INT_ARG is int64: validate at that width, then narrow. A narrowed 2^32 + 1 would read as 1 and run
  // LayerNorm where native's rule rejects it.
  const sd::LongType normTypeArg = INT_ARG_OR(0, 0);
  REQUIRE_TRUE(normTypeArg == 0 || normTypeArg == 1, 0,
               "fused_norm_quantize: normType must be 0 (RMSNorm) or 1 (LayerNorm), got %lld",
               static_cast<long long>(normTypeArg));
  const int normType = static_cast<int>(normTypeArg);
  const double epsilon = T_ARG_OR(0, 1e-5);

  REQUIRE_TRUE(std::isfinite(epsilon) && epsilon >= 0, 0,
               "fused_norm_quantize: epsilon must be finite and nonnegative, got %f", epsilon);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "fused_norm_quantize: the input must have at least one axis");
  const LongType features = input->sizeAt(-1);
  REQUIRE_TRUE(gamma->rankOf() == 1 && gamma->lengthOf() == features, 0,
               "fused_norm_quantize: gamma must be a vector of one value per feature (%lld), got %s", features,
               ShapeUtils::shapeAsString(gamma).c_str());
  REQUIRE_TRUE(beta == nullptr || beta->lengthOf() == features, 0,
               "fused_norm_quantize: beta must hold one value per feature (%lld), got %s", features,
               beta == nullptr ? "" : ShapeUtils::shapeAsString(beta).c_str());
  const DataType quantizedType = quantized->dataType();
  const std::string codesDefect = codesGridDefect(quantizedType, input->dataType());
  REQUIRE_TRUE(codesDefect.empty(), 0,
               "fused_norm_quantize: the codes need a symmetric grid, a signed integer or floating type, got %s: %s",
               DataTypeUtils::asString(quantizedType).c_str(), codesDefect.c_str());
  REQUIRE_TRUE(quantized->isSameShape(input), 0, "fused_norm_quantize: the codes must have the input's shape %s, got %s",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(quantized).c_str());
  const std::vector<LongType> rows(input->shapeOf(), input->shapeOf() + input->rankOf() - 1);
  REQUIRE_TRUE(scales->rankOf() == input->rankOf() - 1 && (rows.empty() || scales->isSameShape(rows)), 0,
               "fused_norm_quantize: the scales must have the input's shape without the last axis, got %s",
               ShapeUtils::shapeAsString(scales).c_str());

  if (input->isEmpty()) {
    // Rows without elements have no magnitude, so their scale is zero.
    if (!scales->isEmpty()) scales->nullify();
    return Status::OK;
  }
  BUILD_SINGLE_SELECTOR(input->dataType(), fusedNormQuantize_,
                        (block.launchContext(), input, gamma, beta, quantized, scales, normType == 1, epsilon),
                        SD_FLOAT_TYPES);
  return Status::OK;
}

DECLARE_TYPES(fused_norm_quantize) {
  // The codes take any type with a symmetric zero-centered grid [-qmax, +qmax] where scale = max|row|/qmax >= 0
  // reconstructs signed normalized rows as code * scale: every floating type (including FP8 E4M3/E5M2) and every
  // signed integer type (INT8/INT16/INT32/INT64). String types (UTF8/16/32: non-numeric), BOOL ({0, 1}: unsigned),
  // and unsigned integers (UINT8/16/32/64: [0, 2^b - 1]) cannot represent negative values on a zero-centered grid
  // without an affine zero-point output, so they are mathematically unrepresentable for symmetric quantization.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2, sd::DataType::INT8,
                                  sd::DataType::INT16, sd::DataType::INT32, sd::DataType::INT64})
      ->setAllowedOutputTypes(1, {ALL_FLOATS})
      ->setShapeValueInputs({})
      ->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(fused_norm_quantize) {
  auto in = inputShape->at(0);
  const int rank = shape::rank(in);
  REQUIRE_TRUE(rank >= 1, 0, "fused_norm_quantize: the input must have at least one axis");
  const DataType dtype = ArrayOptions::dataType(in);
  // The codes default to INT8; a data type argument chooses another grid.
  const DataType quantizedType = block.numD() > 0 ? D_ARG(0) : INT8;
  // The op's own rule (codesGridDefect): a codes type the op refuses is never sized as a result.
  const std::string codesDefect = codesGridDefect(quantizedType, dtype);
  REQUIRE_TRUE(codesDefect.empty(), 0,
               "fused_norm_quantize: the codes need a symmetric grid, a signed integer or floating type, got %s: %s",
               DataTypeUtils::asString(quantizedType).c_str(), codesDefect.c_str());
  std::vector<LongType> dims(shape::shapeOf(in), shape::shapeOf(in) + rank);
  auto* codes = ConstantShapeHelper::getInstance().createShapeInfo(quantizedType, 'c', dims);
  dims.pop_back();
  auto* scales = dims.empty() ? ConstantShapeHelper::getInstance().scalarShapeInfo(dtype)
                              : ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', dims);
  return SHAPELIST(codes, scales);
}

}  // namespace ops
}  // namespace sd
#endif
