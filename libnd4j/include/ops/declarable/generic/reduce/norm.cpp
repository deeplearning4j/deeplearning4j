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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_norm)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>

#include <cmath>

namespace sd {
namespace ops {

// norm's argument checks, the ONE statement its body and its shape step (calculateOutputShape below,
// DECLARE_REDUCTION_OP_WITH_SHAPE_VALIDATION) both run, so every lane raises the same message: a DSP plan infers
// shapes before any backend admits the call, and a lane that forbids native slots would otherwise never reach the
// body's checks. It reads only the call's tArgs, its iArg count, the input's rank and the axes input's LENGTH (the
// body's dims.size() is that length, not the axes' values) -- never an element of any buffer -- so the shape step
// reads no device memory and never syncs.
//   mode       T_ARG(0) truncated toward zero. That conversion is undefined unless the truncated value is an int
//              ([conv.fpint]): a NaN, an infinity or a value at or past 2^31 (at or below -2^31 - 1) names no mode.
//   mode 0     Frobenius: over two axes, or over the whole of a rank-2 input.
//   p-norm     every mode outside 0..4 reads p = T_ARG(1).
// A call without T_ARG(0) is DeclarableOp's own argument-count check (the op declares one tArg).
static void normCallValidation(sd::graph::Context& block, int inputRank, LongType dims) {
  if (block.getTArguments()->empty()) return;
  const double requestedMode = T_ARG(0);
  REQUIRE_TRUE(!std::isnan(requestedMode) && requestedMode > -2147483649.0 && requestedMode < 2147483648.0, 0,
               "Norm: the mode T_ARG(0) must be a number inside int's range, but got %f", requestedMode);
  const int mode = static_cast<int>(requestedMode);
  if (mode == 0) {
    REQUIRE_TRUE(dims == 2 || (inputRank == 2 && dims == 0), 0, "Norm: Frobenius is defined for 2D matrices or TADS only");
  } else if (mode < 0 || mode > 4) {
    REQUIRE_TRUE(block.getTArguments()->size() > 1, 0, "P-Norm reductions requires 2 TArguments, but only 1 was provided");
  }
}

// The axes count native's switch tests: input 1's length when the call wires the axes as an input, else the iArgs.
sd::ShapeList* SD_BACKEND_OPS_CLASS(norm)::calculateOutputShape(sd::ShapeList* inputShape, sd::graph::Context& block) {
  const LongType dims = inputShape->size() > 1 ? shape::length(inputShape->at(1))
                                               : static_cast<LongType>(block.getIArguments()->size());
  normCallValidation(block, shape::rank(inputShape->at(0)), dims);
  return DeclarableReductionOp::calculateOutputShape(inputShape, block);
}

REDUCTION_OP_IMPL(norm, 1, 1, false, 1, -2) {
  auto input = INPUT_VARIABLE(0);
  NDArray *output = OUTPUT_VARIABLE(0);

  normCallValidation(block, input->rankOf(),
                     block.width() > 1 ? INPUT_VARIABLE(1)->lengthOf()
                                       : static_cast<LongType>(block.getIArguments()->size()));
  const int mode = static_cast<int>(T_ARG(0));
  std::vector<sd::LongType> dims = *block.getIArguments();
  bool overwrite = false;

  if (block.width() == 1) {
    output = OUTPUT_VARIABLE(0);
  } else {
    auto axisVector = INPUT_VARIABLE(1);
    dims.resize(axisVector->lengthOf());
    helpers::adjustAxis(input->rankOf(), axisVector, dims);
    // The reduced shape in the caller's output type: z may be any float type whatever x's (ALL_FLOATS), and the
    // reduction writes the caller's own output whenever its shape is the reduced one, as the iArgs path does. An
    // x-typed shape here made every z of another type compare unequal, so the reduction went to a fresh x-typed
    // array and the caller's z was never written.
    auto shape = ShapeUtils::evalReduceShapeInfo(input->ordering(), &dims, *input, output->dataType(), false, false);
    if (!shape::equalsStrict(shape, output->shapeInfo())) {
      output = new NDArray(shape, false, block.launchContext());
      overwrite = true;
    }
  }
  switch (mode) {
    case 0: {
      // fro (normCallValidation REQUIREd the matrix domain)
      input->reduceAlongDimension(reduce::NormFrobenius, output, &dims, false, output->rankOf() == 2);
    } break;
    case 1: {
      // euclidean
      if ((input->rankOf() == 2 && dims.size() == 0) || dims.size() == 2) {
        input->reduceAlongDimension(reduce::NormFrobenius, output, &dims, false, output->rankOf() == 2);
      } else {
        input->reduceAlongDimension(reduce::Norm2, output, &dims, false, output->rankOf() == 2);
      }
    } break;
    case 2: {
      // 1
      input->reduceAlongDimension(reduce::Norm1, output, &dims, false, output->rankOf() == 2);
    } break;
    case 3: {
      // 2
      input->reduceAlongDimension(reduce::Norm2, output, &dims, false, output->rankOf() == 2);
    } break;
    case 4: {
      // inf-norm
      input->reduceAlongDimension(reduce::NormMax, output, &dims, false, output->rankOf() == 2);
    } break;
    default: {
      // p-norm: mode is T_ARG(0), the exponent p is T_ARG(1). The previous check inspected
      // iArgs (which hold the reduction axes, not the T-arguments) so it never actually
      // validated the presence of p, and NormP was invoked with a null extraParams buffer,
      // causing a null deref when the op read params[0]/extraParams[0]. normCallValidation REQUIREs T_ARG(1).
      double p = T_ARG(1);
      ExtraArguments pArgs({p});
      input->reduceAlongDimension(reduce::NormP, output, &dims, false, output->rankOf() == 2, &pArgs);
    }
  }

  if (overwrite) {
    OVERWRITE_RESULT(output);
  }

  return sd::Status::OK;
};

DECLARE_TYPES(norm) {
  // An FP8 input reduces as its exact FLOAT32 value (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE); getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // The shape step reads the axes' values (DeclarableReductionOp::calculateOutputShape), as reduce_sum's does: input 1
  // is a shape-value input, and no other input's values shape the output.
  getOpDescriptor()->setShapeValueInputs({1});
}
}  // namespace ops
}  // namespace sd

#endif
