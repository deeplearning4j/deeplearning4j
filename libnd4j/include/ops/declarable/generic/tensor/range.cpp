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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_range)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/range.h>
#include <system/env_functions.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(range, -2, 1, false, -2, -2) {
  auto output = OUTPUT_VARIABLE(0);
  const int numInArrs = block.width();
  const int numTArgs = block.getTArguments()->size();
  const int numIArgs = block.getIArguments()->size();

  NDArray *s = nullptr;
  NDArray *d = nullptr;

  bool localS = false;
  bool localD = false;
  if (output->isEmpty()) return Status::OK;

  if (numInArrs > 0) {
    if (numInArrs == 1) {
      if (output->isR()) {
        s = NDArrayFactory::create_(0.0f, block.launchContext());
        d = NDArrayFactory::create_(1.0f, block.launchContext());
      } else {
        s = NDArrayFactory::create_(0, block.launchContext());
        d = NDArrayFactory::create_(1, block.launchContext());
      }
      localS = true;
      localD = true;
    } else if (numInArrs == 2) {
      s = INPUT_VARIABLE(0);
      if (output->isR()) {
        d = NDArrayFactory::create_(1.0f, block.launchContext());
      } else {
        d = NDArrayFactory::create_(1, block.launchContext());
      }
      localD = true;
    } else {
      s = INPUT_VARIABLE(0);
      d = INPUT_VARIABLE(2);
    }
  } else if (numIArgs > 0) {
    if (numIArgs == 1) {
      s = NDArrayFactory::create_(0, block.launchContext());
      d = NDArrayFactory::create_(1, block.launchContext());
    } else if (numIArgs == 2) {
      s = NDArrayFactory::create_(INT_ARG(0), block.launchContext());
      d = NDArrayFactory::create_(1, block.launchContext());
    } else {
      s = NDArrayFactory::create_(INT_ARG(0), block.launchContext());
      d = NDArrayFactory::create_(INT_ARG(2), block.launchContext());
    }

    localS = true;
    localD = true;
  } else if (numTArgs > 0) {
    if (numTArgs == 1) {
      s = NDArrayFactory::create_(0.0f, block.launchContext());
      d = NDArrayFactory::create_(1.0f, block.launchContext());
    } else if (numTArgs == 2) {
      s = NDArrayFactory::create_(T_ARG(0), block.launchContext());
      d = NDArrayFactory::create_(1.0f, block.launchContext());
    } else {
      // Keep these at double precision: the output dtype decided by the shape
      // function (DECLARE_SHAPE_FN's numTArgs>0 branch) may be DOUBLE (e.g.
      // env_precisionBoostAllowed()), and creating these as FLOAT here would
      // round T_ARG(0)/T_ARG(2) to float precision before helpers::range ever
      // widens them back out -- a value like 0.1 would already be wrong by the
      // time it reached a DOUBLE output.
      double start = T_ARG(0);
      double delta = T_ARG(2);
      s = NDArrayFactory::create_<double>(start, block.launchContext());
      d = NDArrayFactory::create_<double>(delta, block.launchContext());
    }

    localS = true;
    localD = true;
  } else {
    REQUIRE_TRUE(
        false, 0,
        "CUSTOM RANGE OP: op should have inputs defined in any possible way: T_args, INT_args, or INPUT variables!");
  }

  NDArray& start = *s;
  NDArray& delta = *d;
  NDArray& outputRef = *output;
  helpers::range(block.launchContext(), start, delta, outputRef);

  if (localS) delete s;

  if (localD) delete d;
  return Status::OK;
}

DECLARE_SHAPE_FN(range) {
  const int numInArrs = block.width();
  const int numTArgs = block.getTArguments()->size();
  const int numIArgs = block.getIArguments()->size();
  LongType steps = 0;
  // FIXED: Don't access INPUT_VARIABLE(0) when there are no input arrays!
  // Range can be called with T_args or I_args instead of input arrays.
  // Each branch below will set the correct dataType based on the input mode.
  // Track if D_ARG was used so we don't override it later
  const bool hasDArg = block.numD() > 0;
  DataType dataType = hasDArg ? D_ARG(0) : (numInArrs > 0 ? ArrayOptions::dataType(inputShape->at(0)) : static_cast<sd::DataType>(sd::env_defaultFloatDataType()));

  if (numInArrs > 0) {
    auto dtype = ArrayOptions::dataType(inputShape->at(0));
    auto isR = DataTypeUtils::isR(dtype);
    auto isZ = DataTypeUtils::isZ(dtype);

    if (isR) {
      double start(0), limit, delta(1);

      if (numInArrs == 1)
        limit = INPUT_VARIABLE(0)->e<double>(0);
      else if (numInArrs == 2) {
        start = INPUT_VARIABLE(0)->e<double>(0);
        limit = INPUT_VARIABLE(1)->e<double>(0);
      } else {
        start = INPUT_VARIABLE(0)->e<double>(0);
        limit = INPUT_VARIABLE(1)->e<double>(0);
        delta = INPUT_VARIABLE(2)->e<double>(0);
      }

      if (limit == start) {
        // Return empty 1D array [0] to match TF
        std::vector<LongType> shape = {0};
        return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, shape));
      }

      REQUIRE_TRUE(delta != 0, 0, "CUSTOM RANGE OP: delta should not be equal to zero !");

      // TF/numpy arange length: ceil((limit-start)/delta) in double. See
      // ops/declarable/helpers/range.h -- every lane shares this formula.
      steps = helpers::rangeLengthFloat(start, limit, delta);

      if (!hasDArg) dataType = dtype;

      if(steps <= 0) {
        std::string errorMessage;
        errorMessage += "CUSTOM RANGE OP: value of (limit-start)/delta should be positive !\n";
        errorMessage += "But got: (";
        errorMessage += std::to_string(limit);
        errorMessage += " - ";
        errorMessage += std::to_string(start);
        errorMessage += ") / ";
        errorMessage += std::to_string(delta);
        errorMessage += " = ";
        errorMessage += std::to_string(steps);
        errorMessage += "\n";
        THROW_EXCEPTION(errorMessage.c_str());
      }
    } else if (isZ) {
      LongType start(0), limit, delta(1);

      // NDArray::e<LongType> performs numeric conversion directly. Creating
      // temporary INT64 arrays here launches device casts during host-side shape
      // inference, which is invalid while a DSP composite replay guard is active.
      if (numInArrs == 1) {
        limit = INPUT_VARIABLE(0)->e<LongType>(0);
      } else if (numInArrs == 2) {
        start = INPUT_VARIABLE(0)->e<LongType>(0);
        limit = INPUT_VARIABLE(1)->e<LongType>(0);
      } else {
        start = INPUT_VARIABLE(0)->e<LongType>(0);
        limit = INPUT_VARIABLE(1)->e<LongType>(0);
        delta = INPUT_VARIABLE(2)->e<LongType>(0);
      }

      if (limit == start) {
        // Return [0] to match TF
        std::vector<LongType> shape = {0};
        return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, shape));
      }

      REQUIRE_TRUE(delta != 0, 0, "CUSTOM RANGE OP: delta should not be equal to zero !");

      // Exact integer ceil-division length. See ops/declarable/helpers/range.h.
      steps = helpers::rangeLengthInteger(start, limit, delta);

      if (!hasDArg) dataType = dtype;

      if(steps <= 0) {
        std::string errorMessage;
        errorMessage += "CUSTOM RANGE OP: value of (limit-start)/delta should be positive !\n";
        errorMessage += "But got: (";
        errorMessage += std::to_string(limit);
        errorMessage += " - ";
        errorMessage += std::to_string(start);
        errorMessage += ") / ";
        errorMessage += std::to_string(delta);
        errorMessage += " = ";
        errorMessage += std::to_string(steps);
        errorMessage += "\n";
        THROW_EXCEPTION(errorMessage.c_str());
      }

    }
  } else if (numIArgs > 0) {
    LongType start(0), limit, delta(1);

    if (numIArgs == 1)
      limit = INT_ARG(0);
    else if (numIArgs == 2) {
      start = INT_ARG(0);
      limit = INT_ARG(1);
    } else {
      start = INT_ARG(0);
      limit = INT_ARG(1);
      delta = INT_ARG(2);
    }

    if (limit == start) {
      // Return [0] to match TF
      return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfo(sd::DataType::INT32));
    }

    REQUIRE_TRUE(delta != 0, 0, "CUSTOM RANGE OP: delta should not be equal to zero !");

    if (!hasDArg) {
      if (limit > DataTypeUtils::max<int>())
        dataType = INT64;
      else
        dataType = INT32;
    }

    // Exact integer ceil-division length. See ops/declarable/helpers/range.h.
    steps = helpers::rangeLengthInteger(start, limit, delta);

    if(steps <= 0) {
      std::string errorMessage;
      errorMessage += "CUSTOM RANGE OP: value of (limit-start)/delta should be positive !\n";
      errorMessage += "But got: (";
      errorMessage += std::to_string(limit);
      errorMessage += " - ";
      errorMessage += std::to_string(start);
      errorMessage += ") / ";
      errorMessage += std::to_string(delta);
      errorMessage += " = ";
      errorMessage += std::to_string(steps);
      errorMessage += "\n";
      THROW_EXCEPTION(errorMessage.c_str());
    }

  } else if (numTArgs > 0) {
    double start(0), limit, delta(1);

    if (numTArgs == 1)
      limit = T_ARG(0);
    else if (numTArgs == 2) {
      start = T_ARG(0);
      limit = T_ARG(1);
    } else {
      start = T_ARG(0);
      limit = T_ARG(1);
      delta = T_ARG(2);
    }

    if (limit == start) {
      // Return [0] to match TF
      std::vector<LongType> shape = {0};
      return SHAPELIST(
          ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(static_cast<sd::DataType>(sd::env_defaultFloatDataType()),shape));
    }

    REQUIRE_TRUE(delta != 0, 0, "CUSTOM RANGE OP: delta should not be equal to zero !");

    // TF/numpy arange length: ceil((limit-start)/delta) in double. See
    // ops/declarable/helpers/range.h -- every lane shares this formula.
    steps = helpers::rangeLengthFloat(start, limit, delta);

    if (!hasDArg) {
      if (sd::env_precisionBoostAllowed())
        dataType = DOUBLE;
      else
        dataType = static_cast<sd::DataType>(sd::env_defaultFloatDataType());
    }

    if(steps <= 0) {
      std::string errorMessage;
      errorMessage += "CUSTOM RANGE OP: value of (limit-start)/delta should be positive !\n";
      errorMessage += "But got: (";
      errorMessage += std::to_string(limit);
      errorMessage += " - ";
      errorMessage += std::to_string(start);
      errorMessage += ") / ";
      errorMessage += std::to_string(delta);
      errorMessage += " = ";
      errorMessage += std::to_string(steps);
      errorMessage += "\n";
      THROW_EXCEPTION(errorMessage.c_str());
    }
  } else {
    REQUIRE_TRUE(
        false, 0,
        "CUSTOM RANGE OP: op should have inputs defined in any possible way: T_args, INT_args, or INPUT variables!");
  }


  REQUIRE_TRUE(steps > 0, 0, "CUSTOM RANGE OP: value of (limit-start)/delta should be positive !");
  if(steps == 0) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(dataType));
  }

  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(steps, dataType));
}

DECLARE_TYPES(range) {
  // FP8 (ADR-0166): start + i * delta is computed into a FLOAT32 output and rounded once into an FP8 one; an FP8 operand
  // converts exactly to FLOAT32. FP8 is admitted by the legalization, never named here
  // (OpDescriptor::validateFp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);

  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Shape fn reads start/limit/delta from whichever of INPUT_VARIABLE(0,1,2) are wired.
  getOpDescriptor()->setShapeValueInputs({0, 1, 2});
  getOpDescriptor()->setHostReadInputs({});
}
}  // namespace ops
}  // namespace sd

#endif
