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
// @author Shyrma Yurii (iuriish@yahoo.com), created on 16.11.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_gather)

#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/gather.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// Eager gather index validation (checkIndices). Called only when the indices are already
// host-visible, so it never adds a device synchronization or a D2H copy. Counts indices outside
// [0, limit) where limit = input->sizeAt(axis). Indices may be any (offset/stepped) view.
template <typename Y>
static sd::LongType gatherCountBadIndices_(NDArray* indices, const sd::LongType limit) {
  const Y* y = indices->bufferAsT<Y>();
  const sd::LongType len = indices->lengthOf();
  const sd::LongType rank = indices->rankOf();
  const sd::LongType* yShape = shape::shapeOf(indices->shapeInfo());
  const sd::LongType* yStride = shape::stride(indices->shapeInfo());

  bool packedC = (indices->ordering() == 'c');
  if (packedC && rank > 0) {
    sd::LongType expected = 1;
    for (sd::LongType d = rank - 1; d >= 0; --d) {
      if (yShape[d] == 1) continue;
      if (yStride[d] != expected) {
        packedC = false;
        break;
      }
      expected *= yShape[d];
    }
  }

  if (packedC) {
    if (len <= 65536) {
      sd::LongType bad = 0;
      for (sd::LongType i = 0; i < len; ++i) {
        const auto value = static_cast<sd::LongType>(y[i]);
        if (value < 0 || value >= limit) ++bad;
      }
      return bad;
    }
    auto func = PRAGMA_REDUCE_LONG {
      sd::LongType bad = 0;
      for (auto i = start; i < stop; ++i) {
        const auto value = static_cast<sd::LongType>(y[i]);
        if (value < 0 || value >= limit) ++bad;
      }
      return bad;
    };
    return samediff::Threads::parallel_long(func, LAMBDA_SUML, 0, len);
  }

  if (len <= 4096) {
    sd::LongType bad = 0;
    sd::LongType yCoords[SD_MAX_RANK];
    for (sd::LongType i = 0; i < len; ++i) {
      sd::LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      const auto value = static_cast<sd::LongType>(y[yOffset]);
      if (value < 0 || value >= limit) ++bad;
    }
    return bad;
  }

  auto func = PRAGMA_REDUCE_LONG {
    sd::LongType bad = 0;
    sd::LongType yCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      sd::LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      const auto value = static_cast<sd::LongType>(y[yOffset]);
      if (value < 0 || value >= limit) bad++;
    }
    return bad;
  };
  return samediff::Threads::parallel_long(func, LAMBDA_SUML, 0, len);
}

// int-arg indices are host values: intArgs[0] is the axis, intArgs[1..] are the indices.
static sd::LongType gatherCountBadIntArgIndices(const std::vector<sd::LongType>& intArgs, const sd::LongType limit) {
  sd::LongType bad = 0;
  for (size_t i = 1; i < intArgs.size(); i++) {
    if (intArgs[i] < 0 || intArgs[i] >= limit) bad++;
  }
  return bad;
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(gather, 1, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto indices = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  // Validated on every call, DSP-owned or not: a replayed plan may feed indices that differ from
  // the ones its warmup saw (ADR-0145). The host-visibility gate below keeps this free of syncs.
  const bool checkIndices = block.getBArguments()->empty() ? true : B_ARG(0);

  // Edge case: empty indices or empty input -> empty output
  bool indicesEmpty = indices != nullptr && (indices->isEmpty() || indices->lengthOf() == 0);
  bool inputEmpty = input->isEmpty() || input->lengthOf() == 0;
  bool outputEmpty = output->isEmpty() || output->lengthOf() == 0;

  if (indicesEmpty || inputEmpty || outputEmpty) {
    // For empty arrays, just return - nothing to gather
    return sd::Status::OK;
  }

  const sd::LongType numOfIntArgs = block.numI();

  std::vector<sd::LongType> intArgs;
  if (block.width() > 2) {
    intArgs = INPUT_VARIABLE(2)->template asVectorT<sd::LongType>();
  } else {
    if (numOfIntArgs == 0) {
      intArgs.emplace_back(0);
    } else {
      intArgs.reserve(numOfIntArgs);
      auto iArgs = block.getIArguments();
      for (sd::LongType i = 0; i < numOfIntArgs; i++) {
        intArgs.emplace_back(iArgs->at(i));
      }
    }
  }

  const sd::LongType inputRank = input->rankOf();
  if (intArgs[0] < 0) intArgs[0] += inputRank;

  // input validation
  REQUIRE_TRUE(intArgs[0] >= 0, 0,
               "GATHER op: input axis must be non-negative after normalization, but got %i!", intArgs[0]);
  REQUIRE_TRUE(intArgs[0] < inputRank, 0,
               "GATHER op: input axis must be smaller than input array rank, but got %i and %i correspondingly!",
               intArgs[0], inputRank);
  REQUIRE_TRUE(indices != nullptr || numOfIntArgs > 1, 0,
               "GATHER op: indices should be provided either as additional input array or as IntArguments !");
  // gather moves elements without casting (shape function: output dtype == input dtype); the
  // CPU rank-1 path and every CUDA kernel copy with one element type, so enforce it explicitly.
  // Strings move through strings::writeMapped, which re-encodes them into the output's string dtype.
  REQUIRE_TRUE(output->dataType() == input->dataType() || (output->isS() && input->isS()), 0,
               "GATHER op: output data type must equal input data type, but got %s and %s correspondingly!",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());
  // Index contract: every integer dtype (ALL_INTS), value = static_cast<LongType>(stored value) on
  // every backend. Floating-point indices are not a contract: the CUDA helper never instantiated
  // them (SD_INDEXING_TYPES selector -> unknown-type throw) while CPU truncated, the ONNX importer
  // already casts, and the DL4J embedding converters cast their float network input to INT32.
  REQUIRE_TRUE(indices == nullptr || DataTypeUtils::isZ(indices->dataType()), 0,
               "GATHER op: indices must have an integer data type, but got %s!",
               indices == nullptr ? "none" : DataTypeUtils::asString(indices->dataType()).c_str());

  // Index validation never waits on the host. Host-actual indices (int args, or an indices array
  // whose host copy is actual) are checked here, and a bad one fails the op. Device-resident
  // indices are not read here: that would cost a stream sync + D2H copy per call. checkIndices is
  // passed to the helper, whose CUDA kernels are armed with the device's KernelStatusRecord
  // whatever the indices' residency (a kernel captured over host-actual indices must still record
  // a device-written index on a later replay). They record the first out-of-range index
  // (KERNEL_STATUS_GATHER_INDEX), which fails the next op on that device or the plan at its exit.
  // Out-of-range indices are never clamped: every kernel (CPU and CUDA) writes a zero slice for
  // them (ADR 0128), and with checkIndices off that is the whole contract. CPU buffers are always
  // host-actual, so CPU always takes the host check.
  if (checkIndices && (indices == nullptr || indices->isActualOnHostSide())) {
    const sd::LongType limit = input->sizeAt(intArgs[0]);
    sd::LongType numOfBadIndx = 0;
    if (indices == nullptr) {
      numOfBadIndx = gatherCountBadIntArgIndices(intArgs, limit);
    } else {
      BUILD_SINGLE_SELECTOR(indices->dataType(), numOfBadIndx = gatherCountBadIndices_, (indices, limit),
                            SD_INTEGER_TYPES);
    }

    // Diagnostic: dump actual index values when OOB detected
    if (numOfBadIndx > 0 && sd::Environment::getInstance().isDebug()) {
      sd::LongType axis = intArgs[0];
      sd::LongType dimSize = input->sizeAt(axis);
      // Read on the host through the framework's coherence (no direct sync)
      if (indices != nullptr) {
        NDArray::preparePrimaryUse({}, {indices});
        sd_debug("GATHER OOB DIAGNOSTIC: axis=%lld dimSize=%lld indicesShape=", axis, dimSize);
        for (int r = 0; r < indices->rankOf(); r++) {
          sd_debug("%s%lld", r > 0 ? "x" : "", indices->sizeAt(r));
        }
        sd_debug(" dtype=%d\n", (int)indices->dataType());
        sd_debug("GATHER OOB STRIDES: indicesStrides=[%s", "");
        const sd::LongType* _istrides = indices->stridesOf();
        for (int r = 0; r < indices->rankOf(); r++) {
          sd_debug("%s%lld", r > 0 ? "," : "", (long long)_istrides[r]);
        }
        sd_debug("] order=%c offset=%lld bufAddr=%p\n", indices->ordering(),
                  (long long)indices->offset(),
                  indices->dataBuffer() ? indices->dataBuffer()->primary() : nullptr);
        sd::LongType dumpCount = std::min(indices->lengthOf(), (sd::LongType)32);
        for (sd::LongType idx = 0; idx < dumpCount; idx++) {
          auto val = indices->e<sd::LongType>(idx);
          sd_debug("  indices[%lld] = %lld %s\n", idx, val,
                    (val < 0 || val >= dimSize) ? "<-- OOB" : "");
        }
        sd_debug("GATHER OOB INPUT: inputShape=[%s", "");
        for (int r = 0; r < input->rankOf(); r++) {
          sd_debug("%s%lld", r > 0 ? "x" : "", (long long)input->sizeAt(r));
        }
        sd_debug("] inputStrides=[%s", "");
        const sd::LongType* _in_strides = input->stridesOf();
        for (int r = 0; r < input->rankOf(); r++) {
          sd_debug("%s%lld", r > 0 ? "," : "", (long long)_in_strides[r]);
        }
        sd_debug("] order=%c offset=%lld\n", input->ordering(), (long long)input->offset());
        NDArray::registerPrimaryUse({}, {indices});
      }
    }

    // Check condition after cleanup
    REQUIRE_TRUE(numOfBadIndx == 0, 0,
                 "GATHER OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 numOfBadIndx);
  }

  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h): output element (a, j, b) -- a over the input
    // dimensions before the axis, j over the indices in C order, b over those after it -- is input element
    // (a, indices[j], b). An index outside [0, extent) yields the empty string, the string form of the zero slice
    // (ADR 0128); with checkIndices it is refused before anything is written, wherever the indices reside.
    const sd::LongType axis = intArgs[0];
    const sd::LongType extent = input->sizeAt(axis);
    std::vector<sd::LongType> picks;
    if (indices != nullptr) {
      NDArray::preparePrimaryUse({}, {indices});
      picks.resize(static_cast<size_t>(indices->lengthOf()));
      for (sd::LongType j = 0; j < indices->lengthOf(); ++j) picks[static_cast<size_t>(j)] = indices->e<sd::LongType>(j);
      NDArray::registerPrimaryUse({}, {indices});
    } else {
      picks.assign(intArgs.begin() + 1, intArgs.end());
    }
    sd::LongType outer = 1;
    sd::LongType inner = 1;
    for (sd::LongType d = 0; d < axis; ++d) outer *= input->sizeAt(d);
    for (sd::LongType d = axis + 1; d < inputRank; ++d) inner *= input->sizeAt(d);
    const sd::LongType numPicks = static_cast<sd::LongType>(picks.size());
    REQUIRE_TRUE(output->lengthOf() == outer * numPicks * inner, 0,
                 "GATHER op: %lld strings are gathered, but the output holds %lld!",
                 static_cast<long long>(outer * numPicks * inner), static_cast<long long>(output->lengthOf()));
    if (checkIndices) {
      sd::LongType bad = 0;
      for (sd::LongType pick : picks)
        if (pick < 0 || pick >= extent) bad++;
      REQUIRE_TRUE(bad == 0, 0,
                   "GATHER OP: please check elements of indices-array, total number of wrong elements is %lld!",
                   static_cast<long long>(bad));
    }
    const sd::LongType count = output->lengthOf();
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    for (sd::LongType o = 0; o < count; ++o) {
      const sd::LongType b = o % inner;
      const sd::LongType j = (o / inner) % numPicks;
      const sd::LongType a = o / (inner * numPicks);
      const sd::LongType pick = picks[static_cast<size_t>(j)];
      if (pick < 0 || pick >= extent) continue;
      map[static_cast<size_t>(o)].source = 0;
      map[static_cast<size_t>(o)].index = (a * extent + pick) * inner + b;
    }
    strings::writeMapped("gather (strings)", std::vector<NDArray*>{input}, *output, map);
    return sd::Status::OK;
  }

  helpers::gather(block.launchContext(), input, indices, output, intArgs, checkIndices);

  return sd::Status::OK;
}

DECLARE_TYPES(gather) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // The indices (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement; the
  // tensor axis (input 2) stays SHAPE (its shape-value declaration).
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 2);
  // Strings gather through strings::writeMapped (op body).
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, FLOAT8, FLOAT8_E5M2, ALL_STRINGS});
  // indices: integer dtypes only (see the index-contract REQUIRE_TRUE in the op body)
  getOpDescriptor()->setAllowedInputTypes(1, {ALL_INTS});
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, FLOAT8, FLOAT8_E5M2, ALL_STRINGS});
  // The standard 2-input form (gather(input, indices), axis via iArg) is NOT
  // value-dependent: its output shape is derivable from input shapes + the axis
  // iArg alone. The 3-input dynamic-axis form (gather(input, indices, axis))
  // reads INPUT_VARIABLE(2)'s VALUE in DECLARE_SHAPE_FN to pick which input dims
  // land before/after the indices' shape, so that wiring IS value-dependent.
  // setShapeValueInputs({2}) is wiring-aware: hasShapeValueInputs(numInputs, ...)
  // is false for the 2-input form (index 2 doesn't exist) and true only once a
  // third input is actually wired, so NativePlanCompiler's final corrective gate
  // (outputShapeDependsOnInputValues &&= hasShapeValueInputs(numInputs, ...))
  // keeps the 2-input form classified as NOT value-dependent.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_GATHER |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()->setShapeValueInputs({2});
}

// llama.cpp-compat name: ggml get_rows(weights, indices) == gather(weights, indices) with default axis 0
DECLARE_SYN(get_rows, gather);

DECLARE_SHAPE_FN(gather) {
  // check shape of paddings
  auto inputShapeInfo = inputShape->at(0);
  sd::LongType* outputShapeInfo = nullptr;

  sd::LongType axis = 0;

  if (block.width() > 2) {
    // Guard: INPUT_VARIABLE(2) can be null during the DSP shape pre-pass when
    // _fastpath_in is null-padded to slot.wiring.numInputs. Fall back to iArgs
    // when the axis NDArray is absent to avoid null-ptr SIGSEGV (si_addr=0x10).
    auto axisArr = INPUT_VARIABLE(2);
    if (axisArr != nullptr) {
      axis = axisArr->e<sd::LongType>(0);
    } else {
      axis = block.numI() > 0 ? block.getIArguments()->at(0) : 0;
    }
  } else
    axis = block.numI() > 0 ? block.getIArguments()->at(0) : 0;

  sd::LongType inputRank = shape::rank(inputShapeInfo);
  if (axis < 0) axis += inputRank;

  REQUIRE_TRUE(axis >= 0, 0,
               "GATHER op: input axis must be non-negative after normalization, but got %i!", axis);
  REQUIRE_TRUE(axis < inputRank, 0,
               "GATHER op: input axis must be smaller than input array rank, but got %i and %i correspondingly!", axis,
               inputRank);

  bool isEmpty = false;

  if (block.width() > 1) {
    auto indicesShapeInfo = inputShape->at(1);

    sd::LongType indicesRank = shape::rank(indicesShapeInfo);

    sd::LongType outputRank = inputRank + indicesRank - 1;

    // Special handling for scalar output (rank 0)
    if (outputRank == 0) {
      auto result = ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(inputShapeInfo));
      return SHAPELIST(result);
    }

    ALLOCATE(outputShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outputRank), sd::LongType);

    // fill output shapeInfo
    outputShapeInfo[0] = outputRank;
    sd::LongType shapeIdx = 1;

    for (sd::LongType i = 0; i < axis; ++i) outputShapeInfo[shapeIdx++] = inputShapeInfo[i + 1];

    for (sd::LongType i = 0; i < indicesRank; ++i) outputShapeInfo[shapeIdx++] = indicesShapeInfo[i + 1];

    for (sd::LongType i = axis + 1; i < inputRank; ++i) outputShapeInfo[shapeIdx++] = inputShapeInfo[i + 1];
  } else if (block.numI() > 1) {
    int indicesRank = block.numI() == 2 ? 0 : 1;

    sd::LongType outputRank = inputRank + indicesRank - 1;

    // Special handling for scalar output (rank 0)
    if (outputRank == 0) {
      auto result = ConstantShapeHelper::getInstance().scalarShapeInfo(ArrayOptions::dataType(inputShapeInfo));
      return SHAPELIST(result);
    }

    ALLOCATE(outputShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outputRank), sd::LongType);

    // building shape manually
    outputShapeInfo[0] = outputRank;
    int shapeIdx = 1;
    for (sd::LongType i = 0; i < axis; ++i) outputShapeInfo[shapeIdx++] = inputShapeInfo[i + 1];

    if (block.numI() > 2) outputShapeInfo[shapeIdx++] = block.numI() - 1;

    for (sd::LongType i = axis + 1; i < inputRank; ++i) outputShapeInfo[shapeIdx++] = inputShapeInfo[i + 1];
  } else
    REQUIRE_TRUE(false, 0,
                 "GATHER op: indices should be provided either as additional input array or as IntArguments !");

  ShapeUtils::updateStridesAndType(outputShapeInfo, inputShapeInfo, shape::order(inputShapeInfo));

  // Check if output has any zero dimensions (making it empty)
  if (shape::length(outputShapeInfo) == 0) {
    ArrayOptions::setPropertyBit(outputShapeInfo, ARRAY_EMPTY);
  }

  auto result = ConstantShapeHelper::getInstance().bufferForShapeInfo(outputShapeInfo)->primary();
  RELEASE(outputShapeInfo, block.getWorkspace());
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd
#endif
