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
// @author AbdelRauf
//
#include <ops/declarable/helpers/reductions.h>
#include <system/selective_rendering.h>
namespace sd {
namespace ops {
namespace helpers {
//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void argMax_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argMin_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argAbsMax_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argAbsMin_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

//////////////////////////////////////////////////////////////////////////
// The output types the folds hold a position in directly: argIndex_'s Z, which is also its index and loop type
// (SD_INDEXING_TYPES).
static bool foldsPositionInOutput(DataType type) { return type == DataType::INT32 || type == DataType::INT64; }

// Any other output type -- BOOL, a narrower or unsigned integer, a float -- is one the shape function writes
// (argmax.cpp DECLARE_SHAPE_FN: D_ARG(0)), so the op executes it: the position is folded as INT64 and stored the way
// NDArray::assign converts a value, static_cast<Z>(position). BOOL is position != 0; a narrower integer keeps the
// position's low bits. The KernelSpec index reduction stores the same value through the lane's NARROW
// (KernelTemplates.h reduceFinalizeIsPredicate).
template <typename Fold>
static void argIndexInto(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions, Fold fold) {
  if (foldsPositionInOutput(output.dataType())) {
    fold(input, output, dimensions);
    return;
  }
  NDArray positions(output.shapeInfo(), DataType::INT64, false, output.getContext());
  fold(input, positions, dimensions);
  output.assign(&positions);
}

void argMax(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argMax_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argMin(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argMin_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argAbsMax(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argAbsMax_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argAbsMin(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argAbsMin_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
