/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author raver119@gmail.com
//

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_compat_sparse_to_dense)
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <helpers/StringUtils.h>
#include <ops/declarable/helpers/sparse_to_dense.h>
#include <system/selective_rendering.h>

#include <string>
#include <utility>
#include <vector>
namespace sd {
namespace ops {
namespace helpers {
// The dense C-order element every sparse tuple lands on (TF SparseToDense): `indices` holds one rank-long coordinate
// tuple per sparse value, in order, and `values` holds one value per tuple or a single value every tuple takes. Every
// coordinate is range-checked against the output's extents.
static std::vector<LongType> sparseTargets(NDArray& indices, NDArray& values, NDArray& output) {
  const int rank = output.rankOf();
  const LongType numValues = values.lengthOf();
  if (rank > 0 && indices.lengthOf() % rank != 0) {
    const std::string message = "compat_sparse_to_dense: " + std::to_string(indices.lengthOf()) +
                                " indices do not form rank-" + std::to_string(rank) + " coordinate tuples";
    THROW_EXCEPTION(message.c_str());
  }
  const LongType tuples = rank == 0 ? numValues : indices.lengthOf() / rank;
  if (numValues != tuples && numValues != 1) {
    const std::string message = "compat_sparse_to_dense: " + std::to_string(numValues) + " sparse values for " +
                                std::to_string(tuples) + " index tuples (one per tuple, or one for all)";
    THROW_EXCEPTION(message.c_str());
  }
  const LongType* extents = shape::shapeOf(output.shapeInfo());
  std::vector<LongType> targets(static_cast<size_t>(tuples), 0);
  for (LongType t = 0; t < tuples; ++t) {
    LongType flat = 0;
    for (int p = 0; p < rank; ++p) {
      const LongType coordinate = indices.e<LongType>(t * rank + p);
      if (coordinate < 0 || coordinate >= extents[p]) {
        const std::string message = "compat_sparse_to_dense: index tuple " + std::to_string(t) + " has coordinate " +
                                    std::to_string(coordinate) + " on axis " + std::to_string(p) + " of extent " +
                                    std::to_string(extents[p]);
        THROW_EXCEPTION(message.c_str());
      }
      flat = flat * extents[p] + coordinate;
    }
    targets[static_cast<size_t>(t)] = flat;
  }
  return targets;
}

// Writes each tuple's value at its dense element, in tuple order (a later tuple replaces an earlier one naming the same
// element), through each operand's own strides.
template <typename X>
static void fill_(NDArray& values, NDArray& output, const std::vector<LongType>& targets) {
  const auto* v = values.bufferAsT<X>();
  auto* z = output.bufferAsT<X>();
  const int zRank = output.rankOf();
  const int vRank = values.rankOf();
  const bool broadcast = values.lengthOf() == 1;
  LongType zCoords[SD_MAX_RANK];
  LongType vCoords[SD_MAX_RANK];
  for (size_t t = 0; t < targets.size(); ++t) {
    const LongType target = targets[t];
    INDEX2COORDS(target, zRank, shape::shapeOf(output.shapeInfo()), zCoords);
    LongType zOffset;
    COORDS2INDEX(zRank, shape::stride(output.shapeInfo()), zCoords, zOffset);
    const LongType valueIndex = broadcast ? 0 : static_cast<LongType>(t);
    INDEX2COORDS(valueIndex, vRank, shape::shapeOf(values.shapeInfo()), vCoords);
    LongType vOffset;
    COORDS2INDEX(vRank, shape::stride(values.shapeInfo()), vCoords, vOffset);
    z[zOffset] = v[vOffset];
  }
}

void compat_sparse_to_dense(NDArray& values, NDArray& indices, NDArray* def, NDArray& output) {
  if (output.isS()) {
    const char* op = "compat_sparse_to_dense (strings)";
    // String elements have their own byte lengths: each dense element takes the value whose tuple last names it, or
    // the default's first string (the fill; an empty string without a default), each in the output's string dtype.
    NDArray::preparePrimaryUse({}, {&indices});
    const std::vector<LongType> targets = sparseTargets(indices, values, output);
    NDArray::registerPrimaryUse({}, {&indices});
    const bool broadcast = values.lengthOf() == 1;
    std::vector<strings::SourceElement> map(static_cast<size_t>(output.lengthOf()));
    for (size_t t = 0; t < targets.size(); ++t) {
      map[static_cast<size_t>(targets[t])].source = 0;
      map[static_cast<size_t>(targets[t])].index = broadcast ? 0 : static_cast<LongType>(t);
    }
    strings::writeMapped(op, std::vector<NDArray*>{&values}, output, map, def);
  } else {
    // numeric case is trivial, since all elements have equal sizes

    // write out default values, if they are present
    if (def != nullptr) {
      output.assign(def);
      NDArray::preparePrimaryUse({&output}, {&output, &values, &indices});
    } else {
      NDArray::preparePrimaryUse({&output}, {&values, &indices});
    }
    const std::vector<LongType> targets = sparseTargets(indices, values, output);
    BUILD_SINGLE_SELECTOR(values.dataType(), fill_, (values, output, targets), SD_COMMON_TYPES);
    NDArray::registerPrimaryUse({&output}, {&values, &indices});
  }
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif