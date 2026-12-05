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
// FP8 storage views for the data-movement helpers (stack, unstack, concat).
//
#ifndef LIBND4J_HELPERS_FP8_STORAGE_VIEWS_H
#define LIBND4J_HELPERS_FP8_STORAGE_VIEWS_H

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <helpers/ConstantShapeHelper.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// FP8 is outside SD_COMMON_TYPES (types.h's SD_FP8_TYPES_L), and a movement helper copies elements without reading
// their values. An FP8 call runs the helper's UINT8 instantiation over UINT8 views of the same buffers (same offset,
// shape and strides; a view does not own its buffer, and CUDA prepare/registerSpecialUse act on the shared
// DataBuffer), so every path copies bytes, including a TransformAny Assign or an NDArray::assign, which dispatch on
// the shapeInfo dtype. At the FP8 dtype that Assign widens through FLOAT32 and canonicalizes NaN payloads
// (types/float8.h), so selecting a helper over the FP8 types, or running its UINT8 instantiation over the FP8 arrays
// themselves, would not be a bit-exact copy.
inline bool isFp8Storage(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

// Every non-empty array of an FP8 copy carries that FP8 dtype: the copy moves storage, so it cannot convert.
inline void requireFp8Storage(const char* what, const std::vector<NDArray*>& arrays, DataType type) {
  for (NDArray* array : arrays) {
    if (array == nullptr || array->isEmpty() || array->dataType() == type) continue;
    std::string message = std::string(what) + ": an FP8 copy moves storage and needs its dtype for every array, got " +
                          DataTypeUtils::asString(array->dataType()) + " with " + DataTypeUtils::asString(type);
    THROW_EXCEPTION(message.c_str());
  }
}

// The UINT8 views of `originals` (an empty or absent array is passed through: no path reads its storage), deleted
// with this object.
struct Fp8StorageViews {
  std::vector<NDArray*> arrays;
  std::vector<NDArray*> owned;
  explicit Fp8StorageViews(const std::vector<NDArray*>& originals) {
    arrays.reserve(originals.size());
    for (NDArray* array : originals) {
      if (array == nullptr || array->isEmpty()) {
        arrays.push_back(array);
        continue;
      }
      NDArray* view = new NDArray(array->dataBuffer(),
                                  ConstantShapeHelper::getInstance().castToDataType(array->shapeInfo(), DataType::UINT8),
                                  array->getContext(), array->offset());
      owned.push_back(view);
      arrays.push_back(view);
    }
  }
  ~Fp8StorageViews() {
    for (NDArray* view : owned) delete view;
  }
  Fp8StorageViews(const Fp8StorageViews&) = delete;
  Fp8StorageViews& operator=(const Fp8StorageViews&) = delete;
};

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_FP8_STORAGE_VIEWS_H
