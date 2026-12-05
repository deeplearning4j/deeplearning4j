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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <ops/declarable/helpers/fp8_storage_views.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/specials.h>
#include <system/selective_rendering.h>
#if NOT_EXCLUDED(OP_concat)
namespace sd {
namespace ops {
namespace helpers {
//////////////////////////////////////////////////////////////////////////
template <typename T>
static void concat_(const std::vector<NDArray*>& inArrs, NDArray& output, const int axis) {
  sd::SpecialMethods<T>::concatCpuGeneric(inArrs, output, axis);
}

void concat(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int axis) {
  // Handle case where there are no input arrays
  if (inArrs.empty()) {
    return;
  }

  // Handle case where output is empty - check both isEmpty() flag AND length
  // Arrays with shape like [0,1] might not have ARRAY_EMPTY flag but still have no data
  if (output.isEmpty() || output.lengthOf() == 0) {
    return;
  }

  // Also check if output buffer is null (defensive check)
  if (output.getDataBuffer() == nullptr) {
    return;
  }

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  // FP8 is outside SD_COMMON_TYPES, and concat moves elements without reading their values. Every input
  // carries the output's dtype (the concat op casts into it first), and the UINT8 instantiation runs over
  // UINT8 views of the same buffers (fp8_storage_views.h), so every path copies bytes: the memcpy cases, the
  // strided general case, and the single-survivor and single-input NDArray::assign, which dispatch on the
  // views' UINT8 dtype. Running the UINT8 instantiation over the FP8 arrays themselves left that assign at
  // FLOAT8, which canonicalizes NaN payloads.
  const DataType outType = output.dataType();
  if (isFp8Storage(outType)) {
    requireFp8Storage("helpers::concat", inArrs, outType);
    Fp8StorageViews inputs(inArrs);
    Fp8StorageViews outputs({&output});
    concat_<uint8_t>(inputs.arrays, *outputs.arrays[0], axis);
    return;
  }
#endif

  BUILD_SINGLE_SELECTOR(output.dataType(), concat_, (inArrs, output, axis), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void concat_,
                      (const std::vector<NDArray*>& inArrs, NDArray& output, const int axis), SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif