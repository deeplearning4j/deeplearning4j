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
#ifndef LIBND4J_KERNELSPEC_RUNTIME_SCALAR_H
#define LIBND4J_KERNELSPEC_RUNTIME_SCALAR_H

#include <array/NDArray.h>

#include <vector>

namespace sd {
namespace kernelspec {

// The one way kernelspec host code turns a resolved double (a region constant, an epsilon, a fill value, a
// normalization factor) into an NDArray operand whose dtype is only known at run time.
//
// NDArray's templated scalar API (p<T>, assign<T>, operator+/-/*// <T>, operator*=<T>, ...) is enabled by
// DataTypeUtils::scalarTypesForNDarray<T>, which is true only for the datatypes the build was configured with. A
// selective-datatype build without double therefore has no `array.p(i, someDouble)` or `array *= someDouble`, and
// every call site that hardcoded double failed to compile there. This conversion goes through the NDArray
// constructor that casts a std::vector<double> into the requested runtime dtype (SD_COMMON_TYPES_ALL), so it exists
// in every build and covers every dtype the build supports. Use it instead of the double-typed scalar overloads.
//
// shape defaults to rank 0 (a true scalar that broadcasts against any operand). Pass {1} where the consumer wants
// a one-element vector.
SD_INLINE NDArray runtimeScalar(double value, DataType dtype, LaunchContext* context,
                                std::vector<LongType> shape = std::vector<LongType>()) {
  std::vector<double> data{value};
  return NDArray('c', shape, data, dtype, context);
}

// Writes `value`, converted to the array's own runtime dtype, into element `index` (the logical linear index p(i, v)
// takes, mapped through the array's strides so views write the right element). The replacement for
// `array->p<double>(index, value)`, which is not compiled when double is outside the build's datatype list.
SD_INLINE void writeDoubleElement(NDArray* array, LongType index, double value) {
  NDArray scalar = runtimeScalar(value, array->dataType(), array->getContext());
  array->p(index, &scalar);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RUNTIME_SCALAR_H
