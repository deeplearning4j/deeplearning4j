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
#ifndef LIBND4J_KERNELSPEC_NATIVE_FLOAT_STORAGE_H
#define LIBND4J_KERNELSPEC_NATIVE_FLOAT_STORAGE_H

#include <array/DataType.h>
#include <graph/kernelspec/ElementTypeTable.h>

namespace sd {
namespace kernelspec {

// Whether `type` is a floating storage type the native float kernels instantiate (SD_FLOAT_TYPES):
// every float the element table knows at 16 bits or wider -- HALF, BFLOAT16, FLOAT32 and DOUBLE.
// The two FP8 formats are floats too, but the native loops do not instantiate them. Contracts that
// admit "native floating storage" ask this one predicate instead of listing the four types.
inline bool isNativeFloatStorage(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.isFloat() && info.storageBits >= 16;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NATIVE_FLOAT_STORAGE_H
