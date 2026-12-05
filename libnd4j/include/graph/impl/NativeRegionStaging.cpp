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

#include <graph/NativeRegionStaging.h>

#include <array/NDArrayFactory.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>

namespace sd {
namespace graph {

bool isDenseCOrderOperand(NDArray* arr) {
  return arr != nullptr && kernelspec::vendorTensorLayoutOf(*arr).isDenseC();
}

// An array that holds no elements (ARRAY_EMPTY, which keeps its logical
// extents, or a zero extent) is the operand with null `data`: there is no
// buffer to stage or write back, and NativeSlotRegion presents it to the op as
// that same empty array.
NativeSlotRegionOperand makeDenseNativeRegionInput(NDArray* arr, std::vector<NDArray*>& staging) {
  std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
  if (arr->isEmpty()) return NativeSlotRegionOperand{nullptr, arr->dataType(), shape};
  if (isDenseCOrderOperand(arr)) {
    return NativeSlotRegionOperand{arr->buffer(), arr->dataType(), shape};
  }
  NDArray* denseCopy = arr->dup('c');
  staging.push_back(denseCopy);
  return NativeSlotRegionOperand{denseCopy->buffer(), denseCopy->dataType(), shape};
}

NativeSlotRegionOperand makeDenseNativeRegionOutput(NDArray* arr,
                                                     std::vector<NativeRegionOutputWriteback>& writebacks) {
  std::vector<LongType> shape(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
  if (arr->isEmpty()) return NativeSlotRegionOperand{nullptr, arr->dataType(), shape};
  if (isDenseCOrderOperand(arr)) {
    return NativeSlotRegionOperand{arr->buffer(), arr->dataType(), shape};
  }
  NDArray* scratch = NDArrayFactory::create(arr->dataType(), 'c', shape, arr->getContext());
  writebacks.push_back(NativeRegionOutputWriteback{arr, scratch});
  return NativeSlotRegionOperand{scratch->buffer(), scratch->dataType(), shape};
}

}  // namespace graph
}  // namespace sd
