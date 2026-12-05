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

// The bound-array side of VendorTensorLayout.h. The layout itself is a value.

#ifndef LIBND4J_KERNELSPEC_VENDOR_TENSOR_LAYOUT_SLOT_H
#define LIBND4J_KERNELSPEC_VENDOR_TENSOR_LAYOUT_SLOT_H

#include <array/NDArray.h>
#include <graph/kernelspec/VendorTensorLayout.h>

namespace sd {
namespace kernelspec {

// The layout of an NDArray: its shape info (VendorTensorLayout::fromShapeInfo)
// plus its view offset.
VendorTensorLayout vendorTensorLayoutOf(NDArray& array);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDOR_TENSOR_LAYOUT_SLOT_H
