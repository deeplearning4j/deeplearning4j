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

#ifndef LIBND4J_KERNELSPEC_ACLELEMENTS_H
#define LIBND4J_KERNELSPEC_ACLELEMENTS_H

#include <config.h>

#include <array/DataType.h>

#include <vector>

namespace sd {
namespace kernelspec {

// Every sd storage type an ARM Compute Library tensor holds, in ElementKind order: exactly what
// aclStorageElements() (below) maps, BOOL being held as U8. Declared SDK-free so the one
// device-profile fact it states is read by the registered ACL device (AclGraphBackend.cpp) and by the
// canonical sample profiles (DeviceProfile.cpp, built with no ACL) alike; aclStorageElements()
// verifies at first use that its table maps exactly these types, so the two cannot drift.
const std::vector<DataType>& aclStorageTypes();

}  // namespace kernelspec
}  // namespace sd

#if HAVE_ARMCOMPUTE

#include <arm_compute/core/Types.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/VendorAdmission.h>

#include <cstdint>
#include <limits>

// Arm Compute Library's ONE storage table (ADR-0154 VendorElementMap): which
// arm_compute::DataType holds each sd element kind. Shared by the ACL lane
// (AclKernelExprLane / AclGraphBackend) and the eager helpers
// (platform/armcompute). BOOL is stored as U8 (one byte, 0 / 1), so the
// reverse lookup of U8 answers BOOL (ElementKind order); a consumer that
// reads U8 storage back as UINT8 states that itself.
//
// Storage only. What a lane / helper computes in (the lane's F32 / S32 / BOOL
// expression set, a primitive's F32-only kernel) is admission, declared next
// to the consumer, never by narrowing this table.
//
// Only TUs already compiled against ACL include this header.

namespace sd {
namespace kernelspec {

const VendorElementMap<arm_compute::DataType>& aclStorageElements();
bool aclStorageMapped(DataType type);

// The operand rule every ACL import shares: storage-mapped, rank <=
// arm_compute::MAX_DIMS, explicit strides with a unit innermost stride (ACL's
// X dimension is contiguous in every NEON kernel), no zero / negative stride,
// dims and byte strides that fit ACL's uint32 Strides / TensorShape. Helpers
// add their computeTypes (and minRank) on a copy.
VendorOperandRule aclOperandRule(const char* vendor = "ACL");

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ARMCOMPUTE

#endif  // LIBND4J_KERNELSPEC_ACLELEMENTS_H
