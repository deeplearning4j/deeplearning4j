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

#ifndef LIBND4J_KERNELSPEC_STATICVIEWREGION_H
#define LIBND4J_KERNELSPEC_STATICVIEWREGION_H

#include <graph/kernelspec/KernelLaneTables.h>

#include <vector>

// ADR-0159 B7: the shape-only central VIEW/1 region (RESHAPE, PERMUTE, and
// OpenVINO's additional BROADCAST) was built AND decoded twice, byte-for-byte
// identically apart from the vendor ABI namespace and the op-name/emission
// switch: oneDNN Graph's oneDnnApiMappings' inline view-row loop +
// oneDnnStaticView, and OpenVINO's openVinoApiMappings' inline view-row loop
// + openVinoStaticView. staticViewRegionMapping below is the ONE row
// builder; decodeStaticViewCall is the ONE decoder. A lane still owns its
// own vendor emission (which SDK op it builds for "StaticTranspose" vs
// "Transpose" vs the oneDNN-only "StaticReshape" name) -- that switch is not
// duplicated code, so it stays in each lane file.

namespace sd {
namespace kernelspec {

// The VIEW/1 row for `semantic` over `entry` of the vendor ABI `api`. A view moves bytes without computing,
// so the row carries the element types the vendor's ONE storage table maps (ElementTypeTable.h's
// VendorElementMap) that the lane lowers `entry` over: `storageMapped` is that predicate, never a list of
// types, and the types it admits are both the row's compute set and its storage set. Throws when
// `storageMapped` is null or admits no element type, since an empty set would read as "every type".
ProgramApiMapping staticViewRegionMapping(const char* api, const char* semantic, const char* entry,
                                          bool (*storageMapped)(DataType));

struct DecodedStaticView {
  std::vector<LongType> inputShape;
  std::vector<LongType> outputShape;
  std::vector<LongType> axes;
  DataType type = DataType::UNKNOWN;
};

// `valueMatchesInputShape` / `valueMatchesInputType` are the one vendor-SDK
// check the caller still makes itself (its own Value's dims/dtype against
// `call.operands[0]`); everything else here is the shared ladder both
// duplicated decoders ran, including the no-op starts/strides contract every
// row staticViewRegionMapping builds leaves empty. Throws with the same
// messages either decoder threw.
DecodedStaticView decodeStaticViewCall(const ResolvedProgramCall& call, bool valueMatchesInputShape,
                                       bool valueMatchesInputType);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_STATICVIEWREGION_H
