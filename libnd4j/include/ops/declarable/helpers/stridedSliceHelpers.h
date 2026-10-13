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

#ifndef __STRIDED_SLICE_HELPERS_H__
#define __STRIDED_SLICE_HELPERS_H__

#include <system/common.h>
#include <system/sd_export.h>

#include <vector>

namespace sd {
namespace ops {

/**
 * Shared strided_slice index-resolution core, defined in
 * generic/tensor/strided_slice.cpp and reused (not reimplemented) by every
 * backend that needs the same begin/end/stride/shape resolution without
 * going through the full CUSTOM_OP_IMPL -- e.g. the Vulkan eager-execution
 * recordability gate and kernel-metadata emitter, which must resolve
 * begin_mask/end_mask/ellipsis_mask/new_axis_mask/shrink_axis_mask against
 * the input's concrete per-dimension size exactly the way this op's own
 * execute() and shape function do, instead of duplicating (and risking
 * drifting from) that logic.
 *
 * On success (returns true), `indicesList` holds one (begin, end, stride)
 * triple per INPUT dimension in dense form -- i.e. aligned 1:1 with the
 * input's rank, regardless of masks -- and `final_shape` holds the resulting
 * OUTPUT shape (which may have a different rank than the input when
 * new_axis_mask/shrink_axis_mask are set).
 *
 * `finalShapeGatherIndices`, when non-null, receives the dense-dim-to-
 * output-dim gather sequence used to build `final_shape`: for each entry,
 * either a dense/input dimension index (an input dim that survives into the
 * output, in order), `kShrinkAxisGatherIndex` (an input dim removed by
 * shrink_axis_mask -- it contributes no output dimension), or
 * `kNewAxisGatherIndex` (a synthetic size-1 dimension inserted by
 * new_axis_mask -- it consumes no input dimension). A caller that needs to
 * map between input-space and output-space dimension indices when the ranks
 * differ (e.g. a kernel lowering, rather than a plain elementwise/gather
 * copy) derives that mapping from this sequence instead of recomputing mask
 * bookkeeping itself.
 */
inline constexpr sd::LongType kShrinkAxisGatherIndex = -1;
inline constexpr sd::LongType kNewAxisGatherIndex = -2;

SD_LIB_HIDDEN bool _preprocess_strided_slice(
    std::vector<sd::LongType>* indicesList, std::vector<sd::LongType>* final_shape,
    std::vector<sd::LongType>& input_shape, std::vector<sd::LongType>& begin,
    std::vector<sd::LongType>& end, std::vector<sd::LongType>& strides, int begin_mask,
    int ellipsis_mask, int end_mask, int new_axis_mask, int shrink_axis_mask,
    bool* is_identity, bool* is_simple_slice, bool* slice_dim0,
    std::vector<sd::LongType>* finalShapeGatherIndices = nullptr);

}  // namespace ops
}  // namespace sd

#endif  // __STRIDED_SLICE_HELPERS_H__
