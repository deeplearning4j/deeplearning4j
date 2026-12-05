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

#include <string>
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

/**
 * One axis of the window a slice selects: `count` elements from index `begin`, stepping `stride` (signed, never 0).
 * It is the sub-array calcStridedSliceSubArrShapeInfoAndOffset (strided_slice.cpp) builds from one resolved
 * (begin, end, stride) triplet, and the window slice_bp assigns its gradient into (stride 1). The kernelspec slice-window
 * program (KernelSpec::sliceWindowScatter, RowDispatchRuntimeState.cpp resolveSliceWindowCall) reads these values, so
 * native and every compiled lane place the gradient through one resolution.
 */
struct StridedSliceAxisWindow {
  sd::LongType begin = 0;
  sd::LongType stride = 1;
  sd::LongType count = 0;
};

/**
 * The window of one resolved triplet. begin == end is _preprocess_strided_slice's empty sentinel (count 0); otherwise
 * count = ceil(|end - begin| / |stride|). Empty on success, else why (a zero stride). Defined in strided_slice.cpp.
 */
SD_LIB_HIDDEN std::string stridedSliceAxisWindow(sd::LongType begin, sd::LongType end, sd::LongType stride,
                                                 StridedSliceAxisWindow& window);

/**
 * strided_slice(_bp)'s IArg-form controls. IArgs 0..4 are the masks, followed by n begins, n ends and n strides.
 * Empty on success, else why.
 */
SD_LIB_HIDDEN std::string readStridedSliceIArgControls(const std::vector<sd::LongType>& iArgs,
                                                       std::vector<sd::LongType>& begin, std::vector<sd::LongType>& end,
                                                       std::vector<sd::LongType>& strides);

/**
 * strided_slice_bp's window over x (shape `inputShape`). It runs the op's own control validation, then
 * _preprocess_strided_slice. `triplets` receives the dense (begin, end, stride) per x axis (none for a rank-0 x, whose
 * gradient is the one dL/dz element). `window` receives one StridedSliceAxisWindow per triplet. `gatherIndices`
 * receives the preprocess's finalShapeGatherIndices: per entry, the x axis a dL/dz axis walks, kNewAxisGatherIndex or
 * kShrinkAxisGatherIndex. Empty on success, else the op's own refusal. Defined in strided_slice.cpp; the op itself
 * calls it.
 */
SD_LIB_HIDDEN std::string resolveStridedSliceBpWindow(
    const std::vector<sd::LongType>& inputShape, std::vector<sd::LongType> begin, std::vector<sd::LongType> end,
    std::vector<sd::LongType> strides, int beginMask, int ellipsisMask, int endMask, int newAxisMask,
    int shrinkAxisMask, std::vector<sd::LongType>& triplets, std::vector<StridedSliceAxisWindow>& window,
    std::vector<sd::LongType>& gatherIndices);

/**
 * slice_bp's window over x. Per axis, 0 <= begin <= extent; a size of -1 means the rest; begin + size <= extent; the
 * stride is 1. `empty` is set when some axis selects nothing. Empty on success, else why. Defined in
 * generic/transforms/slice.cpp, and slice_bp itself calls it.
 */
SD_LIB_HIDDEN std::string sliceWindow(const std::vector<sd::LongType>& inputShape, const std::vector<sd::LongType>& begin,
                                      const std::vector<sd::LongType>& size, std::vector<StridedSliceAxisWindow>& window,
                                      bool& empty);

}  // namespace ops
}  // namespace sd

#endif  // __STRIDED_SLICE_HELPERS_H__
