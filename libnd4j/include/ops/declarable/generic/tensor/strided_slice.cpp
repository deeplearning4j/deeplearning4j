/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_strided_slice)

#include <helpers/ShapeBuilders.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <helpers/shape.h>
#include <helpers/Loops.h>
#include <cstring>  // for memcpy
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/stridedSliceHelpers.h>
#include <ops/declarable/helpers/operand_gradient_type.h>
#include <legacy/NativeOpExecutioner.h>
#include <system/Environment.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <thread>
// Full NativeSlot definition: needed here (a leaf .cpp, not a shared header)
// to implement this op's OpDescriptor::ViewOffsetFn (stridedSliceViewOffset,
// below), which reads slot.args.iArgs/numIArgs. OpDescriptor.h itself only
// forward-declares sd::graph::NativeSlot to avoid pulling this header into
// every declarable op translation unit.
#include <graph/NativeDynamicShapePlan.h>

namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
#endif
namespace ops {

constexpr size_t kShrinkAxis = -1, kNewAxis = -2;

struct StridedSliceSparseSpec {
  int dims;
  int num_add_axis_after_ellipsis;
  std::vector<LongType>* begin_tensor;
  const std::vector<LongType>* end_tensor;
  const std::vector<LongType>* strides_tensor;
  const int begin_mask, end_mask;
  int ellipsis_mask;
  const int new_axis_mask, shrink_axis_mask;
};

struct StridedSliceDenseSpec {
  const int dims;
  int begin_mask;
  int end_mask;
  bool begin_valid;
  bool end_valid;
  std::vector<LongType>& begin;
  std::vector<LongType>& end;
  std::vector<LongType>& strides;
  std::vector<LongType> final_shape_gather_indices;
  int shrink_axis_mask;

 public:
  bool buildDenseSpec(StridedSliceSparseSpec& sparse_spec) {
    if (this->begin.size() < static_cast<size_t>(dims)) this->begin.resize(dims);

    if (this->end.size() < static_cast<size_t>(dims)) this->end.resize(dims);

    if (this->strides.size() < static_cast<size_t>(dims)) this->strides.resize(dims);
    this->begin_mask = 0;
    this->end_mask = 0;
    this->shrink_axis_mask = 0;
    {
      int full_index = 0;

      this->begin_valid = sparse_spec.begin_tensor != nullptr;
      this->end_valid = sparse_spec.end_tensor != nullptr;

      for (int e = 0; e < sparse_spec.dims; e++) {
        if ((1 << e) & sparse_spec.ellipsis_mask) {
          int next_index = sd::math::sd_min(
              this->dims - (sparse_spec.dims - e) + 1 + sparse_spec.num_add_axis_after_ellipsis, this->dims);

          for (; full_index < next_index; full_index++) {
            // new_axis' aren't real axis so you have to skip
            this->begin[full_index] = this->end[full_index] = 0;
            this->strides[full_index] = 1;
            this->begin_mask |= (1 << full_index);
            this->end_mask |= (1 << full_index);
            this->final_shape_gather_indices.push_back(full_index);
          }
        } else if ((1 << e) & sparse_spec.new_axis_mask) {
          this->final_shape_gather_indices.emplace_back(kNewAxis);
        } else {
          if (static_cast<size_t>(full_index) == this->begin.size()) {
            return false;
          }

          // Gather slicing spec into appropriate index
          if (sparse_spec.begin_tensor != nullptr) this->begin[full_index] = sparse_spec.begin_tensor->at(e);

          if (sparse_spec.end_tensor != nullptr) this->end[full_index] = sparse_spec.end_tensor->at(e);

          this->strides[full_index] = sparse_spec.strides_tensor->at(e);

          if (sparse_spec.begin_mask & (1 << e)) this->begin_mask |= (1 << full_index);

          if (sparse_spec.end_mask & (1 << e)) this->end_mask |= (1 << full_index);

          // If shrink, record where to get the dimensionality from (i.e.
          // new_axis creates a fake 1 size dimension. Also remember shrink
          // axis (now in dense form) so we can ignore dense->end below.
          if (sparse_spec.shrink_axis_mask & (1 << e)) {
            this->final_shape_gather_indices.push_back(kShrinkAxis);
            this->shrink_axis_mask |= (1 << full_index);
          } else {
            this->final_shape_gather_indices.push_back(full_index);
          }
          full_index++;
        }
      }
    }
    return true;
  }
};

bool _preprocess_strided_slice(std::vector<sd::LongType>* indicesList, std::vector<sd::LongType>* final_shape,
                               std::vector<sd::LongType>& input_shape, std::vector<sd::LongType>& begin,
                               std::vector<sd::LongType>& end, std::vector<sd::LongType>& strides, int begin_mask, int ellipsis_mask, int end_mask,
                               int new_axis_mask, int shrink_axis_mask, bool* is_identity, bool* is_simple_slice,
                               bool* slice_dim0, std::vector<sd::LongType>* finalShapeGatherIndices) {
  // The three flags accumulate with &= per axis below, so they start true here. Every caller declared them
  // uninitialized, so the first &= read an indeterminate value.
  *is_identity = true;
  *is_simple_slice = true;
  *slice_dim0 = true;

  // FIX: Check for zero strides and fix them
  // Zero stride doesn't make logical sense - treat as stride=1 (no skip)
  // This can happen with dynamic ONNX models that compute slice indices
  for (size_t i = 0; i < strides.size(); i++) {
    if (strides[i] == 0) {
      strides[i] = 1;  // Actually set to 1 instead of throwing
    }
  }

  // NOTE: Empty slices (begin==end) are valid and should produce empty arrays
  // Do not throw an exception for begin=0, end=0 - this is valid when masks are applied
  // The check for invalid ONNX slices should happen elsewhere with proper context

  // LongType end to end (begin, end, stride, extent, interval, size): an int narrowed an extent or index beyond
  // 2^31 into a wrapped, valid-looking window.
  std::vector<sd::LongType> preshape;
  bool ellipsis_seen = false;

  // Special handling for ONNX-style slicing
  bool is_onnx_style_slice = false;
  if (input_shape.size() == 2 && begin.size() == 1 && end.size() == 1 && strides.size() == 1) {
    // This looks like ONNX slice on first dimension only
    is_onnx_style_slice = true;

    // Extend begin/end/strides to cover all dimensions
    // For other dimensions, use full range
    if (begin.size() < input_shape.size()) {
      begin.push_back(0);
      end.push_back(input_shape[1]);
      strides.push_back(1);
      // Update masks to indicate we want full range on second dimension
      begin_mask |= (1 << 1);
      end_mask |= (1 << 1);
    }
  }

  // Snapshot the sparse control vectors before dense_spec writes into begin/end/strides by
  // reference: when an ellipsis expands across >= 2 axes, writing dense_spec.begin[full_index]
  // would otherwise overwrite unread sparse_spec entries at later indices with 0.
  std::vector<sd::LongType> sparse_begin(begin);
  std::vector<sd::LongType> sparse_end(end);
  std::vector<sd::LongType> sparse_strides(strides);
  StridedSliceSparseSpec sparse_spec = {(int)sparse_strides.size(), 0,
                                        &sparse_begin,              &sparse_end,
                                        &sparse_strides,            begin_mask,
                                        end_mask,                   ellipsis_mask,
                                        new_axis_mask,              shrink_axis_mask};

  for (int i = 0; i < sparse_spec.dims; i++) {
    if (ellipsis_seen && ((1 << i) & new_axis_mask) != 0) {
      sparse_spec.num_add_axis_after_ellipsis++;
    }
    if ((1 << i) & ellipsis_mask) {
      ellipsis_seen = true;
    }
  }
  // If no ellipsis insert one at the end
  if (!ellipsis_seen) {
    sparse_spec.ellipsis_mask |= (1 << sparse_spec.dims);
    sparse_spec.dims++;  // this effects loop iteration below
  }

  StridedSliceDenseSpec dense_spec = {
      (int)input_shape.size(),  // dims
      0,                        // begin_mask
      0,                        // end_mask
      false,                    // begin_valid
      false,                    // end_valid
      begin,                    // begin (reference)
      end,                      // end (reference)
      strides,                  // strides (reference)
      {},                       // final_shape_gather_indices (empty vector)
      0                         // shrink_axis_mask
  };

  // Build the dense spec from sparse spec
  if (!dense_spec.buildDenseSpec(sparse_spec)) {
    return false;
  }

  for (int e = 0; e < (int)input_shape.size(); e++) {
    sd::LongType begin_idx = begin[e];
    sd::LongType end_idx = end[e];
    const sd::LongType stride_idx = strides[e];
    const sd::LongType size_idx = input_shape[e];

    bool shrink_i = (dense_spec.shrink_axis_mask & (1 << e));

    if (size_idx == -1) {
      preshape.emplace_back(shrink_i ? 1 : -1);
      continue;
    }

    const std::array<int, 2> masks = {{dense_spec.begin_mask & (1 << e), dense_spec.end_mask & (1 << e)}};
    const std::array<sd::LongType, 2> valid_range = {
        {stride_idx > 0 ? sd::LongType{0} : sd::LongType{-1}, stride_idx > 0 ? size_idx : size_idx - 1}};

    // Improved canonical function with better bounds checking
    auto canonical = [stride_idx, size_idx, masks, valid_range](sd::LongType x, int c) -> sd::LongType {
      if (masks[c]) {
        return stride_idx > 0 ? valid_range[c] : valid_range[(c + 1) & 1];
      } else {
        sd::LongType x_fwd = x < 0 ? size_idx + x : x;  // make negative indices positive
        // Add bounds checking to prevent invalid indices
        if (stride_idx > 0) {
          x_fwd = sd::math::sd_max<sd::LongType, sd::LongType, sd::LongType>(
              static_cast<sd::LongType>(valid_range[0]),
              sd::math::sd_min<sd::LongType, sd::LongType, sd::LongType>(
                  static_cast<sd::LongType>(valid_range[1]), x_fwd));
        } else {
          // valid_range is always {lo, hi} with lo < hi regardless of stride sign
          // ({0, size} for stride>0, {-1, size-1} for stride<=0) - the clamp below is the
          // same max(lo, min(hi, x)) as the stride>0 branch above. A previous version of
          // this branch swapped the two valid_range indices, which made the clamp collapse
          // to the constant valid_range[1] for every x (max(hi, min(lo, x)) == hi whenever
          // lo < hi), silently discarding every explicit (non-masked) begin/end value on a
          // negative-stride axis and forcing interval_length to 0.
          x_fwd = sd::math::sd_max<sd::LongType, sd::LongType, sd::LongType>(
              static_cast<sd::LongType>(valid_range[0]),
              sd::math::sd_min<sd::LongType, sd::LongType, sd::LongType>(
                  static_cast<sd::LongType>(valid_range[1]), x_fwd));
        }
        return x_fwd;
      }
    };



    (*is_simple_slice) &= stride_idx == 1;

    const bool begin_and_end_masked = (begin_mask & (1 << e)) && (end_mask & (1 << e));

    if (dense_spec.begin_valid && dense_spec.end_valid) {
      if (shrink_i) {
        const sd::LongType x_fwd = begin_idx < 0 ? size_idx + begin_idx : begin_idx;
        begin_idx = x_fwd;
        end_idx = begin_idx + 1;
        if (x_fwd < 0 || x_fwd >= size_idx) {
          return false;
        }
      } else {
        begin_idx = canonical(begin_idx, 0);
        end_idx = canonical(end_idx, 1);
      }
    } else {
      (*is_identity) &= stride_idx == 1 && begin_and_end_masked;
      (*slice_dim0) &= (e == 0 && stride_idx == 1) || begin_and_end_masked;
    }

    // Improved interval calculation and validation
    sd::LongType interval_length = 1;
    bool known_interval = false;

    if (dense_spec.begin_valid && dense_spec.end_valid) {
      // begin/end were canonicalized exactly once above (or rebuilt as [begin, begin + 1) on a
      // shrink axis). Canonicalizing again is not idempotent: a negative-stride end clamped to
      // the -1 "before index 0" sentinel would be re-read as a negative index and wrap to
      // size - 1, collapsing e.g. [-1:-5:-2] on a size-4 axis from 2 elements to 0.
      interval_length = end_idx - begin_idx;
      known_interval = true;



      // Validate interval based on stride direction
      if (stride_idx > 0) {
        if (interval_length < 0) {
          // For positive stride, if end < begin, treat as empty slice
          interval_length = 0;
        }
      } else if (stride_idx < 0) {
        if (interval_length > 0) {
          // For negative stride, if end > begin, treat as empty slice
          interval_length = 0;
        } else {
          // Make interval positive for calculation
          interval_length = -interval_length;
        }
      }
    } else if (shrink_i) {
      interval_length = 1;
      known_interval = true;
    } else if (begin_and_end_masked) {
      if (size_idx > 0) {
        interval_length = size_idx;
        known_interval = true;
      }
    }

    // Improved size calculation
    if (known_interval) {
      sd::LongType size_i;

      // Handle empty slices
      if (interval_length == 0) {
        size_i = 0;
      }
        // Handle shrink axis
      else if (shrink_i) {
        size_i = 1;  // Will be removed from final shape later
      }
        // Normal slice calculation
      else if (stride_idx != 0) {
        // Calculate absolute values for size computation
        const sd::LongType abs_interval = interval_length < 0 ? -interval_length : interval_length;
        const sd::LongType abs_stride = stride_idx < 0 ? -stride_idx : stride_idx;

        // Calculate the number of elements in the slice
        size_i = (abs_interval + abs_stride - 1) / abs_stride;  // Ceiling division

        // Ensure non-negative result
        size_i = size_i < 0 ? 0 : size_i;
      } else {
        // This should never happen as we check for zero stride earlier
        THROW_EXCEPTION("ERROR: Zero stride encountered in size calculation for dimension %d\n");
        return false;
      }


      // Update indices list for actual slicing operation.
      // Always push a triplet per dimension to maintain the rank*3 contract
      // expected by calcSubArrShapeInfoAndOffset. For empty slices (size_i==0),
      // push begin==end to signal an empty range.
      if (indicesList != nullptr) {
        if (size_i > 0 || shrink_i) {
          indicesList->push_back(begin_idx);
          indicesList->push_back(end_idx);
          indicesList->push_back(stride_idx);
        } else {
          indicesList->push_back(begin_idx);
          indicesList->push_back(begin_idx);
          indicesList->push_back(stride_idx);
        }
      }

      preshape.emplace_back(size_i);
    } else {
      preshape.emplace_back(-1);
    }
  }

  final_shape->clear();
  for (LongType gather_index : dense_spec.final_shape_gather_indices) {
    if (gather_index == kShrinkAxis) {
      // Skip shrink axis dimensions - they are removed from output shape
      continue;
    } else if (gather_index >= 0 && static_cast<size_t>(gather_index) < preshape.size()) {
      final_shape->emplace_back(preshape.at(gather_index));
    } else {
      final_shape->emplace_back(1);
    }
  }

  // Validate generated indices before returning
  if (indicesList && !indicesList->empty()) {
    // Analyze indices in groups of 3
    for (size_t i = 0; i < indicesList->size(); i += 3) {
      if (i + 2 < indicesList->size()) {
        sd::LongType dim_begin = (*indicesList)[i];
        sd::LongType dim_end = (*indicesList)[i + 1];
        sd::LongType dim_stride = (*indicesList)[i + 2];
        size_t dim_idx = i / 3;
      }
    }
  }

  if (finalShapeGatherIndices != nullptr) {
    *finalShapeGatherIndices = dense_spec.final_shape_gather_indices;
  }

  return true;
}

//////////////////////////////////////////////////////////////////////
// The window shared by calcStridedSliceSubArrShapeInfoAndOffset (below), strided_slice_bp and the kernelspec
// slice-window program (stridedSliceHelpers.h).
std::string stridedSliceAxisWindow(sd::LongType begin, sd::LongType end, sd::LongType stride,
                                   StridedSliceAxisWindow& window) {
  if (stride == 0) return "resolved stride 0";
  window.begin = begin;
  window.stride = stride;
  if (begin == end) {
    // _preprocess_strided_slice's own empty-slice sentinel: always size 0.
    window.count = 0;
    return "";
  }
  const sd::LongType interval = end < begin ? begin - end : end - begin;
  const sd::LongType absStride = stride < 0 ? -stride : stride;
  window.count = (interval + absStride - 1) / absStride;  // ceil(|end - begin| / |stride|)
  return "";
}

std::string readStridedSliceIArgControls(const std::vector<sd::LongType>& iArgs, std::vector<sd::LongType>& begin,
                                         std::vector<sd::LongType>& end, std::vector<sd::LongType>& strides) {
  if (iArgs.size() < 5)
    return "the five masks (IArgs 0..4) are required, got " + std::to_string(iArgs.size()) + " IArgs";
  const size_t values = iArgs.size() - 5;
  if (values % 3 != 0)
    return "Number of Integer arguments after the five masks should be begin, end and stride per axis (a multiple of "
           "3), but got " + std::to_string(values);
  const size_t n = values / 3;
  begin.clear();
  end.clear();
  strides.clear();
  for (size_t k = 0; k < n; ++k) {
    begin.push_back(iArgs[5 + k]);
    end.push_back(iArgs[5 + n + k]);
    strides.push_back(iArgs[5 + 2 * n + k]);
  }
  return "";
}

std::string resolveStridedSliceBpWindow(const std::vector<sd::LongType>& inputShape, std::vector<sd::LongType> begin,
                                        std::vector<sd::LongType> end, std::vector<sd::LongType> strides,
                                        int beginMask, int ellipsisMask, int endMask, int newAxisMask,
                                        int shrinkAxisMask, std::vector<sd::LongType>& triplets,
                                        std::vector<StridedSliceAxisWindow>& window,
                                        std::vector<sd::LongType>& gatherIndices) {
  const size_t rank = inputShape.size();
  if (begin.size() != end.size() || begin.size() != strides.size())
    return "begin/end/stride lengths differ: " + std::to_string(begin.size()) + " vs " + std::to_string(end.size()) +
           " vs " + std::to_string(strides.size());
  // The op's own control validation. It is skipped under an ellipsis: begin/end are then shorter than the rank and
  // do not correspond 1:1 to input dimensions until _preprocess_strided_slice expands them.
  if (ellipsisMask == 0) {
    for (size_t dim = 0, b = 0, e = 0; dim < rank; ++dim) {
      if (shrinkAxisMask & (1 << dim)) continue;
      if (b < begin.size() && !(beginMask & (1 << b)) && !(newAxisMask & (1 << dim))) {
        const sd::LongType first =
            strides[b] > 0 ? begin[b] : math::sd_abs<sd::LongType, sd::LongType>(begin[b]) - 1;
        if (first > inputShape[dim])
          return "begin index should be <= corresponding dimension of input array, but got begin_index = " +
                 std::to_string(begin[b]) + " for dimension " + std::to_string(dim) + "!";
      }
      if (e < end.size() && !(endMask & (1 << e)) && !(newAxisMask & (1 << dim))) {
        const sd::LongType last = strides[e] > 0 ? end[e] : math::sd_abs<sd::LongType, sd::LongType>(end[e]) - 1;
        if (last > inputShape[dim])
          return "end index should be <= corresponding dimension of input array, but got end_index = " +
                 std::to_string(end[e]) + " for dimension " + std::to_string(dim) + "!";
      }
      ++b;
      ++e;
    }
  }
  // The triplets are resolved against the input's own rank, exactly as the forward op resolves them. The scatter walks
  // x's rank over them three per axis.
  std::vector<sd::LongType> shape = inputShape;
  std::vector<sd::LongType> finalShape;
  bool isIdentity = true, isSimpleSlice = true, sliceDim0 = true;
  triplets.clear();
  gatherIndices.clear();
  if (!_preprocess_strided_slice(&triplets, &finalShape, shape, begin, end, strides, beginMask, ellipsisMask, endMask,
                                 newAxisMask, shrinkAxisMask, &isIdentity, &isSimpleSlice, &sliceDim0,
                                 &gatherIndices))
    return "shape calculation failed";
  window.clear();
  if (triplets.empty()) return "";
  if (triplets.size() != 3 * rank)
    return std::to_string(triplets.size()) + " resolved index values for a rank-" + std::to_string(rank) +
           " input (need " + std::to_string(3 * rank) + ")";
  window.resize(rank);
  for (size_t axis = 0; axis < rank; ++axis) {
    const std::string refused =
        stridedSliceAxisWindow(triplets[3 * axis], triplets[3 * axis + 1], triplets[3 * axis + 2], window[axis]);
    if (!refused.empty()) return "axis " + std::to_string(axis) + ": " + refused;
  }
  return "";
}

//////////////////////////////////////////////////////////////////////
// Builds, directly from the dense (begin,end,stride) triplets emitted by
// _preprocess_strided_slice, the sub-array shapeInfo (always the same rank as
// `wholeShapeInfo`, matching the legacy keepUnitiesInShape=true contract) and buffer
// offset describing the strided region of `wholeShapeInfo` that those triplets select.
//
// shape::calcSubArrShapeInfoAndOffset (helpers/shape.h) is intentionally NOT used here:
// it interprets a negative triplet value as a Python-style wrap (idx + size + 1) and
// additionally treats idx[step] == idx[step+1] as "use the whole dimension". Neither
// convention matches what _preprocess_strided_slice actually emits — begin/end are
// already resolved, concrete array coordinates (end may legitimately be -1, meaning "one
// before index 0", whenever the axis stride is negative), and begin == end always means
// an empty (size-0) axis, never "whole dimension". Routing a negative-stride triplet
// through the shared helper silently collapsed the axis to size 1 (see
// CpuMlirLayoutContractTest#negativeAndRankChangingSlicesUseNativeSharedIndexResolution).
//
// For positive strides this reproduces shape::calcSubArrShapeInfoAndOffset's own
// size/offset/stride arithmetic bit-for-bit (begin/end are always non-negative there, so
// its "Python wrap" branch is a no-op and its size formula is the same ceil-division),
// so forward-stride behavior is unchanged. The only real difference is that the
// per-axis stride here keeps the triplet's sign, so a negative stride produces a
// genuine negative-stride view instead of a bogus size-1 collapse.
static void calcStridedSliceSubArrShapeInfoAndOffset(const std::vector<sd::LongType>& indexTriplets,
                                                      const sd::LongType* wholeShapeInfo, sd::LongType* subShapeInfo,
                                                      sd::LongType& subOffset) {
  const sd::LongType rank = shape::rank(wholeShapeInfo);
  // One (begin, end, stride) triplet per axis of wholeShapeInfo, each stride non-zero (_preprocess_strided_slice
  // canonicalizes a zero stride): anything else would read past the triplets or divide by zero below.
  if (static_cast<sd::LongType>(indexTriplets.size()) != rank * 3) {
    std::string message = "strided_slice: " + std::to_string(indexTriplets.size()) +
                          " resolved index values for a rank-" + std::to_string(rank) + " array (need " +
                          std::to_string(rank * 3) + ")";
    THROW_EXCEPTION(message.c_str());
  }
  for (sd::LongType i = 0; i < rank; ++i) {
    if (indexTriplets[static_cast<size_t>(i * 3 + 2)] == 0) {
      std::string message = "strided_slice: resolved stride 0 on axis " + std::to_string(i);
      THROW_EXCEPTION(message.c_str());
    }
  }
  const sd::LongType* indices = indexTriplets.data();
  subShapeInfo[0] = rank;
  subOffset = 0;

  for (sd::LongType i = 0, step = 0; i < rank; ++i, step += 3) {
    const sd::LongType beginIdx = indices[step];
    const sd::LongType endIdx = indices[step + 1];
    const sd::LongType strideIdx = indices[step + 2];
    const sd::LongType wholeAxisStride = shape::stride(wholeShapeInfo)[i];

    // The one window rule (stridedSliceAxisWindow), which strided_slice_bp's central program reads too.
    StridedSliceAxisWindow axisWindow;
    const std::string refused = stridedSliceAxisWindow(beginIdx, endIdx, strideIdx, axisWindow);
    if (!refused.empty()) {
      std::string message = "strided_slice: axis " + std::to_string(i) + ": " + refused;
      THROW_EXCEPTION(message.c_str());
    }
    const sd::LongType size = axisWindow.count;

    shape::shapeOf(subShapeInfo)[i] = size;
    shape::stride(subShapeInfo)[i] = size == 1 ? wholeAxisStride : wholeAxisStride * strideIdx;
    subOffset += beginIdx * wholeAxisStride;
  }

  // Set the EWS field to -1 (unknown/not computed) before setting extra/order/datatype,
  // matching shape::calcSubArrShapeInfoAndOffset's own convention for this field.
  if (rank > 0) {
    subShapeInfo[2 * rank + 2] = -1;
  }

  shape::setExtra(subShapeInfo, shape::extra(wholeShapeInfo));
  shape::setOrder(subShapeInfo, 'c');
  ArrayOptions::setDataType(subShapeInfo, ArrayOptions::dataType(wholeShapeInfo));
}

CUSTOM_OP_IMPL(strided_slice, 1, 1, false, 0, 5) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  if (z->isEmpty() || z->lengthOf() == 0) {
    return Status::OK;
  }

  // Shape-fn UB audit: the 5 mask IArgs used to be read unconditionally. The declared
  // IARGS=5 is enforced by DeclarableOp::validateArguments on the full execute() path, but a
  // direct shape-only probe (e.g. a coverage/parity harness calling calculateOutputShape in
  // isolation) does not go through that gate, so the read is guarded explicitly here too.
  REQUIRE_TRUE(block.numI() >= 5, 0,
               "STRIDED_SLICE op: 5 mask IArgs (begin_mask, ellipsis_mask, end_mask, new_axis_mask, "
               "shrink_axis_mask) are required but only %i were provided", static_cast<int>(block.numI()));
  int begin_mask = INT_ARG(0);
  int ellipsis_mask = INT_ARG(1);
  int end_mask = INT_ARG(2);
  int new_axis_mask = INT_ARG(3);
  int shrink_axis_mask = INT_ARG(4);

  // Zero-heap-allocation CPU stack fast path for simple positive unit-stride axis slices
  // (ellipsis=new_axis=shrink=0, all strides==1, non-string, same dtype). Eliminates 7 std::vector
  // heap allocations, _preprocess_strided_slice, subArrShapeInfo ALLOCATE, and generic execTransformAny
  // fallback on non-contiguous row-slices (e.g. Piper WaveNet 64+ slices, Kokoro 147 slices).
  const int xRankFast = x->rankOf();
  if (Environment::getInstance().isCPU() && ellipsis_mask == 0 && new_axis_mask == 0 && shrink_axis_mask == 0 &&
      !x->isS() && !z->isS() && !x->isEmpty() && x->dataType() == z->dataType() &&
      xRankFast > 0 && xRankFast <= SD_MAX_RANK && z->rankOf() == xRankFast &&
      x->buffer() != nullptr && z->buffer() != nullptr) {
    auto readStackIntsExec = [](NDArray* arr, LongType* dst, int maxN, int& outN) -> bool {
      if (arr == nullptr || arr->isEmpty()) return false;
      const LongType len = arr->lengthOf();
      if (len <= 0 || len > maxN) return false;
      const auto dt = arr->dataType();
      if (dt != DataType::INT64 && dt != DataType::INT32) return false;
      arr->syncToHost();
      if (!shape::isDenseRowMajor(arr->shapeInfo()) || arr->buffer() == nullptr) return false;
      if (dt == DataType::INT64) {
        const auto* p = static_cast<const int64_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      } else {
        const auto* p = static_cast<const int32_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      }
      outN = static_cast<int>(len);
      return true;
    };
    LongType bStack[SD_MAX_RANK], eStack[SD_MAX_RANK], sStack[SD_MAX_RANK];
    int nB = 0, nE = 0, nS = 0;
    bool fastReadOk = false;
    const int dimValuesFast = static_cast<int>(block.getIArguments()->size()) - 5;
    if (block.getIArguments()->size() > 5) {
      if (dimValuesFast > 0 && (dimValuesFast % 3) == 0) {
        const int elems = dimValuesFast / 3;
        if (elems > 0 && elems <= xRankFast) {
          const auto& iArgs = *block.getIArguments();
          for (int i = 0; i < elems; ++i) {
            bStack[i] = iArgs[5 + i];
            eStack[i] = iArgs[5 + elems + i];
            sStack[i] = iArgs[5 + elems * 2 + i];
          }
          nB = nE = nS = elems;
          fastReadOk = true;
        }
      }
    } else if (block.width() > 1) {
      if (readStackIntsExec(INPUT_VARIABLE(1), bStack, SD_MAX_RANK, nB) &&
          readStackIntsExec(INPUT_VARIABLE(2), eStack, SD_MAX_RANK, nE) &&
          nB == nE && nB <= xRankFast) {
        if (block.width() > 3) {
          fastReadOk = readStackIntsExec(INPUT_VARIABLE(3), sStack, SD_MAX_RANK, nS) && nS == nB;
        } else {
          for (int i = 0; i < nB; ++i) sStack[i] = 1;
          nS = nB;
          fastReadOk = true;
        }
      }
    }
    if (fastReadOk) {
      const LongType* xDims = x->shapeOf();
      const LongType* xStrides = x->stridesOf();
      const LongType* zDims = z->shapeOf();
      const LongType* zStrides = z->stridesOf();
      LongType effXStrides[SD_MAX_RANK];
      LongType stepPerDim[SD_MAX_RANK];
      LongType startOffset = 0;
      bool validFast = true;
      bool hasNonUnitStep = false;
      for (int d = 0; d < xRankFast; ++d) {
        const LongType dim = xDims[d];
        if (dim <= 0 || xStrides[d] < 0 || zStrides[d] < 0) { validFast = false; break; }
        const LongType step = (d < nS) ? sStack[d] : 1;
        if (step == 0) { validFast = false; break; }
        stepPerDim[d] = step;
        if (step != 1) hasNonUnitStep = true;
        LongType b = 0;
        if (step > 0) {
          b = (d < nB && !(begin_mask & (1 << d))) ? bStack[d] : 0;
          LongType e = (d < nE && !(end_mask & (1 << d))) ? eStack[d] : dim;
          if (b < 0) b += dim;
          if (e < 0) e += dim;
          if (b < 0) b = 0;
          else if (b > dim) b = dim;
          if (e < 0) e = 0;
          else if (e > dim) e = dim;
          if (e <= b) { validFast = false; break; }
          const LongType expectedDim = (e - b + step - 1) / step;
          if (expectedDim != zDims[d] || b >= dim || b + (expectedDim - 1) * step >= dim) {
            validFast = false;
            break;
          }
        } else {
          const bool bMasked = !(d < nB && !(begin_mask & (1 << d)));
          const bool eMasked = !(d < nE && !(end_mask & (1 << d)));
          b = bMasked ? (dim - 1) : bStack[d];
          LongType e = eMasked ? -1 : eStack[d];
          if (!bMasked) {
            if (b < 0) b += dim;
            if (b < -1) b = -1;
            else if (b > dim - 1) b = dim - 1;
          }
          if (!eMasked) {
            if (e < 0) e += dim;
            if (e < -1) e = -1;
            else if (e > dim - 1) e = dim - 1;
          }
          if (b <= e) { validFast = false; break; }
          const LongType negStep = -step;
          const LongType expectedDim = (b - e + negStep - 1) / negStep;
          const LongType lastIdx = b + (expectedDim - 1) * step;
          if (expectedDim != zDims[d] || b < 0 || b >= dim || lastIdx < 0 || lastIdx >= dim) {
            validFast = false;
            break;
          }
        }
        effXStrides[d] = xStrides[d] * step;
        startOffset += b * xStrides[d];
      }
      if (validFast) {
        auto* xBuffer = x->dataBuffer();
        auto* zBuffer = z->dataBuffer();
        const bool sharesStorage = xBuffer == zBuffer ||
                                   (xBuffer->primary() != nullptr && xBuffer->primary() == zBuffer->primary()) ||
                                   (xBuffer->special() != nullptr && xBuffer->special() == zBuffer->special());
        if (sharesStorage) {
          if (!hasNonUnitStep) {
            const bool exactView = z->offset() == x->offset() + startOffset;
            REQUIRE_TRUE(exactView, 0,
                         "STRIDED_SLICE op: output shares the input's storage at offset %lld, but the slice starts at "
                         "offset %lld",
                         static_cast<long long>(z->offset()), static_cast<long long>(x->offset() + startOffset));
            return Status::OK;
          }
          validFast = false;
        }
      }
      if (validFast) {
        // Collapse the largest contiguous unit-stride C-order suffix across both x and z into a single memcpy chunk.
        LongType innerElems = 1;
        int splitDim = xRankFast;
        for (int d = xRankFast - 1; d >= 0; --d) {
          if (zDims[d] == 1) {
            splitDim = d;
            continue;
          }
          if (stepPerDim[d] == 1 && effXStrides[d] == innerElems && zStrides[d] == innerElems) {
            innerElems *= zDims[d];
            splitDim = d;
          } else {
            break;
          }
        }
        if (!hasNonUnitStep || innerElems >= 1) {
          x->syncToHost();
          const size_t elemBytes = x->sizeOfT();
          const size_t chunkBytes = static_cast<size_t>(innerElems) * elemBytes;
          const auto* srcBase = static_cast<const uint8_t*>(x->bufferWithOffset(startOffset));
          auto* dstBase = static_cast<uint8_t*>(z->bufferWithOffset(0));
          if (splitDim == 0) {
            std::memcpy(dstBase, srcBase, chunkBytes);
          } else {
            LongType oDims[SD_MAX_RANK];
            ptrdiff_t oXStrideBytes[SD_MAX_RANK];
            ptrdiff_t oZStrideBytes[SD_MAX_RANK];
            int nOuter = 0;
            for (int d = 0; d < splitDim; ++d) {
              if (zDims[d] > 1) {
                oDims[nOuter] = zDims[d];
                oXStrideBytes[nOuter] = static_cast<ptrdiff_t>(effXStrides[d]) * static_cast<ptrdiff_t>(elemBytes);
                oZStrideBytes[nOuter] = static_cast<ptrdiff_t>(zStrides[d]) * static_cast<ptrdiff_t>(elemBytes);
                ++nOuter;
              }
            }
            if (nOuter == 0) {
              std::memcpy(dstBase, srcBase, chunkBytes);
            } else if (nOuter == 1) {
              const LongType count0 = oDims[0];
              const ptrdiff_t xs0 = oXStrideBytes[0];
              const ptrdiff_t zs0 = oZStrideBytes[0];
              const size_t totalBytes = static_cast<size_t>(count0) * chunkBytes;
              bool ranPar = false;
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
              if (count0 >= 2 && totalBytes >= 65536) {
                int physMax = std::min(16, std::max(1, sd::Environment::getInstance().maxMasterThreads()));
#if defined(__aarch64__)
                static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
                if (kSmallArmCluster) physMax = std::min(physMax, 2);
#endif
                const int cap = (totalBytes <= 1048576)
                                    ? std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                                    : std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
                const int workers = static_cast<int>(std::min<LongType>(
                    {count0, static_cast<LongType>(cap),
                     std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
                if (workers > 1) {
                  struct Slice1dCtx {
                    const uint8_t* srcBase;
                    uint8_t* dstBase;
                    ptrdiff_t xs0;
                    ptrdiff_t zs0;
                    size_t chunkBytes;
                    LongType count0;
                    int workers;
                  } ctx{srcBase, dstBase, xs0, zs0, chunkBytes, count0, workers};
                  auto fn = +[](int tid, void* raw) {
                    const auto* c = static_cast<const Slice1dCtx*>(raw);
                    const LongType base = c->count0 / c->workers;
                    const LongType rem = c->count0 % c->workers;
                    const LongType st = tid * base + (tid < rem ? tid : rem);
                    const LongType en = st + base + (tid < rem ? 1 : 0);
                    const uint8_t* sp = c->srcBase + static_cast<ptrdiff_t>(st) * c->xs0;
                    uint8_t* dp = c->dstBase + static_cast<ptrdiff_t>(st) * c->zs0;
                    for (LongType i = st; i < en; ++i, sp += c->xs0, dp += c->zs0) {
                      std::memcpy(dp, sp, c->chunkBytes);
                    }
                  };
                  ranPar = (totalBytes <= 1048576)
                               ? sd::detail::tryRunCpuDecodeSpinTasks(workers, fn, &ctx)
                               : sd::detail::tryRunCpuWideSpinTasks(workers, fn, &ctx);
                }
              }
#endif
              if (!ranPar) {
                const uint8_t* sp = srcBase;
                uint8_t* dp = dstBase;
                for (LongType i = 0; i < count0; ++i, sp += xs0, dp += zs0) {
                  std::memcpy(dp, sp, chunkBytes);
                }
              }
            } else if (nOuter == 2) {
              const LongType count0 = oDims[0];
              const LongType count1 = oDims[1];
              const ptrdiff_t xs0 = oXStrideBytes[0], xs1 = oXStrideBytes[1];
              const ptrdiff_t zs0 = oZStrideBytes[0], zs1 = oZStrideBytes[1];
              for (LongType i0 = 0; i0 < count0; ++i0) {
                const uint8_t* sp = srcBase + static_cast<ptrdiff_t>(i0) * xs0;
                uint8_t* dp = dstBase + static_cast<ptrdiff_t>(i0) * zs0;
                for (LongType i1 = 0; i1 < count1; ++i1, sp += xs1, dp += zs1) {
                  std::memcpy(dp, sp, chunkBytes);
                }
              }
            } else {
              LongType coords[SD_MAX_RANK] = {};
              LongType totalOuter = 1;
              for (int k = 0; k < nOuter; ++k) totalOuter *= oDims[k];
              for (LongType it = 0; it < totalOuter; ++it) {
                ptrdiff_t xOffBytes = 0;
                ptrdiff_t zOffBytes = 0;
                for (int k = 0; k < nOuter; ++k) {
                  xOffBytes += static_cast<ptrdiff_t>(coords[k]) * oXStrideBytes[k];
                  zOffBytes += static_cast<ptrdiff_t>(coords[k]) * oZStrideBytes[k];
                }
                std::memcpy(dstBase + zOffBytes, srcBase + xOffBytes, chunkBytes);
                for (int k = nOuter - 1; k >= 0; --k) {
                  if (++coords[k] < oDims[k]) break;
                  coords[k] = 0;
                }
              }
            }
          }
          z->tickWriteHost();
          return Status::OK;
        }
      }
    }
  }

  int dim_values = 0;
  int delta = 0;
  int elements = 0;

  // Use stack-based vectors to avoid heap allocation overhead
  std::vector<LongType> beginVec;
  std::vector<LongType> endVec;
  std::vector<LongType> stridesVec;
  std::vector<LongType> argsVec;
  std::vector<LongType> *begin = &beginVec;
  std::vector<LongType> *end = &endVec;
  std::vector<LongType> *strides = &stridesVec;
  std::vector<LongType> *args = &argsVec;

  // statically evaluated
  if (block.getIArguments()->size() > 5) {
    dim_values = block.getIArguments()->size() - 5;
    delta = dim_values % 3;
    elements = dim_values / 3;

    for (size_t e = 5; e < block.getIArguments()->size(); e++) args->emplace_back(INT_ARG(e));

    if (delta != 0) {
      REQUIRE_TRUE(false, 0,
                   "StridedSlice: Number of Integer arguments should be equal to input rank x 3 = %i, but got %i instead",
                   (x->rankOf() * 3), dim_values);
    }

    ShapeUtils::copyVectorPart(*begin, *args, elements, 0);
    ShapeUtils::copyVectorPart(*end, *args, elements, elements);
    ShapeUtils::copyVectorPart(*strides, *args, elements, elements * 2);

  } else if (block.width() > 1) {
    auto v_begin = INPUT_VARIABLE(1);
    auto v_end = INPUT_VARIABLE(2);

    elements = v_begin->lengthOf();

    if (v_begin->lengthOf() != v_end->lengthOf()) {
      REQUIRE_TRUE(false, 0,
                   "StridedSlice: Length of begin/end should match, but got %lld vs %lld instead",
                   static_cast<long long>(v_begin->lengthOf()), static_cast<long long>(v_end->lengthOf()));
    }

    // Read begin/end/strides using bulk host sync — avoids per-element GPU->CPU copies.
    auto beginVals = ShapeUtils::readIntParams(v_begin);
    auto endVals = ShapeUtils::readIntParams(v_end);
    for (size_t e = 0; e < beginVals.size(); e++) begin->emplace_back(beginVals[e]);

    for (size_t e = 0; e < endVals.size(); e++) end->emplace_back(endVals[e]);

    if (block.width() > 3) {
      auto v_stride = INPUT_VARIABLE(3);

      if (v_stride->lengthOf() != v_begin->lengthOf()) {
        REQUIRE_TRUE(false, 0,
                     "StridedSlice: Length of begin/end/stride should match, but got %lld vs %lld vs %lld instead",
                     static_cast<long long>(v_begin->lengthOf()), static_cast<long long>(v_end->lengthOf()),
                     static_cast<long long>(v_stride->lengthOf()));
      }

      auto strideVals = ShapeUtils::readIntParams(v_stride);
      for (size_t e = 0; e < strideVals.size(); e++) strides->emplace_back(strideVals[e]);
    } else {
      for (int e = 0; e < v_begin->lengthOf(); e++) strides->emplace_back(1);
    }
  } else {
    REQUIRE_TRUE(false, 0,
                 "StridedSlice: Can't find begin/end/stride information neither in IArguments or in input arrays");
  }

  // Begin/end bounds are normalized and clamped to [0, size] (stride > 0) or
  // [-1, size - 1] (stride < 0) by _preprocess_strided_slice below, matching
  // DECLARE_SHAPE_FN(strided_slice) and ONNX/TensorFlow Slice semantics
  // (e.g. ONNX Slice passes INT64_MAX as the "to end" sentinel).

  // Use stack-based vectors to avoid heap allocation overhead
  std::vector<LongType> indicesVec;
  std::vector<LongType> *indices = &indicesVec;
  // Avoid heap allocation for input shape
  auto rank = x->rankOf();
  std::vector<LongType> input_shape(rank);
  for (int i = 0; i < rank; i++) {
    input_shape[i] = x->sizeAt(i);
  }
  std::vector<LongType> final_shapeVec;
  std::vector<LongType> *final_shape = &final_shapeVec;
  bool is_identity;
  bool is_simple_slice;
  bool is_dim0;

  bool preprocessResult = _preprocess_strided_slice(indices, final_shape, input_shape, *begin, *end, *strides, begin_mask, ellipsis_mask,
                                end_mask, new_axis_mask, shrink_axis_mask, &is_identity, &is_simple_slice, &is_dim0);

  if (!preprocessResult) {
    REQUIRE_TRUE(false, 0, "StridedSlice: shape calculation failed");
  }

  if (indices->size()) {
    LongType* subArrShapeInfo = nullptr;
    ALLOCATE(subArrShapeInfo, block.getWorkspace(), shape::shapeInfoLength(x->rankOf()) * 8, sd::LongType);
    LongType offset;

    calcStridedSliceSubArrShapeInfoAndOffset(*indices, x->shapeInfo(), subArrShapeInfo, offset);

    const LongType length = z->lengthOf();

    // An output over the input's own storage was installed as this slice's view -- by an allocator
    // honoring the shape function's copy-offset claim, or by the DSP executor through this op's
    // ViewOffsetFn -- so the slice is already in place. It must be exactly the slice: anything else
    // over that storage would be the input itself, overwritten by the copy below.
    auto* xBuffer = x->dataBuffer();
    auto* zBuffer = z->dataBuffer();
    const bool sharesStorage = xBuffer == zBuffer ||
                               (xBuffer->primary() != nullptr && xBuffer->primary() == zBuffer->primary()) ||
                               (xBuffer->special() != nullptr && xBuffer->special() == zBuffer->special());
    if (sharesStorage) {
      const bool exactView = z->offset() == x->offset() + offset && length == shape::length(subArrShapeInfo);
      RELEASE(subArrShapeInfo, block.getWorkspace());
      REQUIRE_TRUE(exactView, 0,
                   "STRIDED_SLICE op: output shares the input's storage at offset %lld, but the slice starts at "
                   "offset %lld",
                   static_cast<long long>(z->offset()), static_cast<long long>(x->offset() + offset));
      return Status::OK;
    }

    if (x->isS() || z->isS()) {
      if (!x->isS() || !z->isS()) {
        RELEASE(subArrShapeInfo, block.getWorkspace());
        REQUIRE_TRUE(false, 0, "STRIDED_SLICE op: strings and numbers do not convert into each other, got %s into %s",
                     DataTypeUtils::asString(x->dataType()).c_str(), DataTypeUtils::asString(z->dataType()).c_str());
      }
      // String storage holds element i at header slot i, its C-order logical index, whatever x's order or strides
      // (helpers/StringStorage.h), so no byte copy of x's elements moves it. The slice is resolved over the dense
      // C-order layout of x's shape, whose offset and strides count slots; z's C-order element j is the slot j's
      // sub-array coordinates reach.
      LongType* slotShapeInfo = ShapeBuilders::createShapeInfo(x->dataType(), 'c', input_shape);
      LongType slotOffset = 0;
      calcStridedSliceSubArrShapeInfoAndOffset(*indices, slotShapeInfo, subArrShapeInfo, slotOffset);
      delete[] slotShapeInfo;
      const LongType subLength = shape::length(subArrShapeInfo);
      if (subLength != length) {
        RELEASE(subArrShapeInfo, block.getWorkspace());
        REQUIRE_TRUE(false, 0, "STRIDED_SLICE op: the slice holds %lld strings but the output %lld",
                     static_cast<long long>(subLength), static_cast<long long>(length));
      }
      if (length > 0) {
        const int subRank = shape::rank(subArrShapeInfo);
        LongType* subShape = shape::shapeOf(subArrShapeInfo);
        LongType* subStride = shape::stride(subArrShapeInfo);
        std::vector<LongType> map(static_cast<size_t>(length));
        LongType coords[SD_MAX_RANK] = {};
        for (LongType j = 0; j < length; ++j) {
          INDEX2COORDS(j, subRank, subShape, coords);
          LongType slot = 0;
          COORDS2INDEX(subRank, subStride, coords, slot);
          map[static_cast<size_t>(j)] = slot + slotOffset;
        }
        strings::writeMapped("strided_slice (strings)", *x, *z, map);
      }
      RELEASE(subArrShapeInfo, block.getWorkspace());
      return Status::OK;
    }

    const bool subContiguous = shape::order(subArrShapeInfo) == 'c' &&
                               sd::isContiguousLayoutForLoops(subArrShapeInfo);
    const bool zContiguous = z->ordering() == 'c' &&
                             sd::isContiguousLayoutForLoops(z->shapeInfo());
    const bool isCpuBackend = Environment::getInstance().isCPU();

    if (isCpuBackend && subContiguous && zContiguous && length > 0) {
      x->syncToHost();
      const auto sizeBytes = length * x->sizeOfT();
      std::memcpy(z->buffer(), x->bufferWithOffset(offset), sizeBytes);
      z->tickWriteHost();
      z->syncToDevice();
    } else if (length > 0) {
      auto subArrShapeInfoPack = ConstantShapeHelper::getInstance().bufferForShapeInfo(subArrShapeInfo);

      NDArray::prepareSpecialUse({z}, {x});

      NativeOpExecutioner::execTransformAny(
          block.launchContext(), transform::Assign,
          sd::LegacyTensorArg::withShape(x, subArrShapeInfoPack->primary(), subArrShapeInfoPack->special(), offset),
          sd::LegacyTensorArg::fromArray(z), nullptr, true);

      NDArray::registerSpecialUse({z}, {x});
    }

    RELEASE(subArrShapeInfo, block.getWorkspace());

  } else if (!z->isEmpty()) {
    NDArray get = x->e(0);
    z->assign(&get);
  }

  // Stack-based vectors are automatically cleaned up

  return Status::OK;
}
DECLARE_SYN(stridedslice, strided_slice);

DECLARE_SHAPE_FN(strided_slice) {
  auto inShape = inputShape->at(0);

  // Shape-fn UB audit: same unconditional 5-mask-IArg read as the op body above,
  // reachable in isolation from a shape-only probe caller that may not exist on this path --
  // guard it directly instead of relying on the execute()-only validateArguments gate.
  REQUIRE_TRUE(block.numI() >= 5, 0,
               "STRIDED_SLICE op: 5 mask IArgs (begin_mask, ellipsis_mask, end_mask, new_axis_mask, "
               "shrink_axis_mask) are required but only %i were provided", static_cast<int>(block.numI()));
  int begin_mask = INT_ARG(0);
  int ellipsis_mask = INT_ARG(1);
  int end_mask = INT_ARG(2);
  int new_axis_mask = INT_ARG(3);
  int shrink_axis_mask = INT_ARG(4);

  int x_rank = shape::rank(inShape);

  // Zero-heap-allocation stack fast path for the common simple axis slice (ellipsis=new_axis=shrink=0,
  // positive strides, non-empty non-string output). Eliminates ~7 std::vector heap allocations +
  // _preprocess_strided_slice + calcStridedSliceSubArrShapeInfoAndOffset per call (e.g. 147 style slices
  // in Kokoro, 179 slices in Piper).
  auto retDtypeFast = block.numD() > 0 ? block.getDArguments()->at(0) : ArrayOptions::dataType(inShape);
  if (ellipsis_mask == 0 && new_axis_mask == 0 && shrink_axis_mask == 0 && x_rank > 0 && x_rank <= SD_MAX_RANK &&
      !DataTypeUtils::isS(retDtypeFast) && !DataTypeUtils::isS(ArrayOptions::dataType(inShape))) {
    auto readStackInts = [](NDArray* arr, LongType* dst, int maxN, int& outN) -> bool {
      if (arr == nullptr || arr->isEmpty()) return false;
      const LongType len = arr->lengthOf();
      if (len <= 0 || len > maxN) return false;
      const auto dt = arr->dataType();
      if (dt != DataType::INT64 && dt != DataType::INT32) return false;
      arr->syncToHost();
      if (!shape::isDenseRowMajor(arr->shapeInfo()) || arr->buffer() == nullptr) return false;
      if (dt == DataType::INT64) {
        const auto* p = static_cast<const int64_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      } else {
        const auto* p = static_cast<const int32_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      }
      outN = static_cast<int>(len);
      return true;
    };
    LongType bStack[SD_MAX_RANK], eStack[SD_MAX_RANK], sStack[SD_MAX_RANK];
    int nB = 0, nE = 0, nS = 0;
    bool fastReadOk = false;
    const int dimValuesFast = static_cast<int>(block.getIArguments()->size()) - 5;
    if (block.width() > 3) {
      fastReadOk = readStackInts(INPUT_VARIABLE(1), bStack, SD_MAX_RANK, nB) &&
                   readStackInts(INPUT_VARIABLE(2), eStack, SD_MAX_RANK, nE) &&
                   readStackInts(INPUT_VARIABLE(3), sStack, SD_MAX_RANK, nS) &&
                   nB == nE && nB == nS && nB <= x_rank;
    } else if (block.width() == 1 && dimValuesFast > 0 && (dimValuesFast % 3) == 0) {
      const int elems = dimValuesFast / 3;
      if (elems > 0 && elems <= x_rank) {
        const auto& iArgs = *block.getIArguments();
        for (int i = 0; i < elems; ++i) {
          bStack[i] = iArgs[5 + i];
          eStack[i] = iArgs[5 + elems + i];
          sStack[i] = iArgs[5 + elems * 2 + i];
        }
        nB = nE = nS = elems;
        fastReadOk = true;
      }
    }
    if (fastReadOk) {
      const LongType* inDims = shape::shapeOf(inShape);
      const LongType* inStrides = shape::stride(inShape);
      LongType outDims[SD_MAX_RANK], outStrides[SD_MAX_RANK];
      LongType viewOffset = 0;
      bool validFast = true;
      for (int d = 0; d < x_rank; ++d) {
        const LongType dim = inDims[d];
        if (dim <= 0) { validFast = false; break; }
        const LongType step = (d < nS) ? sStack[d] : 1;
        if (step <= 0) { validFast = false; break; }
        LongType b = (d < nB && !(begin_mask & (1 << d))) ? bStack[d] : 0;
        LongType e = (d < nE && !(end_mask & (1 << d))) ? eStack[d] : dim;
        if (b < 0) b += dim;
        if (e < 0) e += dim;
        if (b < 0) b = 0;
        else if (b > dim) b = dim;
        if (e < 0) e = 0;
        else if (e > dim) e = dim;
        if (e <= b) { validFast = false; break; }
        outDims[d] = (e - b + step - 1) / step;
        outStrides[d] = inStrides[d] * step;
        viewOffset += b * inStrides[d];
      }
      if (validFast) {
        LongType candidateShapeInfo[SD_MAX_SHAPEINFOLENGTH] = {};
        candidateShapeInfo[0] = x_rank;
        shape::setShape(candidateShapeInfo, outDims);
        shape::setStride(candidateShapeInfo, outStrides);
        shape::setOrder(candidateShapeInfo, shape::order(inShape));
        ArrayOptions::resetFlags(candidateShapeInfo);
        if (viewOffset == 0) ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
        ArrayOptions::setDataType(candidateShapeInfo, retDtypeFast);
        auto viewShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
        return SHAPELIST(viewShape);
      }
    }
  }

  int dim_values = block.getIArguments()->size() - 5;
  int delta = dim_values % 3;
  int elements = dim_values / 3;

  //print all masks
  std::vector<LongType> begin;
  std::vector<LongType> end;
  std::vector<LongType> strides;

  // if that's live - shape will be resolved in runtime
  if (block.width() > 1) {
    // Read begin/end/strides using bulk host sync — avoids per-element GPU->CPU copies.
    begin = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
    end = ShapeUtils::readIntParams(INPUT_VARIABLE(2));

    strides = ShapeUtils::readIntParams(INPUT_VARIABLE(3));
  } else if (dim_values > 0) {
    // Use stack-based vector
    std::vector<LongType> args;
    for (size_t e = 5; e < block.getIArguments()->size(); e++) args.emplace_back(INT_ARG(e));

    ShapeUtils::copyVectorPart(begin, args, elements, 0);
    ShapeUtils::copyVectorPart(end, args, elements, elements);
    ShapeUtils::copyVectorPart(strides, args, elements, elements * 2);
  }

  REQUIRE_TRUE(begin.size() > 0 && end.size() > 0 && strides.size() > 0, 0, "Strided_Slice: empty arguments");

  // Use stack-based vectors for better performance
  auto rank = shape::rank(inShape);
  auto shortShape = shape::shapeOf(inShape);
  std::vector<LongType> input_shape(rank);
  for (auto e = 0; e < rank; e++) input_shape[e] = shortShape[e];

  std::vector<LongType> outputShape;
  bool is_identity;
  bool is_simple_slice;
  bool is_dim0;

  std::vector<LongType> indices;
  std::vector<LongType> finalShapeGatherIndices;
  bool result =
      _preprocess_strided_slice(&indices, &outputShape, input_shape, begin, end, strides, begin_mask, ellipsis_mask, end_mask,
                                new_axis_mask, shrink_axis_mask, &is_identity, &is_simple_slice, &is_dim0,
                                &finalShapeGatherIndices);

  auto retDtype = block.numD() > 0 ? block.getDArguments()->at(0) : ArrayOptions::dataType(inShape);

  // Check outputShape for zero dims — if any dim is 0, result is empty with that shape
  bool hasZeroDim = false;
  for (const auto dim : outputShape) {
    if (dim == 0) {
      hasZeroDim = true;
      break;
    }
  }

  if (hasZeroDim) {
    auto emptyShape = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(retDtype, outputShape);
    return SHAPELIST(emptyShape);
  }

  if (!outputShape.empty()) {
    // `inShape` may itself be a non-contiguous view (e.g. the output of permute/
    // transpose installed as a zero-copy DSP view). createShapeInfo(retDtype, 'c',
    // outputShape) below always built a brand-new DENSE 'c'-order shapeInfo from
    // outputShape's dims alone, discarding inShape's real per-axis strides -- the
    // same bug class fixed in reshape.cpp's DECLARE_SHAPE_FN.
    //
    // Any begin/end/stride/new_axis combination is expressible as a real strided
    // view, not just the unit-stride/no-new-axis case: a surviving axis gets
    // outputStride = inputStride * sliceStride (the standard NumPy view-stride
    // rule; `indices`, filled in by _preprocess_strided_slice() above, already
    // carries that resolved, sign-preserving per-axis stride dense-aligned to
    // the input's rank). A shrink axis contributes no output dimension. A
    // new_axis axis is a synthetic size-1 dimension, and a size-1 dimension's
    // stride is never read by any addressing math (shape traversal always
    // skips an axis of extent 1), so any placeholder stride is safe there.
    // This mirrors -- and does not recompute -- the same per-axis stride and
    // offset math stridedSliceViewOffset() (this op's OpDescriptor::ViewOffsetFn,
    // registered in DECLARE_TYPES below) and calcStridedSliceSubArrShapeInfoAndOffset()
    // (used by this op's own CUSTOM_OP_IMPL) already derive from these same
    // `indices` triples.
    auto inStrides = shape::stride(inShape);
    std::vector<LongType> outStrides;
    outStrides.reserve(outputShape.size());
    bool viewExpressible = true;
    for (const auto gatherIndex : finalShapeGatherIndices) {
      if (gatherIndex == static_cast<LongType>(kShrinkAxis)) continue;
      if (gatherIndex == static_cast<LongType>(kNewAxis)) {
        outStrides.emplace_back(0);
        continue;
      }
      const size_t strideIdx = static_cast<size_t>(gatherIndex) * 3 + 2;
      if (gatherIndex < 0 || strideIdx >= indices.size()) {
        viewExpressible = false;
        break;
      }
      outStrides.emplace_back(inStrides[gatherIndex] * indices[strideIdx]);
    }
    // A string output is never a view: string readers address header slots by C-order logical index and ignore
    // strides and offsets (helpers/StringStorage.h), so a strided or offset view over the input's storage reads other
    // elements. It takes the dense NEEDS_COPY layout below, and the op body copies the slice in.
    const bool stringOutput = DataTypeUtils::isS(retDtype) || DataTypeUtils::isS(ArrayOptions::dataType(inShape));
    if (viewExpressible && !stringOutput && outStrides.size() == outputShape.size()) {
      // ARRAY_COPY_OFFSET_INPUT_0 claims more than a layout: every allocator that turns this
      // descriptor into an array (InferenceSession, CustomOp.initializeOutputs, the Vulkan
      // executioner) makes the output input 0's storage at input 0's OWN offset. That holds only
      // for a slice that begins there. A slice that begins elsewhere keeps its view layout for the
      // DSP executor, which places the view through stridedSliceViewOffset() below, and makes no
      // copy-offset claim: every allocator then densifies it (Shape.allocationShapeInfo,
      // ownedOutputShapeInfo) and the op body copies the slice in.
      LongType viewOffset = 0;
      if (!indices.empty()) {
        std::vector<LongType> subShapeInfo(static_cast<size_t>(shape::shapeInfoLength(x_rank)) * 8);
        calcStridedSliceSubArrShapeInfoAndOffset(indices, inShape, subShapeInfo.data(), viewOffset);
      }
      LongType candidateLen = shape::shapeInfoLength(outputShape.size());
      LongType* candidateShapeInfo = new LongType[candidateLen + SD_SHAPE_ALLOC_PADDING]();
      candidateShapeInfo[0] = outputShape.size();
      shape::setShape(candidateShapeInfo, outputShape.data());
      shape::setStride(candidateShapeInfo, outStrides.data());
      shape::setOrder(candidateShapeInfo, shape::order(inShape));
      ArrayOptions::resetFlags(candidateShapeInfo);
      if (viewOffset == 0) ArrayOptions::togglePropertyBit(candidateShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
      ArrayOptions::setDataType(candidateShapeInfo, retDtype);
      auto viewShape = ConstantShapeHelper::getInstance().createFromExisting(candidateShapeInfo);
      delete[] candidateShapeInfo;
      return SHAPELIST(viewShape);
    }
    auto denseShape = ConstantShapeHelper::getInstance().createShapeInfo(retDtype, 'c', outputShape);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfoWithNeedsCopy(denseShape)->primary());
  }

  // All axes shrunk — result is a scalar (rank 0, exactly 1 element)
  return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(retDtype));
}

CUSTOM_OP_IMPL(strided_slice_bp, 2, 1, false, 0, 5) {
  auto x = INPUT_VARIABLE(0);
  auto epsNext = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  int begin_mask = INT_ARG(0);
  int ellipsis_mask = INT_ARG(1);
  int end_mask = INT_ARG(2);
  int new_axis_mask = INT_ARG(3);
  int shrink_axis_mask = INT_ARG(4);

  LongType elements = 0;

  std::vector<LongType> begin;
  std::vector<LongType> end;
  std::vector<LongType> strides;

  // statically evaluated
  if (block.getIArguments()->size() > 5) {
    // The IArg-form controls, read by the one reader the kernelspec slice-window program shares.
    const std::string unread = readStridedSliceIArgControls(*block.getIArguments(), begin, end, strides);
    REQUIRE_TRUE(unread.empty(), 0, "StridedSliceBP: %s", unread.c_str());
  } else if (block.width() >= 3) {

    auto v_begin = INPUT_VARIABLE(2);
    auto v_end = INPUT_VARIABLE(3);

    elements = v_begin->lengthOf();

    REQUIRE_TRUE(v_begin->lengthOf() == v_end->lengthOf(), 0,
                 "StridedSliceBP: Length of begin/end should match, but got %i vs %i instead", (int)v_begin->lengthOf(),
                 (int)v_end->lengthOf());

    // LongType, as the forward op reads them (ShapeUtils::readIntParams): an int read wraps a value beyond 2^31.
    const std::vector<LongType> beginValues = v_begin->template asVectorT<LongType>();
    const std::vector<LongType> endValues = v_end->template asVectorT<LongType>();
    for (LongType value : beginValues) begin.emplace_back(value);

    // Pass endValues unmodified into resolveStridedSliceBpWindow (_preprocess_strided_slice), matching
    // strided_slice forward: negative end indices (including -1) count back from the axis extent.
    for (LongType value : endValues) end.emplace_back(value);

    // The tensor form is (x, dL/dz, begin, end[, strides]): strides is input 4, present only in a five-input call.
    if (block.width() >= 5) {
      auto v_stride = INPUT_VARIABLE(4);

      REQUIRE_TRUE(v_stride->lengthOf() == v_begin->lengthOf(), 0,
                   "StridedSliceBP: Length of begin/end/stride should match, but got %i vs %i vs %i instead",
                   (int)v_begin->lengthOf(), (int)v_end->lengthOf(), (int)v_stride->lengthOf());

      for (LongType value : v_stride->template asVectorT<LongType>()) strides.emplace_back(value);
    } else {
      for (int e = 0; e < v_begin->lengthOf(); e++) strides.emplace_back(1);
    }
  } else {
    REQUIRE_TRUE(false, 0,
                 "StridedSliceBP: Can't find begin/end/stride information neither in IArguments or in input arrays");
  }

  auto* input_shape_ptr = x->getShapeAsVector();
  std::vector<LongType> input_shape = *input_shape_ptr;
  delete input_shape_ptr;
  std::vector<LongType> indices;
  std::vector<StridedSliceAxisWindow> window;
  std::vector<LongType> gatherIndices;

  // The control validation and the triplets, resolved against the input's own rank exactly as the forward op
  // resolves them (resolveStridedSliceBpWindow, which the kernelspec slice-window program calls too). The scatter
  // below walks output->shapeInfo() (x's rank) over them three per axis. Collapsing a [1, N] shape to [N] here (the
  // former vectorize()) produced rank-1 triplets for a rank-2 output, so calcStridedSliceSubArrShapeInfoAndOffset
  // read past `indices` -- a garbage stride of 0 was a SIGFPE -- and the gradient's region was not the forward's.
  const std::string refused =
      resolveStridedSliceBpWindow(input_shape, begin, end, strides, begin_mask, ellipsis_mask, end_mask, new_axis_mask,
                                  shrink_axis_mask, indices, window, gatherIndices);
  REQUIRE_TRUE(refused.empty(), 0, "StridedSliceBP: %s", refused.c_str());

  output->nullify();

  // Scatter epsNext into the (possibly negative-stride) region of `output` selected by the
  // dense triplets, leaving every other position at the zero `nullify()` left behind.
  //
  // NDArray::operator()(indices, true, true) is NOT used here: it resolves its sub-array
  // through the same shape::calcSubArrShapeInfoAndOffset convention as the forward op's old
  // copy path (Python-style wrap of negative values, "begin==end means whole dimension"),
  // which mishandles exactly the triplets _preprocess_strided_slice emits for a negative
  // stride. Building the sub-array shapeInfo via calcStridedSliceSubArrShapeInfoAndOffset and
  // scattering through the same NativeOpExecutioner::execTransformAny/Assign path the forward
  // op uses keeps a single, already-verified signed-stride code path for both directions.
  //
  // This also replaces the previous "scalar fast path", which compared a stride against a
  // begin index (`indices[2] - indices[0] == 1`) with no regard for rank or axis identity and
  // could scatter a whole gradient into the wrong flat position for any rank > 1 input; the
  // general scatter below is correct for the single-element case too (it is just a length-1
  // Assign), so no special case is needed.
  if (!indices.empty()) {
    LongType* subArrShapeInfo = nullptr;
    ALLOCATE(subArrShapeInfo, block.getWorkspace(), shape::shapeInfoLength(output->rankOf()) * 8, sd::LongType);
    LongType offset;

    calcStridedSliceSubArrShapeInfoAndOffset(indices, output->shapeInfo(), subArrShapeInfo, offset);

    if (epsNext->lengthOf() > 0) {
      auto subArrShapeInfoPack = ConstantShapeHelper::getInstance().bufferForShapeInfo(subArrShapeInfo);

      NDArray::prepareSpecialUse({output}, {epsNext});

      NativeOpExecutioner::execTransformAny(
          block.launchContext(), transform::Assign, sd::LegacyTensorArg::fromArray(epsNext),
          sd::LegacyTensorArg::withShape(output, subArrShapeInfoPack->primary(), subArrShapeInfoPack->special(), offset),
          nullptr, true);

      NDArray::registerSpecialUse({output}, {epsNext});
    }

    RELEASE(subArrShapeInfo, block.getWorkspace());
  } else if (epsNext->lengthOf() == 1 && !output->isEmpty()) {
    // Degenerate case mirroring the forward op's own `indices->empty()` fallback
    // (x->e(0) there): no per-axis triplets were produced at all, so output itself
    // must be the single selected element.
    output->p(sd::LongType(0), epsNext);
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(strided_slice_bp) {
  // dL/dx is dL/dz placed into a zeroed x-shaped region, so its values are dL/dz's: widen only
  // (operand_gradient_type.h).
  auto inShape = inputShape->at(0);
  const DataType own = ArrayOptions::dataType(inShape);
  const DataType gradientType = helpers::operandGradientType(own, ArrayOptions::dataType(inputShape->at(1)));
  if (gradientType == own) return SHAPELIST(CONSTANT(inShape));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inShape));
}

// Op-owned view-offset channel (OpDescriptor::ViewOffsetFn, see OpDescriptor.h):
// computes strided_slice's view offset relative to input0's own offset.
// Reuses the exact same shared helpers the shape function above and this
// op's CUSTOM_OP_IMPL body already use -- _preprocess_strided_slice() for
// index resolution and calcStridedSliceSubArrShapeInfoAndOffset() for the
// offset derivation -- so the offset math exists in exactly one place, not
// a second copy re-derived from iArgs (the bug the old executor-side
// computeStridedSliceViewOffset() in NativeDynamicShapePlan_slotexec.cpp was).
//
// Mirrors the begin/end/strides resolution CUSTOM_OP_IMPL(strided_slice)
// performs for its two calling conventions: statically-evaluated (begin/end/
// strides packed as iArgs[5..]) and tensor-input (begin/end[/strides]
// supplied as wired inputs 1..3).
static LongType stridedSliceViewOffset(const sd::graph::NativeSlot& slot, NDArray* input0, NDArray** inputs,
                                        int numInputs) {
  // A string slice is never a view of its input's storage (see the shape function): no view offset.
  if (input0 == nullptr || input0->isS() || slot.args.numIArgs < 5) return -1;

  const int begin_mask = static_cast<int>(slot.args.iArgs[0]);
  const int ellipsis_mask = static_cast<int>(slot.args.iArgs[1]);
  const int end_mask = static_cast<int>(slot.args.iArgs[2]);
  const int new_axis_mask = static_cast<int>(slot.args.iArgs[3]);
  const int shrink_axis_mask = static_cast<int>(slot.args.iArgs[4]);

  const int dim_values = slot.args.numIArgs - 5;
  const int inRank = input0->rankOf();

  // Zero-heap-allocation stack fast path matching DECLARE_SHAPE_FN(strided_slice) for simple positive-stride slices.
  if (ellipsis_mask == 0 && new_axis_mask == 0 && shrink_axis_mask == 0 && inRank > 0 && inRank <= SD_MAX_RANK) {
    auto readStackInts = [](NDArray* arr, LongType* dst, int maxN, int& outN) -> bool {
      if (arr == nullptr || arr->isEmpty()) return false;
      const LongType len = arr->lengthOf();
      if (len <= 0 || len > maxN) return false;
      const auto dt = arr->dataType();
      if (dt != DataType::INT64 && dt != DataType::INT32) return false;
      arr->syncToHost();
      if (!shape::isDenseRowMajor(arr->shapeInfo()) || arr->buffer() == nullptr) return false;
      if (dt == DataType::INT64) {
        const auto* p = static_cast<const int64_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      } else {
        const auto* p = static_cast<const int32_t*>(arr->buffer());
        for (LongType i = 0; i < len; ++i) dst[i] = static_cast<LongType>(p[i]);
      }
      outN = static_cast<int>(len);
      return true;
    };
    LongType bStack[SD_MAX_RANK], eStack[SD_MAX_RANK], sStack[SD_MAX_RANK];
    int nB = 0, nE = 0, nS = 0;
    bool fastReadOk = false;
    if (dim_values > 0 && (dim_values % 3) == 0) {
      const int elems = dim_values / 3;
      if (elems > 0 && elems <= inRank) {
        for (int i = 0; i < elems; ++i) {
          bStack[i] = slot.args.iArgs[5 + i];
          eStack[i] = slot.args.iArgs[5 + elems + i];
          sStack[i] = slot.args.iArgs[5 + elems * 2 + i];
        }
        nB = nE = nS = elems;
        fastReadOk = true;
      }
    } else if (dim_values == 0 && numInputs > 2 && inputs != nullptr && inputs[1] != nullptr && inputs[2] != nullptr) {
      if (readStackInts(inputs[1], bStack, SD_MAX_RANK, nB) &&
          readStackInts(inputs[2], eStack, SD_MAX_RANK, nE) && nB == nE && nB <= inRank) {
        if (numInputs > 3 && inputs[3] != nullptr) {
          fastReadOk = readStackInts(inputs[3], sStack, SD_MAX_RANK, nS) && nS == nB;
        } else {
          for (int i = 0; i < nB; ++i) sStack[i] = 1;
          nS = nB;
          fastReadOk = true;
        }
      }
    }
    if (fastReadOk) {
      const LongType* inDims = shape::shapeOf(input0->shapeInfo());
      const LongType* inStrides = shape::stride(input0->shapeInfo());
      LongType subOffset = 0;
      bool validFast = true;
      for (int d = 0; d < inRank; ++d) {
        const LongType dim = inDims[d];
        if (dim <= 0) { validFast = false; break; }
        const LongType step = (d < nS) ? sStack[d] : 1;
        if (step <= 0) { validFast = false; break; }
        LongType b = (d < nB && !(begin_mask & (1 << d))) ? bStack[d] : 0;
        LongType e = (d < nE && !(end_mask & (1 << d))) ? eStack[d] : dim;
        if (b < 0) b += dim;
        if (e < 0) e += dim;
        if (b < 0) b = 0;
        else if (b > dim) b = dim;
        if (e < 0) e = 0;
        else if (e > dim) e = dim;
        if (e <= b) { validFast = false; break; }
        subOffset += b * inStrides[d];
      }
      if (validFast) {
        return subOffset;
      }
    }
  }

  std::vector<LongType> begin, end, strides;

  if (dim_values > 0) {
    // Statically-evaluated form: begin/end/strides packed as iArgs[5..].
    if (dim_values % 3 != 0) return -1;
    const int elements = dim_values / 3;
    std::vector<LongType> args;
    args.reserve(dim_values);
    for (int e = 5; e < slot.args.numIArgs; e++) args.emplace_back(slot.args.iArgs[e]);
    ShapeUtils::copyVectorPart(begin, args, elements, 0);
    ShapeUtils::copyVectorPart(end, args, elements, elements);
    ShapeUtils::copyVectorPart(strides, args, elements, elements * 2);
  } else if (numInputs > 2 && inputs != nullptr && inputs[1] != nullptr && inputs[2] != nullptr) {
    // Tensor-input form: begin/end[/strides] supplied as wired inputs 1..3.
    NDArray* beginArr = inputs[1];
    NDArray* endArr = inputs[2];
    NDArray* stridesArr = numInputs > 3 ? inputs[3] : nullptr;
    begin = ShapeUtils::readIntParams(beginArr);
    end = ShapeUtils::readIntParams(endArr);
    if (stridesArr != nullptr) {
      strides = ShapeUtils::readIntParams(stridesArr);
    } else {
      strides.assign(begin.size(), 1);
    }
  } else {
    return -1;
  }

  std::vector<LongType> inputShapeVec;
  inputShapeVec.reserve(input0->rankOf());
  for (int i = 0; i < input0->rankOf(); i++) inputShapeVec.emplace_back(input0->sizeAt(i));

  std::vector<LongType> indices;
  std::vector<LongType> finalShape;
  bool isIdentity = false, isSimpleSlice = false, isDim0 = false;
  const bool ok = _preprocess_strided_slice(&indices, &finalShape, inputShapeVec, begin, end, strides, begin_mask,
                                             ellipsis_mask, end_mask, new_axis_mask, shrink_axis_mask, &isIdentity,
                                             &isSimpleSlice, &isDim0);
  if (!ok || indices.empty()) return -1;

  std::vector<LongType> subShapeInfoBuf(static_cast<size_t>(shape::shapeInfoLength(input0->rankOf())) * 8);
  LongType subOffset = 0;
  calcStridedSliceSubArrShapeInfoAndOffset(indices, input0->shapeInfo(), subShapeInfoBuf.data(), subOffset);
  return subOffset;
}

DECLARE_TYPES(strided_slice) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes(ANY);
  getOpDescriptor()
      ->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_SLICE)
      ->setNumberOfStructuralIArgs(5);
  // Shape fn reads begin/end/strides from INPUT_VARIABLE(1,2,3) when block.width() > 1;
  // otherwise they come from iArgs starting at index 5.
  getOpDescriptor()->setShapeValueInputs({1, 2, 3});
  getOpDescriptor()->setViewOffsetFn(&stridedSliceViewOffset);
}

// FP8 legalization policy for strided_slice_bp (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only):
// slice_bp's rule. The body zeroes the gradient (nullify: the byte 0x00, +0 in both FP8 formats) and assigns dL/dz
// (input 1) into the strided window, so a call whose dL/dz and gradient share one dtype is a bit-exact storage copy; a
// converting call widens FP8 to FLOAT32 and rounds an FP8 gradient once. The begin/end/strides tensors do not decide
// the mode: they are CONTROL inputs (ADR-0166 "Input roles"), read as their values in either mode.
static Fp8Legalization stridedSliceBpFp8Legalization(const std::vector<DataType>& inputTypes,
                                                     const std::vector<DataType>& outputTypes,
                                                     const std::vector<LongType>& iArgs,
                                                     const std::vector<double>& tArgs,
                                                     const std::vector<bool>& bArgs) {
  if (inputTypes.size() < 2) return Fp8Legalization::WIDEN_COMPUTE;
  for (DataType type : outputTypes)
    if (type != inputTypes[1]) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(strided_slice_bp) {
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          stridedSliceBpFp8Legalization);
  // The tensor form (x, dL/dz, begin, end[, strides]) reads begin, end and strides as numbers (asVectorT): inputs 2..4
  // of a 4- or 5-input call are CONTROL inputs, carried as FLOAT32 values instead of byte views.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2, 3, 4}, 4, 5);
  getOpDescriptor()->setAllowedInputTypes(ANY);
  // Places epsNext into the strided region of a zeroed output: data movement, like the forward op.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
}
}  // namespace ops
}  // namespace sd

#endif
