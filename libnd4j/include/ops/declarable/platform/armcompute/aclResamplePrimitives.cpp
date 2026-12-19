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

#include "aclResamplePrimitives.h"

#include <ops/declarable/helpers/resize_nearest_index.h>

#include <cmath>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

namespace {

using kernelspec::callInts;
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

// NEScale's NHWC nearest source index (nearest_neon_scale): v = (y + offset) * ratio in float, with offset 0.5
// for CENTER and 0 for TOP_LEFT and ratio = calculate_resize_ratio(in, out, alignCorners); the index is
// floor(v), or round_half_away_from_zero(v) = floor(|v| + 0.5f) with aligned corners, unclamped. The op's
// three modes map to CENTER (half pixel centers), TOP_LEFT with aligned corners, and TOP_LEFT. Ported from
// resize_nearest.cpp verbatim.
LongType aclNearestIndex(LongType y, LongType in, LongType out, bool alignCorners, bool halfPixelCenters) {
  const LongType offset = alignCorners && out > 1 ? 1 : 0;
  const float ratio = static_cast<float>(in - offset) / static_cast<float>(out - offset);
  const float position = (static_cast<float>(y) + (halfPixelCenters ? 0.5f : 0.0f)) * ratio;
  return static_cast<LongType>(alignCorners ? std::floor(std::fabs(position) + 0.5f) : std::floor(position));
}

// An axis is admitted only when NEScale reads the op's source index for every output index; equality with
// the op's clamped index also keeps NEScale, which does not clamp, in bounds. Ported verbatim.
bool sameNearestIndices(LongType in, LongType out, bool alignCorners, bool halfPixelCenters) {
  if (in < 1 || out < 1 || in > (LongType{1} << 24) || out > (LongType{1} << 24)) return false;
  for (LongType y = 0; y < out; y++)
    if (aclNearestIndex(y, in, out, alignCorners, halfPixelCenters) !=
        helpers::resizeNearestSourceIndex(y, in, out, alignCorners, halfPixelCenters))
      return false;
  return true;
}

class AclResamplePrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "acl.resample"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr || outputs[0] == nullptr)
      return "ACL RESAMPLE needs one image and one result";
    NDArray* input = inputs[0];
    NDArray* output = outputs[0];
    // Central ACL operand admission: AclStorageClass::FLOAT compute, storage / rank / layout rule (also rejects empties).
    const std::string operands = armOperandRejection({input, output}, AclStorageClass::FLOAT);
    if (!operands.empty()) return operands;
    if (input->rankOf() != 4 || output->rankOf() != 4) return "ACL NEScale takes rank-4 NHWC images";
    const auto& coordinateTransform = callInts(call, "coordinate_transform");
    if (coordinateTransform.size() < 2) return "the central RESAMPLE/1 region carries no coordinate transform";
    const bool alignCorners = coordinateTransform[0] != 0;
    const bool halfPixelCenters = coordinateTransform[1] != 0;
    // The op itself rejects this pair (ADR-0134); an admitted row runs instead of the op's own
    // validation, so the same pair must decline here.
    if (alignCorners && halfPixelCenters) return "align_corners with half_pixel_centers is not one resize program";
    if (!sameNearestIndices(input->sizeAt(1), output->sizeAt(1), alignCorners, halfPixelCenters))
      return "NEScale does not read the op's row for every output row at this size";
    if (!sameNearestIndices(input->sizeAt(2), output->sizeAt(2), alignCorners, halfPixelCenters))
      return "NEScale does not read the op's column for every output column at this size";
    return std::string();
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs) override {
    NDArray* input = inputs[0];
    NDArray* output = outputs[0];
    const auto& coordinateTransform = callInts(call, "coordinate_transform");
    const bool alignCorners = coordinateTransform.at(0) != 0;
    const bool halfPixelCenters = coordinateTransform.at(1) != 0;

    auto inInfo = getArmTensorInfo(*input, Arm_DataLayout::NHWC);
    auto outInfo = getArmTensorInfo(*output, Arm_DataLayout::NHWC);

    Arm_Tensor inTensor, outTensor;
    inTensor.allocator()->init(inInfo);
    outTensor.allocator()->init(outInfo);

    arm_compute::NEScale scale;
    arm_compute::ScaleKernelInfo scaleInfo(
        arm_compute::InterpolationPolicy::NEAREST_NEIGHBOR, arm_compute::BorderMode::REPLICATE,
        arm_compute::PixelValue(0.0f),
        halfPixelCenters ? arm_compute::SamplingPolicy::CENTER : arm_compute::SamplingPolicy::TOP_LEFT, false,
        alignCorners);
    scale.configure(&inTensor, &outTensor, scaleInfo);

    if (!input->hasPaddedBuffer() && !inTensor.info()->has_padding()) {
      inTensor.allocator()->import_memory(input->buffer());
    } else {
      inTensor.allocator()->allocate();
      copyToTensor(*input, inTensor);
    }

    bool copyOutput = false;
    if (!output->hasPaddedBuffer() && !outTensor.info()->has_padding()) {
      outTensor.allocator()->import_memory(output->buffer());
    } else {
      outTensor.allocator()->allocate();
      copyOutput = true;
    }

    syncAclPrimitiveThreads();
    scale.run();

    if (copyOutput) copyFromTensor(outTensor, *output);
    return Status::OK;
  }
};

}  // namespace

kernelspec::VendorPrimitive& aclResamplePrimitive() {
  static AclResamplePrimitive primitive;
  return primitive;
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
