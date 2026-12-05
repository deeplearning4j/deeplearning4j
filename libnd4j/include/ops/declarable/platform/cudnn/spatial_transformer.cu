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

//
// @author Adam Gibson
//
// cuDNN spatial transformer as the SPATIAL_TRANSFORM/1 delegation rows (ADR-0159): cudnnOps.cu registers
// cudnnSpatialTransformRows(). There is no hand helper here. Roles, flags, extents and storage come from the central
// region decode (decodeSpatialTransformRegion, SpatialTransformRegionMapping.h), never from a local iArg read.
//
// cudnnSpatialTfGridGeneratorForward builds the base grid with -1 and 1 at the corner pixel centres
// (x_w = 2w / (W - 1) - 1): native affine_grid with align_corners = 1. cudnnSpatialTfSamplerForward is bilinear
// sampling with zero padding and the same align_corners = 1 mapping (ix = (gx + 1) * (W_in - 1) / 2): native
// grid_sample with mode 0, padding_mode 0, align_corners 1. Every other configuration, the 3-D forms and grid extents
// of 1 (native emits 0 there; cuDNN divides by W - 1 = 0) stay native.
//

#include <graph/kernelspec/SpatialTransformRegionMapping.h>

#include <limits>
#include <string>
#include <vector>

#include "cudnnSpatialTransformPrimitives.h"
#include "cudnnUtils.h"
#include "cudnnVendorPrimitive.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// RAII wrapper for Spatial Transformer descriptor
struct SpatialTransformerDesc {
  MOVEONLY_DESC_FULL_IMPL(SpatialTransformerDesc, SpatialTransformerDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetSpatialTransformerNdDescriptor),
                            cudnnSetSpatialTransformerNdDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
// theta [N, 2, 3] -> grid [N, H, W, 2]; both packed row-major (raw pointers, no descriptor).
static void gridGeneratorCUDNN(LaunchContext* context, NDArray* theta, NDArray* grid) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(theta->dataType());
  const int N = static_cast<int>(grid->sizeAt(0));
  const int H = static_cast<int>(grid->sizeAt(1));
  const int W = static_cast<int>(grid->sizeAt(2));

  SpatialTransformerDesc stDesc;
  int dims[4] = {N, 1, H, W};  // [N, C, H, W] - C=1 for grid generation
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  NDArray::prepareSpecialUse({grid}, {theta});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSpatialTfGridGeneratorForward),
      cudnnSpatialTfGridGeneratorForward(*handle, stDesc, theta->specialBuffer(), grid->specialBuffer()));
  NDArray::registerSpecialUse({grid}, {theta});
}

//////////////////////////////////////////////////////////////////////////
// input [N, C, H_in, W_in], grid [N, H_out, W_out, 2] -> output [N, C, H_out, W_out]; all packed.
static void gridSamplerCUDNN(LaunchContext* context, NDArray* input, NDArray* grid, NDArray* output) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());
  const int N = static_cast<int>(input->sizeAt(0));
  const int C = static_cast<int>(input->sizeAt(1));
  const int H_in = static_cast<int>(input->sizeAt(2));
  const int W_in = static_cast<int>(input->sizeAt(3));
  const int H_out = static_cast<int>(grid->sizeAt(1));
  const int W_out = static_cast<int>(grid->sizeAt(2));

  CudnnTensor xDesc;
  xDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_in, W_in);
  CudnnTensor yDesc;
  yDesc.set4D(CUDNN_TENSOR_NCHW, dataType, N, C, H_out, W_out);

  SpatialTransformerDesc stDesc;
  int dims[4] = {N, C, H_out, W_out};
  stDesc.set(CUDNN_SAMPLER_BILINEAR, dataType, 4, dims);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = cudnnScalingFactor(input->dataType(), alpha32, alpha64);
  const void* beta = cudnnScalingFactor(input->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({output}, {input, grid});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSpatialTfSamplerForward),
                          cudnnSpatialTfSamplerForward(*handle, stDesc, alpha, xDesc, input->specialBuffer(),
                                                       grid->specialBuffer(), beta, yDesc, output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input, grid});
}

static bool fitsInt(LongType value) { return value <= static_cast<LongType>(std::numeric_limits<int>::max()); }

// The spatial-transformer region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::SpatialTransformerContract& spatialTransformRegion(const kernelspec::ResolvedProgramCall& call,
                                                                            kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::SpatialTransformerContract>(
      call, [](const kernelspec::ResolvedProgramCall& r) { return kernelspec::decodeSpatialTransformRegion(r); });
}

// One primitive for both ops: the region's op picks the vendor call.
class CudnnSpatialTransformPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.spatial_transform"; }

  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::SpatialTransformerContract& c = spatialTransformRegion(call, state);
    if (!c.supported()) return c.reason;
    return rejection(c, inputs, outputs);
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::SpatialTransformerContract& c = spatialTransformRegion(call, state);
    if (!c.supported()) THROW_EXCEPTION(("cuDNN spatial transformer run: " + c.reason).c_str());
    const std::string rejected = rejection(c, inputs, outputs);
    if (!rejected.empty()) THROW_EXCEPTION(("cuDNN spatial transformer run: " + rejected).c_str());
    NDArray* output = outputs[0];
    if (c.kind == kernelspec::SpatialTransformerKind::AFFINE_GRID)
      gridGeneratorCUDNN(output->getContext(), inputs[c.thetaInput], output);
    else
      gridSamplerCUDNN(output->getContext(), inputs[c.dataInput], inputs[c.gridInput], output);
    return Status::OK;
  }

 private:
  static std::string rejection(const kernelspec::SpatialTransformerContract& c, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs) {
    if (static_cast<int>(inputs.size()) != c.numInputs || outputs.size() != 1)
      return "cuDNN spatial transformer: the region's operands and one output";
    for (NDArray* array : inputs)
      if (array == nullptr) return "cuDNN spatial transformer: an input is not bound";
    NDArray* output = outputs[0];
    if (output == nullptr) return "cuDNN spatial transformer: the output is not bound";
    // cuDNN's spatial transformer is 2-D only and fixes align_corners = 1.
    if (c.spatialRank != 2) return "cuDNN spatial transformer: 2-D only";
    if (!c.alignCorners) return "cuDNN spatial transformer grids are align_corners=1 grids";
    if (c.kind == kernelspec::SpatialTransformerKind::AFFINE_GRID) {
      NDArray* theta = inputs[c.thetaInput];
      const std::string operands = cudnnOperandRejection("cuDNN affine_grid", {theta, output}, CudnnFamily::AFFINE_GRID);
      if (!operands.empty()) return operands;
      if (theta->rankOf() != 3 || theta->sizeAt(1) != 2 || theta->sizeAt(2) != 3)
        return "cuDNN affine_grid: theta is [N, 2, 3]";
      if (output->rankOf() != 4 || output->sizeAt(0) != theta->sizeAt(0) || output->sizeAt(3) != 2)
        return "cuDNN affine_grid: the grid is [N, H, W, 2]";
      if (output->sizeAt(1) < 2 || output->sizeAt(2) < 2)
        return "cuDNN affine_grid: grid extents of 1 keep native's 0 (cuDNN divides by W - 1)";
      if (!fitsInt(output->sizeAt(0)) || !fitsInt(output->sizeAt(1)) || !fitsInt(output->sizeAt(2)))
        return "cuDNN affine_grid: an extent exceeds cuDNN's int";
      if (!cudnnIsDenseC(theta) || !cudnnIsDenseC(output))
        return "cuDNN affine_grid: theta and the grid are raw packed pointers";
      return "";
    }
    if (c.mode != 0) return "cuDNN grid_sample is bilinear only";
    if (c.paddingMode != 0) return "cuDNN grid_sample pads with zeros only";
    NDArray* input = inputs[c.dataInput];
    NDArray* grid = inputs[c.gridInput];
    const std::string operands =
        cudnnOperandRejection("cuDNN grid_sample", {input, grid, output}, CudnnFamily::GRID_SAMPLE);
    if (!operands.empty()) return operands;
    if (input->rankOf() != 4 || grid->rankOf() != 4 || grid->sizeAt(3) != 2 || grid->sizeAt(0) != input->sizeAt(0))
      return "cuDNN grid_sample: input [N, C, H, W] and grid [N, Ho, Wo, 2]";
    if (!output->isSameShape({input->sizeAt(0), input->sizeAt(1), grid->sizeAt(1), grid->sizeAt(2)}))
      return "cuDNN grid_sample: the output is [N, C, Ho, Wo]";
    for (int i = 0; i < 4; ++i)
      if (!fitsInt(input->sizeAt(i))) return "cuDNN grid_sample: an extent exceeds cuDNN's int";
    if (!fitsInt(grid->sizeAt(1)) || !fitsInt(grid->sizeAt(2)))
      return "cuDNN grid_sample: an extent exceeds cuDNN's int";
    // The grid is a raw pointer; x and y are described packed NCHW (set4D).
    if (!cudnnIsDenseC(input) || !cudnnIsDenseC(grid) || !cudnnIsDenseC(output))
      return "cuDNN grid_sample: input, grid and output are packed";
    return "";
  }
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

namespace {
CudnnSpatialTransformPrimitive& cudnnSpatialTransformPrimitive() {
  static CudnnSpatialTransformPrimitive primitive;
  return primitive;
}
}  // namespace

// affine_grid: one row per CudnnFamily::AFFINE_GRID storage type. Native's shape function gives the grid theta's type
// (generic/images/affine_grid.cpp:86) and its types admit every float (:89-94), and cuDNN writes the grid in theta's
// type. grid_sample: one row per CudnnFamily::GRID_SAMPLE storage type.
std::vector<kernelspec::DelegatedOp> cudnnSpatialTransformRows() {
  using kernelspec::delegate;
  using kernelspec::SpatialTransformerKind;
  using kernelspec::spatialTransformRegionMapping;
  auto& primitive = cudnnSpatialTransformPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::AFFINE_GRID))
    rows.push_back(delegate(spatialTransformRegionMapping("cudnn.spatial_transform", "cudnn_affine_grid", 1, storage,
                                                          SpatialTransformerKind::AFFINE_GRID),
                            primitive));
  for (DataType storage : cudnnFamilyStorage(CudnnFamily::GRID_SAMPLE))
    rows.push_back(delegate(spatialTransformRegionMapping("cudnn.spatial_transform", "cudnn_grid_sample", 1, storage,
                                                          SpatialTransformerKind::GRID_SAMPLE),
                            primitive));
  return rows;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
