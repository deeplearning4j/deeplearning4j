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
// cuDNN-based reduce operations: reduce_sum, reduce_mean, reduce_prod, reduce_norm1, reduce_norm2
//

#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/axis.h>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// RAII wrapper for cuDNN reduce tensor descriptor
struct ReduceTensorDesc {
  MOVEONLY_DESC_FULL_IMPL(ReduceTensorDesc, ReduceTensorDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetReduceTensorDescriptor),
                            cudnnSetReduceTensorDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
static void reduceTensorCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                               const std::vector<LongType>& dimensions, cudnnReduceTensorOp_t reduceOp,
                               bool keepDims) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());
  const int rank = input->rankOf();

  PointersManager manager(context, __func__);

  // cudnnReduceTensor requires the A and C descriptors to have the SAME nbDims, with every reduced
  // dimension of C equal to 1 — a collapsed (keepDims=false) output descriptor of lower rank is
  // rejected.  So both descriptors are built at the input's rank: the output's kept dimensions map
  // in order onto the input's kept dimensions (one-to-one when the output keeps the rank, onto the
  // collapsed output dims otherwise), carrying the output's real strides; reduced (unit) dims take
  // the stride the next-outer dim would have.  Ranks below kMinDims are padded with leading unit
  // dims (the documented cuDNN practice for low-rank data).  Fixed arrays: the CHECKs cap rank at 8.
  constexpr int kMaxDims = 8;
  constexpr int kMinDims = 4;
  if (rank < 1 || rank > kMaxDims) THROW_EXCEPTION("reduceTensorCUDNN: input rank must be in [1, 8]");
  bool reduced[kMaxDims] = {};
  for (const auto& d : dimensions) {
    const LongType axis = d < 0 ? d + rank : d;
    if (axis < 0 || axis >= rank) THROW_EXCEPTION("reduceTensorCUDNN: reduction axis out of range");
    reduced[axis] = true;
  }
  int keptCount = 0;
  for (int i = 0; i < rank; i++) keptCount += reduced[i] ? 0 : 1;
  const int outRank = output->rankOf();
  const bool oneToOne = outRank == rank;
  if ((keepDims && !oneToOne) || (keptCount > 0 && !oneToOne && outRank != keptCount))
    THROW_EXCEPTION("reduceTensorCUDNN: output rank matches neither the kept nor the collapsed reduction shape");

  const int nbDims = rank < kMinDims ? kMinDims : rank;
  const int pad = nbDims - rank;
  int xDims[kMaxDims], xStrides[kMaxDims], yDims[kMaxDims], yStrides[kMaxDims];
  int outAxis = outRank - 1;  // collapsed mapping walks the output from its innermost dim
  for (int i = nbDims - 1; i >= 0; --i) {
    const int innerX = i == nbDims - 1 ? 1 : xDims[i + 1] * xStrides[i + 1];
    const int innerY = i == nbDims - 1 ? 1 : yDims[i + 1] * yStrides[i + 1];
    const int axis = i - pad;
    if (axis < 0) {
      xDims[i] = 1;
      xStrides[i] = innerX;
      yDims[i] = 1;
      yStrides[i] = innerY;
      continue;
    }
    xDims[i] = static_cast<int>(input->sizeAt(axis));
    // A unit axis may carry any stride in a view (cudnnStridesRepresentable does not bound it); describe it packed.
    xStrides[i] = xDims[i] == 1 ? innerX : static_cast<int>(input->strideAt(axis));
    if (reduced[axis] || keptCount == 0) {
      yDims[i] = 1;
      yStrides[i] = innerY;
      continue;
    }
    yDims[i] = xDims[i];
    const LongType outStride = output->strideAt(oneToOne ? axis : outAxis--);
    yStrides[i] = yDims[i] == 1 ? innerY : static_cast<int>(outStride);
  }

  CudnnTensor xDesc;
  xDesc.set(dataType, nbDims, xDims, xStrides);
  CudnnTensor yDesc;
  yDesc.set(dataType, nbDims, yDims, yStrides);

  // Create reduce descriptor
  ReduceTensorDesc reduceDesc;
  cudnnDataType_t compType = (dataType == CUDNN_DATA_DOUBLE) ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
  cudnnNanPropagation_t nanOpt = CUDNN_PROPAGATE_NAN;
  cudnnReduceTensorIndices_t indices = CUDNN_REDUCE_TENSOR_NO_INDICES;
  cudnnIndicesType_t indicesType = CUDNN_32BIT_INDICES;
  reduceDesc.set(reduceOp, compType, nanOpt, indices, indicesType);

  // Get workspace size
  size_t wsSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetReductionWorkspaceSize),
                          cudnnGetReductionWorkspaceSize(*handle, reduceDesc, xDesc, yDesc, &wsSize));
  void* wsData = wsSize > 0 ? manager.allocateDevMem(wsSize) : nullptr;

  // Scaling parameters
  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta = input->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  // Execute reduction
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnReduceTensor),
      cudnnReduceTensor(*handle, reduceDesc, nullptr, 0, wsData, wsSize,
                        alpha, xDesc, input->specialBuffer(),
                        beta, yDesc, output->specialBuffer()));


  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
// Layout admission shared by every reduce CHECK. reduceTensorCUDNN describes A and C from the arrays' real strides
// (no repack), so any layout whose extents and strides fit int is usable; both descriptors carry the input's dtype,
// so the output must share it. Empty arrays stay native.
static bool reduceCudnnLayoutUsable(NDArray* input, NDArray* output) {
  return output != nullptr && !input->isEmpty() && !output->isEmpty() && output->dataType() == input->dataType() &&
         cudnnStridesRepresentable(input) && cudnnStridesRepresentable(output);
}

// Native reduce_{sum,mean,prod} follow TF semantics: an EMPTY axes input means "no
// reduction" (the input is copied), whereas these helpers reduce every dimension when no axis is
// given.  That one case is not admitted, so it keeps the native result.
static bool hasEmptyAxesInput(graph::Context& block) {
  return block.width() > 1 && INPUT_VARIABLE(1)->lengthOf() == 0;
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(reduce_sum, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  // If reducing all dimensions or no dimensions specified, reduce to scalar
  if (dimensions.empty()) {
    for (int i = 0; i < input->rankOf(); i++) {
      dimensions.push_back(i);
    }
  }

  reduceTensorCUDNN(block.launchContext(), input, output, dimensions, CUDNN_REDUCE_TENSOR_ADD, keepDims);

  return Status::OK;
}

PLATFORM_CHECK(reduce_sum, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  Requirements req("CUDNN REDUCE_SUM OP");
  req.expectTrue(makeInfoVariable(!hasEmptyAxesInput(block), "AXES_INPUT_NON_EMPTY"), "empty axes input keeps the native copy") &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 8) &&
      req.expectGreaterEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 1) &&
      req.expectTrue(makeInfoVariable(reduceCudnnLayoutUsable(input, output), "REDUCE_LAYOUT"),
                     "same dtype in and out, extents and strides within int");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(reduce_mean, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  if (dimensions.empty()) {
    for (int i = 0; i < input->rankOf(); i++) {
      dimensions.push_back(i);
    }
  }

  reduceTensorCUDNN(block.launchContext(), input, output, dimensions, CUDNN_REDUCE_TENSOR_AVG, keepDims);

  return Status::OK;
}

PLATFORM_CHECK(reduce_mean, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN REDUCE_MEAN OP");
  req.expectTrue(makeInfoVariable(!hasEmptyAxesInput(block), "AXES_INPUT_NON_EMPTY"), "empty axes input keeps the native copy") &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 8) &&
      req.expectGreaterEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 1) &&
      req.expectTrue(makeInfoVariable(reduceCudnnLayoutUsable(input, output), "REDUCE_LAYOUT"),
                     "same dtype in and out, extents and strides within int");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// No reduce_max / reduce_min helpers: native Max / Min skip NaN elements (sd_max / sd_min keep the running value
// when the element is NaN), so [NaN, -2, 3] reduces to 3 and an all-NaN slice yields the identity (-inf / +inf).
// CUDNN_PROPAGATE_NAN returns NaN for any slice holding a NaN, and CUDNN_NOT_PROPAGATE_NAN documents no result for
// an all-NaN slice; a CHECK cannot see the data, so neither mode can be admitted.

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(reduce_prod, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  if (dimensions.empty()) {
    for (int i = 0; i < input->rankOf(); i++) {
      dimensions.push_back(i);
    }
  }

  reduceTensorCUDNN(block.launchContext(), input, output, dimensions, CUDNN_REDUCE_TENSOR_MUL, keepDims);

  return Status::OK;
}

PLATFORM_CHECK(reduce_prod, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN REDUCE_PROD OP");
  req.expectTrue(makeInfoVariable(!hasEmptyAxesInput(block), "AXES_INPUT_NON_EMPTY"), "empty axes input keeps the native copy") &&
      req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 8) &&
      req.expectGreaterEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 1) &&
      req.expectTrue(makeInfoVariable(reduceCudnnLayoutUsable(input, output), "REDUCE_LAYOUT"),
                     "same dtype in and out, extents and strides within int");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(reduce_norm2, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  if (dimensions.empty()) {
    for (int i = 0; i < input->rankOf(); i++) {
      dimensions.push_back(i);
    }
  }

  reduceTensorCUDNN(block.launchContext(), input, output, dimensions, CUDNN_REDUCE_TENSOR_NORM2, keepDims);

  return Status::OK;
}

PLATFORM_CHECK(reduce_norm2, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN REDUCE_NORM2 OP");
  req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 8) &&
      req.expectGreaterEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 1) &&
      req.expectTrue(makeInfoVariable(reduceCudnnLayoutUsable(input, output), "REDUCE_LAYOUT"),
                     "same dtype in and out, extents and strides within int");

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(reduce_norm1, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  std::vector<LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size()) {
    dimensions = *block.getIArguments();
  }

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  if (dimensions.empty()) {
    for (int i = 0; i < input->rankOf(); i++) {
      dimensions.push_back(i);
    }
  }

  reduceTensorCUDNN(block.launchContext(), input, output, dimensions, CUDNN_REDUCE_TENSOR_NORM1, keepDims);

  return Status::OK;
}

PLATFORM_CHECK(reduce_norm1, ENGINE_CUDA) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN REDUCE_NORM1 OP");
  req.expectIn(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 8) &&
      req.expectGreaterEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 1) &&
      req.expectTrue(makeInfoVariable(reduceCudnnLayoutUsable(input, output), "REDUCE_LAYOUT"),
                     "same dtype in and out, extents and strides within int");

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
