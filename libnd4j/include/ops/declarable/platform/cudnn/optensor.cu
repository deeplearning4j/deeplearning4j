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
// cuDNN-based element-wise tensor operations using cudnnOpTensor
// Supports: add, subtract, multiply
//
// No legacy Sqrt helper: CUDNN_OP_TENSOR_SQRT is one memory-bound pass with the same traffic as
// the native transform kernel plus per-call descriptor setup on the host, so it can never beat the
// native kernel it would preempt.
//
// No maximum / minimum helpers: native maximum / minimum use sd_max / sd_min (x > y ? x : y), which return the second
// operand when either one is NaN, so max(NaN, 1) == 1 but max(1, NaN) == NaN. CUDNN_OP_TENSOR_MAX/MIN propagate NaN
// symmetrically (or drop it symmetrically with CUDNN_NOT_PROPAGATE_NAN), so neither mode reproduces the native result,
// and the native same-shape path is already a single pairwise kernel.
//

#include <helpers/PointersManager.h>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

//////////////////////////////////////////////////////////////////////////
// cudnnOpTensor pairs A, B and C elements by coordinates: admit one floating dtype for all three operands, one shape
// (no broadcasting), and layouts an elementwise cuDNN descriptor describes (dense row-major, or real strides up to
// rank 5, which is also cudnnOpTensor's rank limit).
static bool opTensorOperandsUsable(Requirements& req, NDArray* a, NDArray* b, NDArray* c) {
  const DataType type = a->dataType();
  return req.expectIn(makeInfoVariable(type, TYPE_MSG_INPUT0), {HALF, FLOAT32, DOUBLE}) &&
         req.expectEq(makeInfoVariable(type, TYPE_MSG_INPUT0), makeInfoVariable(b->dataType(), TYPE_MSG_INPUT1)) &&
         req.expectEq(makeInfoVariable(type, TYPE_MSG_INPUT0), makeInfoVariable(c->dataType(), TYPE_MSG_OUTPUT0)) &&
         req.expectTrue(makeInfoVariable(cudnnElementwiseUsable({a, b, c}), "ELEMENTWISE_LAYOUT"),
                        "a, b and c share one shape and are dense row-major or describable by strides (rank <= 5)");
}

//////////////////////////////////////////////////////////////////////////
// C = op(alpha1 * A, alpha2 * B) + beta * C. HALF data computes in FLOAT; the add / subtract / multiply results are the
// correctly rounded value of the exact float result, which is what native computes for HALF operands.
static void opTensorCUDNN(const LaunchContext* context, NDArray* a, NDArray* b, NDArray* c,
                          cudnnOpTensorOp_t opType, float alpha1 = 1.0f, float alpha2 = 1.0f, float beta = 0.0f) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(a->dataType());

  CudnnTensor aDesc, bDesc, cDesc;
  setCudnnElementwiseTensors({a, b, c}, {&aDesc, &bDesc, &cDesc});

  OpTensorDesc opDesc;
  const cudnnDataType_t compType = (dataType == CUDNN_DATA_DOUBLE) ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
  opDesc.set(opType, compType, CUDNN_PROPAGATE_NAN);

  // Scaling parameters: float for HALF/FLOAT data, double for DOUBLE data
  const float alpha1_32 = alpha1, alpha2_32 = alpha2, beta_32 = beta;
  const double alpha1_64 = alpha1, alpha2_64 = alpha2, beta_64 = beta;
  const bool useDouble = dataType == CUDNN_DATA_DOUBLE;
  const void* pAlpha1 = useDouble ? reinterpret_cast<const void*>(&alpha1_64) : reinterpret_cast<const void*>(&alpha1_32);
  const void* pAlpha2 = useDouble ? reinterpret_cast<const void*>(&alpha2_64) : reinterpret_cast<const void*>(&alpha2_32);
  const void* pBeta = useDouble ? reinterpret_cast<const void*>(&beta_64) : reinterpret_cast<const void*>(&beta_32);

  NDArray::prepareSpecialUse({c}, {a, b});

  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnOpTensor),
      cudnnOpTensor(*handle, opDesc,
                    pAlpha1, aDesc, a->specialBuffer(),
                    pAlpha2, bDesc, b->specialBuffer(),
                    pBeta, cDesc, c->specialBuffer()));

  NDArray::registerSpecialUse({c}, {a, b});
}

// Op macros below open SD_NS themselves (platform_boilerplate.h) — the
// file-level wrap must end before them or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

//////////////////////////////////////////////////////////////////////////
// add operation: C = A + B
PLATFORM_IMPL(add, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  opTensorCUDNN(block.launchContext(), a, b, c, CUDNN_OP_TENSOR_ADD);

  return Status::OK;
}

PLATFORM_CHECK(add, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN ADD OP");
  opTensorOperandsUsable(req, a, b, c);

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// multiply operation: C = A * B
PLATFORM_IMPL(multiply, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  opTensorCUDNN(block.launchContext(), a, b, c, CUDNN_OP_TENSOR_MUL);

  return Status::OK;
}

PLATFORM_CHECK(multiply, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN MULTIPLY OP");
  opTensorOperandsUsable(req, a, b, c);

  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
// subtract operation: C = A - B (add with alpha2 = -1; negation is exact, so A + (-B) rounds like A - B)
PLATFORM_IMPL(subtract, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  opTensorCUDNN(block.launchContext(), a, b, c, CUDNN_OP_TENSOR_ADD, 1.0f, -1.0f, 0.0f);

  return Status::OK;
}

PLATFORM_CHECK(subtract, ENGINE_CUDA) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto c = OUTPUT_VARIABLE(0);

  Requirements req("CUDNN SUBTRACT OP");
  opTensorOperandsUsable(req, a, b, c);

  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
