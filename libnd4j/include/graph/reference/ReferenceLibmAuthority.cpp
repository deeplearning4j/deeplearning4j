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

#include <graph/reference/ReferenceLibmAuthority.h>

namespace sd {
namespace kernelspec {
namespace reference {

#if defined(SD_CUDA)
// ReferenceLibmAuthorityCuda.cu (CUDA-only translation unit, auto-admitted
// by the existing unconditional graph/*.cu glob under if(SD_CUDA) --
// MainBuildFlow.cmake).
void launchReferenceLibmUnaryCuda(ExprOp op, DataType computeType, const double* in, double* out, size_t n);
void launchReferenceLibmBinaryCuda(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                   size_t n);
#elif defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
// ReferenceLibmAuthorityVulkan.cpp (compiled on every artifact by the
// unconditional graph/reference/*.cpp glob, but its body is itself guarded
// by the same SD_VULKAN && HAVE_VULKAN condition, so these two symbols only
// exist in a Vulkan artifact -- exactly this branch).
void replayReferenceLibmUnaryVulkan(ExprOp op, DataType computeType, const double* in, double* out, size_t n);
void replayReferenceLibmBinaryVulkan(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                     size_t n);
#endif

void refLibmAuthorityEvaluateUnary(ExprOp op, DataType computeType, const double* in, double* out, size_t n) {
#if defined(SD_CUDA)
  launchReferenceLibmUnaryCuda(op, computeType, in, out, n);
#elif defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  replayReferenceLibmUnaryVulkan(op, computeType, in, out, n);
#else
  // CPU (and any artifact that is neither SD_CUDA nor a real Vulkan build):
  // this is bit-for-bit what refLibmUnaryAt/refLibmUnary previously computed
  // on a CPU artifact -- same switch (now shared with the CUDA kernel,
  // ReferenceLibmAuthority.h), same per-element loop, just moved out of the
  // inline lambda refApplyUnary used to take.
  if (computeType == DataType::DOUBLE) {
    for (size_t i = 0; i < n; ++i) out[i] = refLibmAuthorityUnaryAt<double>(op, in[i]);
  } else {
    for (size_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(refLibmAuthorityUnaryAt<float>(op, static_cast<float>(in[i])));
  }
#endif
}

void refLibmAuthorityEvaluateBinary(ExprOp op, DataType computeType, const double* a, const double* b, double* out,
                                    size_t n) {
#if defined(SD_CUDA)
  launchReferenceLibmBinaryCuda(op, computeType, a, b, out, n);
#elif defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  replayReferenceLibmBinaryVulkan(op, computeType, a, b, out, n);
#else
  if (computeType == DataType::DOUBLE) {
    for (size_t i = 0; i < n; ++i) out[i] = refLibmAuthorityBinaryAt<double>(op, a[i], b[i]);
  } else {
    for (size_t i = 0; i < n; ++i)
      out[i] =
          static_cast<double>(refLibmAuthorityBinaryAt<float>(op, static_cast<float>(a[i]), static_cast<float>(b[i])));
  }
#endif
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
