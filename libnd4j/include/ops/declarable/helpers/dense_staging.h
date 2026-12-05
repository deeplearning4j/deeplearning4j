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

#ifndef LIBND4J_HELPERS_DENSE_STAGING_H
#define LIBND4J_HELPERS_DENSE_STAGING_H

// The one staging contract of the typed fused kernels (fused_llm_ops, fused_mrope,
// dual_rope; CPU and CUDA alike): a kernel instantiated for one type T reads
// operands converted to T and writes a dense T-typed buffer, which is then
// assigned into the caller's output of any float type and layout. An output of
// another float type Z therefore holds Z(T(acc)) (kernelspec/
// StagedFloatOutputSignature.h states the same contract for the compiled lanes).
//
// Temporaries are retired through MmulHelper::deleteTemporary, which frees a
// CUDA buffer behind the stream that still reads it and is a plain delete
// elsewhere, so one definition serves every backend.

#include <array/NDArray.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// `a` as a dense row-major array of `dataType`: `a` itself when it is one, else
// a converted or dense copy the caller retires with retireStagingTemporary.
inline NDArray* denseInType(NDArray* a, DataType dataType) {
  if (a == nullptr) return nullptr;
  NDArray* typed = a->dataType() == dataType ? a : a->cast(dataType);
  if (shape::isDenseRowMajor(typed->shapeInfo())) return typed;
  NDArray* dense = typed->dup('c');
  if (typed != a) MmulHelper::deleteTemporary(typed);
  return dense;
}

// The array a kernel writes in place of `a`: `a` itself when it is dense
// row-major and of `dataType`, else a dense temporary of `dataType` that
// finishStagedOutput assigns into `a` and retires.
inline NDArray* denseOutputInType(NDArray* a, DataType dataType, LaunchContext* context) {
  if (a == nullptr || (a->dataType() == dataType && shape::isDenseRowMajor(a->shapeInfo()))) return a;
  std::vector<LongType> dims(a->shapeOf(), a->shapeOf() + a->rankOf());
  return new NDArray('c', dims, dataType, context);
}

// Retires a temporary of a call (an array that is not the caller's own).
inline void retireStagingTemporary(NDArray* temporary, const NDArray* original) {
  if (temporary != nullptr && temporary != original) MmulHelper::deleteTemporary(temporary);
}

// Completes a staged output: the dense T buffer converted and written into the
// caller's array (its own type and layout), then retired.
inline void finishStagedOutput(NDArray* staged, NDArray* original) {
  if (staged == nullptr || staged == original) return;
  original->assign(staged);
  MmulHelper::deleteTemporary(staged);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_DENSE_STAGING_H
