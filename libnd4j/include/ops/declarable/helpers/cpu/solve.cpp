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

//
//  @author GS <sgazeos@gmail.com>
//
#include "../solve.h"

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <type_traits>

#include "../lup.h"
#include "../triangular_solve.h"
#if NOT_EXCLUDED(OP_solve)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void solveRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 8192) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------
// //
template <typename T>
static void adjointMatrix_(sd::LaunchContext* context, NDArray * input, NDArray* output) {
  const sd::LongType rows = input->sizeAt(-2);
  output->assign(input);
  if (rows <= 1) return;

  if (input->rankOf() == 2) {
    T* buf = output->bufferAsT<T>();
    const sd::LongType s0 = output->strideAt(0);
    const sd::LongType s1 = output->strideAt(1);
    for (sd::LongType r = 1; r < rows; ++r) {
      for (sd::LongType c = 0; c < r; ++c) {
        math::sd_swap(buf[r * s0 + c * s1], buf[c * s0 + r * s1]);
      }
    }
    return;
  }

  if (output->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(output->shapeInfo()))) {
    const sd::LongType matElems = rows * rows;
    const sd::LongType batchCount = output->lengthOf() / matElems;
    T* outBuf = output->bufferAsT<T>();
    solveRunSpinOrParallel_(batchCount, output->lengthOf(), [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType batch = start; batch < stop; ++batch) {
        T* m = outBuf + batch * matElems;
        for (sd::LongType r = 1; r < rows; ++r) {
          for (sd::LongType c = 0; c < r; ++c) {
            math::sd_swap(m[r * rows + c], m[c * rows + r]);
          }
        }
      }
    });
    return;
  }

  auto outputPart = output->allTensorsAlongDimension({-2, -1});
  const sd::LongType batchCount = static_cast<sd::LongType>(outputPart.size());
  solveRunSpinOrParallel_(batchCount, batchCount * rows * rows, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType batch = start; batch < stop; ++batch) {
      NDArray* mat = outputPart[batch];
      T* buf = mat->bufferAsT<T>();
      const sd::LongType s0 = mat->strideAt(0);
      const sd::LongType s1 = mat->strideAt(1);
      for (sd::LongType r = 1; r < rows; ++r) {
        for (sd::LongType c = 0; c < r; ++c) {
          math::sd_swap(buf[r * s0 + c * s1], buf[c * s0 + r * s1]);
        }
      }
    }
  });
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// //
template <typename T>
static sd::Status solveFunctor_(sd::LaunchContext* context, NDArray* leftInput, NDArray* rightInput, bool const adjoint,
                                NDArray* output) {
  // stage 1: LU decomposition batched
  auto leftOutput = leftInput->ulike();
  auto permuShape = rightInput->getShapeAsVector();
  permuShape->pop_back();

  // For non-batched (2D) inputs, pop_back() leaves a 1D shape (e.g., [3]). Keep the
  // permutation array at least 2D by prepending a 1 (e.g., [3] -> [1, 3]) so lu writes
  // one pivot vector per matrix. The batched path below splits it along its explicit
  // last axis: a lone {-1} is the TAD helper's "all dimensions" sentinel.
  if (permuShape->size() == 1) {
    permuShape->insert(permuShape->begin(), 1);
  }

  std::vector<sd::LongType> &shapeDeRef = *permuShape;
  auto permutations = NDArrayFactory::create<sd::LongType>('c', shapeDeRef, context);
  helpers::lu(context, leftInput, leftOutput, permutations);


  auto P = leftInput->ulike();  // permutations batched matrix
  P->nullify();                  // to fill up matrices with zeros

  // For unbatched (2D) inputs, allTensorsAlongDimension({-2,-1}) produces rank-0 TADs
  // which breaks coordinate-based indexing. Use the arrays directly instead.
  bool unbatched = (leftInput->rankOf() == 2);
  if (unbatched) {
    for (sd::LongType row = 0; row < P->rows(); row++) {
      P->r<T>(row, permutations->t<sd::LongType>(row)) = T(1.f);
    }
  } else {
    auto PPart = P->allTensorsAlongDimension({-2, -1});
    // One pivot vector per matrix, split along the explicit last axis.
    auto permutationsPart = permutations->allTensorsAlongDimension(
        {static_cast<sd::LongType>(permutations->rankOf()) - 1});
    for (auto batch = 0; batch < permutationsPart.size(); batch++) {
      for (sd::LongType row = 0; row < PPart[batch]->rows(); row++) {
        PPart[batch]->r<T>(row, permutationsPart[batch]->t<sd::LongType>(row)) = T(1.f);
      }
    }
  }

  auto leftLower = leftOutput->dup(leftOutput->ordering());
  auto rightOutput = rightInput->ulike();
  auto rightPart = rightInput->ulike();

  MmulHelper::matmul(P, rightInput, rightPart, false, false, 1.0, 0.0, rightPart);

  // Set diagonal of lower triangular part to 1
  if (unbatched) {
    for (sd::LongType r = 0; r < leftLower->rows(); r++) leftLower->r<T>(r, r) = (T)1.f;
  } else {
    ResultSet leftLowerPart = leftLower->allTensorsAlongDimension({-2, -1});
    for (auto i = 0; i < leftLowerPart.size(); i++) {
      for (sd::LongType r = 0; r < leftLowerPart[i]->rows(); r++) leftLowerPart[i]->r<T>(r, r) = (T)1.f;
    }
  }

  // stage 2: triangularSolveFunctor for Lower with given b
  helpers::triangularSolveFunctor(context, leftLower, rightPart, true, false, rightOutput);
  // stage 3: triangularSolveFunctor for Upper with output of previous stage
  helpers::triangularSolveFunctor(context, leftOutput, rightOutput, false, false, output);

  delete permutations;
  delete permuShape;
  return sd::Status::OK;
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// //
sd::Status solveFunctor(sd::LaunchContext* context, NDArray* leftInput, NDArray* rightInput, bool const adjoint,
                        NDArray* output) {
  BUILD_SINGLE_SELECTOR(leftInput->dataType(), return solveFunctor_, (context, leftInput, rightInput, adjoint, output),
                        SD_FLOAT_TYPES);
}
// ---------------------------------------------------------------------------------------------------------------------------------------
// //
void adjointMatrix(sd::LaunchContext* context, NDArray * input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), adjointMatrix_, (context, input, output), SD_FLOAT_TYPES);
}
// ---------------------------------------------------------------------------------------------------------------------------------------
// //
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif