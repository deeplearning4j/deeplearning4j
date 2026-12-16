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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_attention_distillation_loss)
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/attention_distillation_loss.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <types/saturating_cast.h>

#include <stdexcept>
#include <string>

namespace sd {
namespace ops {
namespace helpers {

// Contract (shared with the CPU helper cpu/attention_distillation_loss.cpp): the student map is
// [batch, sHeads, queries, columns] and the teacher map [batch, tHeads, queries, columns] with
// tHeads >= sHeads. Student head h belongs to the group of ratio = tHeads / sHeads teacher heads
// [h * ratio, h * ratio + ratio); teacher heads past the last group belong to none. Equal head counts are the
// ratio-1 case of the same computation. Every operand is read and written through its own strides, so
// arbitrary views work.
//
// The arithmetic runs in the DOUBLE_OR_FLOAT32 accumulator over the student and teacher storages
// (kernelspec/AccumulatorPolicyTypes.h), the policy the CPU helper uses, with the CPU's reduction structure:
// the squared differences of a row (one batch, student head and query) add up in one block, the row sums add
// up in a single block, and only the final division by the element count is taken in double. The loss and the
// gradients round to their arrays once.
template <typename X, typename Y>
using AdAccT = kernelspec::DoubleOrFloat32AccT<X, Y>;

struct AdMaps {
  LongType batch;
  LongType sHeads;
  LongType tHeads;
  LongType queries;
  LongType columns;
  LongType ratio;
};

// One block per row (grid-striding over the rows), threads striding over the row's columns. The block
// all-reduce ends in a barrier, so the shared scratch is safe to reuse across rows.
template <typename X, typename Y>
SD_KERNEL void adRowLossKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                               const LongType* teacherInfo, AdAccT<X, Y>* rowLoss, AdMaps maps,
                               bool studentDenseC, bool teacherDenseC) {
  using AccT = AdAccT<X, Y>;
  extern __shared__ double adShared[];
  AccT* scratch = reinterpret_cast<AccT*>(adShared);
  const LongType* studentStride = shape::stride(studentInfo);
  const LongType* teacherStride = shape::stride(teacherInfo);
  const LongType rows = maps.batch * maps.sHeads * maps.queries;
  const LongType qCols = maps.queries * maps.columns;
  const LongType tBatchStride = maps.tHeads * qCols;

  for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
    AccT part = static_cast<AccT>(0);
    if (studentDenseC && teacherDenseC) {
      const X* sRow = student + row * maps.columns;
      if (maps.ratio == 1 && maps.tHeads == maps.sHeads) {
        const Y* tRow = teacher + row * maps.columns;
        for (LongType column = threadIdx.x; column < maps.columns; column += blockDim.x) {
          const AccT difference = static_cast<AccT>(sRow[column]) - static_cast<AccT>(tRow[column]);
          part += difference * difference;
        }
      } else {
        const LongType query = row % maps.queries;
        const LongType qDiv = row / maps.queries;
        const LongType studentHead = qDiv % maps.sHeads;
        const LongType batchIndex = qDiv / maps.sHeads;
        const LongType startHead = studentHead * maps.ratio;
        const LongType endHead = startHead + maps.ratio < maps.tHeads ? startHead + maps.ratio : maps.tHeads;
        const LongType numHeads = endHead - startHead;
        const Y* tBase = teacher + batchIndex * tBatchStride + startHead * qCols + query * maps.columns;
        if (numHeads == 1) {
          for (LongType column = threadIdx.x; column < maps.columns; column += blockDim.x) {
            const AccT difference = static_cast<AccT>(sRow[column]) - static_cast<AccT>(tBase[column]);
            part += difference * difference;
          }
        } else {
          const AccT invHeads = static_cast<AccT>(numHeads);
          for (LongType column = threadIdx.x; column < maps.columns; column += blockDim.x) {
            const AccT studentValue = static_cast<AccT>(sRow[column]);
            AccT teacherMean = static_cast<AccT>(0);
            for (LongType h = 0; h < numHeads; ++h) {
              teacherMean += static_cast<AccT>(tBase[h * qCols + column]);
            }
            teacherMean /= invHeads;
            const AccT difference = studentValue - teacherMean;
            part += difference * difference;
          }
        }
      }
    } else {
      const LongType query = row % maps.queries;
      const LongType qDiv = row / maps.queries;
      const LongType studentHead = qDiv % maps.sHeads;
      const LongType batchIndex = qDiv / maps.sHeads;
      const LongType startHead = studentHead * maps.ratio;
      const LongType endHead = startHead + maps.ratio < maps.tHeads ? startHead + maps.ratio : maps.tHeads;
      const LongType studentBase =
          batchIndex * studentStride[0] + studentHead * studentStride[1] + query * studentStride[2];
      const LongType teacherBase = batchIndex * teacherStride[0] + query * teacherStride[2];

      for (LongType column = threadIdx.x; column < maps.columns; column += blockDim.x) {
        const AccT studentValue = static_cast<AccT>(student[studentBase + column * studentStride[3]]);
        AccT teacherMean = static_cast<AccT>(0);
        for (LongType head = startHead; head < endHead; head++)
          teacherMean += static_cast<AccT>(teacher[teacherBase + head * teacherStride[1] + column * teacherStride[3]]);
        teacherMean /= static_cast<AccT>(endHead - startHead);
        const AccT difference = studentValue - teacherMean;
        part += difference * difference;
      }
    }
    const AccT rowSum = sd::device::blockAllReduceSum(part, scratch);
    if (threadIdx.x == 0) rowLoss[row] = rowSum;
  }
}

// Single block folds the row sums into the scalar mean squared difference. An empty map divides 0 by 0, the CPU
// contract (a NaN loss).
template <typename AccT, typename Z>
SD_KERNEL void adLossKernel(const AccT* rowLoss, Z* output, LongType rows, double totalElements) {
  extern __shared__ double adShared[];
  AccT* scratch = reinterpret_cast<AccT*>(adShared);
  AccT part = static_cast<AccT>(0);
  for (LongType row = threadIdx.x; row < rows; row += blockDim.x) part += rowLoss[row];
  const AccT total = sd::device::blockAllReduceSum(part, scratch);
  if (threadIdx.x == 0) output[0] = sd::sd_cast<double, Z>(static_cast<double>(total) / totalElements);
}

// dL/dStudent = 2 * (student - group mean) / N for every student element and, as the mean spreads the gradient
// back, dL/dTeacher = -dL/dStudent / ratio for each teacher head of the group. The groups are disjoint, so each
// grouped teacher element is written once.
template <typename X, typename Y>
SD_KERNEL void adGradKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                            const LongType* teacherInfo, X* dLdStudent, const LongType* dStudentInfo,
                            Y* dLdTeacher, const LongType* dTeacherInfo, AdMaps maps, double totalElements,
                            bool allDenseC) {
  using AccT = AdAccT<X, Y>;
  const AccT scale = static_cast<AccT>(2.0 / totalElements);
  const LongType length = maps.batch * maps.sHeads * maps.queries * maps.columns;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  if (allDenseC && maps.ratio == 1 && maps.tHeads == maps.sHeads) {
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < length; idx += step) {
      const AccT gradient = (static_cast<AccT>(student[idx]) - static_cast<AccT>(teacher[idx])) * scale;
      dLdStudent[idx] = static_cast<X>(gradient);
      dLdTeacher[idx] = static_cast<Y>(-gradient);
    }
    return;
  }

  if (allDenseC) {
    const LongType qCols = maps.queries * maps.columns;
    const LongType sBatchStride = maps.sHeads * qCols;
    const LongType tBatchStride = maps.tHeads * qCols;
    for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
         linearIndex += step) {
      const LongType batchIndex = linearIndex / sBatchStride;
      const LongType remBatch = linearIndex - batchIndex * sBatchStride;
      const LongType studentHead = remBatch / qCols;
      const LongType inHead = remBatch - studentHead * qCols;
      const LongType startHead = studentHead * maps.ratio;
      const LongType endHead = startHead + maps.ratio < maps.tHeads ? startHead + maps.ratio : maps.tHeads;
      const LongType numHeads = endHead - startHead;
      const LongType tBase = batchIndex * tBatchStride + startHead * qCols + inHead;

      const AccT studentValue = static_cast<AccT>(student[linearIndex]);
      AccT teacherMean = static_cast<AccT>(0);
      for (LongType h = 0; h < numHeads; ++h) {
        teacherMean += static_cast<AccT>(teacher[tBase + h * qCols]);
      }
      teacherMean /= static_cast<AccT>(numHeads);

      const AccT gradient = (studentValue - teacherMean) * scale;
      dLdStudent[linearIndex] = static_cast<X>(gradient);

      const AccT teacherGradient = -gradient / static_cast<AccT>(numHeads);
      const Y teacherGradOut = static_cast<Y>(teacherGradient);
      for (LongType h = 0; h < numHeads; ++h) {
        dLdTeacher[tBase + h * qCols] = teacherGradOut;
      }
    }
    return;
  }

  const LongType* studentStride = shape::stride(studentInfo);
  const LongType* teacherStride = shape::stride(teacherInfo);
  const LongType* dStudentStride = shape::stride(dStudentInfo);
  const LongType* dTeacherStride = shape::stride(dTeacherInfo);

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += step) {
    const LongType column = linearIndex % maps.columns;
    LongType rest = linearIndex / maps.columns;
    const LongType query = rest % maps.queries;
    rest /= maps.queries;
    const LongType studentHead = rest % maps.sHeads;
    const LongType batchIndex = rest / maps.sHeads;
    const LongType startHead = studentHead * maps.ratio;
    const LongType endHead = startHead + maps.ratio < maps.tHeads ? startHead + maps.ratio : maps.tHeads;
    const LongType numHeads = endHead - startHead;

    const AccT studentValue = static_cast<AccT>(student[batchIndex * studentStride[0] + studentHead * studentStride[1] +
                                                        query * studentStride[2] + column * studentStride[3]]);
    AccT teacherMean = static_cast<AccT>(0);
    for (LongType head = startHead; head < endHead; head++)
      teacherMean += static_cast<AccT>(teacher[batchIndex * teacherStride[0] + head * teacherStride[1] +
                                               query * teacherStride[2] + column * teacherStride[3]]);
    teacherMean /= static_cast<AccT>(numHeads);

    const AccT gradient = (studentValue - teacherMean) * scale;
    dLdStudent[batchIndex * dStudentStride[0] + studentHead * dStudentStride[1] + query * dStudentStride[2] +
               column * dStudentStride[3]] = static_cast<X>(gradient);

    const AccT teacherGradient = -gradient / static_cast<AccT>(numHeads);
    for (LongType head = startHead; head < endHead; head++)
      dLdTeacher[batchIndex * dTeacherStride[0] + head * dTeacherStride[1] + query * dTeacherStride[2] +
                 column * dTeacherStride[3]] = static_cast<Y>(teacherGradient);
  }
}

// The teacher heads past the last group take no gradient.
template <typename Y>
SD_KERNEL void adZeroUngroupedKernel(Y* dLdTeacher, const LongType* dTeacherInfo, AdMaps maps) {
  const LongType* dTeacherStride = shape::stride(dTeacherInfo);
  const LongType groupedHeads = maps.sHeads * maps.ratio;
  const LongType extraHeads = maps.tHeads - groupedHeads;
  const LongType length = maps.batch * extraHeads * maps.queries * maps.columns;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += step) {
    const LongType column = linearIndex % maps.columns;
    LongType rest = linearIndex / maps.columns;
    const LongType query = rest % maps.queries;
    rest /= maps.queries;
    const LongType head = groupedHeads + rest % extraHeads;
    const LongType batchIndex = rest / extraHeads;
    dLdTeacher[batchIndex * dTeacherStride[0] + head * dTeacherStride[1] + query * dTeacherStride[2] +
               column * dTeacherStride[3]] = static_cast<Y>(0);
  }
}

static void adCheck(cudaStream_t* stream, const char* what) {
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode(what);
}

// Validates the maps the way the CPU helper does and returns their geometry.
static AdMaps adMaps(NDArray* studentAttn, NDArray* teacherAttn, const char* opName) {
  if (studentAttn->rankOf() != 4 || teacherAttn->rankOf() != 4)
    throw std::runtime_error(std::string(opName) + ": attention maps must be rank 4 [batch, heads, rows, cols], got ranks " +
                             std::to_string(studentAttn->rankOf()) + " and " + std::to_string(teacherAttn->rankOf()));
  if (studentAttn->sizeAt(0) != teacherAttn->sizeAt(0) || studentAttn->sizeAt(2) != teacherAttn->sizeAt(2) ||
      studentAttn->sizeAt(3) != teacherAttn->sizeAt(3))
    throw std::runtime_error(std::string(opName) + ": student and teacher maps must agree in batch, rows and columns");
  if (studentAttn->sizeAt(1) <= 0 || teacherAttn->sizeAt(1) < studentAttn->sizeAt(1))
    throw std::runtime_error(std::string(opName) + ": the teacher needs at least as many heads as the student, and the student at least one");
  AdMaps maps;
  maps.batch = studentAttn->sizeAt(0);
  maps.sHeads = studentAttn->sizeAt(1);
  maps.tHeads = teacherAttn->sizeAt(1);
  maps.queries = studentAttn->sizeAt(2);
  maps.columns = studentAttn->sizeAt(3);
  maps.ratio = maps.tHeads / maps.sHeads;
  return maps;
}

template <typename X, typename Y>
static void adLaunchRows(LaunchContext* context, NDArray* student, NDArray* teacher, void* rowLoss, AdMaps maps) {
  using AccT = AdAccT<X, Y>;
  auto* stream = context->getCudaStream();
  const LongType rows = maps.batch * maps.sHeads * maps.queries;
  const dim3 dims = getAttentionDistillationRowsDims(rows, maps.columns, static_cast<int>(sizeof(AccT)));
  const bool studentDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(student->shapeInfo()).isDenseC();
  const bool teacherDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(teacher->shapeInfo()).isDenseC();
  adRowLossKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(), static_cast<AccT*>(rowLoss), maps,
      studentDenseC, teacherDenseC);
  adCheck(stream, "attention_distillation_loss: adRowLossKernel failed");
}

// AccT is the resolved accumulator (selected over SD_NATIVE_FLOAT_TYPES, the policy's codomain).
template <typename AccT, typename Z>
static void adLaunchLoss(LaunchContext* context, const void* rowLoss, NDArray* output, LongType rows,
                         double totalElements) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getAttentionDistillationLossDims(rows, static_cast<int>(sizeof(AccT)));
  adLossKernel<AccT, Z><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const AccT*>(rowLoss), static_cast<Z*>(output->specialBuffer()), rows, totalElements);
  adCheck(stream, "attention_distillation_loss: adLossKernel failed");
}

template <typename X, typename Y>
static void adLaunchGrad(LaunchContext* context, NDArray* student, NDArray* teacher, NDArray* dLdStudent,
                         NDArray* dLdTeacher, AdMaps maps, double totalElements) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getAttentionDistillationGradDims(maps.batch * maps.sHeads * maps.queries * maps.columns);
  const bool allDenseC =
      kernelspec::VendorTensorLayout::fromShapeInfo(student->shapeInfo()).isDenseC() &&
      kernelspec::VendorTensorLayout::fromShapeInfo(teacher->shapeInfo()).isDenseC() &&
      kernelspec::VendorTensorLayout::fromShapeInfo(dLdStudent->shapeInfo()).isDenseC() &&
      kernelspec::VendorTensorLayout::fromShapeInfo(dLdTeacher->shapeInfo()).isDenseC();
  adGradKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(),
      static_cast<X*>(dLdStudent->specialBuffer()), dLdStudent->specialShapeInfo(),
      static_cast<Y*>(dLdTeacher->specialBuffer()), dLdTeacher->specialShapeInfo(), maps, totalElements, allDenseC);
  adCheck(stream, "attention_distillation_loss_grad: adGradKernel failed");

  const LongType ungrouped = maps.batch * (maps.tHeads - maps.sHeads * maps.ratio) * maps.queries * maps.columns;
  if (ungrouped > 0) {
    const dim3 zeroDims = getAttentionDistillationGradDims(ungrouped);
    adZeroUngroupedKernel<Y><<<zeroDims.x, zeroDims.y, zeroDims.z, *stream>>>(
        static_cast<Y*>(dLdTeacher->specialBuffer()), dLdTeacher->specialShapeInfo(), maps);
    adCheck(stream, "attention_distillation_loss_grad: adZeroUngroupedKernel failed");
  }
}

void attentionDistillationLoss(NDArray* studentAttn, NDArray* teacherAttn, NDArray* output,
                               LaunchContext* context) {
  const AdMaps maps = adMaps(studentAttn, teacherAttn, "attentionDistillationLoss");
  const LongType rows = maps.batch * maps.sHeads * maps.queries;
  const double totalElements = static_cast<double>(rows) * static_cast<double>(maps.columns);
  const DataType accumulator =
      kernelspec::doubleOrFloat32Accumulator({studentAttn->dataType(), teacherAttn->dataType()});
  const size_t accSize = DataTypeUtils::sizeOfElement(accumulator);

  NDArray::prepareSpecialUse({output}, {studentAttn, teacherAttn});
  {
    PointersManager manager(context, "attentionDistillationLoss");
    void* rowLoss = nullptr;
    if (rows > 0) {
      rowLoss = manager.allocateDevMem(static_cast<size_t>(rows) * accSize);
      BUILD_DOUBLE_SELECTOR(studentAttn->dataType(), teacherAttn->dataType(), adLaunchRows,
                            (context, studentAttn, teacherAttn, rowLoss, maps), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    }
    // Always written: an empty map produces the CPU's NaN loss.
    BUILD_DOUBLE_SELECTOR(accumulator, output->dataType(), adLaunchLoss, (context, rowLoss, output, rows, totalElements),
                          SD_NATIVE_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
  NDArray::registerSpecialUse({output}, {studentAttn, teacherAttn});
}

void attentionDistillationLossBp(NDArray* studentAttn, NDArray* teacherAttn, NDArray* dLdStudent,
                                 NDArray* dLdTeacher, LaunchContext* context) {
  const AdMaps maps = adMaps(studentAttn, teacherAttn, "attentionDistillationLossBp");
  if (dLdStudent->lengthOf() != studentAttn->lengthOf() || dLdTeacher->lengthOf() != teacherAttn->lengthOf())
    throw std::runtime_error("attentionDistillationLossBp: gradient outputs must match the attention maps");
  if (teacherAttn->lengthOf() == 0) return;
  const double totalElements = static_cast<double>(maps.batch) * static_cast<double>(maps.sHeads) *
                               static_cast<double>(maps.queries) * static_cast<double>(maps.columns);

  // The kernels store the student gradient as the student dtype and the teacher gradient as the teacher dtype
  // (the shape function's output dtypes). A caller-provided output of another float dtype is filled through a
  // device-side cast.
  NDArray* dStudentTmp = dLdStudent->dataType() != studentAttn->dataType()
                             ? new NDArray(dLdStudent->shapeInfo(), studentAttn->dataType(), false, context, false)
                             : nullptr;
  NDArray* dTeacherTmp = dLdTeacher->dataType() != teacherAttn->dataType()
                             ? new NDArray(dLdTeacher->shapeInfo(), teacherAttn->dataType(), false, context, false)
                             : nullptr;
  NDArray* dStudentOut = dStudentTmp != nullptr ? dStudentTmp : dLdStudent;
  NDArray* dTeacherOut = dTeacherTmp != nullptr ? dTeacherTmp : dLdTeacher;

  NDArray::prepareSpecialUse({dStudentOut, dTeacherOut}, {studentAttn, teacherAttn});
  BUILD_DOUBLE_SELECTOR(studentAttn->dataType(), teacherAttn->dataType(), adLaunchGrad,
                        (context, studentAttn, teacherAttn, dStudentOut, dTeacherOut, maps, totalElements),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({dStudentOut, dTeacherOut}, {studentAttn, teacherAttn});

  if (dStudentTmp != nullptr) {
    dLdStudent->assign(dStudentTmp);
    MmulHelper::deleteTemporary(dStudentTmp);
  }
  if (dTeacherTmp != nullptr) {
    dLdTeacher->assign(dTeacherTmp);
    MmulHelper::deleteTemporary(dTeacherTmp);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
