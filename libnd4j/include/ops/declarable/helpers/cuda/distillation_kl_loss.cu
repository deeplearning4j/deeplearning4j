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
#if NOT_EXCLUDED(OP_distillation_kl_loss)
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/DistillationKlTemplates.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/distillation_kl_loss.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// Contract (shared with the CPU helper cpu/distillation_kl_loss.cpp, the semantic reference, and the
// Vulkan lowering): logits are rank 2 [N, V] or rank 3 [B, S, V] flattened to rows = N (or B*S) and
// classes = V. Element (row, c) of every operand is its logical C-order linear index row*V + c, so
// arbitrary views are read through their own shape/strides. The loss, the gradients and the per-row
// statistics are kernelspec/DistillationKlTemplates.h's (rows == 0 gives a NaN loss and writes no
// gradient). Labels hold class indices, read at the row's linear index; a label is valid when
// 0 <= trunc(label) < V. The accumulator is the DOUBLE_OR_FLOAT32 policy over the student and teacher
// storage (kernelspec/AccumulatorPolicyTypes.h), the same one the CPU helper and the delegated
// composition use. Every step is kernelspec/DistillationKlTemplates.h's, through
// ScalarDistillationLane<AccT>; the kernels keep the row tiling, the block reductions and the
// loads/stores. The per-row statistics are laid out as kernelspec::DistillationRowStat.
static constexpr int KD_STATS = kernelspec::kDistillationRowStats;

template <typename X, typename Y>
using KdAccT = kernelspec::DoubleOrFloat32AccT<X, Y>;

// Offset of a logical C-order linear index inside an arbitrary (possibly strided/offset) view.
SD_DEVICE SD_INLINE LongType kdOffset(const LongType* info, LongType linearIndex) {
  const int rank = shape::rank(info);
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(linearIndex, rank, shape::shapeOf(info), coords);
  COORDS2INDEX(rank, shape::stride(info), coords, offset);
  return offset;
}

// Decodes each row's hard label once: truncation toward zero (the CPU e<LongType>() read), valid only
// in [0, classes); anything else (including NaN) becomes -1 and contributes no CE term.
template <typename L>
SD_KERNEL void kdLabelKernel(const L* labels, const LongType* labelsInfo, LongType* rowLabel, LongType rows,
                             LongType classes) {
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += step) {
    const double v = static_cast<double>(labels[kdOffset(labelsInfo, row)]);
    rowLabel[row] = (v > -1.0 && v < static_cast<double>(classes)) ? static_cast<LongType>(v) : -1;
  }
}

// One block per row (grid-striding over rows). Every reduction is a block all-reduce, which ends in a
// barrier, so the shared scratch is safe to reuse across reductions and rows. `ce` is a kernel-uniform
// argument, so every barrier is reached by the whole block.
template <typename X, typename Y>
SD_KERNEL __launch_bounds__(1024) void kdRowStatsKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                                const LongType* teacherInfo, const LongType* rowLabel,
                                KdAccT<X, Y>* stats, LongType rows, LongType classes,
                                double temperature, bool ce) {
  using AccT = KdAccT<X, Y>;
  extern __shared__ double kdShared[];
  AccT* scratch = reinterpret_cast<AccT*>(kdShared);
  const kernelspec::ScalarDistillationLane<AccT> lane{};
  const AccT temp = static_cast<AccT>(temperature);
  // The T = 1 distribution's tempered logit is the logit itself (x / 1 == x).
  auto tempered = [&](AccT x) { return kernelspec::distillationTemperedLogit(lane, x, temp); };

  for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
    const LongType base = row * classes;

    AccT sMax = kernelspec::softmaxMaskedScore(lane), tMax = sMax, s1Max = sMax;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, base + c)]);
      const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]);
      sMax = kernelspec::softmaxRowMax(lane, tempered(sv), sMax);
      tMax = kernelspec::softmaxRowMax(lane, tempered(tv), tMax);
      if (ce) s1Max = kernelspec::softmaxRowMax(lane, sv, s1Max);
    }
    sMax = sd::device::blockAllReduceMax(sMax, scratch);
    tMax = sd::device::blockAllReduceMax(tMax, scratch);
    if (ce) s1Max = sd::device::blockAllReduceMax(s1Max, scratch);

    AccT sSum = 0, tSum = 0, s1Sum = 0;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, base + c)]);
      const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]);
      sSum += kernelspec::distillationPartitionTerm(lane, tempered(sv), sMax);
      tSum += kernelspec::distillationPartitionTerm(lane, tempered(tv), tMax);
      if (ce) s1Sum += kernelspec::distillationPartitionTerm(lane, sv, s1Max);
    }
    const AccT sLse = kernelspec::distillationLogPartition(lane, sd::device::blockAllReduceSum(sSum, scratch));
    const AccT tLse = kernelspec::distillationLogPartition(lane, sd::device::blockAllReduceSum(tSum, scratch));
    AccT s1Lse = 0;
    if (ce) s1Lse = kernelspec::distillationLogPartition(lane, sd::device::blockAllReduceSum(s1Sum, scratch));

    AccT klPart = 0;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT lps = kernelspec::distillationLogProbability(
          lane, tempered(static_cast<AccT>(student[kdOffset(studentInfo, base + c)])), sMax, sLse);
      const AccT tz = tempered(static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]));
      const AccT lpt = kernelspec::distillationLogProbability(lane, tz, tMax, tLse);
      klPart += kernelspec::distillationKlTerm(lane, kernelspec::distillationProbability(lane, tz, tMax, tLse), lpt,
                                               lps);
    }
    const AccT kl = sd::device::blockAllReduceSum(klPart, scratch);

    if (threadIdx.x == 0) {
      AccT ceRow = 0;
      if (ce) {
        const LongType label = rowLabel[row];
        const bool valid = label >= 0;
        const AccT labelLogProbability =
            valid ? kernelspec::distillationLogProbability(
                        lane, static_cast<AccT>(student[kdOffset(studentInfo, base + label)]), s1Max, s1Lse)
                  : static_cast<AccT>(0);
        ceRow = kernelspec::distillationCrossEntropyTerm(lane, valid, labelLogProbability);
      }
      AccT* rowStats = stats + row * KD_STATS;
      rowStats[kernelspec::kDistillationStudentMax] = sMax;
      rowStats[kernelspec::kDistillationStudentLse] = sLse;
      rowStats[kernelspec::kDistillationTeacherMax] = tMax;
      rowStats[kernelspec::kDistillationTeacherLse] = tLse;
      rowStats[kernelspec::kDistillationRowKl] = kl;
      rowStats[kernelspec::kDistillationHardMax] = s1Max;
      rowStats[kernelspec::kDistillationHardLse] = s1Lse;
      rowStats[kernelspec::kDistillationRowCe] = ceRow;
    }
  }
}

// Single block folds the per-row KL/CE terms into the scalar loss. rows == 0 yields 0/0 = NaN, the
// CPU contract.
template <typename AccT, typename Z>
SD_KERNEL void kdLossKernel(const AccT* stats, Z* output, LongType rows, double temperature, double alpha) {
  extern __shared__ double kdShared[];
  AccT* scratch = reinterpret_cast<AccT*>(kdShared);
  AccT klPart = 0, cePart = 0;
  for (LongType r = threadIdx.x; r < rows; r += blockDim.x) {
    klPart += stats[r * KD_STATS + kernelspec::kDistillationRowKl];
    cePart += stats[r * KD_STATS + kernelspec::kDistillationRowCe];
  }
  const AccT kl = sd::device::blockAllReduceSum(klPart, scratch);
  const AccT ceTotal = sd::device::blockAllReduceSum(cePart, scratch);
  if (threadIdx.x == 0) {
    const kernelspec::ScalarDistillationLane<AccT> lane{};
    output[0] = static_cast<Z>(
        kernelspec::distillationLoss(lane, kl, ceTotal, static_cast<double>(rows), alpha, temperature));
  }
}

// Elementwise student and teacher gradients from the per-row statistics.
template <typename X, typename Y>
SD_KERNEL void kdGradKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                            const LongType* teacherInfo, const LongType* rowLabel,
                            const KdAccT<X, Y>* stats, X* dLdStudent, const LongType* dStudentInfo,
                            Y* dLdTeacher, const LongType* dTeacherInfo, LongType rows, LongType classes,
                            double temperature, double alpha, bool ce) {
  using AccT = KdAccT<X, Y>;
  const kernelspec::ScalarDistillationLane<AccT> lane{};
  const AccT temp = static_cast<AccT>(temperature);
  const double rowCount = static_cast<double>(rows);
  const LongType length = rows * classes;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += step) {
    const LongType row = i / classes;
    const LongType c = i - row * classes;
    const AccT* rowStats = stats + row * KD_STATS;
    const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, i)]);
    const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, i)]);
    const AccT sz = kernelspec::distillationTemperedLogit(lane, sv, temp);
    const AccT tz = kernelspec::distillationTemperedLogit(lane, tv, temp);
    const AccT sMax = rowStats[kernelspec::kDistillationStudentMax];
    const AccT sLse = rowStats[kernelspec::kDistillationStudentLse];
    const AccT tMax = rowStats[kernelspec::kDistillationTeacherMax];
    const AccT tLse = rowStats[kernelspec::kDistillationTeacherLse];
    const AccT lps = kernelspec::distillationLogProbability(lane, sz, sMax, sLse);
    const AccT lpt = kernelspec::distillationLogProbability(lane, tz, tMax, tLse);
    const AccT ps = kernelspec::distillationProbability(lane, sz, sMax, sLse);
    const AccT pt = kernelspec::distillationProbability(lane, tz, tMax, tLse);

    const LongType label = ce ? rowLabel[row] : -1;
    const bool valid = label >= 0;
    const AccT hardProbability =
        valid ? kernelspec::distillationProbability(lane, sv, rowStats[kernelspec::kDistillationHardMax],
                                                    rowStats[kernelspec::kDistillationHardLse])
              : static_cast<AccT>(0);
    const AccT ceGrad = kernelspec::distillationCrossEntropyGradient(lane, valid, hardProbability, c == label, alpha);
    dLdStudent[kdOffset(dStudentInfo, i)] =
        static_cast<X>(kernelspec::distillationStudentGradient(lane, ps, pt, ceGrad, alpha, temperature, rowCount));
    dLdTeacher[kdOffset(dTeacherInfo, i)] = static_cast<Y>(kernelspec::distillationTeacherGradient(
        lane, pt, lpt, lps, rowStats[kernelspec::kDistillationRowKl], alpha, temperature, rowCount));
  }
}

static void kdCheck(cudaStream_t* stream, const char* what) {
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode(what);
}

template <typename L>
static void kdLaunchLabels(LaunchContext* context, NDArray* labels, LongType* rowLabel, LongType rows,
                           LongType classes) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlGradDims(rows);
  kdLabelKernel<L><<<dims.x, dims.y, dims.z, *stream>>>(static_cast<const L*>(labels->specialBuffer()),
                                                         labels->specialShapeInfo(), rowLabel, rows, classes);
  kdCheck(stream, "distillation_kl_loss: kdLabelKernel failed");
}

template <typename X, typename Y>
static void kdLaunchRowStats(LaunchContext* context, NDArray* student, NDArray* teacher, const LongType* rowLabel,
                             void* stats, LongType rows, LongType classes, double temperature, bool ce) {
  using AccT = KdAccT<X, Y>;
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlRowsDims(rows, classes, static_cast<int>(sizeof(AccT)));
  kdRowStatsKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(), rowLabel,
      static_cast<AccT*>(stats), rows, classes, temperature, ce);
  kdCheck(stream, "distillation_kl_loss: kdRowStatsKernel failed");
}

// AccT is the resolved accumulator (selected over SD_NATIVE_FLOAT_TYPES, the policy's codomain).
template <typename AccT, typename Z>
static void kdLaunchLoss(LaunchContext* context, const void* stats, NDArray* output, LongType rows,
                         double temperature, double alpha) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlLossDims(rows, static_cast<int>(sizeof(AccT)));
  kdLossKernel<AccT, Z><<<dims.x, dims.y, dims.z, *stream>>>(static_cast<const AccT*>(stats),
                                                             static_cast<Z*>(output->specialBuffer()), rows,
                                                             temperature, alpha);
  kdCheck(stream, "distillation_kl_loss: kdLossKernel failed");
}

template <typename X, typename Y>
static void kdLaunchGrad(LaunchContext* context, NDArray* student, NDArray* teacher, const LongType* rowLabel,
                         void* stats, NDArray* dLdStudent, NDArray* dLdTeacher, LongType rows, LongType classes,
                         double temperature, double alpha, bool ce) {
  using AccT = KdAccT<X, Y>;
  kdLaunchRowStats<X, Y>(context, student, teacher, rowLabel, stats, rows, classes, temperature, ce);
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlGradDims(rows * classes);
  kdGradKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(), rowLabel,
      static_cast<const AccT*>(stats), static_cast<X*>(dLdStudent->specialBuffer()), dLdStudent->specialShapeInfo(),
      static_cast<Y*>(dLdTeacher->specialBuffer()), dLdTeacher->specialShapeInfo(), rows, classes, temperature,
      alpha, ce);
  kdCheck(stream, "distillation_kl_loss_grad: kdGradKernel failed");
}

// rows / classes from the rank-2 [N, V] or rank-3 [B, S, V] student logits; mirrors the CPU checks.
static void kdRowsClasses(NDArray* studentLogits, NDArray* teacherLogits, const char* opName, LongType& rows,
                          LongType& classes) {
  const int rank = studentLogits->rankOf();
  if (rank < 2 || rank > 3)
    throw std::runtime_error(std::string(opName) + ": input rank must be 2 or 3, got " + std::to_string(rank));
  rows = rank == 3 ? studentLogits->sizeAt(0) * studentLogits->sizeAt(1) : studentLogits->sizeAt(0);
  classes = studentLogits->sizeAt(rank - 1);
  if (classes <= 0) throw std::runtime_error(std::string(opName) + ": class dimension must be > 0");
  if (teacherLogits->lengthOf() != studentLogits->lengthOf())
    throw std::runtime_error(std::string(opName) + ": teacher logits length " +
                             std::to_string(teacherLogits->lengthOf()) + " != student logits length " +
                             std::to_string(studentLogits->lengthOf()));
}

// Decodes the hard labels into `rowLabel` when the CE term applies; returns nullptr otherwise.
static LongType* kdDecodeLabels(LaunchContext* context, PointersManager& manager, NDArray* hardLabels, bool ce,
                                LongType rows, LongType classes, const char* opName) {
  if (!ce) return nullptr;
  if (hardLabels->lengthOf() < rows)
    throw std::runtime_error(std::string(opName) + ": hard labels hold " + std::to_string(hardLabels->lengthOf()) +
                             " entries but the logits have " + std::to_string(rows) + " rows");
  auto* rowLabel = static_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(rows) * sizeof(LongType)));
  BUILD_SINGLE_SELECTOR(hardLabels->dataType(), kdLaunchLabels, (context, hardLabels, rowLabel, rows, classes),
                        SD_NUMERIC_TYPES);
  return rowLabel;
}

void distillationKLLoss(NDArray* studentLogits, NDArray* teacherLogits, NDArray* hardLabels, NDArray* output,
                        double temperature, double alpha, LaunchContext* context) {
  LongType rows, classes;
  kdRowsClasses(studentLogits, teacherLogits, "distillationKLLoss", rows, classes);
  const DataType accumulator =
      kernelspec::doubleOrFloat32Accumulator({studentLogits->dataType(), teacherLogits->dataType()});
  const size_t accSize = DataTypeUtils::sizeOfElement(accumulator);
  const bool ce = hardLabels != nullptr && alpha < 1.0 && rows > 0;

  NDArray::prepareSpecialUse({output}, {studentLogits, teacherLogits, ce ? hardLabels : nullptr});
  {
    PointersManager manager(context, "distillationKLLoss");
    void* stats = nullptr;
    if (rows > 0) {
      LongType* rowLabel = kdDecodeLabels(context, manager, hardLabels, ce, rows, classes, "distillationKLLoss");
      stats = manager.allocateDevMem(static_cast<size_t>(rows) * KD_STATS * accSize);
      BUILD_DOUBLE_SELECTOR(studentLogits->dataType(), teacherLogits->dataType(), kdLaunchRowStats,
                            (context, studentLogits, teacherLogits, rowLabel, stats, rows, classes, temperature, ce),
                            SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    }
    // Always written: rows == 0 produces the CPU's NaN loss.
    BUILD_DOUBLE_SELECTOR(accumulator, output->dataType(), kdLaunchLoss,
                          (context, stats, output, rows, temperature, alpha), SD_NATIVE_FLOAT_TYPES,
                          SD_FLOAT_TYPES);
  }
  NDArray::registerSpecialUse({output}, {studentLogits, teacherLogits, ce ? hardLabels : nullptr});
}

void distillationKLLossBp(NDArray* studentLogits, NDArray* teacherLogits, NDArray* hardLabels,
                          NDArray* dLdStudent, NDArray* dLdTeacher, double temperature, double alpha,
                          LaunchContext* context) {
  LongType rows, classes;
  kdRowsClasses(studentLogits, teacherLogits, "distillationKLLossBp", rows, classes);
  const LongType length = rows * classes;
  if (dLdStudent->lengthOf() != length || dLdTeacher->lengthOf() != length)
    throw std::runtime_error("distillationKLLossBp: gradient outputs must match the logits length " +
                             std::to_string(length));
  // rows == 0: nothing to write (the CPU contract).
  if (length == 0) return;
  const size_t accSize = DataTypeUtils::sizeOfElement(
      kernelspec::doubleOrFloat32Accumulator({studentLogits->dataType(), teacherLogits->dataType()}));
  const bool ce = hardLabels != nullptr && alpha < 1.0;

  // The kernel stores the student gradient as the student dtype and the teacher gradient as the
  // teacher dtype (the shape function's output dtypes). A caller-provided output of another float
  // dtype is filled through a device-side cast.
  NDArray* dStudentTmp = dLdStudent->dataType() != studentLogits->dataType()
                             ? new NDArray(dLdStudent->shapeInfo(), studentLogits->dataType(), false, context, false)
                             : nullptr;
  NDArray* dTeacherTmp = dLdTeacher->dataType() != teacherLogits->dataType()
                             ? new NDArray(dLdTeacher->shapeInfo(), teacherLogits->dataType(), false, context, false)
                             : nullptr;
  NDArray* dStudentOut = dStudentTmp != nullptr ? dStudentTmp : dLdStudent;
  NDArray* dTeacherOut = dTeacherTmp != nullptr ? dTeacherTmp : dLdTeacher;

  NDArray::prepareSpecialUse({dStudentOut, dTeacherOut}, {studentLogits, teacherLogits, ce ? hardLabels : nullptr});
  {
    PointersManager manager(context, "distillationKLLossBp");
    LongType* rowLabel = kdDecodeLabels(context, manager, hardLabels, ce, rows, classes, "distillationKLLossBp");
    void* stats = manager.allocateDevMem(static_cast<size_t>(rows) * KD_STATS * accSize);
    BUILD_DOUBLE_SELECTOR(studentLogits->dataType(), teacherLogits->dataType(), kdLaunchGrad,
                          (context, studentLogits, teacherLogits, rowLabel, stats, dStudentOut, dTeacherOut, rows,
                           classes, temperature, alpha, ce),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
  NDArray::registerSpecialUse({dStudentOut, dTeacherOut}, {studentLogits, teacherLogits, ce ? hardLabels : nullptr});

  if (dStudentTmp != nullptr) {
    dLdStudent->assign(dStudentTmp);
    delete dStudentTmp;
  }
  if (dTeacherTmp != nullptr) {
    dLdTeacher->assign(dTeacherTmp);
    delete dTeacherTmp;
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
