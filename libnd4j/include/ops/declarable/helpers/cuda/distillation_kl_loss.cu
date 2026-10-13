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
// arbitrary views are read through their own shape/strides. Per row, with T the temperature:
//   lps = log_softmax(s / T), lpt = log_softmax(t / T), ps = exp(lps), pt = exp(lpt)
//   kl  = sum_c pt * (lpt - lps)                                   (KL(teacher || student))
//   ce  = -log_softmax(s)[label] when alpha < 1, labels are present and 0 <= trunc(label) < V; else 0
// loss = alpha*T^2 * sum(kl)/rows + (1 - alpha) * sum(ce)/rows        (rows == 0 gives NaN)
// dS   = (alpha*T*(ps - pt) + [ce](1 - alpha)*(softmax(s)_c - [c == label])) / rows
// dT   = alpha*T * pt * ((lpt - lps) - kl) / rows                      (rows == 0 writes nothing)
// Labels hold class indices in a float tensor (the op admits float inputs only), read at the row's
// linear index. Accumulation is double when the student or teacher is double, float otherwise.

// Per-row statistics: {student max(s/T), student logsumexp, teacher max(t/T), teacher logsumexp,
//                      kl, student max(s), student logsumexp at T = 1, ce}.
static constexpr int KD_STATS = 8;

template <typename X, typename Y>
struct KdAcc {
  using type = typename std::conditional<std::is_same<X, double>::value || std::is_same<Y, double>::value,
                                         double, float>::type;
};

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
SD_KERNEL void kdRowStatsKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                                const LongType* teacherInfo, const LongType* rowLabel,
                                typename KdAcc<X, Y>::type* stats, LongType rows, LongType classes,
                                double temperature, bool ce) {
  using AccT = typename KdAcc<X, Y>::type;
  extern __shared__ double kdShared[];
  AccT* scratch = reinterpret_cast<AccT*>(kdShared);
  const AccT temp = static_cast<AccT>(temperature);
  const AccT lowest = -DataTypeUtils::max<AccT>();

  for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
    const LongType base = row * classes;

    AccT sMax = lowest, tMax = lowest, s1Max = lowest;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, base + c)]);
      const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]);
      sMax = sd::math::sd_max<AccT>(sMax, sv / temp);
      tMax = sd::math::sd_max<AccT>(tMax, tv / temp);
      if (ce) s1Max = sd::math::sd_max<AccT>(s1Max, sv);
    }
    sMax = sd::device::blockAllReduceMax(sMax, scratch);
    tMax = sd::device::blockAllReduceMax(tMax, scratch);
    if (ce) s1Max = sd::device::blockAllReduceMax(s1Max, scratch);

    AccT sSum = 0, tSum = 0, s1Sum = 0;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, base + c)]);
      const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]);
      sSum += sd::math::sd_exp<AccT, AccT>(sv / temp - sMax);
      tSum += sd::math::sd_exp<AccT, AccT>(tv / temp - tMax);
      if (ce) s1Sum += sd::math::sd_exp<AccT, AccT>(sv - s1Max);
    }
    const AccT sLse = sd::math::sd_log<AccT, AccT>(sd::device::blockAllReduceSum(sSum, scratch));
    const AccT tLse = sd::math::sd_log<AccT, AccT>(sd::device::blockAllReduceSum(tSum, scratch));
    AccT s1Lse = 0;
    if (ce) s1Lse = sd::math::sd_log<AccT, AccT>(sd::device::blockAllReduceSum(s1Sum, scratch));

    AccT klPart = 0;
    for (LongType c = threadIdx.x; c < classes; c += blockDim.x) {
      const AccT lps = static_cast<AccT>(student[kdOffset(studentInfo, base + c)]) / temp - sMax - sLse;
      const AccT lpt = static_cast<AccT>(teacher[kdOffset(teacherInfo, base + c)]) / temp - tMax - tLse;
      klPart += sd::math::sd_exp<AccT, AccT>(lpt) * (lpt - lps);
    }
    const AccT kl = sd::device::blockAllReduceSum(klPart, scratch);

    if (threadIdx.x == 0) {
      AccT ceRow = 0;
      if (ce) {
        const LongType label = rowLabel[row];
        if (label >= 0)
          ceRow = -(static_cast<AccT>(student[kdOffset(studentInfo, base + label)]) - s1Max - s1Lse);
      }
      AccT* rowStats = stats + row * KD_STATS;
      rowStats[0] = sMax;
      rowStats[1] = sLse;
      rowStats[2] = tMax;
      rowStats[3] = tLse;
      rowStats[4] = kl;
      rowStats[5] = s1Max;
      rowStats[6] = s1Lse;
      rowStats[7] = ceRow;
    }
  }
}

// Single block folds the per-row KL/CE terms into the scalar loss. rows == 0 yields 0/0 = NaN, the
// CPU contract.
template <typename AccT, typename Z>
SD_KERNEL void kdLossKernel(const AccT* stats, Z* output, LongType rows, double alphaTT, double oneMinusAlpha) {
  extern __shared__ double kdShared[];
  AccT* scratch = reinterpret_cast<AccT*>(kdShared);
  AccT klPart = 0, cePart = 0;
  for (LongType r = threadIdx.x; r < rows; r += blockDim.x) {
    klPart += stats[r * KD_STATS + 4];
    cePart += stats[r * KD_STATS + 7];
  }
  const AccT kl = sd::device::blockAllReduceSum(klPart, scratch);
  const AccT ceTotal = sd::device::blockAllReduceSum(cePart, scratch);
  if (threadIdx.x == 0) {
    const AccT n = static_cast<AccT>(rows);
    const AccT loss = static_cast<AccT>(alphaTT) * (kl / n) + static_cast<AccT>(oneMinusAlpha) * (ceTotal / n);
    output[0] = static_cast<Z>(loss);
  }
}

// Elementwise student and teacher gradients from the per-row statistics.
template <typename X, typename Y>
SD_KERNEL void kdGradKernel(const X* student, const LongType* studentInfo, const Y* teacher,
                            const LongType* teacherInfo, const LongType* rowLabel,
                            const typename KdAcc<X, Y>::type* stats, X* dLdStudent, const LongType* dStudentInfo,
                            Y* dLdTeacher, const LongType* dTeacherInfo, LongType rows, LongType classes,
                            double temperature, double alphaT, double oneMinusAlpha, double scale, bool ce) {
  using AccT = typename KdAcc<X, Y>::type;
  const AccT temp = static_cast<AccT>(temperature);
  const AccT kdScale = static_cast<AccT>(alphaT);
  const AccT ceScale = static_cast<AccT>(oneMinusAlpha);
  const AccT invRows = static_cast<AccT>(scale);
  const LongType length = rows * classes;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += step) {
    const LongType row = i / classes;
    const LongType c = i - row * classes;
    const AccT* rowStats = stats + row * KD_STATS;
    const AccT sv = static_cast<AccT>(student[kdOffset(studentInfo, i)]);
    const AccT tv = static_cast<AccT>(teacher[kdOffset(teacherInfo, i)]);
    const AccT lps = sv / temp - rowStats[0] - rowStats[1];
    const AccT lpt = tv / temp - rowStats[2] - rowStats[3];
    const AccT ps = sd::math::sd_exp<AccT, AccT>(lps);
    const AccT pt = sd::math::sd_exp<AccT, AccT>(lpt);

    AccT gS = kdScale * (ps - pt);
    if (ce) {
      const LongType label = rowLabel[row];
      if (label >= 0) {
        const AccT p1 = sd::math::sd_exp<AccT, AccT>(sv - rowStats[5] - rowStats[6]);
        gS += ceScale * (p1 - (c == label ? static_cast<AccT>(1) : static_cast<AccT>(0)));
      }
    }
    dLdStudent[kdOffset(dStudentInfo, i)] = static_cast<X>(gS * invRows);
    dLdTeacher[kdOffset(dTeacherInfo, i)] = static_cast<Y>(kdScale * pt * ((lpt - lps) - rowStats[4]) * invRows);
  }
}

static void kdCheck(cudaStream_t* stream, const char* what) {
  if (!DebugHelper::inGraphCapture(stream)) DebugHelper::checkGlobalErrorCode(what);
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
  using AccT = typename KdAcc<X, Y>::type;
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlRowsDims(rows, classes, static_cast<int>(sizeof(AccT)));
  kdRowStatsKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(), rowLabel,
      static_cast<AccT*>(stats), rows, classes, temperature, ce);
  kdCheck(stream, "distillation_kl_loss: kdRowStatsKernel failed");
}

template <typename Z>
static void kdLaunchLoss(LaunchContext* context, const void* stats, NDArray* output, LongType rows, double alphaTT,
                         double oneMinusAlpha, bool wide) {
  auto* stream = context->getCudaStream();
  Z* z = static_cast<Z*>(output->specialBuffer());
  if (wide) {
    const dim3 dims = getDistillationKlLossDims(rows, static_cast<int>(sizeof(double)));
    kdLossKernel<double, Z><<<dims.x, dims.y, dims.z, *stream>>>(static_cast<const double*>(stats), z, rows, alphaTT,
                                                                 oneMinusAlpha);
  } else {
    const dim3 dims = getDistillationKlLossDims(rows, static_cast<int>(sizeof(float)));
    kdLossKernel<float, Z><<<dims.x, dims.y, dims.z, *stream>>>(static_cast<const float*>(stats), z, rows, alphaTT,
                                                                oneMinusAlpha);
  }
  kdCheck(stream, "distillation_kl_loss: kdLossKernel failed");
}

template <typename X, typename Y>
static void kdLaunchGrad(LaunchContext* context, NDArray* student, NDArray* teacher, const LongType* rowLabel,
                         void* stats, NDArray* dLdStudent, NDArray* dLdTeacher, LongType rows, LongType classes,
                         double temperature, double alpha, bool ce) {
  using AccT = typename KdAcc<X, Y>::type;
  kdLaunchRowStats<X, Y>(context, student, teacher, rowLabel, stats, rows, classes, temperature, ce);
  auto* stream = context->getCudaStream();
  const dim3 dims = getDistillationKlGradDims(rows * classes);
  kdGradKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(student->specialBuffer()), student->specialShapeInfo(),
      static_cast<const Y*>(teacher->specialBuffer()), teacher->specialShapeInfo(), rowLabel,
      static_cast<const AccT*>(stats), static_cast<X*>(dLdStudent->specialBuffer()), dLdStudent->specialShapeInfo(),
      static_cast<Y*>(dLdTeacher->specialBuffer()), dLdTeacher->specialShapeInfo(), rows, classes, temperature,
      alpha * temperature, 1.0 - alpha, 1.0 / static_cast<double>(rows), ce);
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
  const bool wide = studentLogits->dataType() == DataType::DOUBLE || teacherLogits->dataType() == DataType::DOUBLE;
  const size_t accSize = wide ? sizeof(double) : sizeof(float);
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
    BUILD_SINGLE_SELECTOR(output->dataType(), kdLaunchLoss,
                          (context, stats, output, rows, alpha * temperature * temperature, 1.0 - alpha, wide),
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
  const bool wide = studentLogits->dataType() == DataType::DOUBLE || teacherLogits->dataType() == DataType::DOUBLE;
  const size_t accSize = wide ? sizeof(double) : sizeof(float);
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
