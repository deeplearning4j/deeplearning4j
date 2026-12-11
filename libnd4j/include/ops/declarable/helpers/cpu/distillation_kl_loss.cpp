/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_distillation_kl_loss)
#include <ops/declarable/helpers/distillation_kl_loss.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/DistillationKlTemplates.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <system/openmp_pragmas.h>
#include <system/type_boilerplate.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <system/Environment.h>
#include <type_traits>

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

inline bool distKlDenseC_(NDArray* arr) {
  return arr != nullptr && shape::strideDescendingCAscendingF(arr->shapeInfo()) &&
         (arr->rankOf() <= 1 || arr->ordering() == 'c');
}

// Offset of a logical C-order linear index inside an arbitrary (F-order or strided) view,
// matching CUDA's kdOffset (helpers/cuda/distillation_kl_loss.cu).
inline sd::LongType distKlLogicalOffset_(const sd::LongType* info, sd::LongType linearIndex) {
  const int rank = shape::rank(info);
  sd::LongType coords[SD_MAX_RANK];
  sd::LongType offset = 0;
  INDEX2COORDS(linearIndex, rank, shape::shapeOf(info), coords);
  COORDS2INDEX(rank, shape::stride(info), coords, offset);
  return offset;
}

template <typename T>
inline T distKlReadLogit_(const T* buf, const sd::LongType* info, sd::LongType linearIndex) {
  return buf[distKlLogicalOffset_(info, linearIndex)];
}

template <typename AccT>
inline void distKlWriteElem_(NDArray* arr, bool denseC, DataType dt, void* buf, sd::LongType idx, AccT val) {
  const sd::LongType phys = denseC ? idx : distKlLogicalOffset_(arr->shapeInfo(), idx);
  if (dt == DataType::FLOAT32) {
    static_cast<float*>(buf)[phys] = static_cast<float>(val);
    return;
  }
  if (dt == DataType::DOUBLE) {
    static_cast<double*>(buf)[phys] = static_cast<double>(val);
    return;
  }
  if (dt == DataType::HALF) {
    static_cast<float16*>(buf)[phys] = static_cast<float16>(val);
    return;
  }
  if (dt == DataType::BFLOAT16) {
    static_cast<bfloat16*>(buf)[phys] = static_cast<bfloat16>(val);
    return;
  }
  arr->p(idx, val);
}

inline sd::LongType distKlReadLabel_(NDArray* labels, bool denseC, DataType dt, const void* buf, sd::LongType b,
                                     sd::LongType classes) {
  const sd::LongType phys = denseC ? b : distKlLogicalOffset_(labels->shapeInfo(), b);
  double v = -1.0;
  switch (dt) {
    case DataType::INT64: return static_cast<const sd::LongType*>(buf)[phys];
    case DataType::INT32: return static_cast<sd::LongType>(static_cast<const int32_t*>(buf)[phys]);
    case DataType::INT16: return static_cast<sd::LongType>(static_cast<const int16_t*>(buf)[phys]);
    case DataType::INT8: return static_cast<sd::LongType>(static_cast<const int8_t*>(buf)[phys]);
    case DataType::UINT64: return static_cast<sd::LongType>(static_cast<const uint64_t*>(buf)[phys]);
    case DataType::UINT32: return static_cast<sd::LongType>(static_cast<const uint32_t*>(buf)[phys]);
    case DataType::UINT16: return static_cast<sd::LongType>(static_cast<const uint16_t*>(buf)[phys]);
    case DataType::UINT8: return static_cast<sd::LongType>(static_cast<const uint8_t*>(buf)[phys]);
    case DataType::FLOAT32: v = static_cast<double>(static_cast<const float*>(buf)[phys]); break;
    case DataType::DOUBLE: v = static_cast<const double*>(buf)[phys]; break;
    case DataType::HALF: v = static_cast<double>(static_cast<const float16*>(buf)[phys]); break;
    case DataType::BFLOAT16: v = static_cast<double>(static_cast<const bfloat16*>(buf)[phys]); break;
    default: return labels->e<sd::LongType>(b);
  }
  return (v > -1.0 && v < static_cast<double>(classes)) ? static_cast<sd::LongType>(v) : -1;
}

template <typename Fn>
void distKlRunRows_(sd::LongType batch, sd::LongType classes, Fn&& fn) {
  if (batch <= 0) return;
  const sd::LongType totalElems = batch * classes;
  if (batch <= 1 || totalElems <= 1024) {
    fn(0, batch);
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
  if (totalElems <= 32768) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {batch, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 1024)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, batch, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {batch, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, batch, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, batch, 1, std::min<sd::LongType>(batch, physMax));
}

}  // namespace

// Every step is kernelspec/DistillationKlTemplates.h's, in the DOUBLE_OR_FLOAT32 accumulator over the
// student and teacher storage (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator the CUDA helper
// and the delegated composition use too; this file keeps the row loops. Every sum and maximum folds
// through the order the row DECLARES (ReduceBlock.h: distillationRowBlock over each row's classes,
// distillationLossBlock over the rows, both through RowBlockFold.h) -- the order kdRowStatsKernel and
// kdLossKernel run on the device and every compiled lane reproduces (nativeNormOrder /
// nativeNormRowsOrder, NormStageTemplates.h) -- so this host reference, the device kernels and the
// compiled lanes agree bit for bit, and none depends on how the rows are chunked across threads.
template <typename X, typename Y>
using DistillationAccT = kernelspec::DoubleOrFloat32AccT<X, Y>;

// One row's distribution at `temperature`: the max of the tempered logits and the log partition.
template <typename AccT>
struct RowDistribution {
    AccT max;
    AccT logPartition;
};

// The two block trees every fold below runs through, resolved once per call: the row kernel's
// (kdRowStatsKernel: distillationRowBlock over the classes) and the loss kernel's
// (kdLossKernel: distillationLossBlock over the rows). Native CUDA, every compiled lane
// (nativeNormOrder / nativeNormRowsOrder) and this file fold exactly these trees.
struct DistillationBlocks {
    kernelspec::ReduceBlock classes;
    kernelspec::ReduceBlock rows;
};

static DistillationBlocks distillationBlocksOf(sd::LongType rows, sd::LongType classes) {
    DistillationBlocks blocks;
    blocks.classes = kernelspec::resolveReduceBlock(kernelspec::distillationRowBlock(), classes);
    blocks.rows = kernelspec::resolveReduceBlock(kernelspec::distillationLossBlock(), rows);
    if (blocks.classes.lanes == 0 || blocks.rows.lanes == 0)
        throw std::runtime_error("distillation_kl_loss: the declared block trees do not cover the logits");
    return blocks;
}

// A sum of `value(i)` for i in [0, len) through `block`'s tree: lane l accumulates i = l, l + lanes, ...
// and the lanes merge by the warp trees (RowBlockFold.h), as kdRowStatsKernel's blockAllReduceSum does.
template <typename AccT, typename Value>
static AccT blockSum(sd::LongType len, const kernelspec::ReduceBlock& block, const Value& value) {
    return rowBlockFold<AccT>(len, block, value);
}

template <typename AccT>
static RowDistribution<AccT> distributionOf(const kernelspec::ScalarDistillationLane<AccT>& lane, const AccT* logits,
                                            sd::LongType len, AccT temperature,
                                            const kernelspec::ReduceBlock& block) {
    const auto tempered = [&](sd::LongType i) {
        return kernelspec::distillationTemperedLogit(lane, logits[i], temperature);
    };
    // blockAllReduceMax: each lane keeps its running max (a NaN never replaces it), the lanes merge by sd_max.
    const AccT rowMax = rowBlockFold<AccT>(
        len, block, kernelspec::softmaxMaskedScore(lane), tempered,
        [&](AccT running, AccT candidate) { return kernelspec::softmaxRowMax(lane, candidate, running); },
        [&](AccT a, AccT b) { return kernelspec::softmaxRowMax(lane, a, b); });
    const AccT partition = blockSum<AccT>(
        len, block, [&](sd::LongType i) { return kernelspec::distillationPartitionTerm(lane, tempered(i), rowMax); });
    return {rowMax, kernelspec::distillationLogPartition(lane, partition)};
}

template <typename AccT>
static AccT logProbabilityOf(const kernelspec::ScalarDistillationLane<AccT>& lane, AccT logit,
                             const RowDistribution<AccT>& distribution, AccT temperature) {
    return kernelspec::distillationLogProbability(lane, kernelspec::distillationTemperedLogit(lane, logit, temperature),
                                                  distribution.max, distribution.logPartition);
}

template <typename AccT>
static AccT probabilityOf(const kernelspec::ScalarDistillationLane<AccT>& lane, AccT logit,
                          const RowDistribution<AccT>& distribution, AccT temperature) {
    return kernelspec::distillationProbability(lane, kernelspec::distillationTemperedLogit(lane, logit, temperature),
                                               distribution.max, distribution.logPartition);
}

// rows / classes from the rank-2 [batch, classes] or rank-3 [batch, seq, classes] student logits; a
// rank-3 input's two leading dims are one flat batch. Validated before any parallel region (a throw
// from a worker terminates).
static void distillationRowsClasses(NDArray* studentLogits, const char* opName, sd::LongType& batch,
                                    sd::LongType& classes) {
    const int rank = studentLogits->rankOf();
    if (rank < 2 || rank > 3) {
        throw std::runtime_error(std::string(opName) + ": input rank must be 2 or 3, got " + std::to_string(rank));
    }
    batch = rank == 3 ? studentLogits->sizeAt(0) * studentLogits->sizeAt(1) : studentLogits->sizeAt(0);
    classes = studentLogits->sizeAt(rank - 1);
    if (classes <= 0) throw std::runtime_error(std::string(opName) + ": class dimension must be > 0");
}

// Element (b, c) is the logical C-order linear index b * classes + c (e<>() reads any view).
template <typename X, typename Y>
static void distillationKLLossImpl(NDArray* studentLogits, NDArray* teacherLogits, NDArray* hardLabels,
                                   NDArray* output, double temperatureArg, double alpha, sd::LongType batch,
                                   sd::LongType classes) {
    using AccT = DistillationAccT<X, Y>;
    const kernelspec::ScalarDistillationLane<AccT> lane{};
    const AccT temperature = static_cast<AccT>(temperatureArg);
    const AccT unit = static_cast<AccT>(1);
    const bool ce = alpha < 1.0 && hardLabels != nullptr;
    const DistillationBlocks blocks = distillationBlocksOf(batch, classes);

    // Each row's KL and cross-entropy terms (kdRowStatsKernel's rowStats[kDistillationRowKl / kDistillationRowCe]):
    // the class folds run through the declared per-row tree, whichever thread owns the row, so the per-row terms
    // never depend on how the rows are chunked across threads.
    std::vector<AccT> rowKl(static_cast<size_t>(batch), static_cast<AccT>(0));
    std::vector<AccT> rowCe(static_cast<size_t>(batch), static_cast<AccT>(0));
    const bool sDense = distKlDenseC_(studentLogits);
    const bool tDense = distKlDenseC_(teacherLogits);
    const X* sBuf = studentLogits->bufferAsT<X>();
    const Y* tBuf = teacherLogits->bufferAsT<Y>();
    const sd::LongType* sShape = studentLogits->shapeInfo();
    const sd::LongType* tShape = teacherLogits->shapeInfo();
    const bool hDense = ce && distKlDenseC_(hardLabels);
    const DataType hType = ce ? hardLabels->dataType() : DataType::INT64;
    const void* hBuf = ce ? hardLabels->buffer() : nullptr;

    distKlRunRows_(batch, classes, [&](sd::LongType start, sd::LongType stop) {
      std::vector<AccT> sLogits(classes), tLogits(classes);
      for (sd::LongType b = start; b < stop; b++) {
        const sd::LongType offset = b * classes;
        if (sDense) {
          const X* sRow = sBuf + offset;
          for (sd::LongType c = 0; c < classes; c++) sLogits[c] = static_cast<AccT>(sRow[c]);
        } else {
          for (sd::LongType c = 0; c < classes; c++)
            sLogits[c] = static_cast<AccT>(distKlReadLogit_(sBuf, sShape, offset + c));
        }
        if (tDense) {
          const Y* tRow = tBuf + offset;
          for (sd::LongType c = 0; c < classes; c++) tLogits[c] = static_cast<AccT>(tRow[c]);
        } else {
          for (sd::LongType c = 0; c < classes; c++)
            tLogits[c] = static_cast<AccT>(distKlReadLogit_(tBuf, tShape, offset + c));
        }

        const RowDistribution<AccT> student =
            distributionOf(lane, sLogits.data(), classes, temperature, blocks.classes);
        const RowDistribution<AccT> teacher =
            distributionOf(lane, tLogits.data(), classes, temperature, blocks.classes);
        rowKl[b] = blockSum<AccT>(classes, blocks.classes, [&](sd::LongType c) {
          return kernelspec::distillationKlTerm(lane, probabilityOf(lane, tLogits[c], teacher, temperature),
                                                logProbabilityOf(lane, tLogits[c], teacher, temperature),
                                                logProbabilityOf(lane, sLogits[c], student, temperature));
        });

        if (ce) {
          const RowDistribution<AccT> hard = distributionOf(lane, sLogits.data(), classes, unit, blocks.classes);
          const sd::LongType label = distKlReadLabel_(hardLabels, hDense, hType, hBuf, b, classes);
          const bool valid = label >= 0 && label < classes;
          rowCe[b] = kernelspec::distillationCrossEntropyTerm(
              lane, valid, valid ? logProbabilityOf(lane, sLogits[label], hard, unit) : static_cast<AccT>(0));
        }
      }
    });

    // The rows fold: kdLossKernel's one block -- thread t accumulates rows t, t + lanes, ... and the warp trees merge
    // them (distillationLossBlock), for the KL terms and the cross-entropy terms alike.
    const AccT klLoss = blockSum<AccT>(batch, blocks.rows, [&](sd::LongType b) { return rowKl[b]; });
    const AccT ceLoss = blockSum<AccT>(batch, blocks.rows, [&](sd::LongType b) { return rowCe[b]; });

    output->p(0, kernelspec::distillationLoss(lane, klLoss, ceLoss, static_cast<double>(batch), alpha, temperatureArg));
}

template <typename X, typename Y>
static void distillationKLLossBpImpl(NDArray* studentLogits, NDArray* teacherLogits, NDArray* hardLabels,
                                     NDArray* dLdStudent, NDArray* dLdTeacher, double temperatureArg, double alpha,
                                     sd::LongType batch, sd::LongType classes) {
    using AccT = DistillationAccT<X, Y>;
    const kernelspec::ScalarDistillationLane<AccT> lane{};
    const AccT temperature = static_cast<AccT>(temperatureArg);
    const AccT unit = static_cast<AccT>(1);
    const bool ce = alpha < 1.0 && hardLabels != nullptr;
    const double rows = static_cast<double>(batch);
    const DistillationBlocks blocks = distillationBlocksOf(batch, classes);

    const bool sDense = distKlDenseC_(studentLogits);
    const bool tDense = distKlDenseC_(teacherLogits);
    const X* sBuf = studentLogits->bufferAsT<X>();
    const Y* tBuf = teacherLogits->bufferAsT<Y>();
    const sd::LongType* sShape = studentLogits->shapeInfo();
    const sd::LongType* tShape = teacherLogits->shapeInfo();
    const bool hDense = ce && distKlDenseC_(hardLabels);
    const DataType hType = ce ? hardLabels->dataType() : DataType::INT64;
    const void* hBuf = ce ? hardLabels->buffer() : nullptr;

    const bool dsDense = distKlDenseC_(dLdStudent);
    const bool dtDense = distKlDenseC_(dLdTeacher);
    const DataType dsType = dLdStudent->dataType();
    const DataType dtType = dLdTeacher->dataType();
    void* dsBuf = dLdStudent->buffer();
    void* dtBuf = dLdTeacher->buffer();

    distKlRunRows_(batch, classes, [&](sd::LongType start, sd::LongType stop) {
      std::vector<AccT> sLogits(classes), tLogits(classes);
      std::vector<AccT> sLogSm(classes), tLogSm(classes), sSm(classes), tSm(classes);
      for (sd::LongType b = start; b < stop; b++) {
        const sd::LongType offset = b * classes;
        if (sDense) {
          const X* sRow = sBuf + offset;
          for (sd::LongType c = 0; c < classes; c++) sLogits[c] = static_cast<AccT>(sRow[c]);
        } else {
          for (sd::LongType c = 0; c < classes; c++)
            sLogits[c] = static_cast<AccT>(distKlReadLogit_(sBuf, sShape, offset + c));
        }
        if (tDense) {
          const Y* tRow = tBuf + offset;
          for (sd::LongType c = 0; c < classes; c++) tLogits[c] = static_cast<AccT>(tRow[c]);
        } else {
          for (sd::LongType c = 0; c < classes; c++)
            tLogits[c] = static_cast<AccT>(distKlReadLogit_(tBuf, tShape, offset + c));
        }

        const RowDistribution<AccT> student =
            distributionOf(lane, sLogits.data(), classes, temperature, blocks.classes);
        const RowDistribution<AccT> teacher =
            distributionOf(lane, tLogits.data(), classes, temperature, blocks.classes);
        for (sd::LongType c = 0; c < classes; c++) {
          sLogSm[c] = logProbabilityOf(lane, sLogits[c], student, temperature);
          tLogSm[c] = logProbabilityOf(lane, tLogits[c], teacher, temperature);
          sSm[c] = probabilityOf(lane, sLogits[c], student, temperature);
          tSm[c] = probabilityOf(lane, tLogits[c], teacher, temperature);
        }
        // The row's KL (kdRowStatsKernel's rowStats[kDistillationRowKl], the gradient's teacher term) folds the
        // classes through the declared per-row tree.
        const AccT rowKl = blockSum<AccT>(classes, blocks.classes, [&](sd::LongType c) {
          return kernelspec::distillationKlTerm(lane, tSm[c], tLogSm[c], sLogSm[c]);
        });

        sd::LongType hardLabel = -1;
        RowDistribution<AccT> hard{static_cast<AccT>(0), static_cast<AccT>(0)};
        if (ce) {
          hard = distributionOf(lane, sLogits.data(), classes, unit, blocks.classes);
          hardLabel = distKlReadLabel_(hardLabels, hDense, hType, hBuf, b, classes);
        }
        const bool valid = ce && hardLabel >= 0 && hardLabel < classes;

        for (sd::LongType c = 0; c < classes; c++) {
          const AccT ps = sSm[c];
          const AccT pt = tSm[c];
          const AccT hardProbability = valid ? probabilityOf(lane, sLogits[c], hard, unit) : static_cast<AccT>(0);
          const AccT ceGrad =
              kernelspec::distillationCrossEntropyGradient(lane, valid, hardProbability, c == hardLabel, alpha);
          const AccT sGrad =
              kernelspec::distillationStudentGradient(lane, ps, pt, ceGrad, alpha, temperatureArg, rows);
          const AccT tGrad = kernelspec::distillationTeacherGradient(lane, pt, tLogSm[c], sLogSm[c], rowKl, alpha,
                                                                     temperatureArg, rows);
          distKlWriteElem_(dLdStudent, dsDense, dsType, dsBuf, offset + c, sGrad);
          distKlWriteElem_(dLdTeacher, dtDense, dtType, dtBuf, offset + c, tGrad);
        }
      }
    });
}

void distillationKLLoss(NDArray* studentLogits, NDArray* teacherLogits,
                         NDArray* hardLabels, NDArray* output,
                         double temperature, double alpha,
                         LaunchContext* context) {
    sd::LongType batch, classes;
    distillationRowsClasses(studentLogits, "distillationKLLoss", batch, classes);
    BUILD_DOUBLE_SELECTOR(studentLogits->dataType(), teacherLogits->dataType(), distillationKLLossImpl,
                          (studentLogits, teacherLogits, hardLabels, output, temperature, alpha, batch, classes),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

void distillationKLLossBp(NDArray* studentLogits, NDArray* teacherLogits,
                            NDArray* hardLabels,
                            NDArray* dLdStudent, NDArray* dLdTeacher,
                            double temperature, double alpha,
                            LaunchContext* context) {
    sd::LongType batch, classes;
    distillationRowsClasses(studentLogits, "distillationKLLossBp", batch, classes);
    BUILD_DOUBLE_SELECTOR(studentLogits->dataType(), teacherLogits->dataType(), distillationKLLossBpImpl,
                          (studentLogits, teacherLogits, hardLabels, dLdStudent, dLdTeacher, temperature, alpha,
                           batch, classes),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
