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
#if NOT_EXCLUDED(OP_attention_distillation_loss)
#include <ops/declarable/helpers/attention_distillation_loss.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <system/openmp_pragmas.h>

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
void runAttnDistillRows_(sd::LongType rows, sd::LongType rowWork, Fn&& fn) {
  if (rows <= 0) return;
  if (rows == 1 || rows * rowWork <= 4096) {
    fn(0, rows);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType minRowChunk = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, rowWork));
  const sd::LongType byChunk = std::max<sd::LongType>(1, (rows + minRowChunk - 1) / minRowChunk);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, rows);
    return;
  }
  struct Ctx {
    sd::LongType rows;
    int workers;
    Fn* fn;
  };
  Ctx ctx{rows, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->rows) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->rows) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

// Contract (shared with cuda/attention_distillation_loss.cu): the student map is [batch, sHeads, rows, cols] and
// the teacher map [batch, tHeads, rows, cols] with tHeads >= sHeads. Student head h belongs to the group of
// ratio = tHeads / sHeads teacher heads [h * ratio, h * ratio + ratio); teacher heads past the last group
// belong to none. Equal head counts are the ratio-1 case of the same computation.
static void checkAttentionMaps(NDArray* studentAttn, NDArray* teacherAttn, const char* opName) {
    if (studentAttn->rankOf() != 4 || teacherAttn->rankOf() != 4)
        throw std::runtime_error(std::string(opName) + ": attention maps must be rank 4 [batch, heads, rows, cols], got ranks " +
                                 std::to_string(studentAttn->rankOf()) + " and " + std::to_string(teacherAttn->rankOf()));
    if (studentAttn->sizeAt(0) != teacherAttn->sizeAt(0) || studentAttn->sizeAt(2) != teacherAttn->sizeAt(2) ||
        studentAttn->sizeAt(3) != teacherAttn->sizeAt(3))
        throw std::runtime_error(std::string(opName) + ": student and teacher maps must agree in batch, rows and columns");
    if (studentAttn->sizeAt(1) <= 0 || teacherAttn->sizeAt(1) < studentAttn->sizeAt(1))
        throw std::runtime_error(std::string(opName) + ": the teacher needs at least as many heads as the student, and the student at least one");
}

// Each student head against the mean of the `ratio` teacher heads that belong to it. The maps are read in
// their own storages X (student) and Y (teacher); the means, the squared differences and their sum run in the
// DOUBLE_OR_FLOAT32 accumulator over both (kernelspec/AccumulatorPolicyTypes.h), and only the final division
// by the element count is taken in double. `mse` is the mean squared difference.
//
// Fold order: each row (batch, student head, query) sums its columns serially into its own slot, then the row sums
// add up serially in row order (batch outer, then student head, then query -- the CUDA helper's row index). The
// threads only decide which thread computes a row, never the order of an addition, so the loss is the same for
// every thread count.
template <typename X, typename Y>
static void headAveragedMse_(NDArray* studentAttn, NDArray* teacherAttn, double* mse) {
    using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
    const auto batch = studentAttn->sizeAt(0);
    const auto sHeads = studentAttn->sizeAt(1);
    const auto tHeads = teacherAttn->sizeAt(1);
    const auto seqLen = studentAttn->sizeAt(2);
    const auto cols = studentAttn->sizeAt(3);

    // Teacher heads per student head
    const sd::LongType ratio = tHeads / sHeads;

    const X* sBuf = studentAttn->bufferAsT<X>();
    const sd::LongType sS0 = studentAttn->strideAt(0), sS1 = studentAttn->strideAt(1),
                       sS2 = studentAttn->strideAt(2), sS3 = studentAttn->strideAt(3);
    const Y* tBuf = teacherAttn->bufferAsT<Y>();
    const sd::LongType tS0 = teacherAttn->strideAt(0), tS1 = teacherAttn->strideAt(1),
                       tS2 = teacherAttn->strideAt(2), tS3 = teacherAttn->strideAt(3);
    const bool unitCols = (sS3 == 1 && tS3 == 1);

    // One sum per row, each written by whichever thread computes that row.
    const sd::LongType rows = batch * sHeads * seqLen;
    std::vector<AccT> rowLoss(static_cast<size_t>(rows), static_cast<AccT>(0));
    AccT* rowLossBuf = rowLoss.data();
    runAttnDistillRows_(rows, cols * ratio, [&](sd::LongType r0, sd::LongType r1) {
        for (sd::LongType row = r0; row < r1; ++row) {
            const sd::LongType i = row % seqLen;
            const sd::LongType sh = (row / seqLen) % sHeads;
            const sd::LongType b = row / (seqLen * sHeads);
            const sd::LongType startHead = sh * ratio;
            const sd::LongType endHead = std::min(startHead + ratio, tHeads);
            const sd::LongType numHeads = endHead - startHead;
            const X* sRow = sBuf + b * sS0 + sh * sS1 + i * sS2;
            const Y* tBase = tBuf + b * tS0 + startHead * tS1 + i * tS2;
            AccT sum = static_cast<AccT>(0);
            if (numHeads == 1 && unitCols) {
                for (sd::LongType j = 0; j < cols; ++j) {
                    const AccT diff = static_cast<AccT>(sRow[j]) - static_cast<AccT>(tBase[j]);
                    sum += diff * diff;
                }
            } else if (unitCols) {
                const AccT denom = static_cast<AccT>(numHeads);
                for (sd::LongType j = 0; j < cols; ++j) {
                    const AccT sVal = static_cast<AccT>(sRow[j]);
                    AccT tAvg = static_cast<AccT>(0);
                    for (sd::LongType h = 0; h < numHeads; ++h) {
                        tAvg += static_cast<AccT>(tBase[h * tS1 + j]);
                    }
                    tAvg /= denom;
                    const AccT diff = sVal - tAvg;
                    sum += diff * diff;
                }
            } else {
                const AccT denom = static_cast<AccT>(numHeads);
                for (sd::LongType j = 0; j < cols; ++j) {
                    const AccT sVal = static_cast<AccT>(sRow[j * sS3]);
                    AccT tAvg = static_cast<AccT>(0);
                    const Y* tCol = tBase + j * tS3;
                    for (sd::LongType h = 0; h < numHeads; ++h) {
                        tAvg += static_cast<AccT>(tCol[h * tS1]);
                    }
                    tAvg /= denom;
                    const AccT diff = sVal - tAvg;
                    sum += diff * diff;
                }
            }
            rowLossBuf[row] = sum;
        }
    });

    // The row sums in row order, serially: the same additions in the same order for every thread count.
    AccT totalLoss = static_cast<AccT>(0);
    for (sd::LongType row = 0; row < rows; row++) {
        totalLoss += rowLoss[static_cast<size_t>(row)];
    }
    const double totalElements = static_cast<double>(batch) * static_cast<double>(sHeads) *
                                 static_cast<double>(seqLen) * static_cast<double>(cols);
    *mse = static_cast<double>(totalLoss) / totalElements;
}

void attentionDistillationLoss(NDArray* studentAttn, NDArray* teacherAttn,
                                NDArray* output, LaunchContext* context) {
    checkAttentionMaps(studentAttn, teacherAttn, "attentionDistillationLoss");

    double totalLoss = 0.0;
    BUILD_DOUBLE_SELECTOR(studentAttn->dataType(), teacherAttn->dataType(), headAveragedMse_,
                          (studentAttn, teacherAttn, &totalLoss), SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    output->p(0, totalLoss);
}

// dL/dStudent = 2 * (student - mean(teacher heads)) / N for every student element and, as the mean spreads the
// gradient back, dL/dTeacher = -dL/dStudent / ratio for each teacher head of the group. The groups are disjoint
// and the teacher gradient starts zeroed, so each teacher element is written once. The arithmetic runs in the
// DOUBLE_OR_FLOAT32 accumulator over both maps' storages; the gradients are rounded to their arrays once.
template <typename X, typename Y>
static void headAveragedGradients_(NDArray* studentAttn, NDArray* teacherAttn, NDArray* dLdStudent,
                                   NDArray* dLdTeacher) {
    using AccT = kernelspec::DoubleOrFloat32AccT<X, Y>;
    const auto batch = studentAttn->sizeAt(0);
    const auto sHeads = studentAttn->sizeAt(1);
    const auto tHeads = teacherAttn->sizeAt(1);
    const auto seqLen = studentAttn->sizeAt(2);
    const auto cols = studentAttn->sizeAt(3);

    const sd::LongType ratio = tHeads / sHeads;
    const double totalElements = static_cast<double>(batch) * static_cast<double>(sHeads) *
                                 static_cast<double>(seqLen) * static_cast<double>(cols);
    const AccT scale = static_cast<AccT>(2.0 / totalElements);

    const X* sBuf = studentAttn->bufferAsT<X>();
    const sd::LongType sS0 = studentAttn->strideAt(0), sS1 = studentAttn->strideAt(1),
                       sS2 = studentAttn->strideAt(2), sS3 = studentAttn->strideAt(3);
    const Y* tBuf = teacherAttn->bufferAsT<Y>();
    const sd::LongType tS0 = teacherAttn->strideAt(0), tS1 = teacherAttn->strideAt(1),
                       tS2 = teacherAttn->strideAt(2), tS3 = teacherAttn->strideAt(3);

    const bool dsSameDt = (dLdStudent->dataType() == studentAttn->dataType());
    const bool dtSameDt = (dLdTeacher->dataType() == teacherAttn->dataType());
    X* dsBuf = dsSameDt ? dLdStudent->bufferAsT<X>() : nullptr;
    Y* dtBuf = dtSameDt ? dLdTeacher->bufferAsT<Y>() : nullptr;
    const sd::LongType dsS0 = dLdStudent->strideAt(0), dsS1 = dLdStudent->strideAt(1),
                       dsS2 = dLdStudent->strideAt(2), dsS3 = dLdStudent->strideAt(3);
    const sd::LongType dtS0 = dLdTeacher->strideAt(0), dtS1 = dLdTeacher->strideAt(1),
                       dtS2 = dLdTeacher->strideAt(2), dtS3 = dLdTeacher->strideAt(3);

    const sd::LongType rows = batch * sHeads * seqLen;
    runAttnDistillRows_(rows, cols * ratio * 2, [&](sd::LongType r0, sd::LongType r1) {
        for (sd::LongType row = r0; row < r1; ++row) {
            const sd::LongType i = row % seqLen;
            const sd::LongType sh = (row / seqLen) % sHeads;
            const sd::LongType b = row / (seqLen * sHeads);
            const sd::LongType startHead = sh * ratio;
            const sd::LongType endHead = std::min(startHead + ratio, tHeads);
            const sd::LongType numHeads = endHead - startHead;
            const AccT denom = static_cast<AccT>(numHeads);

            const X* sRow = sBuf + b * sS0 + sh * sS1 + i * sS2;
            const Y* tBase = tBuf + b * tS0 + startHead * tS1 + i * tS2;
            X* dsRow = dsSameDt ? (dsBuf + b * dsS0 + sh * dsS1 + i * dsS2) : nullptr;
            Y* dtBase = dtSameDt ? (dtBuf + b * dtS0 + startHead * dtS1 + i * dtS2) : nullptr;

            for (sd::LongType j = 0; j < cols; ++j) {
                const AccT sVal = static_cast<AccT>(sRow[j * sS3]);

                AccT tAvg = static_cast<AccT>(0);
                const Y* tCol = tBase + j * tS3;
                for (sd::LongType h = 0; h < numHeads; ++h) {
                    tAvg += static_cast<AccT>(tCol[h * tS1]);
                }
                tAvg /= denom;

                const AccT diff = (sVal - tAvg) * scale;

                // dL/dStudent
                if (dsSameDt) {
                    dsRow[j * dsS3] = static_cast<X>(static_cast<double>(diff));
                } else {
                    dLdStudent->p(b, sh, i, j, static_cast<double>(diff));
                }

                // dL/dTeacher: spread gradient to averaged heads
                const AccT teacherGrad = -diff / denom;
                if (dtSameDt) {
                    const Y tgVal = static_cast<Y>(static_cast<double>(teacherGrad));
                    Y* dtCol = dtBase + j * dtS3;
                    for (sd::LongType h = 0; h < numHeads; ++h) {
                        dtCol[h * dtS1] = tgVal;
                    }
                } else {
                    for (sd::LongType th = startHead; th < endHead; ++th) {
                        dLdTeacher->p(b, th, i, j, static_cast<double>(teacherGrad));
                    }
                }
            }
        }
    });
}

void attentionDistillationLossBp(NDArray* studentAttn, NDArray* teacherAttn,
                                   NDArray* dLdStudent, NDArray* dLdTeacher,
                                   LaunchContext* context) {
    checkAttentionMaps(studentAttn, teacherAttn, "attentionDistillationLossBp");

    double zero = 0.0;
    dLdStudent->assign(zero);
    dLdTeacher->assign(zero);

    BUILD_DOUBLE_SELECTOR(studentAttn->dataType(), teacherAttn->dataType(), headAveragedGradients_,
                          (studentAttn, teacherAttn, dLdStudent, dLdTeacher), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
