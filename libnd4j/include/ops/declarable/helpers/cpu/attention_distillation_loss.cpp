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
#include <system/type_boilerplate.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <system/openmp_pragmas.h>

namespace sd {
namespace ops {
namespace helpers {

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

    // One sum per row, each written by whichever thread computes that row.
    const sd::LongType rows = batch * sHeads * seqLen;
    std::vector<AccT> rowLoss(static_cast<size_t>(rows), static_cast<AccT>(0));
    auto rowSums = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; row += increment) {
        const sd::LongType i = row % seqLen;
        const sd::LongType sh = (row / seqLen) % sHeads;
        const sd::LongType b = row / (seqLen * sHeads);
        const sd::LongType startHead = sh * ratio;
        const sd::LongType endHead = std::min(startHead + ratio, tHeads);
        // A row's squared differences add up on their own before joining the total, so no running sum of a
        // whole map accumulates the rounding of every term.
        AccT sum = static_cast<AccT>(0);
        for (sd::LongType j = 0; j < cols; j++) {
            const AccT sVal = static_cast<AccT>(studentAttn->e<X>(b, sh, i, j));

            // Average corresponding teacher heads
            AccT tAvg = static_cast<AccT>(0);
            for (sd::LongType th = startHead; th < endHead; th++) {
                tAvg += static_cast<AccT>(teacherAttn->e<Y>(b, th, i, j));
            }
            tAvg /= static_cast<AccT>(endHead - startHead);

            const AccT diff = sVal - tAvg;
            sum += diff * diff;
        }
        rowLoss[static_cast<size_t>(row)] = sum;
    }
    };
    if (rows > 0) samediff::Threads::parallel_for(rowSums, 0, rows);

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

    auto studentHeads = PRAGMA_THREADS_FOR_2D {
    for (sd::LongType b = start_x; b < stop_x; b++) {
        for (sd::LongType sh = start_y; sh < stop_y; sh++) {
            const sd::LongType startHead = sh * ratio;
            const sd::LongType endHead = std::min(startHead + ratio, tHeads);
            const sd::LongType numHeads = endHead - startHead;

            for (sd::LongType i = 0; i < seqLen; i++) {
                for (sd::LongType j = 0; j < cols; j++) {
                    const AccT sVal = static_cast<AccT>(studentAttn->e<X>(b, sh, i, j));

                    AccT tAvg = static_cast<AccT>(0);
                    for (sd::LongType th = startHead; th < endHead; th++) {
                        tAvg += static_cast<AccT>(teacherAttn->e<Y>(b, th, i, j));
                    }
                    tAvg /= static_cast<AccT>(numHeads);

                    const AccT diff = (sVal - tAvg) * scale;

                    // dL/dStudent
                    dLdStudent->p(b, sh, i, j, static_cast<double>(diff));

                    // dL/dTeacher: spread gradient to averaged heads
                    const AccT teacherGrad = -diff / static_cast<AccT>(numHeads);
                    for (sd::LongType th = startHead; th < endHead; th++) {
                        dLdTeacher->p(b, th, i, j, static_cast<double>(teacherGrad));
                    }
                }
            }
        }
    }
    };
    samediff::Threads::parallel_for(studentHeads, 0, batch, 1, 0, sHeads, 1);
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
