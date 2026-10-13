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

#ifndef LIBND4J_HELPERS_DISTILLATION_KL_LOSS_H
#define LIBND4J_HELPERS_DISTILLATION_KL_LOSS_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Knowledge Distillation KL Divergence Loss.
 *
 * Logits are [N, V] or [B, S, V], flattened to rows = N (or B*S) of V classes. Per row:
 *   kl = KL(softmax(teacher/T) || softmax(student/T)) = sum_c pt * (log pt - log ps)
 *   ce = -log_softmax(student)[label] when alpha < 1, labels are given and 0 <= trunc(label) < V
 * L = alpha * T^2 * mean_rows(kl) + (1-alpha) * mean_rows(ce)
 * The backward op returns dL/dStudent and dL/dTeacher (both nonzero in general).
 *
 * @param studentLogits [N, V] or [B, S, V]
 * @param teacherLogits same length as studentLogits
 * @param hardLabels    class indices, one per row ([N] or [B, S]); optional (nullptr), unused when alpha >= 1
 * @param output        scalar loss
 * @param temperature   softmax temperature (default 4.0)
 * @param alpha         interpolation weight (default 0.5)
 * @param context       launch context
 */
SD_LIB_HIDDEN void distillationKLLoss(NDArray* studentLogits, NDArray* teacherLogits,
                                        NDArray* hardLabels, NDArray* output,
                                        double temperature, double alpha,
                                        LaunchContext* context);

SD_LIB_HIDDEN void distillationKLLossBp(NDArray* studentLogits, NDArray* teacherLogits,
                                          NDArray* hardLabels,
                                          NDArray* dLdStudent, NDArray* dLdTeacher,
                                          double temperature, double alpha,
                                          LaunchContext* context);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
