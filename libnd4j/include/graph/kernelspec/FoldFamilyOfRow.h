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

#ifndef LIBND4J_KERNELSPEC_FOLDFAMILYOFROW_H
#define LIBND4J_KERNELSPEC_FOLDFAMILYOFROW_H

#include <graph/kernelspec/FoldUlpBounds.h>
#include <graph/kernelspec/KernelSpec.h>

namespace sd {
namespace kernelspec {

// The fold family of a registry row (FoldUlpBounds.h), read off the row's own structural facts: a recurrence by its
// DenseRecurrenceExpansion, a normalization by its NormExpansion (or the authored program of softmax_bp and the
// supplied-moments batchnorm), a pool by its ConvolutionExpansion, a log-sum-exp by its ReduceExpansion, and a plain
// reduction by the shape of its (init, combine, finalize) triple -- never off its name. False when the row folds in no
// declared family. The one mapping: KernelSpecConsistency.cpp's FOLD_ROW inventory lines (read by FoldUlp.java) and
// the native eager-helper sweep (ReferenceLaneHarness.cpp) both read it.
bool foldFamilyOfRow(const KernelSpec& spec, FoldFamily* family);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_FOLDFAMILYOFROW_H
