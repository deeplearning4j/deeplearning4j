/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <helpers/FlashAttentionHelper.h>
#include <utility>

namespace sd {

// Shape metadata only: shared admission for CPU, CUDA and Vulkan. No tensor
// buffer access or host attention execution belongs in this translation unit.
bool FlashAttentionHelper::isAttentionBiasShape(NDArray* bias, LongType batch, LongType numHeads,
                                                LongType seqQ, LongType seqKV) {
  if (bias == nullptr || bias->isEmpty()) return false;
  const int rank = bias->rankOf();
  if (rank < 2 || rank > 4) return false;
  LongType queryDim = bias->sizeAt(rank - 2);
  LongType keyDim = bias->sizeAt(rank - 1);
  // ONNX (source, target) ordering, flipped by every reader under exactly this condition.
  if (seqQ != seqKV && queryDim == seqKV && keyDim == seqQ) std::swap(queryDim, keyDim);
  if (queryDim != 1 && queryDim != seqQ) return false;
  if (keyDim != 1 && keyDim < seqKV) return false;
  if (rank >= 3 && bias->sizeAt(0) != 1 && bias->sizeAt(0) != batch) return false;
  if (rank == 4 && bias->sizeAt(1) != 1 && bias->sizeAt(1) != numHeads) return false;
  return true;
}

}  // namespace sd
