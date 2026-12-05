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

#ifndef LIBND4J_KERNELSPEC_CTCOPKIND_H
#define LIBND4J_KERNELSPEC_CTCOPKIND_H

#include <cstdint>

// The CTC region's op vocabulary (ADR-0159 Section 3p), on its own so KernelSpec.h can name a row's CTC
// op without pulling in the region contract (CtcContract.h).
namespace sd {
namespace kernelspec {

enum class CtcOpKind : uint8_t {
  NONE = 0,
  LOSS,           // ctc_loss
  LOSS_GRAD,      // ctc_loss_grad
  BEAM_SEARCH,    // ctc_beam
  GREEDY_DECODE,  // ctc_greedy_decoder
};

// The native op's name ("none" for NONE). Defined in impl/CtcContract.cpp.
const char* ctcOpKindName(CtcOpKind op);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CTCOPKIND_H
