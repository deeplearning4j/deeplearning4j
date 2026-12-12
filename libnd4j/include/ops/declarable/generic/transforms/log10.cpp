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

//
// Log10: the base-10 logarithm of each element, ADR-0196's own leaf (sd_log10_raw over math/LogarithmCompositions.h)
// evaluated in DOUBLE and narrowed once to the float type x and z share. No zero guard: log10(0) is -inf and a
// negative element is NaN (C99 Annex F), as the leaf itself is. The audio helpers' log10 (whisper_mel_spectrogram,
// a_weighting, mel_filterbank) is this same leaf, so a composition over Log10 states their arithmetic.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_Log10)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/log10.h>

namespace sd {
namespace ops {

OP_IMPL(Log10, 1, 1, true) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  helpers::base10Logarithm(block.launchContext(), x, z);

  return Status::OK;
}
DECLARE_SYN(log10, Log10);

DECLARE_TYPES(Log10) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

}  // namespace ops
}  // namespace sd

#endif
