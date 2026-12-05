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

#ifndef LIBND4J_KERNELSPEC_ATTENTIONVENDORPROFILE_H
#define LIBND4J_KERNELSPEC_ATTENTIONVENDORPROFILE_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

// ADR-0159 B7: oneDNN Graph's and OpenVINO's attention admissions ran the
// identical admission ladder -- same
// checks, same messages -- over the SAME central AttentionContract
// (dispatch.attention, AttentionContract.h's describeAttentionContract), in
// two separately maintained copies. The one place they genuinely differ is
// causal masking (OpenVINO builds it via an explicit additive mask; oneDNN
// Graph has not yet verified its row/column convention against a real
// build). AttentionVendorProfile states only the axes where a lane's
// lowering legitimately differs; attentionProfileRejection below runs the
// shared ladder once. Do not copy this ladder into a third lane file --
// add a profile field instead.

namespace sd {
namespace kernelspec {

struct AttentionVendorProfile {
  bool supportsCausal = false;
  // ONNX past-KV dual-buffer concatenation.
  bool supportsDualBuffer = false;
  // GGUF dpa_v2 KV-cache write-in-place.
  bool supportsGguf = false;
  // A non-BSHD Q/K operand layout.
  bool supportsNonBshd = false;
  // Sliding-window masking.
  bool supportsWindow = false;
  // An additive logits bias.
  bool supportsBias = false;
  // The one operand/output storage type this lowering builds exactly.
  DataType storageType = DataType::FLOAT32;
};

// Declines every AttentionContract case `profile` does not claim to build,
// including the shared operand-addressing and storage-type checks neither
// oneDNN Graph's nor OpenVINO's lowering skipped. Returns "" (admitted) only
// when dispatch.attention is supported() and every field it sets is one
// `profile` builds. A lane with its own additional, lane-specific
// requirement may still decline further after this returns "".
std::string attentionProfileRejection(const RowDispatch& dispatch, const AttentionVendorProfile& profile);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTIONVENDORPROFILE_H
