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

// The bound-array side of CalibratedContraction.h: converting a contract's
// immutable packed weight array into the requantized constants every consumer
// binds. It reads an NDArray and runs the shared GGML decode, so it is a
// runtime binding, not part of the emitter (ADR-0192). The contract itself is
// a value.

#ifndef LIBND4J_DISPATCH_CALIBRATEDCONTRACTIONSLOT_H
#define LIBND4J_DISPATCH_CALIBRATEDCONTRACTIONSLOT_H

#include <array/NDArray.h>
#include <graph/kernelspec/CalibratedContraction.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The requantized constants every consumer binds, converted once from the
// immutable packed bytes through helpers::ggmlDequantize.
struct CalibratedWeights {
  std::string reason;
  std::vector<int8_t> filter;      // [N, K] row-major symmetric codes
  AffineQuantization filterQuant;  // INT8, per-channel axis 0, scales[N], zp 0, [-127, 127]
  AffineQuantization biasQuant;    // INT32, per-channel axis 0, scales[N] = activationScale * filterScale[c]
  std::vector<int32_t> bias;       // N zeros: the packed contraction has no bias term
  std::string sourceDigest;        // ContentDigest256 of the packed bytes
  // contract.identity + sourceDigest + digest of every converted constant.
  std::string identity;
  bool supported() const { return reason.empty(); }
};

// `packedWeights` must be the contract's packed operand itself (INT8/UINT8,
// exactly contract.totalBytes long); it is read, never modified.
CalibratedWeights convertCalibratedWeights(const CalibratedContractionContract& contract, NDArray* packedWeights);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_CALIBRATEDCONTRACTIONSLOT_H
