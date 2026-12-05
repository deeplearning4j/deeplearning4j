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

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/LaunchContext.h>
#include <graph/dispatch/CalibratedContractionSlot.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <ops/declarable/helpers/per_token_quant.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace sd {
namespace kernelspec {

CalibratedWeights convertCalibratedWeights(const CalibratedContractionContract& contract, NDArray* packedWeights) {
  CalibratedWeights w;
  if (!contract.supported()) {
    w.reason = contract.reason;
    return w;
  }
  if (packedWeights == nullptr || packedWeights->dataType() != contract.weightContainer) {
    w.reason = "packed weight array must be the contract's own INT8/UINT8 byte operand";
    return w;
  }
  if (packedWeights->lengthOf() != contract.totalBytes) {
    w.reason = "packed weight array length differs from the contract's packed byte count";
    return w;
  }
  const int code = ggmlCodeOfQuantFormat(contract.weightFormat);
  const LongType n = contract.n, k = contract.k;
  // The ONE shared block decode (GGMLDequantize / ggml_qmatmul use the same),
  // never a backend-local decoder; then symmetric per-output-channel requant.
  NDArray* dequantized =
      NDArrayFactory::create('c', std::vector<LongType>{n, k}, DataType::FLOAT32, LaunchContext::defaultContext());
  try {
    ops::helpers::ggmlDequantize(LaunchContext::defaultContext(), packedWeights, dequantized, code);
    dequantized->syncToHost();
  } catch (...) {
    delete dequantized;
    throw;
  }
  w.filter.resize(static_cast<size_t>(n * k));
  w.filterQuant = symmetricInt8(0.0f, kCalibratedSymmetricMax);
  w.filterQuant.channelAxis = 0;
  w.filterQuant.scales.assign(static_cast<size_t>(n), 0.0f);
  w.biasQuant.storage = DataType::INT32;
  w.biasQuant.channelAxis = 0;
  w.biasQuant.zeroPoint = 0;
  w.biasQuant.quantMin = std::numeric_limits<int32_t>::min();
  w.biasQuant.quantMax = std::numeric_limits<int32_t>::max();
  w.biasQuant.scales.assign(static_cast<size_t>(n), 0.0f);
  w.bias.assign(static_cast<size_t>(n), 0);
  const float* data = dequantized->bufferAsT<float>();
  for (LongType channel = 0; channel < n && w.reason.empty(); ++channel) {
    const float* row = data + static_cast<size_t>(channel * k);
    float absMax = 0.0f;
    for (LongType element = 0; element < k; ++element) {
      if (!std::isfinite(row[element])) {
        w.reason = "packed weight row decodes to a non-finite value";
        break;
      }
      absMax = std::max(absMax, std::abs(row[element]));
    }
    if (!w.reason.empty()) break;
    const float scale = ops::helpers::symmetricInt8ScaleFromAbsMax(absMax);
    const float biasScale = contract.calibration.activationScale * scale;
    if (!std::isfinite(scale) || scale <= 0.0f || !std::isfinite(biasScale) || biasScale <= 0.0f) {
      w.reason = "packed weight channel produced an invalid filter or bias scale";
      break;
    }
    w.filterQuant.scales[static_cast<size_t>(channel)] = scale;
    w.biasQuant.scales[static_cast<size_t>(channel)] = biasScale;
    int8_t* codes = w.filter.data() + static_cast<size_t>(channel * k);
    for (LongType element = 0; element < k; ++element)
      codes[element] = ops::helpers::quantizeSymmetricInt8(row[element], scale);
  }
  delete dequantized;
  if (!w.reason.empty()) return w;

  // Compile-time conversion of an immutable constant (never inside capture or
  // replay): the digest reads the host copy of the same bytes just decoded.
  packedWeights->syncToHost();
  ContentDigest256 source;
  source.mix(packedWeights->buffer(), static_cast<size_t>(contract.totalBytes));
  w.sourceDigest = source.hex();
  ContentDigest256 converted;
  converted.mix(w.filter.data(), w.filter.size());
  converted.mix(w.filterQuant.scales.data(), w.filterQuant.scales.size() * sizeof(float));
  converted.mix(w.biasQuant.scales.data(), w.biasQuant.scales.size() * sizeof(float));
  converted.mix(w.bias.data(), w.bias.size() * sizeof(int32_t));
  w.identity = contract.identity + ";source=" + w.sourceDigest + ";converted=" + converted.hex();
  return w;
}

}  // namespace kernelspec
}  // namespace sd
