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

#include <graph/kernelspec/ElidedOutputs.h>

#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <array/ArrayOptions.h>
#include <execution/LaunchContext.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/shape.h>
#include <system/common.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

// Output 2 of causal_conv1d_with_prefix and gated_delta_rule_with_prefix is the
// speculative-decoding per-position prefix checkpoint tensor ([W, B, ...]).
// When the plan proves output 2 has no consumer and is not a requested plan
// output (optionalOutputMask[2] != 0), eliding it avoids materializing multi-GB
// prefill checkpoint buffers (e.g. 6.0 GiB GDN + 5.76 GiB conv at L=2048) and
// skips dead DRAM checkpoint writes on both CPU and CUDA.
bool prefixAuxOutputElided(const KernelSpec* row, int output) {
  if (row == nullptr || output != 2) return false;
  return row->convolutionPrefix ||
         row->recurrentScanExpansion == RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX;
}

}  // namespace

bool planOutputElided(const uint8_t* optionalOutputMask, int numOutputs, int output, const KernelSpec* row,
                      const std::vector<LongType>& inputLengths, const std::vector<int>& inputRanks) {
  if (optionalOutputMask == nullptr || output < 0 || output >= numOutputs || optionalOutputMask[output] == 0)
    return false;
  if (prefixAuxOutputElided(row, output)) return true;
  return attentionAuxOutputsElided(row, inputLengths, inputRanks);
}

bool slotOutputElided(const SlotDescriptor& slot, size_t output) {
  if (output >= slot.optionalOutputs.size() || slot.optionalOutputs[output] == 0) return false;
  if (prefixAuxOutputElided(slotRow(slot), static_cast<int>(output))) return true;
  return attentionAuxOutputsElided(slot);
}

NDArray* makeElidedOutputPlaceholder(const LongType* logicalShape) {
  LongType* shapeInfo = ShapeBuilders::copyShapeInfo(logicalShape, true, nullptr);
  ArrayOptions::setPropertyBit(shapeInfo, ARRAY_EMPTY);
  ArrayOptions::setPropertyBit(shapeInfo, ARRAY_ELIDED_OUTPUT);
  NDArray* placeholder = new NDArray(nullptr, shapeInfo, LaunchContext::defaultContext(), false, 0);
  delete[] shapeInfo;
  return placeholder;
}

bool elidedOutputPlaceholder(NDArray* array) {
  if (array == nullptr) return false;
  const LongType* info = array->shapeInfo();
  if (info == nullptr || !ArrayOptions::hasPropertyBitSet(info, ARRAY_ELIDED_OUTPUT)) return false;
  if (array->dataBuffer() != nullptr || !shape::isEmptyConst(info))
    THROW_EXCEPTION("ADR-0141: an array flagged ARRAY_ELIDED_OUTPUT holds storage or is not ARRAY_EMPTY: "
                    "something materialized into an elided output's placeholder");
  return true;
}

void requireElidedOutputAgreement(bool elided, NDArray* array, const char* site, int output) {
  if (array == nullptr) return;
  const bool placeholder = elidedOutputPlaceholder(array);
  if (elided == placeholder) return;
  const std::string message =
      std::string("ADR-0141 elided-output disagreement at ") + (site != nullptr ? site : "an unnamed site") +
      ", output " + std::to_string(output) + ": the plan's authority (its optional-output mask and its operand " +
      "shapes, planOutputElided) says " + (elided ? "ELIDED" : "DEMANDED") + " but the output's bound array is " +
      (placeholder ? "the payload-less elided placeholder" : "a materialized array");
  THROW_EXCEPTION(message.c_str());
}

}  // namespace kernelspec
}  // namespace sd
