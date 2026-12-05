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

#include <graph/kernelspec/CtcContract.h>

namespace sd {
namespace kernelspec {

const char* ctcOpKindName(CtcOpKind op) {
  switch (op) {
    case CtcOpKind::LOSS: return "ctc_loss";
    case CtcOpKind::LOSS_GRAD: return "ctc_loss_grad";
    case CtcOpKind::BEAM_SEARCH: return "ctc_beam";
    case CtcOpKind::GREEDY_DECODE: return "ctc_greedy_decoder";
    case CtcOpKind::NONE: break;
  }
  return "none";
}

CtcContract describeCtcContract(CtcOpKind op, const std::vector<std::vector<LongType>>& inputShapes,
                                const std::vector<DataType>& inputTypes, LongType rawBlank) {
  CtcContract c;
  c.op = op;
  c.rawBlank = rawBlank;
  const std::string name = ctcOpKindName(op);
  const bool loss = op == CtcOpKind::LOSS || op == CtcOpKind::LOSS_GRAD;
  if (op == CtcOpKind::NONE) {
    c.reason = "no CTC op";
    return c;
  }
  const size_t logitSlot = loss ? 1 : 0;
  if (inputShapes.size() <= logitSlot || inputTypes.size() <= logitSlot || (loss && inputShapes.size() < 4)) {
    c.reason = name + ": operands are not bound";
    return c;
  }
  const std::vector<LongType>& logits = inputShapes[logitSlot];
  if (logits.size() != 3) {
    c.reason = name + ": logits must be rank 3 [batch, frames, classes]";
    return c;
  }
  c.batch = logits[0];
  c.maxFrames = logits[1];
  c.classes = logits[2];
  c.logitType = inputTypes[logitSlot];
  c.blank = normalizeCtcBlankIndex(rawBlank, c.classes);
  if (op == CtcOpKind::BEAM_SEARCH) c.normalization = CtcInputNormalization::NORMALIZED_BY_OP;

  if (loss) {
    const std::vector<LongType>& labels = inputShapes[0];
    if (labels.size() != 2 || inputShapes[2].size() != 1 || inputShapes[3].size() != 1) {
      c.reason = name + ": labels must be rank 2 and both length arrays rank 1";
      return c;
    }
    c.maxLabels = labels[1];
    c.labelType = inputTypes[0];
    c.labelLengthType = inputTypes[2];
    c.inputLengthType = inputTypes[3];
  } else if (inputTypes.size() > 1) {
    c.inputLengthType = inputTypes[1];
  }
  if (c.batch == 0 || c.maxFrames == 0 || c.classes == 0) {
    c.reason = name + ": empty logits keep native's own empty-input rules";
    return c;
  }
  return c;
}

}  // namespace kernelspec
}  // namespace sd
