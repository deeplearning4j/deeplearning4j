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

#include <graph/kernelspec/CtcRegionMapping.h>
#include <graph/kernelspec/ProgramCallAttributes.h>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}

// A required integer attribute of exactly `count` values; false (and `reason` set) otherwise. Reads
// through callAttribute, not callInts, so an incomplete call is a decline reason rather than a throw.
bool requiredInts(const ResolvedProgramCall& call, const char* name, size_t count, std::vector<LongType>& out,
                  std::string& reason) {
  const ProgramAttribute* attribute = callAttribute(call, name);
  if (attribute != nullptr && attribute->kind == ProgramAttribute::Kind::INTEGERS &&
      attribute->integers.size() == count) {
    out = attribute->integers;
    return true;
  }
  reason = std::string("CTC/1: ") + name + " must carry exactly " + std::to_string(count) + " integers";
  return false;
}
}  // namespace

ProgramApiMapping ctcRegionMapping(const std::string& api, const std::string& entry, int revision,
                                   DataType storage, CtcOpKind op, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "CTC/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // ctc_loss and ctc_loss_grad: labels, logits, labelLengths, inputLengths -> one output (the per-sample
  // loss, or the logits-shaped gradient). The decoders are not CTC/1 delegation calls.
  mapping.operands = {0, 1, 2, 3};
  mapping.results = {0};
  mapping.computeTypes = {storage};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  mapping.constraints = {programInts("ctc_op", {static_cast<LongType>(op)}), programInts("compute_type", {stored}),
                         programInts("storage_type", {stored})};
  // Resolution only CHECKS a constraint; it does not put it on the call. Every name decodeCtcRegion reads -- the
  // constrained ones included -- is therefore also projected. The fixed-arity region also carries the shared
  // dispatch tail's per-operand descriptors (input_*_0..3, output_*_0), which resolution requires every mapping to
  // consume; they are projected so a primitive can read the operand layouts from the call.
  for (const char* name : {"ctc_op", "compute_type", "storage_type", "ctc_extents", "ctc_blank", "ctc_index_types",
                           "ctc_normalization", "ctc_results"})
    passThroughAttribute(mapping, name);
  for (int i = 0; i < 4; i++)
    for (const char* field : {"input_shape_", "input_strides_", "input_order_", "input_storage_"})
      mapping.attributes.push_back(
          ProgramAttributeMap{field + std::to_string(i), field + std::to_string(i), ProgramAttribute{}});
  for (const char* field : {"output_shape_", "output_strides_", "output_order_", "output_storage_"})
    mapping.attributes.push_back(ProgramAttributeMap{std::string(field) + "0", std::string(field) + "0", ProgramAttribute{}});
  return mapping;
}

CtcContract decodeCtcRegion(const ResolvedProgramCall& call) {
  CtcContract c;
  std::vector<LongType> values;
  if (!requiredInts(call, "ctc_op", 1, values, c.reason)) return c;
  c.op = static_cast<CtcOpKind>(values[0]);
  if (c.op != CtcOpKind::LOSS && c.op != CtcOpKind::LOSS_GRAD) {
    c.reason = "CTC/1: only ctc_loss and ctc_loss_grad are delegation calls";
    return c;
  }

  if (!requiredInts(call, "storage_type", 1, values, c.reason)) return c;
  c.logitType = static_cast<DataType>(values[0]);

  if (!requiredInts(call, "ctc_extents", 4, values, c.reason)) return c;
  c.batch = values[0];
  c.maxFrames = values[1];
  c.classes = values[2];
  c.maxLabels = values[3];

  if (!requiredInts(call, "ctc_blank", 2, values, c.reason)) return c;
  c.rawBlank = values[0];
  c.blank = values[1];
  if (c.blank != normalizeCtcBlankIndex(c.rawBlank, c.classes)) {
    c.reason = "CTC/1: the projected blank is not the region's normalized blank";
    return c;
  }

  if (!requiredInts(call, "ctc_index_types", 3, values, c.reason)) return c;
  c.labelType = static_cast<DataType>(values[0]);
  c.inputLengthType = static_cast<DataType>(values[1]);
  c.labelLengthType = static_cast<DataType>(values[2]);

  if (!requiredInts(call, "ctc_normalization", 1, values, c.reason)) return c;
  c.normalization = static_cast<CtcInputNormalization>(values[0]);

  if (!requiredInts(call, "ctc_results", 2, values, c.reason)) return c;
  c.emptyLossIsNegativeInfinity = values[0] != 0;
  c.zeroGradientOutsideFrames = values[1] != 0;
  return c;
}

}  // namespace kernelspec
}  // namespace sd
