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

#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/MatmulContract.h>

namespace sd {
namespace kernelspec {

namespace {
// Match RowDispatchSelect.cpp::bindTypes: LAYOUT is not storageOnly(), so narrow float storages
// (HALF, BFLOAT16, FLOAT8, FLOAT8_E5M2) carry compute_type=FLOAT32 in dispatchProgramMetadata.
DataType layoutComputeTypeFor(DataType storage) {
  return isFp8StorageType(storage) ? DataType::FLOAT32
                                   : floatAccumulatorOf(storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}

// Shared envelope every fixed-arity (1 input, 1 output) LAYOUT/1 builder
// below starts from: fixed dtype/expansion constraints, the per-operand
// shape/strides/order pass-through every vendor needs to build its own
// memory descriptor and to admit denseInDeclaredOrder() against.
ProgramApiMapping fixedArityLayoutEnvelope(const std::string& api, const std::string& entry, int revision,
                                           DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "LAYOUT/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  const DataType compute = layoutComputeTypeFor(storage);
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType computed = static_cast<LongType>(compute);
  // "input_storage_0" / "output_storage_0" are dispatchProgramMetadata's
  // per-index {type, quantFormat} pair (RowDispatch.cpp's common tail:
  // ints("input_storage_" + i, {input.type, input.quantFormat})) -- a
  // constraint must match that exact two-element shape (sameAttribute
  // compares the full serialized attribute, not just its first element), so
  // every LAYOUT/1 row here is plain (unquantized) storage: NONE.
  const LongType unquantized = static_cast<LongType>(QuantFormat::NONE);
  // A logical reshape neither reads a whole DataBuffer's raw bytes nor
  // mutates an input descriptor. Storage ownership is part of the signature.
  mapping.constraints = {programInts("expansion", {static_cast<LongType>(expansion)}),
                         programInts("storage_action", {static_cast<LongType>(LayoutStorageAction::LOGICAL)}),
                         programInts("compute_type", {computed}), programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, unquantized}),
                         programInts("output_storage_0", {stored})};
  // The LAYOUT/1 vendor primitives (oneDNN/ACL) read "expansion" through
  // callInts as a matched constraint (ResolvedProgramCall::constraints).
  for (const char* name : {"input_shape_0", "input_strides_0", "input_order_0", "output_shape_0",
                           "output_strides_0", "output_order_0"})
    passThroughAttribute(mapping, name);
  return mapping;
}
}  // namespace

ProgramApiMapping permuteLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                       DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  ProgramApiMapping mapping = fixedArityLayoutEnvelope(api, entry, revision, storage, expansion, route);
  passThroughAttribute(mapping, "permutation");
  return mapping;
}

ProgramApiMapping flatCopyLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                        DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  ProgramApiMapping mapping = fixedArityLayoutEnvelope(api, entry, revision, storage, expansion, route);
  // Every flat-copy primitive (oneDNN's 1-D reorder, ACL's NEReshapeLayer) walks both buffers in C order, so the
  // mapping binds only a region whose traversal is C. The mapping matches by expansion, not by op: without this
  // constraint it bound reshape_no_copy's 'f' flatten and paired its elements in C order.
  mapping.constraints.push_back(programInts("copy_order", {static_cast<LongType>('c')}));
  passThroughAttribute(mapping, "flat_copy");
  passThroughAttribute(mapping, "fortran_order_flatten");
  return mapping;
}

namespace {
// Shared envelope for the two variadic-arity builders: fixed dtype/expansion
// constraints, NO per-operand shape/strides/order pass-through (the index
// count varies per call; dispatchProgramMetadata's LAYOUT case never emits
// those attributes for a variadic side -- see RowDispatch.cpp's
// variadicInputs/variadicOutputs branch), no literal operand/result
// permutation (variadicOperands/variadicResults instead).
ProgramApiMapping variadicArityLayoutEnvelope(const std::string& api, const std::string& entry, int revision,
                                              DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "LAYOUT/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  const DataType compute = layoutComputeTypeFor(storage);
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType computed = static_cast<LongType>(compute);
  // Every variadic layout builder here remaps logical elements only.
  mapping.constraints = {programInts("expansion", {static_cast<LongType>(expansion)}),
                         programInts("storage_action", {static_cast<LongType>(LayoutStorageAction::LOGICAL)}),
                         programInts("compute_type", {computed}), programInts("storage_type", {stored})};
  return mapping;
}
}  // namespace

ProgramApiMapping concatLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                      DataType storage, ProgramRoute route) {
  ProgramApiMapping mapping =
      variadicArityLayoutEnvelope(api, entry, revision, storage, LayoutExpansion::CONCAT, route);
  mapping.variadicOperands = true;
  mapping.results = {0};
  passThroughAttribute(mapping, "axis");
  return mapping;
}

ProgramApiMapping splitLikeLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                         DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  ProgramApiMapping mapping = variadicArityLayoutEnvelope(api, entry, revision, storage, expansion, route);
  mapping.variadicResults = true;
  mapping.operands = {0};
  passThroughAttribute(mapping, "axis");
  passThroughAttribute(mapping, "chunk_extents");
  return mapping;
}

ProgramApiMapping shapeRatioLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                          DataType storage, LayoutExpansion expansion, ProgramRoute route) {
  // No extra attribute: the fixed-arity envelope's own input_shape_0/
  // output_shape_0 pass-through is all BROADCAST/TILE need (see the header
  // doc comment).
  return fixedArityLayoutEnvelope(api, entry, revision, storage, expansion, route);
}

ProgramApiMapping stackLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route) {
  // Mirrors concatLayoutMapping exactly: variadicOperands, single result,
  // `axis` pass-through. See the header doc comment for RowDispatch.cpp's
  // concatLike fix that makes this safe (variadicInputs now set for STACK).
  ProgramApiMapping mapping =
      variadicArityLayoutEnvelope(api, entry, revision, storage, LayoutExpansion::STACK, route);
  mapping.variadicOperands = true;
  mapping.results = {0};
  passThroughAttribute(mapping, "axis");
  return mapping;
}

ProgramApiMapping padLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                   DataType storage, ProgramRoute route) {
  ProgramApiMapping mapping = fixedArityLayoutEnvelope(api, entry, revision, storage, LayoutExpansion::PAD, route);
  passThroughAttribute(mapping, "paddings");
  passThroughAttribute(mapping, "pad_mode");
  passThroughAttribute(mapping, "pad_constant");
  passThroughAttribute(mapping, "pad_value_input");
  passThroughAttribute(mapping, "pad_linear");
  return mapping;
}

ProgramApiMapping reverseLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                       DataType storage, ProgramRoute route) {
  ProgramApiMapping mapping =
      fixedArityLayoutEnvelope(api, entry, revision, storage, LayoutExpansion::REVERSE, route);
  passThroughAttribute(mapping, "axes");
  passThroughAttribute(mapping, "axes_input");
  return mapping;
}

ProgramApiMapping sliceLayoutMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route) {
  ProgramApiMapping mapping = fixedArityLayoutEnvelope(api, entry, revision, storage, LayoutExpansion::SLICE, route);
  // The vendor primitive takes operand 0 and host-constant windows only: a runtime
  // begin tensor (slice_begin_input >= 0, an extra operand) never matches this row.
  mapping.constraints.push_back(programInts("slice_begin_input", {-1}));
  passThroughAttribute(mapping, "slice_begin");
  passThroughAttribute(mapping, "slice_end");
  passThroughAttribute(mapping, "slice_stride");
  passThroughAttribute(mapping, "slice_output_axis");
  return mapping;
}

}  // namespace kernelspec
}  // namespace sd
