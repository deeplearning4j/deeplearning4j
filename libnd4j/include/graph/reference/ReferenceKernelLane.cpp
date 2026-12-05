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

#include <graph/reference/ReferenceKernelLane.h>
#include <graph/reference/LeafDisplacement.h>
#include <graph/reference/ReferenceArithmetic.h>
#include <graph/reference/ReferenceValue.h>

#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/AttentionTemplates.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/NodePolicyTemplates.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <ops/declarable/helpers/gammaMathFunc.h>
#include <system/type_boilerplate.h>
#include <types/types.h>

#if defined(SD_CUDA)
// The BLOCK_TREE association's emission-time geometry read (tokenContractWhole): the SAME
// LaunchDims accessor the native ggml_qmatmul kernel itself reads. CUDA-build-only -- on the
// CPU build the stated tree resolves to the plain serial chain native's helper folds.
#include <execution/cuda/LaunchDims.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace sd {
namespace kernelspec {
namespace reference {

using sd::kernelspec::ExprNode;
using sd::kernelspec::ExprOp;
using sd::kernelspec::ExprStatementArgs;
using sd::kernelspec::ReduceMonoid;
using sd::kernelspec::TensorOp;
using sd::kernelspec::TensorTokenArgs;
using sd::kernelspec::TensorTokenMode;

// ── small shape helpers (dense C-order; every array this lane's harness
//    builds is C-contiguous, so these -- not an operand's own possibly-stale
//    SlotOperand::strides -- are the addressing authority). ────────────────
namespace {

std::vector<LongType> denseCStrides(const std::vector<LongType>& shape) {
  std::vector<LongType> strides(shape.size(), 1);
  for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d) strides[static_cast<size_t>(d)] =
      strides[static_cast<size_t>(d) + 1] * shape[static_cast<size_t>(d) + 1];
  return strides;
}

LongType elementsOf(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType e : shape) n *= e;
  return n;
}

// Every "lane" (coordinate-set) a vector<RefValue> coords addresses: one
// flat row-major offset into `shape` per lane, broadcasting a coord that
// holds a single value across every lane the others declare.
std::vector<LongType> flatOffsets(const std::vector<LongType>& shape, const std::vector<RefValue>& coords) {
  if (coords.empty()) return {0};
  size_t n = 1;
  for (const RefValue& c : coords) n = std::max(n, c.bits.size());
  const std::vector<LongType> strides = denseCStrides(shape);
  std::vector<LongType> offsets(n, 0);
  const size_t rank = std::min(coords.size(), shape.size());
  for (size_t d = 0; d < rank; ++d) {
    const RefValue& c = coords[d];
    const DataType ctype = c.type == DataType::UNKNOWN ? DataType::INT64 : c.type;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t raw = c.bits.empty() ? 0 : c.bits[c.bits.size() == 1 ? 0 : i];
      const LongType idx = static_cast<LongType>(refDecodeInt(raw, ctype));
      offsets[i] += idx * strides[d];
    }
  }
  return offsets;
}

// numpy-style broadcast of a whole-tensor `in` (its own `tile` shape, or
// `shape` itself when `in` is a bare scalar constant) to `shape`.
RefValue refBroadcastWhole(const RefValue& in, const std::vector<LongType>& shape) {
  RefValue out;
  out.type = in.type;
  out.role = in.role;
  out.tile = shape;
  const LongType n = elementsOf(shape);
  out.bits.resize(static_cast<size_t>(n));
  const std::vector<LongType> srcShape = in.tile.empty() ? shape : in.tile;
  const std::vector<LongType> srcStrides = denseCStrides(srcShape);
  const std::vector<LongType> dstStrides = denseCStrides(shape);
  const size_t rank = shape.size();
  const size_t srcRank = srcShape.size();
  // A value with its own tile broadcasts only onto a shape its trailing axes align with (each extent 1 or the
  // target's), as StableHLO's broadcast_in_dim requires; anything else reads elements of the wrong rows, so it is a
  // contract violation, never a read of element 0. Only a bare scalar constant (no tile) repeats its one element.
  if (!in.tile.empty()) {
    bool aligned = srcRank <= rank && elementsOf(srcShape) == static_cast<LongType>(in.bits.size());
    for (size_t sd = 0; aligned && sd < srcRank; ++sd) {
      const LongType extent = srcShape[sd];
      aligned = extent == 1 || extent == shape[rank - srcRank + sd];
    }
    if (!aligned) {
      std::string text = "reference lane: BROADCAST of a value with tile [";
      for (size_t sd = 0; sd < srcRank; ++sd) text += (sd == 0 ? "" : ",") + std::to_string(srcShape[sd]);
      text += "] (" + std::to_string(in.bits.size()) + " elements) onto shape [";
      for (size_t d = 0; d < rank; ++d) text += (d == 0 ? "" : ",") + std::to_string(shape[d]);
      text += "]: the trailing axes do not align";
      THROW_EXCEPTION(text.c_str());
    }
  }
  for (LongType flat = 0; flat < n; ++flat) {
    LongType srcOffset = 0;
    for (size_t d = 0; d < rank; ++d) {
      if (d + srcRank < rank) continue;  // a leading axis `in` has no counterpart for
      const size_t sd = d + srcRank - rank;
      const LongType extent = sd < srcShape.size() ? srcShape[sd] : 1;
      if (extent == 1) continue;  // broadcast axis: contributes 0
      const LongType coord = dstStrides[d] == 0 ? 0 : (flat / dstStrides[d]) % shape[d];
      srcOffset += coord * (sd < srcStrides.size() ? srcStrides[sd] : 0);
    }
    const size_t idx = static_cast<size_t>(srcOffset);
    // In range for every tiled value (checked above); a bare scalar constant repeats its element.
    out.bits[static_cast<size_t>(flat)] = idx < in.bits.size() ? in.bits[idx] : (in.bits.empty() ? 0 : in.bits[0]);
  }
  return out;
}

// A whole-tensor slice [start, start+length) of `in` along `axis`.
RefValue refSliceWhole(const RefValue& in, int axis, LongType start, LongType length) {
  std::vector<LongType> outShape = in.tile;
  if (axis < 0 || static_cast<size_t>(axis) >= outShape.size()) THROW_EXCEPTION("reference lane: HALVES axis out of range");
  outShape[static_cast<size_t>(axis)] = length;
  const std::vector<LongType> inStrides = denseCStrides(in.tile);
  const std::vector<LongType> outStrides = denseCStrides(outShape);
  RefValue out;
  out.type = in.type;
  out.role = in.role;
  out.tile = outShape;
  const LongType n = elementsOf(outShape);
  out.bits.resize(static_cast<size_t>(n));
  for (LongType flat = 0; flat < n; ++flat) {
    LongType srcOffset = 0;
    for (size_t d = 0; d < in.tile.size(); ++d) {
      LongType coord = outStrides[d] == 0 ? 0 : (flat / outStrides[d]) % outShape[d];
      if (static_cast<int>(d) == axis) coord += start;
      srcOffset += coord * inStrides[d];
    }
    const size_t idx = static_cast<size_t>(srcOffset);
    out.bits[static_cast<size_t>(flat)] = idx < in.bits.size() ? in.bits[idx] : 0;
  }
  return out;
}

// A whole-tensor rotation of `in` along `axis`: position j holds in's position (j + shift) mod the axis extent.
RefValue refRotateWhole(const RefValue& in, int axis, LongType shift) {
  if (axis < 0 || static_cast<size_t>(axis) >= in.tile.size())
    THROW_EXCEPTION("reference lane: HALVING_LOOP axis out of range");
  const LongType n = elementsOf(in.tile);
  if (static_cast<size_t>(n) != in.bits.size())
    THROW_EXCEPTION("reference lane: HALVING_LOOP operand does not hold one element per position of its shape");
  const LongType extent = in.tile[static_cast<size_t>(axis)];
  const LongType stride = denseCStrides(in.tile)[static_cast<size_t>(axis)];
  RefValue out = in;
  for (LongType flat = 0; flat < n; ++flat) {
    const LongType coord = (flat / stride) % extent;
    const LongType source = flat + ((coord + shift) % extent - coord) * stride;
    out.bits[static_cast<size_t>(flat)] = in.bits[static_cast<size_t>(source)];
  }
  return out;
}

}  // namespace

// ── RefLaneCore: the shared Lane interface ─────────────────────────────────

std::string RefLaneCore::bindTypes(const LaneTypes& types) {
  compute = types.compute;
  storage = types.storage;
  scalarValues = types.scalars;
  integralScalarValues = types.integralScalars;
  integral = !types.computeInfo().isFloat();
  computeValueBits = static_cast<int>(types.computeInfo().storageBits);
  return "";
}

std::string RefLaneCore::beginKernelCore(const DispatchKernel& kernel, const KernelStage& stage,
                                         const std::vector<KernelScratch>& scratch) {
  rowName = kernel.name;
  if (suppliedInputs.size() < kernel.inputs.size())
    return "reference lane: harness supplied fewer inputs than the dispatch's kernel declares";
  inputLayouts = kernel.inputs;
  outputLayouts = kernel.outputs;
  if (stageOutputs.size() < kernel.outputs.size()) stageOutputs.resize(kernel.outputs.size());
  if (stageOutputWritten.size() < stageOutputs.size()) stageOutputWritten.resize(stageOutputs.size(), 0);
  for (size_t k = 0; k < kernel.outputs.size(); ++k) {
    RefValue& out = stageOutputs[k];
    const LongType elements = elementsOf(outputLayouts[k].shape);
    // A held output (an earlier stage's, or the harness's seeded prior content) is kept only when it is this kernel's
    // output exactly: its element count AND its storage type. A different type is re-allocated unwritten like a
    // different count, so a read of it THROWs rather than decoding another type's bits.
    if (out.bits.size() != static_cast<size_t>(elements) || out.type != outputLayouts[k].type) {
      stageOutputWritten[k] = 0;
      out = RefValue{};
      out.type = outputLayouts[k].type;
      out.role = RefRole::STORAGE;
      out.tile = outputLayouts[k].shape;
      out.bits.assign(static_cast<size_t>(elements), 0ULL);
    }
  }
  scratchLayouts = scratch;
  if (stageScratch.size() < scratch.size()) stageScratch.resize(scratch.size());
  for (size_t s = 0; s < scratch.size(); ++s) {
    if (stageScratch[s].bits.size() != static_cast<size_t>(scratch[s].elements) ||
        stageScratch[s].type != scratch[s].type) {
      stageScratch[s] = RefValue{};
      stageScratch[s].type = scratch[s].type;
      stageScratch[s].bits.assign(static_cast<size_t>(scratch[s].elements), 0ULL);
    }
  }
  currentStage = stage;
  stageSpace = kernelspec::stageOutputShape(kernel, stage);
  kernelOpen = true;
  // No PER_LANE region survives into another kernel.
  laneMask = RefValue{};
  predicateRegions.reset();
  // ADR-0194: the kernel's SHAPE_TABLE records (read with no record held, so the table's own read is addressed by
  // its static length), then each held argument's dense-C strides over its run-time extents.
  shapeTable = KernelShapeTable<Index>{};
  shapeTableDenseStrides.clear();
  KernelShapeTable<Index> table = readKernelShapeTable(*this, kernel);
  shapeTableDenseStrides.resize(table.extents.size());
  for (size_t argument = 0; argument < table.extents.size(); ++argument) {
    const std::vector<Index>& extents = table.extents[argument];
    std::vector<Index> strides(extents.size());
    Index stride = constant(1);
    for (size_t d = extents.size(); d-- > 0;) {
      strides[d] = stride;
      stride = multiply(stride, extents[d]);
    }
    shapeTableDenseStrides[argument] = std::move(strides);
  }
  shapeTable = std::move(table);
  return "";
}

void RefLaneCore::endKernelCore() { kernelOpen = false; }

void RefLaneCore::bindSlot(const DispatchKernel& kernel) {
  rowName = kernel.name;
  inputLayouts = kernel.inputs;
  outputLayouts = kernel.outputs;
  // An open kernel already holds its stage's own space (beginKernelCore: stageOutputShape -- the explicit space of a
  // stage that writes a mutable input, kv_scatter_dynamic's cache groups, or the output the stage names). The
  // dispatcher binds the slot right after it opens the kernel (RowDispatchTemplates.h emitDispatchStage), so
  // resetting it here to output 0 decomposed every such stage's OUTPUT_COORD against the wrong shape. Only a slot
  // bound with no kernel open takes output 0's shape.
  if (!kernelOpen) stageSpace = kernel.outputs.empty() ? std::vector<LongType>{} : kernel.outputs[0].shape;
}

// The argumentStride hook (RowDispatch.h section 5a, HasArgumentStride):
// this lane's own dense-C-order layout authority, independent of the
// argument's own, possibly-stale SlotOperand::strides -- the same rule
// flatOffsets used to apply by hand (denseCStrides(shape)).
RefValue RefLaneCore::argumentStride(int argument, int axis) {
  if (argument < 0 || static_cast<size_t>(argument) >= inputLayouts.size() + outputLayouts.size())
    THROW_EXCEPTION("reference lane: argumentStride of an argument the bound kernel does not have");
  if (shapeTable.holds(argument)) {
    const std::vector<RefValue>& strides = shapeTableDenseStrides.at(static_cast<size_t>(argument));
    if (axis < 0 || static_cast<size_t>(axis) >= strides.size())
      THROW_EXCEPTION("reference lane: argumentStride axis out of range");
    return strides[static_cast<size_t>(axis)];
  }
  const std::vector<LongType>& shape = static_cast<size_t>(argument) < inputLayouts.size()
      ? inputLayouts[static_cast<size_t>(argument)].shape
      : outputLayouts[static_cast<size_t>(argument) - inputLayouts.size()].shape;
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    THROW_EXCEPTION("reference lane: argumentStride axis out of range");
  return constant(denseCStrides(shape)[static_cast<size_t>(axis)]);
}

// ADR-0194 (HasArgumentExtent): an argument the open kernel's SHAPE_TABLE holds.
bool RefLaneCore::runtimeExtents(int argument) const { return shapeTable.holds(argument); }

RefValue RefLaneCore::argumentExtent(int argument, int axis) {
  if (!shapeTable.holds(argument))
    THROW_EXCEPTION("reference lane: argumentExtent of an argument the kernel's shape table does not hold");
  const std::vector<RefValue>& extents = shapeTable.extents.at(static_cast<size_t>(argument));
  if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
    THROW_EXCEPTION("reference lane: argumentExtent axis out of range");
  return extents[static_cast<size_t>(axis)];
}

// Every bit of `inside` (coordinatesInside's 0/1 Index) that decodes to 0:
// a LOAD outside its argument's own shape THROWS (no lane gives it a value --
// compiled lanes read a clamped placeholder -- so the oracle refuses it).
// A STORE follows contract (g)'s store guard every compiled lane emits
// (RowDispatch.h: "Every store guards that bound with coordinatesInside"):
// an invocation whose coordinate is outside the shape writes nothing.
// A scatter names an entry native skips by an out-of-range coordinate
// (PagedKvAppendTemplates.h), and a dropped write native does perform still
// surfaces as a parity mismatch against native.
namespace {
bool refAllInside(const RefValue& inside) {
  for (uint64_t raw : inside.bits)
    if (refDecodeInt(raw, DataType::INT64) == 0) return false;
  return true;
}

// Invocation i's store guard: `inside` holds one broadcast bit or one bit per
// invocation of the store.
bool refStoreInside(const RefValue& inside, size_t invocation, size_t invocations, const char* site) {
  if (inside.bits.size() != 1 && inside.bits.size() != invocations)
    THROW_EXCEPTION((std::string("reference lane: ") + site + " store guard holds " +
                     std::to_string(inside.bits.size()) + " invocations for a store of " +
                     std::to_string(invocations)).c_str());
  return refDecodeInt(inside.bits[inside.bits.size() == 1 ? 0 : invocation], DataType::INT64) != 0;
}
}  // namespace

bool RefLaneCore::laneLive(size_t invocation, size_t invocations, const char* site) const {
  if (laneMask.empty()) return true;
  const size_t lanes = laneMask.bits.size();
  if (lanes != 1 && lanes != invocations)
    THROW_EXCEPTION((std::string("reference lane: ") + site + " of " + std::to_string(invocations) +
                     " invocation(s) inside a PER_LANE WHEN region of " + std::to_string(lanes) + " lanes")
                        .c_str());
  return refDecodeInt(laneMask.bits[lanes == 1 ? 0 : invocation], DataType::BOOL) != 0;
}

RefValue RefLaneCore::loadTensor(int input, const std::vector<RefValue>& coords) {
  if (input < 0 || static_cast<size_t>(input) >= suppliedInputs.size())
    THROW_EXCEPTION("reference lane: loadTensor input index out of range");
  const RefValue& array = suppliedInputs[static_cast<size_t>(input)];
  if (coords.empty()) return array;
  const std::vector<LongType>& shape =
      static_cast<size_t>(input) < inputLayouts.size() ? inputLayouts[static_cast<size_t>(input)].shape : array.tile;
  SlotOperand descriptor;
  descriptor.shape = shape;
  descriptor.strides.assign(shape.size(), 0);  // unread: argumentStride supplies the real (dense C) value.
  const RefValue inside = coordinatesInside(*this, descriptor, input, coords);
  // Outside every PER_LANE region every invocation is live: any coordinate outside the shape throws, as always.
  if (laneMask.empty() && !refAllInside(inside))
    THROW_EXCEPTION("reference lane: loadTensor coordinate outside the input's own shape");
  const RefValue offset = stridedElementOffset(*this, descriptor, input, coords);
  RefValue out;
  out.type = array.type;
  out.role = RefRole::STORAGE;
  out.invocations = static_cast<LongType>(offset.bits.size());
  out.bits.resize(offset.bits.size());
  for (size_t i = 0; i < offset.bits.size(); ++i) {
    // Inside a PER_LANE region a dead invocation reads nothing (a masked load: 0, its coordinate never asked); a
    // live one outside the shape still throws.
    if (!laneMask.empty()) {
      if (!laneLive(i, offset.bits.size(), "loadTensor")) continue;
      if (!refStoreInside(inside, i, offset.bits.size(), "loadTensor"))
        THROW_EXCEPTION("reference lane: loadTensor coordinate outside the input's own shape");
    }
    const auto idx = static_cast<size_t>(refDecodeInt(offset.bits[i], DataType::INT64));
    out.bits[i] = idx < array.bits.size() ? array.bits[idx] : 0;
  }
  return out;
}

// (g) read-back of a real output this dispatch's own earlier stage already
// wrote (HasOutputRead): the mirror of loadTensor above, but sourced from
// stageOutputs/outputLayouts instead of suppliedInputs/inputLayouts, and
// addressed through the SAME inputs-then-outputs argument ordinal
// storeTensor already uses for this exact output (argumentStride/
// stridedElementOffset number kernel arguments inputs first, so `output`
// becomes inputLayouts.size() + output here exactly as it does there) --
// the value comes back at the output's own declared storage type (`array.
// type`), never widened or narrowed, since it is read exactly as it was
// stored.
RefValue RefLaneCore::loadOutputTensor(int output, const std::vector<RefValue>& coords) {
  if (output < 0 || static_cast<size_t>(output) >= stageOutputs.size())
    THROW_EXCEPTION("reference lane: loadOutputTensor output index out of range");
  // An output the harness did not seed with its array's prior content and no stage of this dispatch has stored to
  // has no content (the StableHLO lane's rule): THROW, never an assumed zero.
  if (static_cast<size_t>(output) >= stageOutputWritten.size() || stageOutputWritten[static_cast<size_t>(output)] == 0)
    THROW_EXCEPTION(("reference lane: loadOutputTensor reads output " + std::to_string(output) + " of row '" + rowName +
                     "', which has no prior content and no stage has written").c_str());
  const RefValue& array = stageOutputs[static_cast<size_t>(output)];
  if (coords.empty()) return array;
  const std::vector<LongType>& shape =
      static_cast<size_t>(output) < outputLayouts.size() ? outputLayouts[static_cast<size_t>(output)].shape : array.tile;
  const int argument = static_cast<int>(inputLayouts.size()) + output;
  SlotOperand descriptor;
  descriptor.shape = shape;
  descriptor.strides.assign(shape.size(), 0);  // unread: argumentStride supplies the real (dense C) value.
  const RefValue inside = coordinatesInside(*this, descriptor, argument, coords);
  if (laneMask.empty() && !refAllInside(inside))
    THROW_EXCEPTION("reference lane: loadOutputTensor coordinate outside the output's own shape");
  const RefValue offset = stridedElementOffset(*this, descriptor, argument, coords);
  RefValue out;
  out.type = array.type;
  out.role = RefRole::STORAGE;
  out.invocations = static_cast<LongType>(offset.bits.size());
  out.bits.resize(offset.bits.size());
  for (size_t i = 0; i < offset.bits.size(); ++i) {
    // loadTensor's PER_LANE rule: a dead invocation reads 0; a live one outside the shape throws.
    if (!laneMask.empty()) {
      if (!laneLive(i, offset.bits.size(), "loadOutputTensor")) continue;
      if (!refStoreInside(inside, i, offset.bits.size(), "loadOutputTensor"))
        THROW_EXCEPTION("reference lane: loadOutputTensor coordinate outside the output's own shape");
    }
    const auto idx = static_cast<size_t>(refDecodeInt(offset.bits[i], DataType::INT64));
    out.bits[i] = idx < array.bits.size() ? array.bits[idx] : 0;
  }
  return out;
}

void RefLaneCore::storeTensor(int output, const std::vector<RefValue>& coords, const RefValue& value) {
  if (output < 0 || static_cast<size_t>(output) >= stageOutputs.size())
    THROW_EXCEPTION("reference lane: storeTensor output index out of range");
  RefValue& array = stageOutputs[static_cast<size_t>(output)];
  stageOutputWritten[static_cast<size_t>(output)] = 1;
  const std::vector<LongType>& shape =
      static_cast<size_t>(output) < outputLayouts.size() ? outputLayouts[static_cast<size_t>(output)].shape : array.tile;
  // Design item 4's storeTensor checks. Role varies legitimately by
  // provenance (STORAGE straight from loadTensor or a NARROW, COMPUTE when a
  // cast's own narrow was a no-op because its compute type already equalled
  // the output's, TRUTH/POSITION for a boolean/index-producing row's own
  // result) -- RowDispatchTemplates.h's CAST/FILL/SCALAR_FILL emission always
  // narrows a value to the output's own declared type before writing it
  // (`if (type != outputType) value = e.narrow(...)`), so by the time any
  // store receives it, only `.type` is a reliable invariant to check, never
  // `.role`. refRequireToken names the row refRequireToken's own way;
  // refRequireStoreSpan is the element-count half of the same contract.
  refRequireToken(value.type == array.type, rowName, "STORE", DataTypeUtils::asString(array.type),
                  DataTypeUtils::asString(value.type));
  if (coords.empty()) {
    if (!laneMask.empty()) THROW_EXCEPTION("reference lane: a whole-tensor storeTensor inside a PER_LANE WHEN region");
    refRequireStoreSpan(value.bits.size(), array.bits.size(), "storeTensor");
    for (size_t i = 0; i < array.bits.size(); ++i) {
      const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
      array.bits[i] = refConvertElement(raw, value.type, array.type);
    }
    return;
  }
  const int argument = static_cast<int>(inputLayouts.size()) + output;
  SlotOperand descriptor;
  descriptor.shape = shape;
  descriptor.strides.assign(shape.size(), 0);  // unread: argumentStride supplies the real (dense C) value.
  const RefValue inside = coordinatesInside(*this, descriptor, argument, coords);
  const RefValue offset = stridedElementOffset(*this, descriptor, argument, coords);
  refRequireStoreSpan(value.bits.size(), offset.bits.size(), "storeTensor");
  for (size_t i = 0; i < offset.bits.size(); ++i) {
    // A dead invocation of an open PER_LANE region writes nothing (a masked store).
    if (!laneLive(i, offset.bits.size(), "storeTensor")) continue;
    if (!refStoreInside(inside, i, offset.bits.size(), "storeTensor")) continue;
    const auto idx = static_cast<size_t>(refDecodeInt(offset.bits[i], DataType::INT64));
    const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
    if (idx < array.bits.size()) array.bits[idx] = refConvertElement(raw, value.type, array.type);
  }
}

void RefLaneCore::storeTensorSlice(int output, const std::vector<RefValue>& coords, int axis, const RefValue& ordinal,
                                   const RefValue& value) {
  if (output < 0 || static_cast<size_t>(output) >= stageOutputs.size())
    THROW_EXCEPTION("reference lane: storeTensorSlice output index out of range");
  RefValue& array = stageOutputs[static_cast<size_t>(output)];
  stageOutputWritten[static_cast<size_t>(output)] = 1;
  const std::vector<LongType>& shape =
      static_cast<size_t>(output) < outputLayouts.size() ? outputLayouts[static_cast<size_t>(output)].shape : array.tile;
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    THROW_EXCEPTION("reference lane: storeTensorSlice slice axis out of range");
  refRequireToken(value.type == array.type, rowName, "STORE", DataTypeUtils::asString(array.type),
                  DataTypeUtils::asString(value.type));
  const auto encodeSliceWord = [&](uint64_t raw) -> uint64_t {
    return refConvertElement(raw, value.type, array.type);
  };
  if (ordinal.bits.empty()) THROW_EXCEPTION("reference lane: storeTensorSlice ordinal has no value");
  if (coords.empty()) {
    if (!laneMask.empty())
      THROW_EXCEPTION("reference lane: a whole-tensor storeTensorSlice inside a PER_LANE WHEN region");
    if (ordinal.bits.size() != 1)
      THROW_EXCEPTION("reference lane: whole-tensor storeTensorSlice expects scalar slice ordinal");
    const LongType sliceDim = shape[static_cast<size_t>(axis)];
    const LongType sliceIdx = refDecodeInt(ordinal.bits[0], ordinal.type);
    if (sliceIdx < 0 || sliceIdx >= sliceDim)
      THROW_EXCEPTION("reference lane: storeTensorSlice slice ordinal outside output extent");
    LongType strideAfter = 1;
    for (size_t a = static_cast<size_t>(axis) + 1; a < shape.size(); ++a) strideAfter *= shape[a];
    LongType sliceElements = 1;
    for (size_t a = 0; a < shape.size(); ++a)
      if (static_cast<int>(a) != axis) sliceElements *= shape[a];
    refRequireStoreSpan(value.bits.size(), static_cast<size_t>(sliceElements), "storeTensorSlice");
    for (LongType e = 0; e < sliceElements; ++e) {
      const LongType outer = e / strideAfter;
      const LongType inner = e % strideAfter;
      const size_t idx = static_cast<size_t>((outer * sliceDim + sliceIdx) * strideAfter + inner);
      const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : static_cast<size_t>(e)];
      if (idx < array.bits.size()) array.bits[idx] = encodeSliceWord(raw);
    }
    return;
  }
  std::vector<RefValue> fullCoords;
  if (coords.size() == shape.size()) {
    fullCoords = coords;
    fullCoords[static_cast<size_t>(axis)] = ordinal;
  } else if (coords.size() + 1 == shape.size()) {
    fullCoords.reserve(shape.size());
    for (size_t a = 0; a < static_cast<size_t>(axis); ++a) fullCoords.push_back(coords[a]);
    fullCoords.push_back(ordinal);
    for (size_t a = static_cast<size_t>(axis); a < coords.size(); ++a) fullCoords.push_back(coords[a]);
  } else {
    THROW_EXCEPTION("reference lane: storeTensorSlice coordinate rank mismatch");
  }
  const int argument = static_cast<int>(inputLayouts.size()) + output;
  SlotOperand descriptor;
  descriptor.shape = shape;
  descriptor.strides.assign(shape.size(), 0);
  const RefValue inside = coordinatesInside(*this, descriptor, argument, fullCoords);
  const RefValue offset = stridedElementOffset(*this, descriptor, argument, fullCoords);
  refRequireStoreSpan(value.bits.size(), offset.bits.size(), "storeTensorSlice");
  for (size_t i = 0; i < offset.bits.size(); ++i) {
    if (!laneLive(i, offset.bits.size(), "storeTensorSlice")) continue;
    if (!refStoreInside(inside, i, offset.bits.size(), "storeTensorSlice")) continue;
    const auto idx = static_cast<size_t>(refDecodeInt(offset.bits[i], DataType::INT64));
    const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
    if (idx < array.bits.size()) array.bits[idx] = encodeSliceWord(raw);
  }
}

// (g') The in-place write of an INPUT argument (HasInputWrite): storeTensor's mirror over suppliedInputs/inputLayouts,
// addressed through the same flat kernel-argument ordinal loadTensor uses for this input (`input` itself -- inputs
// first). The same checks storeTensor makes: the value is the input's own declared storage type (a store never
// converts silently), the whole-tensor form spans exactly the array, and a coordinate form writes nothing for an
// invocation outside the input's own shape (contract (g)'s store guard; see refAllInside). The ordinal is recorded so the harness can compare / publish the array.
void RefLaneCore::storeInputTensor(int input, const std::vector<RefValue>& coords, const RefValue& value) {
  if (input < 0 || static_cast<size_t>(input) >= suppliedInputs.size())
    THROW_EXCEPTION("reference lane: storeInputTensor input index out of range");
  RefValue& array = suppliedInputs[static_cast<size_t>(input)];
  const std::vector<LongType>& shape =
      static_cast<size_t>(input) < inputLayouts.size() ? inputLayouts[static_cast<size_t>(input)].shape : array.tile;
  refRequireToken(value.type == array.type, rowName, "STORE", DataTypeUtils::asString(array.type),
                  DataTypeUtils::asString(value.type));
  if (std::find(writtenInputs.begin(), writtenInputs.end(), input) == writtenInputs.end()) writtenInputs.push_back(input);
  if (coords.empty()) {
    if (!laneMask.empty())
      THROW_EXCEPTION("reference lane: a whole-tensor storeInputTensor inside a PER_LANE WHEN region");
    refRequireStoreSpan(value.bits.size(), array.bits.size(), "storeInputTensor");
    for (size_t i = 0; i < array.bits.size(); ++i) {
      const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
      array.bits[i] = refConvertElement(raw, value.type, array.type);
    }
    return;
  }
  SlotOperand descriptor;
  descriptor.shape = shape;
  descriptor.strides.assign(shape.size(), 0);  // unread: argumentStride supplies the real (dense C) value.
  const RefValue inside = coordinatesInside(*this, descriptor, input, coords);
  const RefValue offset = stridedElementOffset(*this, descriptor, input, coords);
  refRequireStoreSpan(value.bits.size(), offset.bits.size(), "storeInputTensor");
  for (size_t i = 0; i < offset.bits.size(); ++i) {
    if (!laneLive(i, offset.bits.size(), "storeInputTensor")) continue;
    if (!refStoreInside(inside, i, offset.bits.size(), "storeInputTensor")) continue;
    const auto idx = static_cast<size_t>(refDecodeInt(offset.bits[i], DataType::INT64));
    const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
    if (idx >= array.bits.size())
      THROW_EXCEPTION("reference lane: storeInputTensor element offset outside the input's own array");
    array.bits[idx] = refConvertElement(raw, value.type, array.type);
  }
}

void RefLaneCore::bindStream(int streamIndex, std::function<Value(Index, char)> load) {
  if (streamIndex < 0) return;
  if (boundStreams.size() <= static_cast<size_t>(streamIndex)) boundStreams.resize(static_cast<size_t>(streamIndex) + 1);
  boundStreams[static_cast<size_t>(streamIndex)] = std::move(load);
}

const std::function<RefValue(RefValue, char)>& RefLaneCore::stream(int index) const {
  static const std::function<RefValue(RefValue, char)> empty;
  if (index < 0 || static_cast<size_t>(index) >= boundStreams.size()) return empty;
  return boundStreams[static_cast<size_t>(index)];
}

RefValue RefLaneCore::mapPosition() const { return currentPosition; }

RefValue RefLaneCore::constant(LongType v) const {
  return RefValue::scalar(DataType::INT64, RefRole::POSITION, refEncodeInt(v, DataType::INT64));
}

RefValue RefLaneCore::add(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::INT64, RefRole::POSITION, [](double a, double b) { return a + b; },
                        [](int64_t a, int64_t b) { return a + b; });
}
RefValue RefLaneCore::subtract(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::INT64, RefRole::POSITION, [](double a, double b) { return a - b; },
                        [](int64_t a, int64_t b) { return a - b; });
}
RefValue RefLaneCore::multiply(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::INT64, RefRole::POSITION, [](double a, double b) { return a * b; },
                        [](int64_t a, int64_t b) { return a * b; });
}
RefValue RefLaneCore::divide(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::INT64, RefRole::POSITION,
                        [](double a, double b) { return b == 0.0 ? 0.0 : a / b; },
                        [](int64_t a, int64_t b) { return refIntDiv(a, b); });
}
RefValue RefLaneCore::remainder(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::INT64, RefRole::POSITION,
                        [](double a, double b) { return b == 0.0 ? a : std::fmod(a, b); },
                        [](int64_t a, int64_t b) { return refIntRem(a, b); });
}
RefValue RefLaneCore::less(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::BOOL, RefRole::TRUTH, [](double a, double b) { return a < b ? 1.0 : 0.0; },
                        [](int64_t a, int64_t b) { return a < b ? 1 : 0; });
}
// less()'s own sibling, the identical signed comparison (every position this
// lane compares is a non-negative row/key index, so signed vs unsigned never
// disagrees in range, and matching less()'s own convention is what keeps the
// oracle's truth value byte-identical to a real lane's).
RefValue RefLaneCore::lessEqual(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::BOOL, RefRole::TRUTH,
                        [](double a, double b) { return a <= b ? 1.0 : 0.0; },
                        [](int64_t a, int64_t b) { return a <= b ? 1 : 0; });
}
// AND/OR of two TRUTH (0/1) values, e.g. less()/lessEqual()'s own results.
RefValue RefLaneCore::logicalAnd(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::BOOL, RefRole::TRUTH,
                        [](double a, double b) { return (a != 0.0 && b != 0.0) ? 1.0 : 0.0; },
                        [](int64_t a, int64_t b) { return (a != 0 && b != 0) ? 1 : 0; });
}
RefValue RefLaneCore::logicalOr(RefValue lhs, RefValue rhs) const {
  return refApplyBinary(lhs, rhs, DataType::BOOL, RefRole::TRUTH,
                        [](double a, double b) { return (a != 0.0 || b != 0.0) ? 1.0 : 0.0; },
                        [](int64_t a, int64_t b) { return (a != 0 || b != 0) ? 1 : 0; });
}
RefValue RefLaneCore::select(RefValue condition, RefValue lhs, RefValue rhs) const {
  // RowDispatch.h section 5's index vocabulary has no logicalAnd: an index condition is a 0/1 integer, the
  // multiply-of-less chain coordinatesInside, PagedKvAppendTemplates.h and token_sample build, and every compiled
  // lane's select reads it as != 0 (CpuKernelExprLane, SpirvSimtLane, TritonExprLane). Only that integral POSITION
  // condition becomes a TRUTH here; the expression-level ExprOp SELECT (exprSelect) keeps refSelect's TRUTH/BOOL rule.
  if (condition.role == RefRole::POSITION && refIsIntegralType(condition.type))
    condition = refApplyUnary(condition, DataType::BOOL, RefRole::TRUTH,
                              [](double a) { return a != 0.0 ? 1.0 : 0.0; },
                              [](int64_t a) -> int64_t { return a != 0 ? 1 : 0; });
  // The index vocabulary computes in one integer type: add/multiply/divide above produce INT64 from any integral mix,
  // and every compiled lane unifies its index operands (CPU asIndex, Triton unifyIndices). An index read through
  // LaneIndexBridge keeps its storage width here (PagedKvAppendTemplates.h's INT32 page-table block against an INT64
  // constant), so two integral arms of different widths widen to the wider one, never narrow.
  const size_t lhsBytes = refIsIntegralType(lhs.type) ? DataTypeUtils::sizeOfElement(lhs.type) : 0;
  const size_t rhsBytes = refIsIntegralType(rhs.type) ? DataTypeUtils::sizeOfElement(rhs.type) : 0;
  // Equal widths of different signedness widen to INT64 only below 8 bytes; INT64 against UINT64 has no wider type,
  // so refSelect's operand-type check names it.
  if (lhs.type != rhs.type && lhsBytes > 0 && rhsBytes > 0 && (lhsBytes != rhsBytes || lhsBytes < 8)) {
    const DataType wide = lhsBytes > rhsBytes ? lhs.type : rhsBytes > lhsBytes ? rhs.type : DataType::INT64;
    const auto widen = [wide](const RefValue& arm) {
      return arm.type == wide ? arm
                              : refApplyUnary(arm, wide, arm.role, [](double a) { return a; },
                                              [](int64_t a) -> int64_t { return a; });
    };
    lhs = widen(lhs);
    rhs = widen(rhs);
  }
  return refSelect(rowName, condition, lhs, rhs);
}

// The row program's masked-score sentinel (OnlineSoftmaxTemplates.h
// softmaxMaskedScore): a COMPUTE-role scalar -inf in the lane's current
// compute type, the same RefValue::scalar(compute, RefRole::COMPUTE, ...)
// construction the constant-folding statements above already use.
RefValue RefLaneCore::negativeInfinity() const {
  return RefValue::scalar(compute, RefRole::COMPUTE,
                          refEncodeFloat(-std::numeric_limits<double>::infinity(), compute));
}

// scratchIndex is the stage-LOCAL slot DispatchIO::scratchSlot returns (a
// position in KernelStage::scratch, KernelTemplates.h); stageScratch is held by
// the plan's GLOBAL scratch ordinal. Remap through the current stage's list,
// the same local -> global binding every compiled lane performs when it builds
// a stage's argument table (CpuKernelExprLane / TritonKernelExprLane beginKernel).
static size_t refScratchOrdinal(const KernelStage& stage, size_t declared, int scratchIndex, const char* what) {
  if (scratchIndex < 0 || static_cast<size_t>(scratchIndex) >= stage.scratch.size())
    THROW_EXCEPTION((std::string("reference lane: ") + what + " slot " + std::to_string(scratchIndex) +
                     " is outside the stage's " + std::to_string(stage.scratch.size()) + " bound scratch")
                        .c_str());
  const int ordinal = stage.scratch[static_cast<size_t>(scratchIndex)];
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= declared)
    THROW_EXCEPTION((std::string("reference lane: ") + what + " names scratch ordinal " + std::to_string(ordinal) +
                     ", the plan declares " + std::to_string(declared))
                        .c_str());
  return static_cast<size_t>(ordinal);
}

RefValue RefLaneCore::loadScratch(int scratchIndex, RefValue element) {
  const RefValue& buffer =
      stageScratch[refScratchOrdinal(currentStage, stageScratch.size(), scratchIndex, "loadScratch")];
  const std::vector<LongType> offsets = flatOffsets({static_cast<LongType>(buffer.bits.size())}, {element});
  RefValue out;
  out.type = buffer.type;
  out.role = RefRole::COMPUTE;
  out.bits.resize(offsets.size());
  for (size_t i = 0; i < offsets.size(); ++i) {
    if (!laneLive(i, offsets.size(), "loadScratch")) continue;  // a dead PER_LANE invocation reads 0
    const size_t idx = static_cast<size_t>(offsets[i]);
    out.bits[i] = idx < buffer.bits.size() ? buffer.bits[idx] : 0;
  }
  return out;
}

void RefLaneCore::storeScratch(int scratchIndex, RefValue element, const RefValue& value) {
  RefValue& buffer = stageScratch[refScratchOrdinal(currentStage, stageScratch.size(), scratchIndex, "storeScratch")];
  const std::vector<LongType> offsets = flatOffsets({static_cast<LongType>(buffer.bits.size())}, {element});
  for (size_t i = 0; i < offsets.size(); ++i) {
    const size_t idx = static_cast<size_t>(offsets[i]);
    if (!laneLive(i, offsets.size(), "storeScratch")) continue;  // a dead PER_LANE invocation writes nothing
    const uint64_t raw = value.bits.empty() ? 0 : value.bits[value.bits.size() == 1 ? 0 : i];
    if (idx < buffer.bits.size()) buffer.bits[idx] = refConvertElement(raw, value.type, buffer.type);
  }
}

// ADR-0141 storage views across scratch (DispatchIO::retypeScratchEdge): a RefValue's bits already hold each element's
// exact storage-width pattern (ReferenceValue.h), so reinterpreting it at another type of that width is a relabel --
// whether it was loaded from a streamed scratch buffer or held whole in a whole-space scratch cell.
RefValue RefLaneCore::retypeScratch(const RefValue& value, DataType to) const {
  if (elementTypeInfo(value.type).storageBits != elementTypeInfo(to).storageBits)
    THROW_EXCEPTION(("reference lane: a scratch storage retype from " + DataTypeUtils::asString(value.type) + " to " +
                     DataTypeUtils::asString(to) + " changes the element width")
                        .c_str());
  RefValue out = value;
  out.type = to;
  return out;
}

// ── RefWholeLane: schedule regions ──────────────────────────────────────────

void RefWholeLane::positions(LongType extent, const std::function<void(Index)>& body) {
  // Restore the enclosing position afterward, mirroring RefStreamedLane::positions
  // below: a row that runs this schedule mid-dispatch (rather than only at
  // beginKernel) must not leave currentPosition stuck at constant(extent - 1) for
  // whatever OUTPUT_COORD read this same dispatch makes next.
  const RefValue enclosing = currentPosition;
  for (LongType i = 0; i < extent; ++i) {
    currentPosition = constant(i);
    body(currentPosition);
  }
  currentPosition = enclosing;
}
void RefWholeLane::leader(const std::function<void()>& body) { body(); }

// ExprOp::OUTPUT_COORD (exprOutputCoord above) reads lane.mapPosition()/row() for
// "this output element's own coordinate", on every lane that reaches it,
// including this one: kv_cache_update/kv_scatter (KvCacheStageHooks.h) and
// grid_sample/affine_grid (SpatialTransformStageHooks.h) all build their
// addressing through g.outputCoord(axis). RefStreamedLane's currentPosition is
// refreshed every invocation by runInvocations/positions() (RowDispatch.h
// section (e)/(j)); this lane has no equivalent per-dispatch refresh outside its
// own positions() above, which is a genuinely scalar, one-at-a-time schedule a
// different row shape opts into -- ordinary MAP and position-program dispatch
// (RowDispatchTemplates.h's emitKernelExprMap/emitPosition) never call it. Left
// unset, currentPosition stays whatever a PRIOR, unrelated dispatch happened to
// leave it: typically a stale one-element scalar from some other row's
// positions() loop. refRequireMatchingExtents (ReferenceArithmetic.h) accepts a
// one-element operand as a broadcastable scalar, so OUTPUT_COORD does not throw
// on that staleness -- it silently broadcasts the same wrong coordinate to every
// output element instead, exactly the MODE_DIVERGENCE signature those rows
// showed (nearly every element wrong, one matching only by coincidence, never a
// crash). beginKernel calls this so every dispatch starts with the real,
// whole-output flat position vector instead.
void RefWholeLane::primeOutputPosition() {
  // The stage's own positions (stageSpace): a stage writing a mutable input spans that input, not output 0.
  LongType total = 1;
  for (LongType extent : stageSpace) total *= extent;
  currentPosition = RefValue{};
  currentPosition.type = DataType::INT64;
  currentPosition.role = RefRole::POSITION;
  currentPosition.bits.resize(static_cast<size_t>(total));
  for (LongType i = 0; i < total; ++i)
    currentPosition.bits[static_cast<size_t>(i)] = refEncodeInt(i, DataType::INT64);
}

// ── RefWholeLane: scratch, whole-tensor form ────────────────────────────────

namespace {

// The cell a scratch access names: its Index is one INT64 value, the cell's number.
size_t refScratchCell(const RefValue& element, const char* what) {
  if (element.bits.size() != 1)
    THROW_EXCEPTION((std::string("reference lane: a whole-tensor scratch ") + what + " addresses one cell").c_str());
  const int64_t cell = refDecodeInt(element.bits[0], element.type == DataType::UNKNOWN ? DataType::INT64 : element.type);
  if (cell < 0) THROW_EXCEPTION((std::string("reference lane: a scratch ") + what + " names a negative cell").c_str());
  return static_cast<size_t>(cell);
}

}  // namespace

RefValue RefWholeLane::loadScratch(int scratchIndex, Index element) {
  const size_t ordinal = refScratchOrdinal(currentStage, stageScratch.size(), scratchIndex, "loadScratch");
  if (ordinal < wholeScratch.size() && element.bits.size() == 1) {
    const size_t cell = refScratchCell(element, "load");
    if (cell < wholeScratch[ordinal].size() && !wholeScratch[ordinal][cell].bits.empty()) {
      RefValue held = wholeScratch[ordinal][cell];
      held.role = RefRole::COMPUTE;
      return held;
    }
  }
  return RefLaneCore::loadScratch(scratchIndex, std::move(element));
}

void RefWholeLane::storeScratch(int scratchIndex, Index element, const Value& value) {
  if (value.bits.size() <= 1 && value.tile.empty()) {
    RefLaneCore::storeScratch(scratchIndex, std::move(element), value);
    return;
  }
  const size_t ordinal = refScratchOrdinal(currentStage, stageScratch.size(), scratchIndex, "storeScratch");
  const size_t cell = refScratchCell(element, "store");
  if (wholeScratch.size() <= ordinal) wholeScratch.resize(ordinal + 1);
  if (wholeScratch[ordinal].size() <= cell) wholeScratch[ordinal].resize(cell + 1);
  // The cell holds the tensor in the scratch's declared type, as a scalar store converts to it.
  const DataType declared = stageScratch[ordinal].type;
  RefValue held = value;
  if (declared != DataType::UNKNOWN && declared != value.type) {
    held.type = declared;
    for (size_t i = 0; i < held.bits.size(); ++i) held.bits[i] = refConvertElement(value.bits[i], value.type, declared);
  }
  wholeScratch[ordinal][cell] = std::move(held);
}

// ── RefWholeLane: the tensorized carried region ─────────────────────────────
//
// TensorizedCarriedRegion.h's provider over real element bits. The semantics are native's, and the streamed
// presentation of the same rows computes them through per-invocation scalar programs; KernelPrimitiveConformance and
// ReferenceLaneHarness compare the two bit for bit, so a primitive here is the one definition of a value a whole-tensor
// lane may hold. Arithmetic is the lane's own (refEncodeFloat / refEncodeInt over the decoded operands, as ADD and MUL
// statements run it): a float32 or float64 operation is one IEEE operation, an integer one wraps in its width.

namespace {

// Whether `value` is the whole tensor of `shape`: it holds that many elements and its own tile says so, or it carries no
// tile (an element-wise statement over a scalar and a shaped operand derives its tile from the shaped one, and a select
// of two scalars over a shaped predicate has none).
bool refHoldsShape(const RefValue& value, const std::vector<LongType>& shape) {
  if (value.bits.size() != static_cast<size_t>(elementsOf(shape))) return false;
  return value.tile == shape || value.tile.empty();
}

// A tensor of `shape` split along `axis` into outer * inner independent lines of `extent` positions each: element
// (o, j, i) lives at (o * extent + j) * inner + i.
struct RefAxisLines {
  size_t outer = 1;
  size_t extent = 0;
  size_t inner = 1;
  size_t at(size_t o, size_t j, size_t i) const { return (o * extent + j) * inner + i; }
};

RefAxisLines refAxisLines(const std::vector<LongType>& shape, size_t axis, const char* what) {
  if (axis >= shape.size())
    THROW_EXCEPTION((std::string("reference lane: the ") + what + " axis is out of range").c_str());
  RefAxisLines lines;
  for (size_t d = 0; d < axis; ++d) lines.outer *= static_cast<size_t>(shape[d]);
  lines.extent = static_cast<size_t>(shape[axis]);
  for (size_t d = axis + 1; d < shape.size(); ++d) lines.inner *= static_cast<size_t>(shape[d]);
  return lines;
}

RefValue refTensorLike(const RefValue& like, const std::vector<LongType>& shape, size_t elements) {
  RefValue out;
  out.type = like.type;
  out.role = like.role;
  out.tile = shape;
  out.bits.assign(elements, 0ULL);
  return out;
}

void refRequireWhole(const RefValue& value, const std::vector<LongType>& shape, const char* what) {
  if (!refHoldsShape(value, shape))
    THROW_EXCEPTION((std::string("reference lane: the ") + what + " operand is not the tensor of its declared shape").c_str());
}

// One step of an identity-seeded ADD or MUL fold in `type`.
uint64_t refSerialStep(bool product, uint64_t running, uint64_t element, DataType type) {
  if (refIsIntegralType(type)) {
    const uint64_t a = static_cast<uint64_t>(refDecodeInt(running, type));
    const uint64_t b = static_cast<uint64_t>(refDecodeInt(element, type));
    return refEncodeInt(static_cast<int64_t>(product ? a * b : a + b), type);
  }
  const double a = refDecodeFloat(running, type);
  const double b = refDecodeFloat(element, type);
  return refEncodeFloat(product ? a * b : a + b, type);
}

// What a sort orders by: one key per element, a NaN the greatest value.
struct RefOrderKey {
  bool nan = false;
  bool integral = false;
  bool unsignedOrder = false;
  double real = 0.0;
  int64_t whole = 0;
};

RefOrderKey refOrderKeyOf(uint64_t raw, DataType type) {
  RefOrderKey key;
  if (refIsIntegralType(type)) {
    key.integral = true;
    key.unsignedOrder = refIsUnsignedType(type);
    key.whole = refDecodeInt(raw, type);
  } else {
    key.real = refDecodeFloat(raw, type);
    key.nan = std::isnan(key.real);
  }
  return key;
}

// Whether `x` sorts strictly before `y` ascending: a NaN sorts after every number and not before another NaN, and the two
// zeros compare equal (a stable sort keeps their input order).
bool refOrderedBefore(const RefOrderKey& x, const RefOrderKey& y) {
  if (x.integral)
    return x.unsignedOrder ? static_cast<uint64_t>(x.whole) < static_cast<uint64_t>(y.whole) : x.whole < y.whole;
  if (x.nan) return false;
  if (y.nan) return true;
  return x.real < y.real;
}

std::vector<size_t> refStableOrder(const std::vector<RefOrderKey>& keys, bool descending) {
  std::vector<size_t> order(keys.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
    return descending ? refOrderedBefore(keys[y], keys[x]) : refOrderedBefore(keys[x], keys[y]);
  });
  return order;
}

}  // namespace

void RefWholeLane::tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
  if (value.type != type || !refHoldsShape(value, shape))
    THROW_EXCEPTION("reference lane: a tensorized carried value differs from its shape/type contract");
}
void RefWholeLane::tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
  if (index.type != DataType::INT64 || !refHoldsShape(index, shape))
    THROW_EXCEPTION("reference lane: a tensorized index differs from its shape/type contract");
}
std::vector<LongType> RefWholeLane::tensorizedIndexShape(const Value& index) const { return index.tile; }
RefValue RefWholeLane::tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) const {
  RefValue out;
  out.type = DataType::INT64;
  out.role = RefRole::POSITION;
  out.tile = shape;
  out.bits.assign(static_cast<size_t>(elementsOf(shape)), refEncodeInt(value, DataType::INT64));
  return out;
}
RefValue RefWholeLane::tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) const {
  if (scalar.bits.size() != 1) THROW_EXCEPTION("reference lane: a tensorized index broadcast takes one value");
  RefValue out = scalar;
  out.tile = shape;
  out.bits.assign(static_cast<size_t>(elementsOf(shape)), scalar.bits[0]);
  return out;
}
RefValue RefWholeLane::tensorizedIndexAdd(const Value& left, const Value& right) const { return add(left, right); }
RefValue RefWholeLane::tensorizedIndexScale(const Value& value, LongType scale) const {
  return multiply(value, constant(scale));
}
RefValue RefWholeLane::tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) const {
  if (elementsOf(shape) != 0) THROW_EXCEPTION("reference lane: a tensorized empty value holds no element");
  RefValue out;
  out.type = type;
  out.role = RefRole::COMPUTE;
  out.tile = shape;
  return out;
}
RefValue RefWholeLane::tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                                        const Value& offsets, const std::vector<LongType>& iterationShape,
                                        LongType sourceElements, LongType iterationElements) const {
  tensorizedCheckValue(source, sourceShape, type);
  tensorizedCheckIndex(offsets, iterationShape);
  if (static_cast<LongType>(source.bits.size()) != sourceElements ||
      static_cast<LongType>(offsets.bits.size()) != iterationElements)
    THROW_EXCEPTION("reference lane: a tensorized gather's element counts differ from its operands");
  RefValue out = refTensorLike(source, iterationShape, offsets.bits.size());
  for (size_t i = 0; i < offsets.bits.size(); ++i) {
    const int64_t at = refDecodeInt(offsets.bits[i], DataType::INT64);
    if (at < 0 || at >= sourceElements) THROW_EXCEPTION("reference lane: a tensorized gather reads outside its source");
    out.bits[i] = source.bits[static_cast<size_t>(at)];
  }
  return out;
}
RefValue RefWholeLane::tensorizedCoordinate(const std::vector<LongType>& shape, size_t axis) const {
  const RefAxisLines lines = refAxisLines(shape, axis, "tensorized coordinate");
  RefValue out;
  out.type = DataType::INT64;
  out.role = RefRole::POSITION;
  out.tile = shape;
  out.bits.assign(lines.outer * lines.extent * lines.inner, 0ULL);
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t j = 0; j < lines.extent; ++j)
      for (size_t i = 0; i < lines.inner; ++i)
        out.bits[lines.at(o, j, i)] = refEncodeInt(static_cast<int64_t>(j), DataType::INT64);
  return out;
}
RefValue RefWholeLane::tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape,
                                               DataType type, const Value& offsets,
                                               const std::vector<LongType>& iterationShape, const Value& updates,
                                               LongType sourceElements, LongType iterationElements) const {
  tensorizedCheckValue(source, sourceShape, type);
  tensorizedCheckValue(updates, iterationShape, type);
  tensorizedCheckIndex(offsets, iterationShape);
  if (static_cast<LongType>(source.bits.size()) != sourceElements ||
      static_cast<LongType>(offsets.bits.size()) != iterationElements)
    THROW_EXCEPTION("reference lane: a tensorized scatter's element counts differ from its operands");
  RefValue out = source;
  out.tile = sourceShape;
  std::vector<char> written(source.bits.size(), 0);
  for (size_t i = 0; i < offsets.bits.size(); ++i) {
    const int64_t at = refDecodeInt(offsets.bits[i], DataType::INT64);
    if (at < 0 || at >= sourceElements) THROW_EXCEPTION("reference lane: a tensorized scatter writes outside its source");
    if (written[static_cast<size_t>(at)] != 0)
      THROW_EXCEPTION("reference lane: a tensorized scatter writes one element twice, its coordinates are not unique");
    written[static_cast<size_t>(at)] = 1;
    out.bits[static_cast<size_t>(at)] = updates.bits[i];
  }
  return out;
}
RefWholeLane::Values RefWholeLane::tensorizedLoop(LongType rounds, Values carried, const LoopBody& body) const {
  if (rounds < 0) THROW_EXCEPTION("reference lane: a tensorized loop has negative extent");
  for (LongType round = 0; round < rounds; ++round) carried = body(carried, tensorizedIndexConstant({}, round));
  return carried;
}
RefValue RefWholeLane::padAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/, size_t axis,
                               LongType low, LongType high, const Value& padValue) const {
  refRequireWhole(value, shape, "padAxis");
  const RefAxisLines lines = refAxisLines(shape, axis, "padAxis");
  const LongType grown = shape[axis] + low + high;
  if (grown < 0) THROW_EXCEPTION("reference lane: padAxis crops past the axis extent");
  if (padValue.bits.empty()) THROW_EXCEPTION("reference lane: padAxis has no pad value");
  const uint64_t pad = refConvertElement(padValue.bits[0], padValue.type, value.type);
  std::vector<LongType> grownShape = shape;
  grownShape[axis] = grown;
  const size_t extent = static_cast<size_t>(grown);
  RefValue out = refTensorLike(value, grownShape, lines.outer * extent * lines.inner);
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t j = 0; j < extent; ++j) {
      const LongType from = static_cast<LongType>(j) - low;
      for (size_t i = 0; i < lines.inner; ++i)
        out.bits[(o * extent + j) * lines.inner + i] =
            from >= 0 && from < shape[axis] ? value.bits[lines.at(o, static_cast<size_t>(from), i)] : pad;
    }
  return out;
}
RefValue RefWholeLane::reverseAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/,
                                   size_t axis) const {
  refRequireWhole(value, shape, "reverseAxis");
  const RefAxisLines lines = refAxisLines(shape, axis, "reverseAxis");
  RefValue out = refTensorLike(value, shape, value.bits.size());
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t j = 0; j < lines.extent; ++j)
      for (size_t i = 0; i < lines.inner; ++i)
        out.bits[lines.at(o, j, i)] = value.bits[lines.at(o, lines.extent - 1 - j, i)];
  return out;
}
// The identity-seeded prefix scan native's helpers/cpu/prefix.cpp folds (the running value starts at the identity and
// every position folds one element), so a leading -0.0 scans to +0.0 under ADD: inclusive[j] = (identity op x_0) op ...
// op x_j, exclusive[j] = the same fold over x_0 .. x_{j-1}, `reverse` folding from the far end of each line.
RefValue RefWholeLane::sequentialScanAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/,
                                          size_t axis, ScanMonoid monoid, bool reverse, bool exclusive) const {
  if (monoid != ScanMonoid::ADD && monoid != ScanMonoid::MUL)
    THROW_EXCEPTION("reference lane: a serial scan is defined for ADD and MUL");
  refRequireWhole(value, shape, "scan");
  const RefAxisLines lines = refAxisLines(shape, axis, "scan");
  const bool product = monoid == ScanMonoid::MUL;
  const DataType held = value.type;
  const uint64_t identity = refIsIntegralType(held) ? refEncodeInt(product ? 1 : 0, held)
                                                    : refEncodeFloat(product ? 1.0 : 0.0, held);
  RefValue out = refTensorLike(value, shape, value.bits.size());
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t i = 0; i < lines.inner; ++i) {
      uint64_t running = identity;
      for (size_t step = 0; step < lines.extent; ++step) {
        const size_t at = lines.at(o, reverse ? lines.extent - 1 - step : step, i);
        if (exclusive) {
          out.bits[at] = running;
          running = refSerialStep(product, running, value.bits[at], held);
        } else {
          running = refSerialStep(product, running, value.bits[at], held);
          out.bits[at] = running;
        }
      }
    }
  return out;
}
// cumprodBpScan's recurrence over operands the hook has lagged (and flipped for a reverse row): S[0] = b[0] with no
// operation, so a -0.0 or an inf * 0 never reaches it, and S[k] = a[k] * S[k-1] + b[k], the multiply rounded to the
// element type before the add (scanProgramOfAffine's combineB; native is compiled -ffp-contract=off).
RefValue RefWholeLane::sequentialAffineScanAxis(const Value& a, const Value& b, const std::vector<LongType>& shape,
                                                DataType /*type*/, size_t axis) const {
  if (a.type != b.type) THROW_EXCEPTION("reference lane: an affine scan takes two operands of one type");
  refRequireWhole(a, shape, "affine scan");
  refRequireWhole(b, shape, "affine scan");
  const RefAxisLines lines = refAxisLines(shape, axis, "affine scan");
  RefValue out = refTensorLike(b, shape, b.bits.size());
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t i = 0; i < lines.inner; ++i) {
      uint64_t running = 0;
      for (size_t j = 0; j < lines.extent; ++j) {
        const size_t at = lines.at(o, j, i);
        if (j == 0) {
          running = b.bits[at];
        } else {
          const uint64_t scaled = refSerialStep(true, a.bits[at], running, a.type);
          running = refSerialStep(false, scaled, b.bits[at], a.type);
        }
        out.bits[at] = running;
      }
    }
  return out;
}
RefValue RefWholeLane::sortAxis(const Value& value, const std::vector<LongType>& shape, DataType /*type*/, size_t axis,
                                bool descending) const {
  refRequireWhole(value, shape, "sortAxis");
  const RefAxisLines lines = refAxisLines(shape, axis, "sortAxis");
  RefValue out = refTensorLike(value, shape, value.bits.size());
  std::vector<RefOrderKey> keys(lines.extent);
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t i = 0; i < lines.inner; ++i) {
      for (size_t j = 0; j < lines.extent; ++j) keys[j] = refOrderKeyOf(value.bits[lines.at(o, j, i)], value.type);
      const std::vector<size_t> order = refStableOrder(keys, descending);
      for (size_t j = 0; j < lines.extent; ++j) out.bits[lines.at(o, j, i)] = value.bits[lines.at(o, order[j], i)];
    }
  return out;
}
std::pair<RefValue, RefValue> RefWholeLane::sortPairsAxis(const Value& keys, const Value& payload,
                                                          const std::vector<LongType>& shape, DataType /*keyType*/,
                                                          DataType /*payloadType*/, size_t axis) const {
  refRequireWhole(keys, shape, "sortPairsAxis keys");
  refRequireWhole(payload, shape, "sortPairsAxis payload");
  const RefAxisLines lines = refAxisLines(shape, axis, "sortPairsAxis");
  RefValue sortedKeys = refTensorLike(keys, shape, keys.bits.size());
  RefValue sortedPayload = refTensorLike(payload, shape, payload.bits.size());
  std::vector<RefOrderKey> line(lines.extent);
  for (size_t o = 0; o < lines.outer; ++o)
    for (size_t i = 0; i < lines.inner; ++i) {
      for (size_t j = 0; j < lines.extent; ++j) line[j] = refOrderKeyOf(keys.bits[lines.at(o, j, i)], keys.type);
      const std::vector<size_t> order = refStableOrder(line, false);
      for (size_t j = 0; j < lines.extent; ++j) {
        sortedKeys.bits[lines.at(o, j, i)] = keys.bits[lines.at(o, order[j], i)];
        sortedPayload.bits[lines.at(o, j, i)] = payload.bits[lines.at(o, order[j], i)];
      }
    }
  return {sortedKeys, sortedPayload};
}

// The declarations are checked where they are made: a whole-tensor lane that loses one of these primitives would fall
// back to the central "has no serial scan primitive" / "no carried region" decline without a word, and the two
// presentations of this reference lane would stop being compared on the rows that need them.
static_assert(scan_stage::tensorized::HasSequentialScanAxis<RefWholeLane>::value &&
                  scan_stage::tensorized::HasSequentialAffineScanAxis<RefWholeLane>::value,
              "RefWholeLane must declare the serial scans: scansSequentially, sequentialScanAxis and "
              "sequentialAffineScanAxis");
static_assert(token_tensor::HasTokenRegion<RefWholeLane>::value,
              "RefWholeLane must declare the whole-space token region: the carried-region provider, sortAxis / "
              "sortPairsAxis and sequentialScanAxis / scansSequentially");

// ── RefStreamedLane: schedule regions + parallelChunks ──────────────────────

void RefStreamedLane::positions(LongType extent, const std::function<void(Index)>& body) {
  // A positions sweep spreads the row's work over its lanes: never inside a PER_LANE region.
  predicateRegions.requireRowUniform("reference_streamed", "a positions sweep");
  const RefValue enclosing = currentPosition;
  if (currentStage.lanes == 0) {
    currentPosition = row();
    body(currentPosition);
  } else {
    for (LongType i = 0; i < extent; ++i) {
      currentPosition = constant(i);
      body(currentPosition);
    }
  }
  currentPosition = enclosing;
}
void RefStreamedLane::leader(const std::function<void()>& body) {
  predicateRegions.requireRowUniform("reference_streamed", "a leader-only region");
  body();
}

void RefStreamedLane::runInvocations(LongType rows, const std::function<void()>& body) {
  for (LongType r = 0; r < rows; ++r) {
    currentRow = constant(r);
    currentPosition = currentRow;
    body();
  }
  currentRow = RefValue{};
  currentPosition = RefValue{};
}

RefValue RefStreamedLane::row() const {
  if (currentRow.empty()) THROW_EXCEPTION("RefStreamedLane: row() outside a running invocation");
  return currentRow;
}

std::vector<std::vector<RefValue>> RefStreamedLane::parallelChunks(
    LongType chunks, int width, const std::function<std::vector<RefValue>(LongType)>& foldBody) {
  predicateRegions.requireRowUniform("reference_streamed", "a chunked fold");
  std::vector<std::vector<RefValue>> result(static_cast<size_t>(std::max<LongType>(chunks, 0)));
  for (LongType t = 0; t < chunks; ++t) {
    std::vector<RefValue> state = foldBody(t);
    (void)width;
    result[static_cast<size_t>(t)] = std::move(state);
  }
  return result;
}

// ── ExprOp statements (shared: identical semantics on either lane) ────────

namespace {

template <typename Lane>
typename Lane::Value exprInput(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const int idx = args.node.index;
  if (idx < 0 || static_cast<size_t>(idx) >= lane.boundInputs.size())
    THROW_EXCEPTION("reference lane: INPUT ordinal out of range");
  return lane.boundInputs[static_cast<size_t>(idx)];
}

// A literal the walk already resolved (ExprStatementArgs::literal), for
// either a SCALAR_PARAM or a CONST_F node alike. ReferenceArithmetic.h's
// literalBits carries the position carrier's own always-INT64 width (ADR-0154
// -- matchPositionProgram's sentinel beside ExprOp::REDUCE_POSITION, or the
// finalize's threshold the folded INT64 accumulator compares against) through
// `literal.type` itself, never `lane.compute`'s ambient width, so this lane
// decides nothing beyond wrapping the already-resolved bits/type in its own
// Value.
template <typename Lane>
typename Lane::Value exprScalarParam(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const ExprLiteral& literal = args.resolvedLiteral();
  return RefValue::scalar(literal.type, RefRole::COMPUTE, literalBits(literal));
}

template <typename Lane>
typename Lane::Value exprConstF(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const ExprLiteral& literal = args.resolvedLiteral();
  return RefValue::scalar(literal.type, RefRole::COMPUTE, literalBits(literal));
}

// ExprOp::OUTPUT_COORD leaf (KernelExpr.h's own doc comment): the destination
// element's own coordinate along output axis `args.node.index` (0-based, in
// the output's own rank) -- (flatIndex / stride[axis]) % extent[axis] under
// the open stage's space (stageSpace: kernelspec::stageOutputShape, so a stage
// that writes a mutable input decomposes that input's shape, as CpuKernelExprLane's
// lane.stageSpace does), taken unscaled for exactly one axis, mirroring
// CpuKernelExprLane.cpp's kexprOutputCoord (kspecReadAxisCoordinate) for this
// lane's own Value. `lane.mapPosition()` is the same flat position POSITION_WORD
// would read (ReferenceKernelLane.h's own doc comment on mapPosition()); this
// leaf is lane-bound like INPUT/SCALAR_PARAM/POSITION_WORD (KernelExpr.h), so
// both RefWholeLane and RefStreamedLane state this one binding below rather
// than declining the whole row. Dual meaning like REDUCE_POSITION: the integer
// coordinate unchanged under an integral row, converted to the compute float
// type (never bit-reinterpreted) under a float row. A negative index counts from the end
// (kernelspec::exprOutputCoordAxis against that same shape), so outputCoord(-1) reads the last
// axis at any rank.
// The type a coordinate leaf (OUTPUT_COORD / OUTPUT_EXTENT) is held in: under an integral row, the integer type the
// typed plan holds the node in (args.held -- INT64 where the plan holds the coordinate as a position, never the
// narrower walk compute it would wrap in); under a float row the walk's compute, the coordinate converted, never
// bit-reinterpreted. The tag and the encoding below always name this one type.
template <typename Lane>
DataType refCoordinateLeafType(const Lane& lane, const ExprStatementArgs<RefValue>& args) {
  return lane.integral && args.held != DataType::UNKNOWN && refIsIntegralType(args.held) ? args.held : lane.compute;
}

template <typename Lane>
typename Lane::Value exprOutputCoord(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  if (lane.outputLayouts.empty() && lane.stageSpace.empty())
    THROW_EXCEPTION("reference lane: OUTPUT_COORD reached before the kernel bound an output shape");
  const std::vector<LongType>& shape = lane.stageSpace;
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("reference lane: OUTPUT_COORD axis out of range");
  const std::vector<LongType> strides = denseCStrides(shape);
  const LongType extent = shape[static_cast<size_t>(axis)];
  const LongType stride = strides[static_cast<size_t>(axis)];
  const RefValue pos = lane.mapPosition();
  const DataType held = refCoordinateLeafType(lane, args);
  RefValue out;
  out.type = held;
  out.role = lane.integral && args.position ? RefRole::POSITION : RefRole::COMPUTE;
  out.invocations = pos.invocations;
  out.bits.resize(pos.bits.size());
  for (size_t i = 0; i < pos.bits.size(); ++i) {
    const int64_t flat = refDecodeInt(pos.bits[i], pos.type);
    const int64_t coord = extent <= 1 ? 0 : (flat / stride) % extent;
    out.bits[i] = lane.integral ? refEncodeInt(coord, held) : refEncodeFloat(static_cast<double>(coord), held);
  }
  return out;
}

// ExprOp::OUTPUT_EXTENT leaf (KernelExpr.h's own doc comment): the extent of output axis `args.node.index`
// of the open stage's space -- the bound the coordinate exprOutputCoord above reads stays below -- under the
// same stageSpace, resolved by the same kernelspec::exprOutputCoordAxis, so a negative index counts from
// the end. The value is the same for every element, held as one element per position of the dispatch
// (lane.mapPosition()'s own vector, exactly the shape OUTPUT_COORD returns), so every consumer sees the
// operand extents it sees for a coordinate. Dual meaning like OUTPUT_COORD: the integer extent unchanged
// under an integral row, converted to the compute float type (never bit-reinterpreted) under a float row.
// Lane-bound like OUTPUT_COORD, so both RefWholeLane and RefStreamedLane state this one binding below.
template <typename Lane>
typename Lane::Value exprOutputExtent(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  if (lane.outputLayouts.empty() && lane.stageSpace.empty())
    THROW_EXCEPTION("reference lane: OUTPUT_EXTENT reached before the kernel bound an output shape");
  const std::vector<LongType>& shape = lane.stageSpace;
  const int axis = kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("reference lane: OUTPUT_EXTENT axis out of range");
  const LongType extent = shape[static_cast<size_t>(axis)];
  const RefValue pos = lane.mapPosition();
  const DataType held = refCoordinateLeafType(lane, args);
  RefValue out;
  out.type = held;
  out.role = lane.integral && args.position ? RefRole::POSITION : RefRole::COMPUTE;
  out.invocations = pos.invocations;
  out.bits.assign(pos.bits.size(), lane.integral ? refEncodeInt(extent, held)
                                                 : refEncodeFloat(static_cast<double>(extent), held));
  return out;
}

// ExprOp::SCALAR_INTEGRAL leaf (KernelExpr.h's own doc comment): runtime integral scalar `args.node.index` of the
// invocation, the call's exact INT64 value bindTypes bound (LaneTypes::integralScalars), read per invocation -- the
// interpreter's form of a runtime kernel argument. Held as the exact INT64 the typed plan states under every walk
// (KernelExpr.h): a POSITION under an integral row where the plan holds it as one, an INT64 COMPUTE value under a
// float row, which each consumer converts where it reads it (RefComputeScope::operand through the shared node policy),
// never rounded here. Held as one element per position of the dispatch, as OUTPUT_EXTENT is. The central planner
// declines a plan reading a slot the call does not bind, so an ordinal outside the bound values throws here.
template <typename Lane>
typename Lane::Value exprScalarIntegral(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const int ordinal = args.node.index;
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= lane.integralScalarValues.size())
    THROW_EXCEPTION("reference lane: SCALAR_INTEGRAL ordinal outside the invocation's bound integral scalars");
  const LongType value = lane.integralScalarValues[static_cast<size_t>(ordinal)];
  const RefValue pos = lane.mapPosition();
  const DataType held = args.held != DataType::UNKNOWN && refIsIntegralType(args.held) ? args.held : DataType::INT64;
  RefValue out;
  out.type = held;
  out.role = lane.integral && args.position ? RefRole::POSITION : RefRole::COMPUTE;
  out.invocations = pos.invocations;
  out.bits.assign(pos.bits.size(), refEncodeInt(value, held));
  return out;
}

// ExprOp::INPUT_GATHER leaf (KernelExpr.h's own doc comment): input
// `args.gatherInput` read at the per-axis coordinates the walk already
// evaluated (args.gatherCoords, one per axis of that input, in its own axis
// order), through the same addressed loadTensor every other read uses -- which
// THROWs on a coordinate outside the input, so the oracle never masks a body
// that left its padding unresolved. A float coordinate truncates toward zero
// into the INT64 position role, the conversion CpuKernelExprLane's (and
// Triton's, SPIR-V's, NVRTC's) kexprInputGather gives. The walk converts the
// stored value it returns (ExprGatherConversion), as for every lane.
template <typename Lane>
typename Lane::Value exprInputGather(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("reference lane: INPUT_GATHER reached with no gather coordinates bound");
  std::vector<RefValue> coords;
  coords.reserve(args.gatherCoords->size());
  for (const RefValue& coord : *args.gatherCoords) {
    RefValue index = coord;
    index.type = DataType::INT64;
    index.role = RefRole::POSITION;
    const bool integralCoord = DataTypeUtils::isZ(coord.type) || coord.type == DataType::BOOL;
    for (size_t i = 0; i < coord.bits.size(); ++i) {
      const int64_t v = integralCoord ? refDecodeInt(coord.bits[i], coord.type)
                                      : static_cast<int64_t>(std::trunc(refDecodeFloat(coord.bits[i], coord.type)));
      index.bits[i] = refEncodeInt(v, DataType::INT64);
    }
    coords.push_back(std::move(index));
  }
  return lane.loadTensor(args.gatherInput, coords);
}

// The type an integral statement computes and encodes its result in: the type the typed plan holds the node in
// (args.held -- INT64 for a node over positions, planExprWalk's positionValue, the type native holds that
// arithmetic in), never the narrower walk compute it would wrap in. A float walk (or a float-scoped node), and a
// plan that states no integer type, keep lane.compute. For every other node of an integral walk the plan holds
// lane.compute, so this is lane.compute there.
template <typename Lane>
DataType refStatementCompute(const Lane& lane, const ExprStatementArgs<RefValue>& args) {
  return lane.integral && args.held != DataType::UNKNOWN && refIsIntegralType(args.held) ? args.held : lane.compute;
}
// The role of that statement's result: POSITION exactly where the plan marks the node a position under an integral
// walk (the coordinate leaves' own rule), else COMPUTE.
template <typename Lane>
RefRole refStatementRole(const Lane& lane, const ExprStatementArgs<RefValue>& args) {
  return lane.integral && args.position ? RefRole::POSITION : RefRole::COMPUTE;
}
// The integer width a width-sensitive integral statement (SHL/SHR/MUL_HI) works at: the lane's own integer width
// when the statement computes in lane.compute, else the storage width of the held type it computes in.
template <typename Lane>
int refStatementIntegerWidth(const Lane& lane, DataType compute) {
  if (compute != lane.compute) return static_cast<int>(kernelspec::elementTypeInfo(compute).storageBits);
  return lane.integerWidth() > 0 ? lane.integerWidth() : 64;
}

template <typename Lane>
typename Lane::Value exprNeg(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "NEG");
  return refApplyUnary(*args.a, compute, refStatementRole(lane, args), [](double x) { return -x; },
                       [](int64_t x) { return -x; });
}
template <typename Lane>
typename Lane::Value exprAbs(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "ABS");
  // refDecodeInt (ReferenceValue.h) decodes UINT64 by reinterpreting its raw
  // bits as int64_t, so a value >= 2^63 arrives here already negative --
  // negating it again is wrong: an unsigned value's ABS is itself. Recover
  // its TRUE magnitude the same way exprCompare/exprShr below already do
  // (static_cast<uint64_t> of the int64_t decode is the original bit
  // pattern, exact) and skip the negation for that case; every other
  // integral type decodes non-negative already, so `x < 0` there means what
  // it says.
  const bool unsignedCompute = compute == DataType::UINT64;
  return refApplyUnary(*args.a, compute, refStatementRole(lane, args), [](double x) { return std::fabs(x); },
                       [unsignedCompute](int64_t x) -> int64_t {
                         if (unsignedCompute) return static_cast<int64_t>(static_cast<uint64_t>(x));
                         return x < 0 ? -x : x;
                       });
}
template <typename Lane>
typename Lane::Value exprSqrt(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "SQRT");
  return refApplyUnary(*args.a, compute, refStatementRole(lane, args), [](double x) { return std::sqrt(x); },
                       [](int64_t x) { return x; });
}
template <typename Lane>
typename Lane::Value exprNot(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  return refApplyUnary(*args.a, DataType::BOOL, RefRole::TRUTH, [](double x) { return x == 0.0 ? 1.0 : 0.0; },
                       [](int64_t x) { return x == 0 ? 1 : 0; });
}
template <typename Lane>
typename Lane::Value exprBitNot(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "BIT_NOT");
  return refApplyUnary(*args.a, compute, refStatementRole(lane, args), [](double x) { return x; },
                       [](int64_t x) { return ~x; });
}

template <typename Lane>
typename Lane::Value exprAdd(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "ADD");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "ADD");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "ADD");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double b) { return a + b; },
                        [](int64_t a, int64_t b) { return a + b; });
}
template <typename Lane>
typename Lane::Value exprSub(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "SUB");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "SUB");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "SUB");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double b) { return a - b; },
                        [](int64_t a, int64_t b) { return a - b; });
}
template <typename Lane>
typename Lane::Value exprMul(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "MUL");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "MUL");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "MUL");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double b) { return a * b; },
                        [](int64_t a, int64_t b) { return a * b; });
}
template <typename Lane>
typename Lane::Value exprDiv(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "DIV");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "DIV");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "DIV");
  // refIntDiv is signed C++ division; a UINT64 operand >= 2^63 decoded
  // through refDecodeInt already looks negative, so running it through
  // refIntDiv computes the wrong (signed) quotient. Recover both operands'
  // TRUE magnitude (static_cast<uint64_t>, exact bit-pattern recovery, the
  // same move exprAbs/exprCompare/exprShr use) and divide unsigned via
  // refUIntDiv instead; every other integral type is unaffected.
  const bool unsignedCompute = compute == DataType::UINT64;
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double b) { return a / b; },
                        [unsignedCompute](int64_t a, int64_t b) -> int64_t {
                          if (unsignedCompute)
                            return static_cast<int64_t>(refUIntDiv(static_cast<uint64_t>(a), static_cast<uint64_t>(b)));
                          return refIntDiv(a, b);
                        });
}
template <typename Lane>
typename Lane::Value exprSelect(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  return refSelect(lane.rowName, *args.a, *args.b, *args.c);
}
// ExprOp::FMA (contractFmaSumGraph's SERIAL_FMA K-step): this ground-truth
// lane never reaches contractFmaSumGraph through TensorOp::CONTRACT -- its
// own whole-tensor GEMM already calls refFma directly (see the acc =
// refFma(...) ascending-K fold below) -- but seal() still requires every
// ExprOp assigned on every real lane, so this statement exists for any OTHER
// caller that walks an explicit FMA node through the generic ExprOp path,
// reusing the exact same refFma the CONTRACT fold already trusts.
template <typename Lane>
typename Lane::Value exprFma(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "FMA");
  refRequireOperandTypesEqual(args.a->type, args.c->type, "FMA");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "FMA");
  refRequireAmbientCompute(args.b->type, args.b->role, lane.compute, "FMA");
  refRequireAmbientCompute(args.c->type, args.c->role, lane.compute, "FMA");
  return refApplyFma(*args.a, *args.b, *args.c, lane.compute);
}
template <typename Lane>
typename Lane::Value exprStorageRound(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const RefValue rounded = refConvert(*args.a, lane.storage, RefRole::STORAGE);
  return refConvert(rounded, lane.compute, RefRole::COMPUTE);
}

template <typename Lane>
typename Lane::Value exprCompare(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const ExprOp op = args.node.op;
  refRequireOperandTypesEqual(args.a->type, args.b->type, "CMP");
  // The walk's ordering (ExprStatementArgs::compare): FLOAT compares as IEEE
  // double (NaN false except CMP_NE, matching IEEE !=); otherwise isSigned()
  // decides which 64-bit C++ integer type the decoded operands compare as --
  // UNSIGNED matters for a UINT64 operand at or above 2^63, which a plain
  // int64_t decode-and-compare would otherwise order as negative.
  const ExprCompareOrder& order = args.compareOrder();
  if (order.isFloat()) {
    return refApplyCompare(*args.a, *args.b, RefRole::TRUTH,
                          [op](double a, double b) -> double {
                            switch (op) {
                              case ExprOp::CMP_LT: return a < b ? 1.0 : 0.0;
                              case ExprOp::CMP_LE: return a <= b ? 1.0 : 0.0;
                              case ExprOp::CMP_GT: return a > b ? 1.0 : 0.0;
                              case ExprOp::CMP_GE: return a >= b ? 1.0 : 0.0;
                              case ExprOp::CMP_EQ: return a == b ? 1.0 : 0.0;
                              default: return a != b ? 1.0 : 0.0;  // CMP_NE: true on NaN, as IEEE != is.
                            }
                          },
                          [](int64_t, int64_t) -> int64_t {
                            THROW_EXCEPTION("reference lane: exprCompare reached the int path under a FLOAT order");
                            return 0;
                          });
  }
  const bool isSigned = order.isSigned();
  return refApplyCompare(*args.a, *args.b, RefRole::TRUTH,
                        [](double, double) -> double {
                          THROW_EXCEPTION("reference lane: exprCompare reached the float path under an integer order");
                          return 0.0;
                        },
                        [op, isSigned](int64_t a, int64_t b) -> int64_t {
                          if (!isSigned) {
                            const uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
                            switch (op) {
                              case ExprOp::CMP_LT: return ua < ub ? 1 : 0;
                              case ExprOp::CMP_LE: return ua <= ub ? 1 : 0;
                              case ExprOp::CMP_GT: return ua > ub ? 1 : 0;
                              case ExprOp::CMP_GE: return ua >= ub ? 1 : 0;
                              case ExprOp::CMP_EQ: return ua == ub ? 1 : 0;
                              default: return ua != ub ? 1 : 0;
                            }
                          }
                          switch (op) {
                            case ExprOp::CMP_LT: return a < b ? 1 : 0;
                            case ExprOp::CMP_LE: return a <= b ? 1 : 0;
                            case ExprOp::CMP_GT: return a > b ? 1 : 0;
                            case ExprOp::CMP_GE: return a >= b ? 1 : 0;
                            case ExprOp::CMP_EQ: return a == b ? 1 : 0;
                            default: return a != b ? 1 : 0;
                          }
                        });
}

template <typename Lane>
typename Lane::Value exprLogical(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const bool isAnd = args.node.op == ExprOp::AND;
  refRequireOperandTypesEqual(args.a->type, args.b->type, isAnd ? "AND" : "OR");
  return refApplyBinary(*args.a, *args.b, DataType::BOOL, RefRole::TRUTH,
                        [isAnd](double a, double b) { return (isAnd ? (a != 0.0 && b != 0.0) : (a != 0.0 || b != 0.0)) ? 1.0 : 0.0; },
                        [isAnd](int64_t a, int64_t b) { return (isAnd ? (a != 0 && b != 0) : (a != 0 || b != 0)) ? 1 : 0; });
}

template <typename Lane>
typename Lane::Value exprBitwise(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const ExprOp op = args.node.op;
  refRequireOperandTypesEqual(args.a->type, args.b->type, "BITWISE");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "BITWISE");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "BITWISE");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double) { return a; },
                        [op](int64_t a, int64_t b) -> int64_t {
                          switch (op) {
                            case ExprOp::BIT_AND: return a & b;
                            case ExprOp::BIT_OR: return a | b;
                            default: return a ^ b;  // BIT_XOR
                          }
                        });
}

template <typename Lane>
typename Lane::Value exprShl(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  const int width = refStatementIntegerWidth(lane, compute);
  refRequireOperandTypesEqual(args.a->type, args.b->type, "SHL");
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "SHL");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "SHL");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double) { return a; },
                        [width](int64_t a, int64_t b) -> int64_t { return b >= width || b < 0 ? 0 : (a << b); });
}
template <typename Lane>
typename Lane::Value exprShr(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  const int width = refStatementIntegerWidth(lane, compute);
  const bool unsignedT = refIsUnsignedType(compute);
  refRequireOperandTypesEqual(args.a->type, args.b->type, "SHR");
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "SHR");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "SHR");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double) { return a; },
                        [width, unsignedT](int64_t a, int64_t b) -> int64_t {
                          if (b >= width || b < 0) return unsignedT ? 0 : (a < 0 ? -1 : 0);
                          if (unsignedT) {
                            const uint64_t mask = width >= 64 ? ~0ULL : ((1ULL << width) - 1);
                            return static_cast<int64_t>((static_cast<uint64_t>(a) & mask) >> b);
                          }
                          return a >> b;
                        });
}

template <typename Lane>
typename Lane::Value exprTruth(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const RefValue& x = *args.a;
  const bool integral = refIsIntegralType(x.type);
  RefValue out;
  out.type = DataType::BOOL;
  out.role = RefRole::TRUTH;
  out.invocations = x.invocations;
  out.tile = x.tile;
  out.bits.resize(x.bits.size());
  for (size_t i = 0; i < x.bits.size(); ++i) {
    const bool nonzero = integral ? refDecodeInt(x.bits[i], x.type) != 0 : refDecodeFloat(x.bits[i], x.type) != 0.0;
    out.bits[i] = refEncodeInt(nonzero ? 1 : 0, DataType::BOOL);
  }
  return out;
}

// ExprOp::CONVERT (ADR-0165 step 2): converts args.a from its own type to the
// node's target (exprConvertTarget). refConvert already dispatches
// conversionRuleOf(from, to) to the matching rule for every explicit cast;
// this is the only place the reference lane implements CONVERT.
template <typename Lane>
typename Lane::Value exprConvert(Lane&, const ExprStatementArgs<RefValue>& args) {
  return refConvert(*args.a, kernelspec::exprConvertTarget(args.node), RefRole::COMPUTE);
}

template <typename Lane>
typename Lane::Value exprLibmUnary(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const ExprOp op = args.node.op;
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "libm-unary");
  return displaceDeclaredLeaf(refApplyLibmUnary(*args.a, op, lane.compute), args.node, lane.compute);
}
template <typename Lane>
typename Lane::Value exprLibmBinary(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const ExprOp op = args.node.op;
  refRequireOperandTypesEqual(args.a->type, args.b->type, "libm-binary");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "libm-binary");
  refRequireAmbientCompute(args.b->type, args.b->role, lane.compute, "libm-binary");
  const DataType compute = lane.compute;
  // EXP_SCALED is its own independent oracle (refLibmExpScaled,
  // ReferenceArithmetic.h) -- it must never be routed through the native
  // libm authority, which would compare the composition under test against
  // native's own (possibly identically-biased) ExpScaled lowering instead
  // of an oracle computed independently of either.
  if (op == ExprOp::EXP_SCALED) {
    return refApplyBinary(*args.a, *args.b, compute, RefRole::COMPUTE,
                          [](double a, double b) { return refLibmExpScaled(a, b); },
                          [](int64_t a, int64_t) { return a; });
  }
  return refApplyLibmBinary(*args.a, *args.b, op, compute);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): the
// folded element's own position among just the row's reduced axes, 0-based,
// C order of those axes alone (KernelExpr.h's own doc comment on the enum
// value). Always INT64, role POSITION -- the position-carrier CONST_F
// literal this is always compared/selected against (exprConstF above)
// renders at that same fixed width regardless of lane.compute, so this leaf
// matches it directly, with no WIDEN/NARROW of its own needed.
//
// Two disjoint binding mechanisms exist, matching the two lanes' own
// TensorOp::REDUCE declaration (RefWholeLane EMITs, RefStreamedLane EXPANDs;
// ReferenceKernelLane.h's own doc comment on RefLaneCore's reduceFold*
// fields):
//  - RefStreamedLane's expanded fold (KernelTemplates.h's foldStep,
//    `e.lane.reduceFoldPosition = e.positions(start, f.lanes())`) binds
//    reduceFoldPosition directly, to the same per-chunk position Value
//    e.positions() already builds for the index-pair fold's own position
//    slot. Mirrors CpuKernelExprLane.cpp's kexprReduceOrdinal exactly: a bare
//    read-back, no further computation needed here.
//  - RefWholeLane's EMIT (KernelTemplates.h's emittedPass) has no per-element
//    loop position to read, so it binds the pass's own pre-reduction
//    reduceFoldShape/reduceFoldAxes instead (`e.lane.reduceFoldShape =
//    g.shape; e.lane.reduceFoldAxes = g.axes; e.lane.reduceFoldBound =
//    true;`) and leaves this leaf to build its own "arange over the reduced
//    axes" from them. Mirrors NnapiKernelExprLane.cpp's kexprReduceOrdinal
//    (:946) exactly -- same fullStride/reducedStride/positionAt fold --
//    generalized from NNAPI's INT32/FLOAT32 host-filled tensor (NNAPI has no
//    INT64 tensor type) to this lane's own native INT64 RefValue, since this
//    lane has no such type-availability constraint.
template <typename Lane>
typename Lane::Value exprReducePosition(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)args;
  if (lane.reduceFoldPosition.has_value()) return *lane.reduceFoldPosition;
  if (!lane.reduceFoldBound)
    THROW_EXCEPTION("reference lane: REDUCE_POSITION reached outside a REDUCE pass's own step/map");
  const std::vector<LongType>& shape = lane.reduceFoldShape;
  const std::vector<int>& axes = lane.reduceFoldAxes;
  if (axes.empty()) THROW_EXCEPTION("reference lane: REDUCE_POSITION reached with no reduced axes bound");
  const std::vector<LongType> fullStride = denseCStrides(shape);
  std::vector<LongType> axesExtents(axes.size());
  for (size_t k = 0; k < axes.size(); ++k) axesExtents[k] = shape.at(static_cast<size_t>(axes[k]));
  const std::vector<LongType> reducedStride = denseCStrides(axesExtents);
  RefValue out;
  out.type = DataType::INT64;
  out.role = RefRole::POSITION;
  out.tile = shape;
  out.bits.resize(static_cast<size_t>(elementsOf(shape)));
  for (size_t flat = 0; flat < out.bits.size(); ++flat) {
    LongType position = 0;
    for (size_t k = 0; k < axes.size(); ++k) {
      const size_t axis = static_cast<size_t>(axes[k]);
      const LongType coord =
          fullStride.at(axis) == 0 ? 0 : (static_cast<LongType>(flat) / fullStride.at(axis)) % shape.at(axis);
      position += coord * reducedStride[k];
    }
    out.bits[flat] = refEncodeInt(position, DataType::INT64);
  }
  return out;
}

// ── special-function / bit / loop primitives (specialMathExpr campaign) ───
//
// Each statement below calls NATIVE's own scalar implementation directly
// (sd::math::sd_lgamma / sd::ops::helpers::diGammaScalar / polyGammaScalar /
// sd::math::sd_igamma / sd_igammac / sd::math::p_remainder, or a plain scalar
// restatement of a documented native algorithm -- refMulHi64,
// refBitcastTarget), never the shared
// KernelExprMath.cpp composition (composeLgamma/composeDigamma/
// composePolygamma/composeIgamma/composeIgammac/
// composeRemainderIntegral/composeRotl/...) every OTHER lane maps/composes
// into: this ground-truth lane must disagree with a buggy composition, not
// reproduce it, exactly as EXP_SCALED's own statement above already does.
// FAST_EXP / FAST_EXP_APPROX are the exception: their composition IS the
// contract for a lane without a hardware fast exponential (KernelExpr.h).

// Portable 64x64 -> 128-bit unsigned widening multiply, high half. The
// project avoids __int128 because CUDA device code cannot use it
// (PermutationTemplates.h's own doc comment on permutationOffset); this is
// the same 32-bit-limb (Knuth) decomposition, used here purely on the host.
uint64_t refMulHi64(uint64_t a, uint64_t b) {
  const uint64_t aLo = a & 0xffffffffULL, aHi = a >> 32;
  const uint64_t bLo = b & 0xffffffffULL, bHi = b >> 32;
  const uint64_t lo = aLo * bLo;
  const uint64_t mid1 = aHi * bLo;
  const uint64_t mid2 = aLo * bHi;
  const uint64_t hi = aHi * bHi;
  const uint64_t carry = ((lo >> 32) + (mid1 & 0xffffffffULL) + (mid2 & 0xffffffffULL)) >> 32;
  return hi + (mid1 >> 32) + (mid2 >> 32) + carry;
}

// ExprOp::POSITION_WORD leaf (KernelExpr.h's own doc comment; ADR-0141 RNG
// contract, ADR-0126): the destination element's own flat linear output
// index (the same value lane.mapPosition() already gives exprOutputCoord
// above), split into two 32-bit words -- node.index 0 selects the low word,
// 1 the high word -- and zero-extended (never sign-extended) into the row's
// own integral compute type, mirroring CpuKernelExprLane.cpp's
// kexprPositionWord (kspecPositionWord): "one zero-extended 32-bit word,
// even in a 64-bit integral domain." Lane-bound like INPUT/SCALAR_PARAM/
// OUTPUT_COORD, so both RefWholeLane and RefStreamedLane state this one
// binding directly rather than declining the whole row.
template <typename Lane>
typename Lane::Value exprPositionWord(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const int word = args.node.index;
  if (word != 0 && word != 1) THROW_EXCEPTION("reference lane: POSITION_WORD selects word 0 (low) or 1 (high)");
  const RefValue pos = lane.mapPosition();
  RefValue out;
  out.type = lane.compute;
  out.role = RefRole::COMPUTE;
  out.invocations = pos.invocations;
  out.bits.resize(pos.bits.size());
  for (size_t i = 0; i < pos.bits.size(); ++i) {
    const uint64_t flat = static_cast<uint64_t>(refDecodeInt(pos.bits[i], pos.type));
    const uint32_t halfWord = static_cast<uint32_t>(word == 0 ? flat : (flat >> 32));
    out.bits[i] = refEncodeInt(static_cast<int64_t>(static_cast<uint64_t>(halfWord)), lane.compute);
  }
  return out;
}

// ExprOp::MUL_HI (KernelExpr.h's own doc comment): high half of the full
// 2*bits(T)-bit product of a*b, both operands zero-extended first
// (unsigned widening multiply regardless of T's own signedness) --
// matching RandomGenerator::philoxBlock's 32x32->64 step. width <= 32 fits
// the full product in a uint64_t directly; width == 64 needs refMulHi64's
// 128-bit-equivalent high half.
template <typename Lane>
typename Lane::Value exprMulHi(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  const DataType compute = refStatementCompute(lane, args);
  const int width = refStatementIntegerWidth(lane, compute);
  refRequireOperandTypesEqual(args.a->type, args.b->type, "MUL_HI");
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "MUL_HI");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "MUL_HI");
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args), [](double a, double) { return a; },
                        [width](int64_t a, int64_t b) -> int64_t {
                          const uint64_t mask = width >= 64 ? ~0ULL : ((1ULL << width) - 1);
                          const uint64_t ua = static_cast<uint64_t>(a) & mask;
                          const uint64_t ub = static_cast<uint64_t>(b) & mask;
                          if (width >= 64) return static_cast<int64_t>(refMulHi64(ua, ub));
                          return static_cast<int64_t>((ua * ub) >> width);
                        });
}

// Runs `scalar` at the C++ type of a floating compute type's accumulator (FLOAT32 -> float, DOUBLE ->
// double: FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32, whose codomain is SD_NATIVE_FLOAT_TYPES) and returns
// the result in the oracle's double domain. `scalar` is a generic callable taking a zero of AccT, so one
// body states native's scalar math at both widths.
template <typename AccT, typename Scalar>
double refScalarAt(Scalar& scalar) {
  return static_cast<double>(scalar(AccT{}));
}
template <typename Scalar>
double refAtComputeWidth(DataType computeType, Scalar scalar) {
  const DataType accumulator = doubleOrFloat32Accumulator(computeType);
  double value = 0.0;
  BUILD_SINGLE_SELECTOR(accumulator, value = refScalarAt, (scalar), SD_NATIVE_FLOAT_TYPES);
  return value;
}

// ExprOp::REMAINDER (KernelExpr.h's own doc comment): platformmath.h's own
// sd::math::p_remainder<T> -- called directly at the row's own compute
// width, never re-derived and never KernelExprMath.cpp's
// composeRemainderFloat/composeRemainderIntegral. p_remainder<T>'s float
// specializations call remainderf/remainder (platformmath.h:796-818); its
// generic integral template (platformmath.h:828-859) is exact-in-T ties-to-
// even built from truncating / and %, with power==-1 forced to 0 and
// power==0 returning value unchanged, matching p_fmod's convention. Calling
// it at int64_t/uint64_t (rather than the narrower storage width) is safe:
// value and power are already sign/zero-extended into that range by
// refDecodeInt, ordinary truncating division/remainder is width-invariant
// once no overflow occurs, and the only width-sensitive case -- T::MIN /
// (T)-1 overflowing at T's own width -- is exactly the power==-1 branch,
// which short-circuits before any division regardless of width.
template <typename Lane>
typename Lane::Value exprRemainder(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireOperandTypesEqual(args.a->type, args.b->type, "REMAINDER");
  const DataType compute = refStatementCompute(lane, args);
  refRequireAmbientCompute(args.a->type, args.a->role, compute, "REMAINDER");
  refRequireAmbientCompute(args.b->type, args.b->role, compute, "REMAINDER");
  // UINT64 recovers its TRUE magnitude before dividing, the same move
  // exprDiv/exprAbs/exprCompare/exprShr above already use.
  const bool unsignedCompute = compute == DataType::UINT64;
  return refApplyBinary(*args.a, *args.b, compute, refStatementRole(lane, args),
                        [compute](double a, double b) {
                          return refAtComputeWidth(compute, [a, b](auto acc) {
                            using AccT = decltype(acc);
                            return sd::math::p_remainder<AccT>(static_cast<AccT>(a), static_cast<AccT>(b));
                          });
                        },
                        [unsignedCompute](int64_t a, int64_t b) -> int64_t {
                          if (unsignedCompute)
                            return static_cast<int64_t>(sd::math::p_remainder<uint64_t>(
                                static_cast<uint64_t>(a), static_cast<uint64_t>(b)));
                          return sd::math::p_remainder<int64_t>(a, b);
                        });
}

// ExprOp::BITCAST (KernelExpr.h's own doc comment): the same-width value in
// the opposite representation, no numeric conversion. A RefValue's own
// `bits` slot already holds the exact storage-width bit pattern
// (ReferenceValue.h's own header comment), so the oracle's bit_cast is
// simply a type relabel with no bit movement. refBitcastTarget is
// ElementTypeTable.h's kspecBitcastResultType (16/32/64-bit
// widths only, float<->int target chosen by width alone -- a 16-bit int
// always bitcasts to HALF, never BFLOAT16, the rule MlirNarrowing.h's
// kspecBitcastElement applies); a width with no IEEE counterpart (e.g.
// FLOAT8) throws exactly as CpuKernelExprLane.cpp's kexprBitcast does.
DataType refBitcastTarget(DataType from) {
  const DataType target = kspecBitcastResultType(from);
  if (target == DataType::UNKNOWN)
    THROW_EXCEPTION("reference lane: BITCAST needs a same-width IEEE representation");
  return target;
}
template <typename Lane>
typename Lane::Value exprBitcast(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  (void)lane;
  const RefValue& x = *args.a;
  RefValue out;
  out.type = refBitcastTarget(x.type);
  out.role = RefRole::COMPUTE;
  out.invocations = x.invocations;
  out.tile = x.tile;
  out.bits = x.bits;
  return out;
}

// LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC (specialMathExpr campaign): each
// evaluates native's own scalar implementation at the row's ambient
// compute width (FLOAT32 or DOUBLE -- refRequireLibmCompute's existing
// contract, ReferenceLibmAuthority.h), never the shared ExprGraph
// composition (composeLgamma/composeDigamma/composePolygamma/composeIgamma/
// composeIgammac, KernelExprMath.cpp) every other composing lane reuses.
// LGAMMA, DIGAMMA, POLYGAMMA, IGAMMA and IGAMMAC go through the libm authority
// (refApplyLibmUnary/Binary, ReferenceLibmAuthority.h): their scalar
// implementation calls exp/log inside it, and native evaluates it on the
// artifact's device, so the authority evaluates it there as well.
template <typename Lane>
typename Lane::Value exprLgamma(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireLibmCompute(lane.compute, "LGAMMA");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "LGAMMA");
  return refApplyLibmUnary(*args.a, ExprOp::LGAMMA, lane.compute);
}
template <typename Lane>
typename Lane::Value exprDigamma(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireLibmCompute(lane.compute, "DIGAMMA");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "DIGAMMA");
  return refApplyLibmUnary(*args.a, ExprOp::DIGAMMA, lane.compute);
}
template <typename Lane>
typename Lane::Value exprPolygamma(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireLibmCompute(lane.compute, "POLYGAMMA");
  refRequireOperandTypesEqual(args.a->type, args.b->type, "POLYGAMMA");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "POLYGAMMA");
  refRequireAmbientCompute(args.b->type, args.b->role, lane.compute, "POLYGAMMA");
  return refApplyLibmBinary(*args.a, *args.b, ExprOp::POLYGAMMA, lane.compute);
}
template <typename Lane>
typename Lane::Value exprIgamma(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireLibmCompute(lane.compute, "IGAMMA");
  refRequireOperandTypesEqual(args.a->type, args.b->type, "IGAMMA");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "IGAMMA");
  refRequireAmbientCompute(args.b->type, args.b->role, lane.compute, "IGAMMA");
  return refApplyLibmBinary(*args.a, *args.b, ExprOp::IGAMMA, lane.compute);
}
template <typename Lane>
typename Lane::Value exprIgammac(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  refRequireLibmCompute(lane.compute, "IGAMMAC");
  refRequireOperandTypesEqual(args.a->type, args.b->type, "IGAMMAC");
  refRequireAmbientCompute(args.a->type, args.a->role, lane.compute, "IGAMMAC");
  refRequireAmbientCompute(args.b->type, args.b->role, lane.compute, "IGAMMAC");
  return refApplyLibmBinary(*args.a, *args.b, ExprOp::IGAMMAC, lane.compute);
}

// ExprOp::BOUNDED_LOOP (KernelExpr.h's own doc comment): the shared
// fixed-cap, per-element masked loop construct. Mirrors
// CpuKernelExprLane.cpp's kexprBoundedLoop contract/hook names
// (loopInitial/loopOutputs/loopStep/loopCap). Every element runs the scalar
// loop a compiled lane opens for it (CpuKernelExprLane.cpp's scf::WhileOp,
// NvrtcKernelExprLane.h's `for`):
//
//   carried = initial;
//   for (round = 0; round < cap; ++round) {
//     (next, stillOpen) = step(carried);
//     carried = next;         // the round's update is committed,
//     if (!stillOpen) break;  // then the flag decides whether another round runs
//   }
//
// This lane's RefValue already packs every lane/element into one call, so
// those loops run together: `running` holds, per element, whether its own
// loop has reached the current round. A round's update is committed only
// where `running` held when the round began (an explicit vectorized SELECT,
// like MlxKernelExprLane.cpp's kexprBoundedLoop and
// StableHloKernelExprEmitter.cpp's stableHloBoundedLoop), and the round's own
// flag folds into `running` afterwards. The round in which an element's flag
// goes false therefore still counts, and that element's carried values stay
// bit-identical from then on. The loop ends at the cap or once no element is
// running.
// LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC above call native directly instead
// of composing through BOUNDED_LOOP; the programs that reach this statement
// build the node themselves (VisionEmbeddingMergeStageHooks.h's prefix count,
// TransientElementwiseRow.cpp's loop primitive row), and the primitive is
// mapped explicitly in buildExprTable below.
template <typename Lane>
typename Lane::Value exprBoundedLoop(Lane& lane, const ExprStatementArgs<RefValue>& args) {
  if (args.loopInitial == nullptr || args.loopOutputs == nullptr || !args.loopStep || args.loopCap < 0)
    THROW_EXCEPTION("reference lane: BOUNDED_LOOP needs state, outputs, step and a nonnegative cap");
  std::vector<RefValue> carried = *args.loopInitial;
  const size_t k = carried.size();
  // Every element's loop reaches its first round.
  RefValue running = RefValue::scalar(DataType::BOOL, RefRole::TRUTH, refEncodeInt(1, DataType::BOOL));
  for (int64_t round = 0; round < args.loopCap; ++round) {
    std::vector<RefValue> next = args.loopStep(carried);
    if (next.size() != k + 1)
      THROW_EXCEPTION("reference lane: BOUNDED_LOOP step must return its carried values plus one boolean predicate");
    if (next.back().type != DataType::BOOL)
      THROW_EXCEPTION("reference lane: BOUNDED_LOOP step's trailing predicate must be BOOL");
    const RefValue stillOpen = next.back();
    refRequireToken(stillOpen.role == RefRole::TRUTH, lane.rowName, "BOUNDED_LOOP_PREDICATE", "TRUTH role, BOOL type",
                    std::string(refRoleName(stillOpen.role)) + " role, " + DataTypeUtils::asString(stillOpen.type) +
                        " type");
    const std::vector<RefValue> nextCarried(next.begin(), next.end() - 1);
    refRequireCarriedTypesPreserved("BOUNDED_LOOP", carried, nextCarried);
    for (size_t slot = 0; slot < k; ++slot)
      carried[slot] = refSelect(lane.rowName, running, nextCarried[slot], carried[slot]);
    running = lane.logicalAnd(stillOpen, running);
    if (std::none_of(running.bits.begin(), running.bits.end(),
                     [](uint64_t bit) { return refDecodeInt(bit, DataType::BOOL) != 0; }))
      break;
  }
  *args.loopOutputs = carried;
  return RefValue{};
}

// A computeType-annotated node (KernelExpr.h: any other element type requires
// that compute type) runs its own statement with the lane rescoped to that exact
// type, exactly like every other lane's node policy (ADR-0154,
// NodePolicyTemplates.h) -- CpuKernelExprLane.cpp's CpuComputeScope and
// MlxKernelExprLane.cpp's MlxComputeScope are this same Scope for their own
// Value type. buildExprTable registers it through scopedComputeNodePolicy, the
// policy adapter KernelExprEmitter.h's legality() looks for on every
// computeType/noContraction node: a computeType override is nothing more than
// "run this one statement at node.computeType instead of lane.compute", which
// this lane's own refConvert does for every other conversion.
//
// A float computeType is a floating precision scope, and it is meaningful inside an
// INTEGRAL walk too (MlxKernelExprLane.cpp's MlxComputeScope carries the same
// contract): exprIntegralComposition (KernelExprMath.cpp)
// emits POW/ATAN2/EXP/LOG/... at a non-float storage as the float32
// primitive tagged computeType FLOAT32, mirroring native's generic
// platformmath.h `p_pow<T>`, which itself narrows through
// sd::sd_cast<float, T> (SATURATING_FLOAT_TO_INT), not a raw
// static_cast<T>(powf(...)). So inside an integral walk, such a node converts
// its integer operands into the scoped float type and runs the statement
// floating; the function-boundary family's own narrow back to the outer
// lane's integral compute type is two explicit ExprOp::CONVERT nodes
// (composeIntegralFloatReturn, KernelExprMath.cpp -- ADR-0165 step 2), each
// handled by this lane's own exprConvert/refConvert, not by this scope's
// result() -- see result()'s own doc comment below.
template <typename Lane>
struct RefComputeScope : kernelspec::DefaultComputeScope<Lane> {
  using Value = typename Lane::Value;
  using Args = ExprStatementArgs<Value>;

  static bool passThrough(const Lane&, const ExprNode& node) { return node.computeType == DataType::UNKNOWN; }
  static void scope(Lane& scoped, const Lane&, const ExprNode& node) {
    const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(node.computeType);
    scoped.compute = node.computeType;
    scoped.integral = !info.isFloat();
    scoped.computeValueBits = static_cast<int>(info.storageBits);
  }
  static void scopeAdmission(Lane& scoped, const Lane& outer, const ExprNode& node) { scope(scoped, outer, node); }
  // Matches MlxComputeScope's own operand()/result() pairing: a floating-kind
  // operand is always rescoped; an integral-kind operand is rescoped only
  // when the outer walk itself is integral (a real integer operand being
  // promoted into the float scope) -- inside a floating walk an
  // integral-typed operand is a POSITION/TRUTH value, always decoded through
  // its own integral path regardless of lane.compute, and must pass through
  // unconverted (refRequireAmbientCompute's own exemption, mirrored here).
  // An unscoped node reaches operand() only through the shared policy's passThrough branch, where the typed plan
  // reads operand `child` in another type than it holds (INT64 beside a position, KernelExprTyping.cpp): converted
  // to exactly that type, never to scoped.compute (there the narrow walk type, which would narrow the INT64 read).
  // An integer operand of a scoped node the plan reads as another integer converts to that integer, in a float walk
  // too: a BITCAST's signed pattern under an INT64 or unsigned scope (ExprGraphConversionLane::bitcast types the node
  // signed and its consumers are scoped nodes that read it in their own scope -- quantize's halfByte SHR,
  // fp8_dequantize's bit_or). Integer to integer extends or wraps by the source's signedness (refConvert). result()
  // passes child -1, which names no operand slot, so only the rules below it apply there.
  static Value operand(Lane& scoped, const Lane& outer, const Args& args, int32_t child, const Value& value) {
    const DataType planned = child >= 0 ? args.operandTypeOf(child == args.node.a ? 0 : child == args.node.b ? 1 : 2)
                                        : DataType::UNKNOWN;
    if (child >= 0 && args.node.computeType == DataType::UNKNOWN) return refConvert(value, planned, RefRole::COMPUTE);
    if (planned != DataType::UNKNOWN && planned != value.type && refIsIntegralType(value.type) &&
        refIsIntegralType(planned))
      return refConvert(value, planned, RefRole::COMPUTE);
    if (refIsIntegralType(value.type) && !outer.integral) return value;
    return refConvert(value, scoped.compute, RefRole::COMPUTE);
  }
  // result() narrows nothing (ADR-0165 step 2): the function-boundary
  // family's own float-scoped node (this statement's `value`) feeds an
  // explicit CONVERT(storage) node the walk builds in-graph
  // (composeIntegralFloatReturn), which this lane's exprConvert
  // narrows through refSaturatingFloatToInt -- converting here too would
  // narrow the same value twice. result() always just re-stamps the
  // already-computed value at scoped.compute, in an integral outer walk as
  // in a floating one.
  static Value result(Lane& scoped, const Lane& outer, const Args& args, Value value) {
    if (args.booleanResult) return value;  // a predicate holds no float to convert
    return operand(scoped, outer, args, -1, value);
  }
};

template <typename Lane>
ExprLaneTable<Lane> buildExprTable() {
  ExprLaneTable<Lane> table;
  // everyNode: an unscoped node passes through the policy too, so an operand the typed plan reads in another type than
  // its child holds (INT64 beside a position) is converted (NodePolicyTemplates.h's passThrough branch).
  kernelspec::scopedComputeNodePolicy<Lane, RefComputeScope<Lane>>(table, /*everyNode=*/true);
  table.map(ExprOp::INPUT, exprInput<Lane>)
      .map(ExprOp::SCALAR_PARAM, exprScalarParam<Lane>)
      .map(ExprOp::CONST_F, exprConstF<Lane>)
      .map(ExprOp::OUTPUT_COORD, exprOutputCoord<Lane>)
      .map(ExprOp::OUTPUT_EXTENT, exprOutputExtent<Lane>)
      .map(ExprOp::SCALAR_INTEGRAL, exprScalarIntegral<Lane>)
      .map(ExprOp::INPUT_GATHER, exprInputGather<Lane>)
      .map(ExprOp::NEG, exprNeg<Lane>)
      .map(ExprOp::ABS, exprAbs<Lane>)
      .map(ExprOp::SQRT, exprSqrt<Lane>)
      .map(ExprOp::NOT, exprNot<Lane>)
      .map(ExprOp::BIT_NOT, exprBitNot<Lane>)
      .map(ExprOp::ADD, exprAdd<Lane>)
      .map(ExprOp::SUB, exprSub<Lane>)
      .map(ExprOp::MUL, exprMul<Lane>)
      .map(ExprOp::DIV, exprDiv<Lane>)
      .map(ExprOp::SELECT, exprSelect<Lane>)
      .map(ExprOp::FMA, exprFma<Lane>)
      .map(ExprOp::STORAGE_ROUND, exprStorageRound<Lane>)
      .map(ExprOp::CMP_LT, exprCompare<Lane>)
      .map(ExprOp::CMP_LE, exprCompare<Lane>)
      .map(ExprOp::CMP_GT, exprCompare<Lane>)
      .map(ExprOp::CMP_GE, exprCompare<Lane>)
      .map(ExprOp::CMP_EQ, exprCompare<Lane>)
      .map(ExprOp::CMP_NE, exprCompare<Lane>)
      .map(ExprOp::AND, exprLogical<Lane>)
      .map(ExprOp::OR, exprLogical<Lane>)
      .map(ExprOp::BIT_AND, exprBitwise<Lane>)
      .map(ExprOp::BIT_OR, exprBitwise<Lane>)
      .map(ExprOp::BIT_XOR, exprBitwise<Lane>)
      .map(ExprOp::SHL, exprShl<Lane>)
      .map(ExprOp::SHR, exprShr<Lane>)
      .map(ExprOp::TRUTH, exprTruth<Lane>)
      .map(ExprOp::CONVERT, exprConvert<Lane>)
      .map(ExprOp::EXP, exprLibmUnary<Lane>)
      .map(ExprOp::LOG, exprLibmUnary<Lane>)
      .map(ExprOp::LOG10, exprLibmUnary<Lane>)
      .map(ExprOp::LOG2, exprLibmUnary<Lane>)
      .map(ExprOp::TANH, exprLibmUnary<Lane>)
      .map(ExprOp::SIN, exprLibmUnary<Lane>)
      .map(ExprOp::COS, exprLibmUnary<Lane>)
      .map(ExprOp::ERF, exprLibmUnary<Lane>)
      .map(ExprOp::ERFC, exprLibmUnary<Lane>)
      .map(ExprOp::FLOOR, exprLibmUnary<Lane>)
      .map(ExprOp::CEIL, exprLibmUnary<Lane>)
      .map(ExprOp::ROUND, exprLibmUnary<Lane>)
      .map(ExprOp::RINT, exprLibmUnary<Lane>)
      .map(ExprOp::ASIN, exprLibmUnary<Lane>)
      .map(ExprOp::ACOS, exprLibmUnary<Lane>)
      .map(ExprOp::ATAN, exprLibmUnary<Lane>)
      .map(ExprOp::SINH, exprLibmUnary<Lane>)
      .map(ExprOp::COSH, exprLibmUnary<Lane>)
      .map(ExprOp::TAN, exprLibmUnary<Lane>)
      .map(ExprOp::TRUNC, exprLibmUnary<Lane>)
      .map(ExprOp::EXPM1, exprLibmUnary<Lane>)
      .map(ExprOp::LOG1P, exprLibmUnary<Lane>)
      .map(ExprOp::ASINH, exprLibmUnary<Lane>)
      .map(ExprOp::ACOSH, exprLibmUnary<Lane>)
      .map(ExprOp::ATANH, exprLibmUnary<Lane>)
      .map(ExprOp::POW, exprLibmBinary<Lane>)
      .map(ExprOp::ATAN2, exprLibmBinary<Lane>)
      .map(ExprOp::FMOD, exprLibmBinary<Lane>)
      // EXP_SCALED: mapped, not composed -- this lane is the ground-truth
      // oracle, so it must compute the feature independently of
      // composeExpScaled (refLibmBinary's own EXP_SCALED case,
      // ReferenceArithmetic.h), never reuse the composition under test.
      .map(ExprOp::EXP_SCALED, exprLibmBinary<Lane>)
      .map(ExprOp::REDUCE_POSITION, exprReducePosition<Lane>)
      .map(ExprOp::POSITION_WORD, exprPositionWord<Lane>)
      .map(ExprOp::MUL_HI, exprMulHi<Lane>)
      .map(ExprOp::REMAINDER, exprRemainder<Lane>)
      .map(ExprOp::BITCAST, exprBitcast<Lane>)
      .map(ExprOp::LGAMMA, exprLgamma<Lane>)
      .map(ExprOp::DIGAMMA, exprDigamma<Lane>)
      .map(ExprOp::POLYGAMMA, exprPolygamma<Lane>)
      .map(ExprOp::IGAMMA, exprIgamma<Lane>)
      .map(ExprOp::IGAMMAC, exprIgammac<Lane>)
      .map(ExprOp::BOUNDED_LOOP, exprBoundedLoop<Lane>)
      .compose(ExprOp::MIN)
      .compose(ExprOp::MAX)
      // FAST_EXP's width split (sdExp at 64-bit, FAST_EXP_APPROX below) stays
      // composed so no lane maps FAST_EXP directly. FAST_EXP_APPROX maps
      // through the per-artifact libm authority (ReferenceLibmAuthority.h):
      // __expf on CUDA devices (bit-exact with FlashAttentionHelper.cu and
      // NVRTC/PTX/Triton), exact expf on CPU/host and at 64-bit, and SPIR-V
      // emitFastExpApprox on Vulkan.
      .compose(ExprOp::FAST_EXP)
      .map(ExprOp::FAST_EXP_APPROX, exprLibmUnary<Lane>);
  // Every ExprOp not explicitly mapped/composed above is one of the two
  // outcomes ExprLaneTable::seal() itself exempts from its exhaustiveness
  // check (KernelExprEmitter.h): ROTL/ROTR (integral-only ops with their own
  // unconditional exprIntegralComposition, expanded before any lane walk
  // reaches them) and LOOP_RESULT/LOOP_CARRIED/INPUT_SHIFTED/INPUT_LAST_AXIS_AT
  // (framework-resolved -- emitExpr/RowDispatch answer them directly, no
  // lane ever registers a statement for them). No lane in this codebase maps
  // or composes any of those five; this ground-truth oracle does not need to
  // either, and declining them with a reject() would only trip seal()'s own
  // hand-declared-composite-outcome guard for ROTL/ROTR.
  // FMA (primitive-dtype-domains.md step 1): exprFma above always runs
  // refApplyFma's float path (refApplyFma's own doc comment: "always
  // through refFma's float path ... there is no intOp branch to dispatch
  // on"). No INTEGER/BOOL dtype-domain reject is declared: ExprOp::FMA's own
  // integral composition (exprIntegralComposition, KernelExprMath.cpp)
  // expands an integral-context FMA into its mul+add primitives before any
  // walk reaches a statement call, independent of this lane's float-only
  // map, so this ground-truth oracle keeps its native map and still
  // composes correctly for integer/bool.
  // LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC are
  // float-only by construction (exprOpHasIntegralMeaning is false for every
  // one of them, KernelExpr.cpp) -- the same FMA-style dtype domain applies.
  {
    static const char* kGammaReason =
        "exprLgamma/exprDigamma/exprPolygamma/exprIgamma/exprIgammac always call native's own double/float scalar "
        "helper (sd_lgamma/diGammaScalar/polyGammaScalar/sd_igamma/sd_igammac), which has no integer or BOOL form";
    static const ExprOp kGammaOps[] = {ExprOp::LGAMMA, ExprOp::DIGAMMA, ExprOp::POLYGAMMA, ExprOp::IGAMMA,
                                        ExprOp::IGAMMAC};
    for (ExprOp op : kGammaOps) {
      table.dtypeDomain(op, DtypeClass::INTEGER,
                         DtypeDomainEntry{DtypeDomainMode::REJECT, DataType::UNKNOWN, kGammaReason});
      table.dtypeDomain(op, DtypeClass::BOOL,
                         DtypeDomainEntry{DtypeDomainMode::REJECT, DataType::UNKNOWN, kGammaReason});
    }
  }
  table.seal(Lane::wholeSpace ? "reference_whole" : "reference_streamed");
  return table;
}

// ── TensorOp statements shared by both lanes ───────────────────────────────

template <typename Lane>
std::vector<typename Lane::Value> tokenWiden(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  // Design item 4's WIDEN check: Emitter::widen(value, type) (KernelTemplates.h)
  // always sets args.type to the caller's own declared source type for this
  // conversion (e.g. RowDispatchTemplates.h's `d.slot.inputs.at(...).type`, or
  // a multi-pass fold's own locally-bound storage width) -- tokenWiden itself
  // always converts to `lane.compute` regardless, so the one invariant a
  // mismatch here would break is the caller's own declared source type, not
  // tokenWiden's math. Role is deliberately NOT checked: a confirmed legal
  // WIDEN input is STORAGE straight from a TAKE/loadTensor, but also COMPUTE
  // from a scratch-bound TAKE (IndexedWriteStageHooks.h binds scratch streams
  // to lane.loadScratch, which this lane tags COMPUTE) -- role is not a
  // reliable invariant across every legal caller.
  const RefValue& in = args.operands.at(0);
  refRequireToken(in.type == args.type, lane.rowName, "WIDEN", DataTypeUtils::asString(args.type),
                  DataTypeUtils::asString(in.type));
  return {refConvert(in, lane.compute, RefRole::COMPUTE)};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenNarrow(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  // Design item 4's NARROW check: Emitter::narrow(value, type, from) declares
  // `from` as "the storage [NARROW] converts from; UNKNOWN for the compute
  // type" (TensorTokenArgs::from's own doc comment) -- so the input's
  // expected type is `lane.compute` when the caller left `from` at its
  // default, else the declared `from` (e.g. RowDispatchTemplates.h's whole
  // MATMUL index narrow, `e.narrow(e.offset(...), wholeMatmulIndexType(d))`,
  // narrows an OFFSET-produced POSITION-role INT64 value while the lane is
  // temporarily rebound to index types). Role is deliberately NOT checked
  // for the same reason as WIDEN above: that OFFSET example alone proves a
  // legal NARROW input is not always COMPUTE.
  const RefValue& in = args.operands.at(0);
  const DataType expectedFrom = args.from == DataType::UNKNOWN ? lane.compute : args.from;
  refRequireToken(in.type == expectedFrom, lane.rowName, "NARROW", DataTypeUtils::asString(expectedFrom),
                  DataTypeUtils::asString(in.type));
  return {refConvert(in, args.type, RefRole::STORAGE)};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenFill(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  RefValue out;
  out.type = lane.compute;
  out.role = RefRole::COMPUTE;
  LongType n = 1;
  if constexpr (Lane::wholeSpace) {
    n = elementsOf(args.shape);
    out.tile = args.shape;
  }
  out.bits.assign(static_cast<size_t>(n), literalBits(args.resolvedLiteral()));
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenBroadcast(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  (void)lane;
  if constexpr (Lane::wholeSpace) {
    return {refBroadcastWhole(args.operands.at(0), args.shape)};
  } else {
    return {args.operands.at(0)};
  }
}
template <typename Lane>
std::vector<typename Lane::Value> tokenReshape(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  RefValue out = args.operands.at(0);
  if constexpr (Lane::wholeSpace) {
    // A reshape keeps every element: one that would drop or invent elements is an emission defect, reported as one,
    // never relabelled into a value the oracle then compares (a real lane throws on it).
    const LongType requested = elementsOf(args.shape);
    if (out.elements() != requested) {
      const auto text = [](const std::vector<LongType>& shape) {
        std::string s = "[";
        for (size_t i = 0; i < shape.size(); ++i) s += (i == 0 ? "" : ",") + std::to_string(shape[i]);
        return s + "]";
      };
      THROW_EXCEPTION(("RefWholeLane RESHAPE: the operand of tile " + text(out.tile) + " holds " +
                       std::to_string(out.elements()) + " elements, the requested shape " + text(args.shape) +
                       " holds " + std::to_string(requested))
                          .c_str());
    }
    out.tile = args.shape;
  }
  (void)lane;
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenHalves(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  (void)lane;
  const RefValue& in = args.operands.at(0);
  if constexpr (Lane::wholeSpace) {
    const int axis = args.axes.empty() ? 0 : args.axes[0];
    const int normAxis = axis < 0 ? static_cast<int>(in.tile.size()) + axis : axis;
    const LongType extent = in.tile.at(static_cast<size_t>(normAxis));
    return {refSliceWhole(in, normAxis, 0, extent / 2), refSliceWhole(in, normAxis, extent / 2, extent - extent / 2)};
  } else {
    // One scalar per invocation, laid out over the token's `shape` in C order
    // (the streamed lane keeps no tile of its own): the halves along axes[0],
    // as SimtTokens.h's exchangeHalf pairs them. A one-scalar value is
    // uniform, so both halves hold it.
    if (in.bits.size() == 1) return {in, in};
    if (elementsOf(args.shape) != static_cast<LongType>(in.bits.size()))
      THROW_EXCEPTION("reference lane: HALVES operand does not hold one scalar per element of its shape");
    const int axis = args.axes.empty() ? 0 : args.axes[0];
    const int normAxis = axis < 0 ? static_cast<int>(args.shape.size()) + axis : axis;
    RefValue shaped = in;
    shaped.tile = args.shape;
    const LongType extent = args.shape.at(static_cast<size_t>(normAxis));
    RefValue lower = refSliceWhole(shaped, normAxis, 0, extent / 2);
    RefValue upper = refSliceWhole(shaped, normAxis, extent / 2, extent - extent / 2);
    lower.tile.clear();
    upper.tile.clear();
    lower.invocations = lower.elements();
    upper.invocations = upper.elements();
    return {lower, upper};
  }
}
// SELECT's arms are held in ONE form (Emitter::select): refSelect requires the two to share a type, and the
// form a program states for them (TensorTokenArgs::type -- the storage type of a narrowed 16-bit float or a TAKE
// value) is the type both hold. An arm in another form is named with both types, never converted.
template <typename Lane>
std::vector<typename Lane::Value> tokenTensorSelect(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  if (args.type != DataType::UNKNOWN) {
    for (size_t arm = 1; arm <= 2; ++arm)
      refRequireToken(args.operands.at(arm).type == args.type, lane.rowName, "SELECT_ARM",
                      DataTypeUtils::asString(args.type), DataTypeUtils::asString(args.operands.at(arm).type));
  }
  return {refSelect(lane.rowName, args.operands.at(0), args.operands.at(1), args.operands.at(2))};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenTake(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const auto& loader = lane.stream(args.stream);
  if (!loader) THROW_EXCEPTION("reference lane: TAKE with no bound stream");
  const RefValue loaded = loader(args.operands.at(0), 'c');
  // ADR-0203 storage-copy byte view (viewStorageCopyFp8Operands): when a RowGraph child STORAGE_COPY stage (e.g.
  // gather inside sddmm/sparse_mul_mat) TAKEs an outer FP8 real input as UINT8, loaded.bits already holds the exact
  // 8-bit storage pattern, so relabel the view to args.type (mirroring retypeScratch and compiled lanes' byte views).
  const DataType takeType =
      (args.type == DataType::UINT8 && (loaded.type == DataType::FLOAT8 || loaded.type == DataType::FLOAT8_E5M2))
          ? args.type
          : loaded.type;
  if constexpr (!Lane::wholeSpace) {
    // RefStreamedLane's bound stream (bindMapStreams / emitPosition's own
    // per-input binder, RowDispatchTemplates.h) already turns `position`
    // into real coordinates and reads exactly those elements -- `loaded` IS
    // the TAKE result.
    if (takeType == loaded.type) return {loaded};
    RefValue viewed = loaded;
    viewed.type = takeType;
    return {viewed};
  } else {
    // RefWholeLane's bound stream ignores `position` and always hands back
    // the WHOLE stream tensor (correct for every ordinary MAP input, which
    // never reaches TAKE: the whole lane reads those elementwise through its
    // own RefValue machinery). The two callers that DO reach TAKE on a whole
    // lane -- emitIndexRead's gather/gather_nd/embedding_lookup/
    // legacy_pull_rows (MapTemplates.h) and emitPosition's concat/stack
    // layout movement (RowDispatchTemplates.h) -- both pass a `position`
    // operand holding, per output element, the FLAT C-order offset into
    // THIS stream's own tensor (not the output's). TAKE's real contract is
    // therefore a gather over the whole cached tensor at those positions --
    // exactly the primitive MlxKernelExprLane.cpp's tokenTake performs with
    // mx::take(mx::flatten(input), position) -- not a second broadcast of
    // the untouched whole tensor.
    const RefValue& positions = args.operands.at(0);
    RefValue out;
    out.type = takeType;
    out.role = loaded.role;
    out.tile = positions.tile;
    out.bits.resize(positions.bits.size());
    for (size_t i = 0; i < positions.bits.size(); ++i) {
      const int64_t p = refDecodeInt(positions.bits[i], positions.type);
      if (p < 0 || static_cast<size_t>(p) >= loaded.bits.size())
        THROW_EXCEPTION("reference lane: TAKE position outside its stream's own element count");
      out.bits[i] = loaded.bits[static_cast<size_t>(p)];
    }
    return {out};
  }
}
namespace {
// Lane `lane` of a PER_LANE mask or predicate (one broadcast bit, or one bit per lane).
bool refLaneHolds(const RefValue& mask, size_t lane) {
  return refDecodeInt(mask.bits[mask.bits.size() == 1 ? 0 : lane], DataType::BOOL) != 0;
}
// A nested region's live lanes: the enclosing mask AND the predicate, over the wider lane space (a one-lane side
// broadcasts; any other pairing has no per-lane meaning).
RefValue refLaneAnd(const RefValue& outer, const RefValue& inner) {
  const size_t a = outer.bits.size();
  const size_t b = inner.bits.size();
  if (a != b && a != 1 && b != 1)
    THROW_EXCEPTION("reference lane: a nested PER_LANE WHEN predicate spans other lanes than its enclosing region");
  RefValue out;
  out.type = DataType::BOOL;
  out.role = RefRole::TRUTH;
  out.bits.resize(std::max(a, b));
  out.invocations = static_cast<LongType>(out.bits.size());
  for (size_t i = 0; i < out.bits.size(); ++i)
    out.bits[i] = refEncodeInt(refLaneHolds(outer, i) && refLaneHolds(inner, i) ? 1 : 0, DataType::BOOL);
  return out;
}
// Lane by lane, `next` where `predicate` holds and `carried` elsewhere (Triton's tl.where(predicate, body, carried)).
// The predicate spans the carried value's lanes or is one broadcast lane; a one-lane carried value under a
// multi-lane predicate has no per-lane meaning and throws, as Triton's perLaneRegion does.
RefValue refLaneSelect(const RefValue& predicate, const RefValue& next, const RefValue& carried) {
  const size_t lanes = carried.bits.size();
  if (predicate.bits.size() != 1 && predicate.bits.size() != lanes)
    THROW_EXCEPTION("reference lane: a PER_LANE WHEN carries a value across other lanes than its predicate");
  if (next.bits.size() != 1 && next.bits.size() != lanes)
    THROW_EXCEPTION("reference lane: a PER_LANE WHEN body returned a value of other lanes than it carried");
  RefValue out = carried;
  for (size_t i = 0; i < lanes; ++i)
    if (refLaneHolds(predicate, i)) out.bits[i] = next.bits[next.bits.size() == 1 ? 0 : i];
  return out;
}
}  // namespace

// WHEN through the shared lowering (kernelspec::lowerWhen).
// ROW_UNIFORM: the row's one condition (its element 0); the body's values when it holds, the carried operands
// otherwise.
// PER_LANE (RefStreamedLane only: RefWholeLane declares no scope, so TensorLaneTable::apply refuses it there): no
// branch, the shape TritonKernelExprLane.cpp's perLaneRegion has. Every invocation runs the body; the predicate,
// ANDed with any enclosing region's, is the region mask (RefLaneCore::laneMask) every load and store of the region
// takes lane by lane (a dead invocation reads 0 and writes nothing); lowerWhen's PredicateRegions scope makes a row
// collective inside it throw; and each carried value is, lane by lane, the body's where the predicate holds and the
// carried one elsewhere.
template <typename Lane>
std::vector<typename Lane::Value> tokenWhen(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  if (args.operands.empty() || !args.body) THROW_EXCEPTION("reference lane: WHEN needs a condition and a body");
  using Body = typename TensorTokenArgs<RefValue>::Body;
  WhenPrimitives<RefValue> when;
  when.rowUniform = [](const RefValue& condition) { return condition; };
  when.perLane = [](const RefValue& condition) {
    if (condition.type != DataType::BOOL || condition.bits.empty())
      THROW_EXCEPTION("reference lane: a PER_LANE WHEN condition is not a boolean lane value");
    return condition;
  };
  when.branch = [&lane](const RefValue& holds, const std::vector<RefValue>& carried, const Body& body,
                        PredicateScope scope) -> std::vector<RefValue> {
    if (scope == PredicateScope::ROW_UNIFORM) {
      const bool taken = !holds.bits.empty() && refDecodeInt(holds.bits[0], DataType::BOOL) != 0;
      if (!taken) return carried;
      std::vector<RefValue> result = body(carried, holds);
      refRequireCarriedTypesPreserved("WHEN", carried, result);
      return result;
    }
    struct MaskScope {
      RefValue& mask;
      RefValue saved;
      ~MaskScope() { mask = saved; }
    } restore{lane.laneMask, lane.laneMask};
    lane.laneMask = restore.saved.empty() ? holds : refLaneAnd(restore.saved, holds);
    std::vector<RefValue> next = body(carried, holds);
    if (next.size() != carried.size())
      THROW_EXCEPTION("reference lane: a PER_LANE WHEN body carried another count of values");
    refRequireCarriedTypesPreserved("WHEN", carried, next);
    std::vector<RefValue> result;
    result.reserve(carried.size());
    for (size_t i = 0; i < carried.size(); ++i) result.push_back(refLaneSelect(holds, next[i], carried[i]));
    return result;
  };
  return lowerWhen(args, lane.predicateRegions, when);
}

// ── streamed-only TensorOp statements ───────────────────────────────────────

template <typename Lane>
int64_t tokenBoundPosition(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  (void)lane;
  int64_t a = args.bound;
  for (size_t i = 0; i < args.operands.size() && i < args.scales.size(); ++i) {
    const RefValue& op = args.operands[i];
    a += args.scales[i] * (op.bits.empty() ? 0 : refDecodeInt(op.bits[0], op.type));
  }
  return a;
}

// BELOW (Emitter::below, KernelTemplates.h): positions below
// bound + Σ scales[i] · operands[i]. Held per presented position
// (args.perPosition), the positions are the map positions this invocation
// presents. Otherwise they are the chunk axis 0 .. W - 1 of `args.shape`
// (W = its last extent, the same W positions tokenChunk reads), so a
// streamed fold's partial last chunk keeps the state of the positions at or
// past the count -- Triton's tokenBelow (MakeRange(0, W) < bound) and the
// expanded IOTA < bound are the same mask.
template <typename Lane>
std::vector<typename Lane::Value> tokenBelow(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const int64_t a = tokenBoundPosition(lane, args);
  RefValue out;
  out.type = DataType::BOOL;
  out.role = RefRole::TRUTH;
  if (args.perPosition) {
    const RefValue pos = lane.mapPosition();
    out.invocations = pos.invocations;
    out.bits.resize(pos.bits.size());
    // The element each presented position holds (heldPerPosition, KernelLaneTables.h): element 0 of a one-element
    // token -- a serial fold's one-element chunk, whose mask is its round's -- else the position itself (the token
    // is the presented space). Triton's presentedElement states the same.
    const bool oneElement = elementsOf(args.shape) <= 1;
    for (size_t i = 0; i < pos.bits.size(); ++i) {
      const int64_t p = oneElement ? 0 : refDecodeInt(pos.bits[i], pos.type);
      out.bits[i] = refEncodeInt(p < a ? 1 : 0, DataType::BOOL);
    }
    return {out};
  }
  const LongType w = args.shape.empty() ? 1 : args.shape.back();
  out.bits.resize(static_cast<size_t>(w));
  for (LongType j = 0; j < w; ++j) out.bits[static_cast<size_t>(j)] = refEncodeInt(j < a ? 1 : 0, DataType::BOOL);
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenChunk(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const int64_t a = tokenBoundPosition(lane, args);
  const LongType w = args.shape.empty() ? 1 : args.shape.back();
  const auto& loader = lane.stream(args.stream);
  // Emitter::chunk() (KernelTemplates.h) never sets args.type -- CHUNK's own
  // contract is the bound stream's raw element, in THAT STREAM's own storage
  // type, never a caller-declared one; every central call site immediately
  // calls e.widen(e.chunk(...), realStorageType) to promote it (KernelTemplates.h
  // :4116/:6325, TokenPrograms.h:493). The fallback below previously defaulted
  // the whole chunk's type to `lane.compute` whenever a real loader was bound
  // (args.type is always UNKNOWN here), so a widened-compute storage width
  // (F16/BF16, whose lane.compute is the promoted FLOAT accumulator) made
  // tokenChunk hand back a FLOAT-typed value instead of HALF/BFLOAT16 -- the
  // very next WIDEN call then threw a CONTRACT_VIOLATION ("expected HALF, got
  // FLOAT") instead of ever converting anything, for every streamed row whose
  // compute type differs from its storage type. Read the type from the
  // loader's own first returned element (RefLaneCore::loadTensor's closure
  // already tags it with the real stream dtype) instead of synthesizing one;
  // keep the old args.type/lane.compute fallback only for the no-loader edge
  // case, where there is no real element to read a type from.
  const DataType fallbackType = args.type == DataType::UNKNOWN ? lane.compute : args.type;
  RefValue out;
  out.type = fallbackType;
  out.role = RefRole::STORAGE;
  out.bits.reserve(static_cast<size_t>(w));
  // A MAP input's chunk (ChunkRead, KernelTemplates.h): run position p = a + j
  // of slice r -- this invocation's row(), the slice it folds -- is the
  // C-order index r * read.slice + p of read.space, whose element sits at
  // read.scales: the same composition and kernelExprPosition decode every
  // production lane's CHUNK runs (SimtTokens.h simtReadChunk), in read.order.
  const bool mapRead = args.read.present();
  const KernelExprPosition readPosition =
      mapRead ? kernelExprPosition(args.read.space, args.read.scales) : KernelExprPosition{};
  const char readOrder = mapRead ? args.read.order : args.order;
  int64_t sliceBase = 0;
  if (mapRead) {
    const RefValue slice = lane.row();
    sliceBase = args.read.slice * (slice.bits.empty() ? 0 : refDecodeInt(slice.bits[0], slice.type));
  }
  for (LongType j = 0; j < w; ++j) {
    int64_t at = sliceBase + a + j;
    if (mapRead && !readPosition.atIndex) {
      int64_t addressed = 0;
      for (const KernelExprPositionTerm& term : readPosition.terms)
        addressed += ((at / term.divisor) % term.extent) * term.scale;
      at = addressed;
    }
    RefValue pos = lane.constant(at);
    RefValue v;
    if (!loader) {
      v = RefValue::scalar(fallbackType, RefRole::STORAGE, 0);
    } else if (lane.laneMask.empty()) {
      v = loader(pos, readOrder);
    } else {
      // Inside a PER_LANE region chunk lane j reads under its own predicate bit: the loader's one-invocation access
      // sees a one-lane mask, so a dead lane reads 0 in the stream's own type and never asks its coordinate.
      const bool live = lane.laneLive(static_cast<size_t>(j), static_cast<size_t>(w), "CHUNK");
      struct MaskScope {
        RefValue& mask;
        RefValue saved;
        ~MaskScope() { mask = saved; }
      } restore{lane.laneMask, lane.laneMask};
      lane.laneMask = RefValue::scalar(DataType::BOOL, RefRole::TRUTH, refEncodeInt(live ? 1 : 0, DataType::BOOL));
      v = loader(pos, readOrder);
    }
    if (j == 0 && loader) out.type = v.type;
    out.bits.push_back(v.bits.empty() ? 0 : v.bits[0]);
  }
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenPositions(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const int64_t a = tokenBoundPosition(lane, args);
  const LongType w = args.shape.empty() ? 1 : args.shape.back();
  RefValue out;
  out.type = DataType::INT64;
  out.role = RefRole::POSITION;
  out.bits.resize(static_cast<size_t>(w));
  for (LongType j = 0; j < w; ++j) out.bits[static_cast<size_t>(j)] = refEncodeInt(a + j, DataType::INT64);
  (void)lane;
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenLoop(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  std::vector<RefValue> carried = args.operands;
  if (!args.body) THROW_EXCEPTION("reference lane: LOOP needs a body");
  // ADR-0194: a run-time trip count is the one integral element of its value.
  LongType rounds = args.bound;
  if (!args.rounds.empty()) {
    const RefValue& count = args.rounds.front();
    if (count.bits.size() != 1 || !refIsIntegralType(count.type))
      THROW_EXCEPTION("reference lane: a run-time LOOP trip count must be one integral element");
    rounds = static_cast<LongType>(refDecodeInt(count.bits[0], count.type));
  }
  for (LongType round = 0; round < rounds; ++round) {
    RefValue idx = lane.constant(round);
    std::vector<RefValue> next = args.body(carried, idx);
    refRequireCarriedTypesPreserved("LOOP", carried, next);
    carried = std::move(next);
  }
  return carried;
}
// HALVING_LOOP (KernelLaneTables.h): the k operands, each of `shape` (last extent n, a power of two >= 2), folded
// along the last axis level by level at the one fixed shape. A level of span m hands the body every operand as the
// lower half (positions [0, m/2) are the operand's own) followed by every operand rotated by m/2 (positions [0, m/2)
// hold the upper half [m/2, m)); positions at or past m/2 are never read by a later level. The result is the k
// values at position 0, kept over the axis as size 1 -- the values HALVES' unrolled levels give, in the same
// association. kernel_templates::foldTrees reaches it on the streamed presentation (streamedFold's trees), where a
// value is one scalar per invocation laid out over `shape` in C order (as tokenHalves' streamed branch reads it): the
// loop lays each operand out over `shape`, and hands every level and the result back in that per-invocation form.
template <typename Lane>
std::vector<typename Lane::Value> tokenHalvingLoop(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  static_assert(!Lane::wholeSpace, "HALVING_LOOP folds a streamed lane's per-invocation trees");
  if (!args.body) THROW_EXCEPTION("reference lane: HALVING_LOOP needs a body");
  if (args.shape.empty()) THROW_EXCEPTION("reference lane: HALVING_LOOP over a rank-0 shape");
  const int rank = static_cast<int>(args.shape.size());
  const int axis = args.axes.empty() ? rank - 1 : (args.axes[0] < 0 ? rank + args.axes[0] : args.axes[0]);
  if (axis != rank - 1) THROW_EXCEPTION("reference lane: HALVING_LOOP folds the last axis of its shape only");
  const LongType n = args.shape.back();
  if (n < 2 || (n & (n - 1)) != 0)
    THROW_EXCEPTION("reference lane: HALVING_LOOP extent is not a power of two of at least 2");
  const LongType elements = elementsOf(args.shape);
  // Laid out over `shape` (a one-scalar value is uniform: every position holds it), and back to per-invocation form.
  const auto laidOut = [&](const RefValue& value) {
    RefValue shaped = value.bits.size() == 1 ? refBroadcastWhole(value, args.shape) : value;
    if (elementsOf(args.shape) != static_cast<LongType>(shaped.bits.size()))
      THROW_EXCEPTION("reference lane: HALVING_LOOP operand does not hold one scalar per element of its shape");
    shaped.tile = args.shape;
    return shaped;
  };
  const auto perInvocation = [](RefValue value) {
    value.tile.clear();
    value.invocations = value.elements();
    return value;
  };
  std::vector<RefValue> carried;
  carried.reserve(args.operands.size());
  for (const RefValue& value : args.operands) carried.push_back(perInvocation(laidOut(value)));
  LongType level = 0;
  for (LongType span = n; span > 1; span /= 2, ++level) {
    std::vector<RefValue> halves = carried;
    for (const RefValue& value : carried)
      halves.push_back(perInvocation(refRotateWhole(laidOut(value), axis, span / 2)));
    std::vector<RefValue> next = args.body(halves, lane.constant(level));
    refRequireCarriedTypesPreserved("HALVING_LOOP", carried, next);
    for (const RefValue& value : next)
      if (value.bits.size() != 1 && static_cast<LongType>(value.bits.size()) != elements)
        THROW_EXCEPTION("reference lane: a HALVING_LOOP level returned a value not of the loop's shape");
    carried = std::move(next);
  }
  for (RefValue& value : carried) value = perInvocation(refSliceWhole(laidOut(value), axis, 0, 1));
  return carried;
}
template <typename Lane>
std::vector<typename Lane::Value> tokenPrecedes(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  (void)lane;
  return {refApplyBinary(args.operands.at(0), args.operands.at(1), DataType::BOOL, RefRole::TRUTH,
                         [](double a, double b) { return a < b ? 1.0 : 0.0; },
                         [](int64_t a, int64_t b) { return a < b ? 1 : 0; })};
}
// The position's coordinates come from the index space `args.shape` (the
// shared kernelExprPosition decomposition every production lane's READ and
// this lane's own tokenChunk use), never from the read's kept shape: a
// broadcast axis that is not trailing ([rows, 1] over [rows, cols]) has a
// different stride in the space than in its kept shape.
template <typename Lane>
std::vector<typename Lane::Value> tokenRead(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue rowPos = lane.mapPosition();
  const KernelExprPosition decomposed = kernelExprPosition(args.shape, args.scales);
  RefValue position;
  position.type = DataType::INT64;
  position.role = RefRole::POSITION;
  position.invocations = rowPos.invocations;
  position.bits.resize(rowPos.bits.size());
  for (size_t i = 0; i < rowPos.bits.size(); ++i) {
    const int64_t flat = refDecodeInt(rowPos.bits[i], rowPos.type);
    int64_t addr = flat;
    if (!decomposed.atIndex) {
      addr = 0;
      for (const KernelExprPositionTerm& term : decomposed.terms) addr += ((flat / term.divisor) % term.extent) * term.scale;
    }
    position.bits[i] = refEncodeInt(args.bound + addr, DataType::INT64);
  }
  const auto& loader = lane.stream(args.stream);
  if (!loader) THROW_EXCEPTION("reference lane: READ with no bound stream");
  return {loader(position, args.order)};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenOffset(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  std::vector<PositionSpan> spans;
  if (!offsetComputedSpans(args.shape, args.scales, args.bound, spans))
    THROW_EXCEPTION("RefStreamedLane OFFSET: the positions overflow INT64");
  // Every OFFSET producer binds its own compute/index type immediately before
  // calling this token (RowDispatchTemplates.h's admitOffset doc comment:
  // "every OFFSET producer admits ... with the compute type it binds at
  // emission"), exactly as emitPosition's `bind(indexType)` does right before
  // `e.offset(...)`. RefWholeLane's EXPAND-mode counterpart (Emitter::offset,
  // KernelTemplates.h) walks the affine graph through ordinary ADD/MUL
  // ExprOps, so its result is naturally typed at that same bound `lane.compute`
  // -- never hardcoded. This EMIT-mode token built positions directly instead
  // of going through Emitter (same note as tokenIota/refRequirePositionSpan
  // above), and used to hardcode DataType::INT64 regardless of what the
  // caller bound: downstream, p.indices's ExprGraph pairs this OFFSET value
  // against literals resolved at that same bound compute type
  // (resolveExprLiteral's boundCompute), so a row whose index type is
  // DataType::INT32 (positionIndexType, RowDispatchTemplates.h -- chosen
  // whenever every operand/control/constant provably fits) hit
  // refRequireOperandTypesEqual's DIV/MUL/etc check with INT64 on one side and
  // INT32 on the other: two reference-lane statements disagreeing about this
  // row's own already-bound type, not a real heterogeneous pairing. Match the
  // ambient compute type here instead, mirroring EXPAND mode exactly.
  refRequirePositionSpan("OFFSET", lane.compute, spans);
  const RefValue rowPos = lane.mapPosition();
  const std::vector<LongType> strides = denseCStrides(args.shape);
  RefValue position;
  position.type = lane.compute;
  position.role = RefRole::POSITION;
  position.invocations = rowPos.invocations;
  position.bits.resize(rowPos.bits.size());
  for (size_t i = 0; i < rowPos.bits.size(); ++i) {
    const int64_t flat = refDecodeInt(rowPos.bits[i], rowPos.type);
    int64_t addr = args.bound;
    for (size_t d = 0; d < args.shape.size(); ++d) {
      const int64_t extent = args.shape[d];
      const int64_t stride = d < strides.size() ? strides[d] : 1;
      const int64_t coord = extent <= 1 ? 0 : (flat / stride) % extent;
      addr += coord * (d < args.scales.size() ? args.scales[d] : 0);
    }
    position.bits[i] = refEncodeInt(addr, position.type);
  }
  return {position};
}

// Folds `n` SUM/PROD elements (`values[0..n)`, already visited in the same
// ascending TAD-local order tokenReduceWhole's own outFlat bucketing below
// preserves) in the association `order` names (ReduceBlock.h's own doc:
// HOST_CHUNKS's `chunks` CONTIGUOUS partials merged LINEARLY in ascending
// chunk order, or DEVICE_BLOCK's `lanes` strided partials -- lane j takes
// positions j, j+lanes, j+2*lanes, ... -- merged by a binary tree within each
// `group` lanes and one tree over the group totals, exactly KernelTemplates.h's
// own laneTreeSumPass distribution/merge formula, just over RefValue's plain
// double instead of an Emitter<Lane>::Value), rounding every combine through
// `computeType`'s own representable width (a storage round-trip, skipped for
// an integral compute type) instead of tokenReduceWhole's previous hidden-
// double-precision-until-the-final-cast fold -- so this lane's EMIT token
// folds at the same accumulator width and association native does, still a
// second, independently written derivation of the same contract (never
// delegating to the streamed lane's own chunked/tree pass templates).
// `order.blocks > 1` (a grid reduction spread over more than one block) is
// handled by re-applying this SAME single-block association to the block
// results (ReduceBlock.h: "the block results merge as one block's partials
// do") -- unlike the single-block path above, no sample this reference
// harness builds today (probe=256, odd=111, degenerate=1 elements, all below
// reduceKernelBlock()'s 512-block grid threshold) ever resolves blocks > 1,
// so this branch is unverified by the harness; flagged in the Cluster E
// report rather than claimed proven.
// The association is independent of what is folded: `P` is one partial (a
// rounded double for SUM/PROD, MOMENTS's (n, mean, M2) state), `values` are the
// per-element leaves and `combine(acc, leaf)` -- rounding included -- is both
// the per-element step and the partial merge, as native's own monoids are
// (SummaryStatsReduce::update folds an initWithValue leaf and merges two
// partials through the one function).
template <typename P, typename Combine>
P foldReduceOrdered(const std::vector<P>& values, const ReduceOrder& order, const P& identity,
                    const Combine& combine) {
  const LongType n = static_cast<LongType>(values.size());
  if (n == 0) return identity;
  // A top-down power-of-two binary tree over partial[first, first+width):
  // position i merges with i + half, halving until one slot (first) holds
  // the total -- aggregatePartials' own association (ReduceBlock.h:44-57).
  const auto mergeTree = [&](std::vector<P>& partial, LongType first, LongType width) {
    for (LongType half = width / 2; half >= 1; half /= 2)
      for (LongType i = 0; i < half; ++i) {
        const size_t lo = static_cast<size_t>(first + i), hi = static_cast<size_t>(first + i + half);
        partial[lo] = combine(partial[lo], partial[hi]);
      }
  };
  // `group` is read from the enclosing `order` (every call in this function
  // shares one order): the width a thread-partial tree merges within before
  // one more tree merges the group totals (ReduceBlock.h:44-57).
  const LongType group = order.group > 1 && order.group <= std::max<LongType>(order.lanes, 1)
                              ? order.group
                              : std::max<LongType>(order.lanes, 1);
  // `lanes` already-folded thread partials, merged by a binary tree within
  // each `group` lanes and one tree over the group totals (ReduceBlock.h:
  // 44-57) -- shared by the single-block fold below and, applied a second
  // time, by the cross-block merge of `blocks` block results.
  const auto mergeLanes = [&](std::vector<P>& partial, LongType lanes) {
    const LongType g = std::min(group, lanes);
    for (LongType start = 0; start < lanes; start += g) mergeTree(partial, start, g);
    if (g >= lanes) return partial[0];
    std::vector<P> groupTotals;
    for (LongType start = 0; start < lanes; start += g) groupTotals.push_back(partial[static_cast<size_t>(start)]);
    mergeTree(groupTotals, 0, static_cast<LongType>(groupTotals.size()));
    return groupTotals[0];
  };
  // `lanes` threads fold `count` elements, round-robin: thread t's k-th
  // element (k ascending) is at `pos(t, k)`, folded in that order into its
  // own partial, seeded at the identity -- laneTreeSumPass's own
  // full/remainder distribution (thread t takes count/lanes elements, plus
  // one more if t < count % lanes), then merged via `mergeLanes` above.
  // Correct only when every thread's own share truly has this regular
  // full/(full+1) shape -- true for a single block (pos(t,k)=t+k*lanes over
  // the real count) and for the final cross-block merge (pos(t,k)=t over
  // the `blocks` block results, one each) below; the per-block grid-stride
  // share (fewer than `lanes` real elements can land irregularly across
  // blocks) is folded directly instead, never through this round-robin
  // assumption.
  // `leaves` is the array `pos` addresses: the elements for a single block,
  // the block results for the cross-block merge.
  const auto foldLanes = [&](const std::vector<P>& leaves, LongType lanes, LongType count,
                             const std::function<LongType(LongType, LongType)>& pos) {
    const LongType full = count / lanes;
    const LongType remainder = count % lanes;
    std::vector<P> partial(static_cast<size_t>(lanes), identity);
    for (LongType t = 0; t < lanes; ++t) {
      const LongType span = full + (t < remainder ? 1 : 0);
      P acc = identity;
      for (LongType k = 0; k < span; ++k) acc = combine(acc, leaves[static_cast<size_t>(pos(t, k))]);
      partial[static_cast<size_t>(t)] = acc;
    }
    return mergeLanes(partial, lanes);
  };
  if (order.chunks > 1) {
    const LongType chunks = order.chunks;
    const LongType chunkSize = n / chunks;
    P result = identity;
    bool any = false;
    for (LongType t = 0; t < chunks; ++t) {
      const LongType from = t * chunkSize;
      const LongType to = (t + 1 == chunks) ? n : from + chunkSize;
      if (to <= from) continue;
      P acc = identity;
      for (LongType i = from; i < to; ++i) acc = combine(acc, values[static_cast<size_t>(i)]);
      result = any ? combine(result, acc) : acc;
      any = true;
    }
    return result;
  }
  const LongType lanes = order.lanes > 1 ? order.lanes : 1;
  if (lanes <= 1) {
    P acc = identity;
    for (LongType i = 0; i < n; ++i) acc = combine(acc, values[static_cast<size_t>(i)]);
    return acc;
  }
  if (order.blocks <= 1)
    return foldLanes(values, lanes, n, [lanes](LongType t, LongType k) { return t + k * lanes; });
  // A grid of `blocks` blocks: block b's thread t folds the elements at
  // absolute position b*lanes + t, stepped by the grid's total thread count
  // blocks*lanes (ReduceBlock.h:52-57); each block's own `lanes` partials
  // merge exactly as the one-block case above, then the `blocks` block
  // results merge the SAME way again ("the block results merge as one
  // block's partials do"). No sample this reference harness builds today
  // (probe=256, odd=111, degenerate=1, all at or under reduceKernelBlock()'s
  // 512-block grid threshold) ever resolves blocks > 1 -- this branch is
  // unverified by the harness; flagged in the Cluster E report rather than
  // claimed proven.
  const LongType blocks = order.blocks;
  const LongType span = blocks * lanes;
  std::vector<P> blockResults(static_cast<size_t>(blocks), identity);
  for (LongType b = 0; b < blocks; ++b) {
    // Thread t of block b folds the real grid-stride elements at absolute
    // position b*lanes + t, b*lanes + t + span, ... directly (never through
    // foldLanes's round-robin assumption: the LAST grid-stride round can
    // leave fewer than `lanes` threads with a real element, and which
    // threads those are depends on n mod span, not a simple "first
    // remainder threads" split).
    std::vector<P> partial(static_cast<size_t>(lanes), identity);
    for (LongType t = 0; t < lanes; ++t) {
      P acc = identity;
      for (LongType g = b * lanes + t; g < n; g += span) acc = combine(acc, values[static_cast<size_t>(g)]);
      partial[static_cast<size_t>(t)] = acc;
    }
    blockResults[static_cast<size_t>(b)] = mergeLanes(partial, lanes);
  }
  // The block results merge as one block's partials do: block t is leaf t.
  return foldLanes(blockResults, blocks, blocks, [](LongType t, LongType) { return t; });
}

// MOMENTS's partial: SummaryStatsData's (n, mean, M2), always DOUBLE.
struct RefMoments {
  double n = 0.0, mean = 0.0, m2 = 0.0;
};

// SummaryStatsReduce::update (loops/summarystatsreduce.h) term for term -- its
// n == 0 short circuits, then mean = x.mean + delta * y.n / n and
// M2 = (x.M2 + y.M2) + delta * delta * x.n * y.n / n in native's grouping. One
// function folds an initWithValue leaf {1, x, 0} and merges two partials.
RefMoments refMomentsUpdate(const RefMoments& x, const RefMoments& y) {
  if (static_cast<long>(x.n) == 0 && static_cast<long>(y.n) > 0) return y;
  if (static_cast<long>(x.n) > 0 && static_cast<long>(y.n) == 0) return x;
  const double n = x.n + y.n;
  const double delta = y.mean - x.mean;
  const double delta2 = delta * delta;
  RefMoments z;
  z.n = n;
  z.mean = x.mean + delta * y.n / n;
  double m2 = x.m2 + y.m2;
  m2 += delta2 * x.n * y.n / n;
  z.m2 = m2;
  return z;
}

// ── whole-only TensorOp statements ──────────────────────────────────────────

template <typename Lane>
std::vector<typename Lane::Value> tokenReduceWhole(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue& in = args.operands.at(0);
  const std::vector<LongType>& inShape = in.tile;
  std::vector<LongType> outShape = inShape;
  for (int axis : args.axes) {
    const int a = axis < 0 ? static_cast<int>(outShape.size()) + axis : axis;
    if (a >= 0 && static_cast<size_t>(a) < outShape.size()) outShape[static_cast<size_t>(a)] = 1;
  }
  const std::vector<LongType> inStrides = denseCStrides(inShape);
  const std::vector<LongType> outStrides = denseCStrides(outShape);
  // The index monoids yield a position within the reduced slice, in the C order of the reduced axes
  // (ReduceContract.h; exprReducePosition's fullStride / reducedStride fold, which RefStreamedLane's
  // reduceFoldPosition binds): each reduced axis's coordinate weighted by its dense C stride over the
  // reduced extents alone. The input's flat offset equals that position only when the slice is the whole
  // input; for slice k > 0 it is k * sliceLength + position, which no consumer (onehot's depth, a
  // Where over the slice) can read.
  std::vector<bool> axisReduced(inShape.size(), false);
  for (int axis : args.axes) {
    const int a = axis < 0 ? static_cast<int>(inShape.size()) + axis : axis;
    if (a >= 0 && static_cast<size_t>(a) < inShape.size()) axisReduced[static_cast<size_t>(a)] = true;
  }
  std::vector<LongType> sliceStrides(inShape.size(), 0);
  {
    LongType sliceStride = 1;
    for (size_t d = inShape.size(); d-- > 0;) {
      if (!axisReduced[d]) continue;
      sliceStrides[d] = sliceStride;
      sliceStride *= inShape[d];
    }
  }
  const LongType outN = elementsOf(outShape);
  const LongType inN = elementsOf(inShape);
  const bool isIndexMonoid = args.monoid == ReduceMonoid::ARGMAX || args.monoid == ReduceMonoid::ARGMIN ||
                              args.monoid == ReduceMonoid::FIRST_MATCH || args.monoid == ReduceMonoid::LAST_MATCH;
  const bool isMoments = args.monoid == ReduceMonoid::MOMENTS;
  // SUM / PROD are the two order-sensitive monoids this cluster's fix
  // targets (ADR-0141 Cluster E): their elements are bucketed per output
  // below, in the same ascending visitation order this loop already walks,
  // then folded by foldReduceOrdered in the dispatcher's own resolved
  // association instead of this loop's flat running accumulator. MOMENTS
  // folds its (n, mean, M2) leaves through the same association (below).
  // MAX/MIN compare exact stored values (association does not change the
  // result), and the index monoids keep their flat first/last pick.
  const bool isOrderedFold = args.monoid == ReduceMonoid::SUM || args.monoid == ReduceMonoid::PROD;
  RefValue out;
  out.type = isIndexMonoid ? DataType::INT64 : lane.compute;
  out.role = RefRole::COMPUTE;
  out.tile = outShape;
  out.bits.assign(static_cast<size_t>(outN), 0ULL);
  std::vector<double> acc(static_cast<size_t>(outN), 0.0);
  std::vector<double> bestValue(static_cast<size_t>(outN), 0.0);
  std::vector<int64_t> bestIndex(static_cast<size_t>(outN), -1);
  std::vector<bool> seen(static_cast<size_t>(outN), false);
  // ADR-0182 NaN-first: once an output's first NaN element is kept it is never displaced, and its raw element
  // bits are kept so the result is never re-encoded through `double` (a payload/sign survives only as bits).
  std::vector<bool> nanKept(static_cast<size_t>(outN), false);
  std::vector<uint64_t> nanBits(static_cast<size_t>(outN), 0ULL);
  std::vector<std::vector<double>> orderedBuckets;
  if (isOrderedFold) orderedBuckets.resize(static_cast<size_t>(outN));
  // MOMENTS's own 3-slot FoldState (n, mean, M2; ReduceContract.h:55-73): one
  // initWithValue leaf per element, folded by refMomentsUpdate in the
  // dispatcher's resolved association -- written independently of the shared
  // momentsUpdateMean/momentsUpdateM2 ExprGraph helpers RefStreamedLane's
  // `.expand(TensorOp::REDUCE)` consumes, so the two lanes stay two
  // independent derivations of the same contract. Always DOUBLE regardless of
  // in.type, same as native's SummaryStatsData.
  std::vector<std::vector<RefMoments>> momentsBuckets;
  if (isMoments) momentsBuckets.resize(static_cast<size_t>(outN));
  const bool inIntegral = refIsIntegralType(in.type);
  // An integral MAX / MIN folds exactly in its integral accumulator (out.type),
  // starting at that type's own identity bits (reduceMonoidIdentityBits): a
  // double cannot hold every INT64 value, and the double +-inf identity is no
  // integer at all (ReduceContract.h: no lane converts a double sentinel).
  const bool integralExtremum = (args.monoid == ReduceMonoid::MAX || args.monoid == ReduceMonoid::MIN) &&
                                inIntegral && refIsIntegralType(out.type);
  const bool accumulatorUnsigned = integralExtremum && refIsUnsignedType(out.type);
  // An integral SUM / PROD folds exactly in its integral accumulator (out.type) as well -- never
  // through the double carrier below, which holds an integer exactly only up to 2^53: an INT64 /
  // UINT64 sum or product past it rounded here and disagreed bit for bit with RefStreamedLane's
  // expanded ADD / MUL (refApplyBinary's int64_t path through refEncodeInt) and with native's
  // AggregateType<X>::type accumulation (KernelSpecPilots.cpp reduce_sum: "bit-exact with
  // AggregateType<X>::type"). Integer + and * modulo 2^width are associative and commutative, so
  // no association (args.reduceOrder) can change the bits and the fold runs in visitation order.
  const bool integralOrderedFold = isOrderedFold && inIntegral && refIsIntegralType(out.type);
  std::vector<int64_t> integralAcc;
  if (integralExtremum || integralOrderedFold)
    integralAcc.assign(static_cast<size_t>(outN),
                       refDecodeInt(reduceMonoidIdentityBits(args.monoid, out.type), out.type));
  // An integral ARGMAX / ARGMIN compares exact mapped values in their own signedness, like the integral
  // MAX / MIN above: a double holds no more than 2^53, so wide keys (argamax / argamin's UMAX - x over
  // UINT64) would round into ties and the first-extreme rule would keep the slice's first position. The
  // slice's first element seeds the pick: every element beats or ties indexFoldStart, so starting from it
  // at that position picks exactly what starting from indexFoldStart does.
  const bool integralIndex =
      (args.monoid == ReduceMonoid::ARGMAX || args.monoid == ReduceMonoid::ARGMIN) && inIntegral;
  const bool indexUnsigned = integralIndex && refIsUnsignedType(in.type);
  std::vector<int64_t> bestIntegral;
  if (integralIndex) bestIntegral.assign(static_cast<size_t>(outN), 0);
  for (LongType flat = 0; flat < inN; ++flat) {
    LongType outFlat = 0;
    LongType slicePosition = 0;
    for (size_t d = 0; d < inShape.size(); ++d) {
      LongType coord = inStrides[d] == 0 ? 0 : (flat / inStrides[d]) % inShape[d];
      slicePosition += coord * sliceStrides[d];
      if (outShape[d] == 1) coord = 0;
      outFlat += coord * (d < outStrides.size() ? outStrides[d] : 0);
    }
    // refDecodeInt reinterprets a UINT64 raw value >= 2^63 as negative
    // int64_t; every consumer of `value` below that is not the dedicated
    // integralExtremum (MAX/MIN) or integralIndex (ARGMAX/ARGMIN) path --
    // SUM/PROD's orderedBuckets, FIRST_MATCH/LAST_MATCH's `value >
    // 0.0`, MOMENTS -- needs the TRUE unsigned magnitude instead, recovered
    // the same way exprAbs/exprDiv above do (static_cast<uint64_t> of the
    // int64_t decode is the original bit pattern, exact up to double's
    // normal 2^53 precision limit, same limit every other wide integral
    // type here already accepts).
    const double value =
        !inIntegral ? refDecodeFloat(in.bits[static_cast<size_t>(flat)], in.type)
                    : (in.type == DataType::UINT64
                           ? static_cast<double>(
                                 static_cast<uint64_t>(refDecodeInt(in.bits[static_cast<size_t>(flat)], in.type)))
                           : static_cast<double>(refDecodeInt(in.bits[static_cast<size_t>(flat)], in.type)));
    const size_t oi = static_cast<size_t>(outFlat);
    switch (args.monoid) {
      // A float SUM / PROD is bucketed, never streamed into acc[oi] directly: foldReduceOrdered
      // below folds each output's own bucket in the dispatcher's resolved association once every
      // element has been visited. An integral one folds in integralAcc as it goes (see
      // integralOrderedFold above).
      case ReduceMonoid::SUM:
      case ReduceMonoid::PROD: {
        if (!integralOrderedFold) {
          orderedBuckets[oi].push_back(value);
          break;
        }
        // The element widened to the accumulator exactly as MAX / MIN below widen theirs, combined
        // as unsigned 64-bit (a wrap is then defined, never signed-overflow UB), then reduced to
        // the accumulator's own width and signedness again.
        const uint64_t held = static_cast<uint64_t>(
            refDecodeInt(refEncodeInt(refDecodeInt(in.bits[static_cast<size_t>(flat)], in.type), out.type), out.type));
        const uint64_t current = static_cast<uint64_t>(integralAcc[oi]);
        integralAcc[oi] = refDecodeInt(
            refEncodeInt(static_cast<int64_t>(args.monoid == ReduceMonoid::SUM ? current + held : current * held),
                         out.type),
            out.type);
        break;
      }
      // MAX / MIN / ARGMAX / ARGMIN follow the shared contract (ReduceContract.h),
      // ADR-0182 NaN-first. A slice starts at the monoid's identity
      // (reduceMonoidIdentity) or index fold start (indexFoldStart, at the
      // slice's first position). Over the elements in this loop's ascending
      // logical C order the FIRST NaN wins, keeps its raw element bits (MAX /
      // MIN) or its position (ARGMAX / ARGMIN), and is never displaced;
      // otherwise an element replaces the kept one only when it strictly beats
      // it (indexPickOf's direction), so a tie keeps the earlier element and
      // its bits (-0 vs +0). An all-NaN slice yields its first element.
      case ReduceMonoid::MAX:
      case ReduceMonoid::MIN: {
        if (integralExtremum) {
          // The element widened to the accumulator, compared in its signedness.
          const int64_t held =
              refDecodeInt(refEncodeInt(refDecodeInt(in.bits[static_cast<size_t>(flat)], in.type), out.type), out.type);
          const int64_t current = integralAcc[oi];
          const bool greater = accumulatorUnsigned ? static_cast<uint64_t>(held) > static_cast<uint64_t>(current)
                                                   : held > current;
          const bool less = accumulatorUnsigned ? static_cast<uint64_t>(held) < static_cast<uint64_t>(current)
                                                : held < current;
          if (args.monoid == ReduceMonoid::MAX ? greater : less) integralAcc[oi] = held;
          break;
        }
        if (!seen[oi]) acc[oi] = reduceMonoidIdentity(args.monoid);
        if (nanKept[oi]) break;  // the first NaN wins and is never displaced
        if (std::isnan(value)) {
          acc[oi] = value;
          nanKept[oi] = true;
          nanBits[oi] = in.bits[static_cast<size_t>(flat)];
          break;
        }
        const bool beats = args.monoid == ReduceMonoid::MAX ? value > acc[oi] : value < acc[oi];
        if (beats) acc[oi] = value;
        break;
      }
      case ReduceMonoid::ARGMAX:
      case ReduceMonoid::ARGMIN: {
        if (integralIndex) {
          const int64_t held = refDecodeInt(in.bits[static_cast<size_t>(flat)], in.type);
          if (!seen[oi]) {
            bestIntegral[oi] = held;
            bestIndex[oi] = slicePosition;
            break;
          }
          const int64_t current = bestIntegral[oi];
          const bool greater = indexUnsigned ? static_cast<uint64_t>(held) > static_cast<uint64_t>(current)
                                             : held > current;
          const bool less = indexUnsigned ? static_cast<uint64_t>(held) < static_cast<uint64_t>(current)
                                          : held < current;
          if (indexPickOf(args.monoid).greater ? greater : less) {
            bestIntegral[oi] = held;
            bestIndex[oi] = slicePosition;
          }
          break;
        }
        if (!seen[oi]) {
          bestValue[oi] = indexFoldStart(args.monoid);
          bestIndex[oi] = slicePosition;
        }
        if (nanKept[oi]) break;  // the first NaN's position wins and is never displaced
        if (std::isnan(value)) {
          bestValue[oi] = value;
          bestIndex[oi] = slicePosition;
          nanKept[oi] = true;
          break;
        }
        const bool beats = indexPickOf(args.monoid).greater ? value > bestValue[oi] : value < bestValue[oi];
        if (beats) {
          bestValue[oi] = value;
          bestIndex[oi] = slicePosition;
        }
        break;
      }
      case ReduceMonoid::MOMENTS: momentsBuckets[oi].push_back(RefMoments{1.0, value, 0.0}); break;
      // FIRST_MATCH / LAST_MATCH: position of the first / last mapped element
      // that is positive, in the C order of the reduced axes; no such element
      // (an empty slice included) leaves bestIndex at its -1 initializer
      // (ReduceContract.h:74-77).
      case ReduceMonoid::FIRST_MATCH:
        if (bestIndex[oi] < 0 && value > 0.0) bestIndex[oi] = slicePosition;
        break;
      case ReduceMonoid::LAST_MATCH:
        if (value > 0.0) bestIndex[oi] = slicePosition;
        break;
      default:
        THROW_EXCEPTION("RefWholeLane REDUCE: ONLINE_SOFTMAX has no whole-tensor fold (the attention/softmax composite row program owns it, never a generic REDUCE token)");
    }
    seen[oi] = true;
  }
  if (isOrderedFold && !integralOrderedFold) {
    const double identity = reduceMonoidIdentity(args.monoid);
    const bool isProd = args.monoid == ReduceMonoid::PROD;
    // Every combine rounds through the compute type's width (a storage
    // round-trip, skipped for an integral compute type).
    const bool roundSteps = !refIsIntegralType(lane.compute);
    const DataType computeType = lane.compute;
    const auto combine = [isProd, roundSteps, computeType](double a, double b) {
      const double v = isProd ? a * b : a + b;
      return roundSteps ? refDecodeFloat(refEncodeFloat(v, computeType), computeType) : v;
    };
    for (size_t oi = 0; oi < static_cast<size_t>(outN); ++oi)
      acc[oi] = foldReduceOrdered(orderedBuckets[oi], args.reduceOrder, identity, combine);
  }
  if (isMoments) {
    RefValue nOut;
    nOut.type = DataType::DOUBLE;
    nOut.role = RefRole::COMPUTE;
    nOut.tile = outShape;
    nOut.bits.resize(static_cast<size_t>(outN));
    RefValue meanOut;
    meanOut.type = DataType::DOUBLE;
    meanOut.role = RefRole::COMPUTE;
    meanOut.tile = outShape;
    meanOut.bits.resize(static_cast<size_t>(outN));
    RefValue m2Out;
    m2Out.type = DataType::DOUBLE;
    m2Out.role = RefRole::COMPUTE;
    m2Out.tile = outShape;
    m2Out.bits.resize(static_cast<size_t>(outN));
    for (size_t oi = 0; oi < static_cast<size_t>(outN); ++oi) {
      const RefMoments moments =
          foldReduceOrdered(momentsBuckets[oi], args.reduceOrder, RefMoments{}, refMomentsUpdate);
      nOut.bits[oi] = refEncodeFloat(moments.n, DataType::DOUBLE);
      meanOut.bits[oi] = refEncodeFloat(moments.mean, DataType::DOUBLE);
      m2Out.bits[oi] = refEncodeFloat(moments.m2, DataType::DOUBLE);
    }
    return {nOut, meanOut, m2Out};
  }
  const bool outIntegral = refIsIntegralType(out.type);
  for (size_t oi = 0; oi < static_cast<size_t>(outN); ++oi) {
    if (isIndexMonoid) {
      out.bits[oi] = refEncodeInt(bestIndex[oi], DataType::INT64);
    } else if (integralExtremum || integralOrderedFold) {
      out.bits[oi] = refEncodeInt(integralAcc[oi], out.type);
    } else if (nanKept[oi] && out.type == in.type &&
               (out.type == DataType::FLOAT32 || out.type == DataType::DOUBLE)) {
      // ADR-0182: FLOAT32 / DOUBLE keep the first NaN element's own bits, never re-encoded through double.
      // HALF / BFLOAT16 / FP8 yield the type's canonical NaN (390bde Option A: native accumulates them in float),
      // which refEncodeFloat of a NaN produces below.
      out.bits[oi] = nanBits[oi];
    } else {
      out.bits[oi] = outIntegral ? refEncodeInt(static_cast<int64_t>(acc[oi]), out.type) : refEncodeFloat(acc[oi], out.type);
    }
  }
  return {out};
}

// The arithmetic of the one fixed join native's host attention dot applies to its
// kAttentionHostDotLanes partial sums (attentionHostDotJoin, the same tree the streamed lane's dot
// join graph maps): values this lane holds rounded to its compute type, each add rounded back to it.
struct RefContractJoinLane {
  using Value = double;
  DataType compute;
  Value add(Value a, Value b) const {
    return refIsIntegralType(compute) ? a + b : refDecodeFloat(refEncodeFloat(a + b, compute), compute);
  }
};

// blockReduceSum's two-level tree (device_primitives.cuh:75-88) on the host, the join the
// stated BLOCK_TREE association names: each 32-chain group folds through the descending-offset
// butterfly (offsets 16, 8, 4, 2, 1 -- warpReduceSum) into a warp total, then warp 0's butterfly
// folds the first numWarps totals, lanes >= numWarps contributing an exact +0.0 (identity except
// a -0.0 warp total, which the zero-fill turns into +0.0 -- stated in KernelLaneTables.h's
// descriptor comment). `chains` holds every chain total; the result is lane 0's.
double blockTreeJoin(const std::vector<double>& chains, int blockDim) {
  const int numWarps = (blockDim + 31) / 32;
  double warpTotals[32];
  for (int w = 0; w < numWarps; ++w) {
    double values[32];
    for (int l = 0; l < 32; ++l) {
      const int chain = w * 32 + l;
      values[l] = chain < blockDim ? chains[static_cast<size_t>(chain)] : 0.0;
    }
    for (int offset = 16; offset > 0; offset /= 2)
      for (int l = 0; l + offset < 32; ++l) values[l] += values[l + offset];
    warpTotals[w] = values[0];
  }
  double second[32];
  for (int l = 0; l < 32; ++l) second[l] = l < numWarps ? warpTotals[l] : 0.0;
  for (int offset = 16; offset > 0; offset /= 2)
    for (int l = 0; l + offset < 32; ++l) second[l] += second[l + offset];
  return second[0];
}

template <typename Lane>
std::vector<typename Lane::Value> tokenContractWhole(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue& left = args.operands.at(0);
  const RefValue& right = args.operands.at(1);
  const std::vector<LongType>& leftShape = left.tile;
  const std::vector<LongType>& rightShape = right.tile;
  const int rightKAxisRaw = args.axes.size() > 1 ? args.axes[1] : -2;
  const int rightKAxis = rightKAxisRaw < 0 ? static_cast<int>(rightShape.size()) + rightKAxisRaw : rightKAxisRaw;
  const bool rightKLast = rightKAxis == static_cast<int>(rightShape.size()) - 1;
  const LongType K = leftShape.back();
  const LongType M = leftShape.size() >= 2 ? leftShape[leftShape.size() - 2] : 1;
  const LongType N = rightKLast ? (rightShape.size() >= 2 ? rightShape[rightShape.size() - 2] : 1) : rightShape.back();
  const std::vector<LongType>& outShape = args.shape;
  LongType batch = 1;
  for (size_t d = 0; d + 2 < outShape.size(); ++d) batch *= outShape[d];
  const std::vector<LongType> leftStrides = denseCStrides(leftShape);
  const std::vector<LongType> rightStrides = denseCStrides(rightShape);
  const std::vector<LongType> outStrides = denseCStrides(outShape);
  // b is the C-order flat index over every leading (batch) axis of outShape -- [B, H] for a rank-4
  // attention contraction, not just axis 0. Each operand's batch offset maps b's coordinates onto that
  // operand's own leading axes, right-aligned (the broadcast rule): an absent axis or one of extent 1
  // contributes nothing, any other extent must equal the output's. A single leading-axis stride
  // (strides[0]) is only that map at rank 3; at rank 4 it walks b past the operand's storage.
  const size_t outLead = outShape.size() >= 2 ? outShape.size() - 2 : 0;
  const auto batchOffsetsOf = [&](const std::vector<LongType>& shape, const std::vector<LongType>& strides,
                                  const char* operand) {
    std::vector<LongType> offsets(static_cast<size_t>(batch), 0);
    const size_t lead = shape.size() >= 2 ? shape.size() - 2 : 0;
    if (lead > outLead)
      THROW_EXCEPTION((std::string("RefWholeLane CONTRACT: the ") + operand + " operand has " + std::to_string(lead) +
                       " batch axes, the output " + std::to_string(outLead))
                          .c_str());
    for (size_t back = 0; back < lead; ++back) {
      const LongType extent = shape[lead - 1 - back];
      const LongType outExtent = outShape[outLead - 1 - back];
      if (extent != 1 && extent != outExtent)
        THROW_EXCEPTION((std::string("RefWholeLane CONTRACT: the ") + operand + " operand's batch extent " +
                         std::to_string(extent) + " neither equals the output's " + std::to_string(outExtent) +
                         " nor broadcasts from 1")
                            .c_str());
    }
    for (LongType b = 0; b < batch; ++b) {
      LongType remaining = b;
      LongType offset = 0;
      for (size_t back = 0; back < outLead; ++back) {
        const LongType outExtent = outShape[outLead - 1 - back];
        const LongType coord = remaining % outExtent;
        remaining /= outExtent;
        if (back < lead && shape[lead - 1 - back] != 1) offset += coord * strides[lead - 1 - back];
      }
      offsets[static_cast<size_t>(b)] = offset;
    }
    return offsets;
  };
  const std::vector<LongType> leftBatchOffsets = batchOffsetsOf(leftShape, leftStrides, "left");
  const std::vector<LongType> rightBatchOffsets = batchOffsetsOf(rightShape, rightStrides, "right");
  const std::vector<LongType> outBatchOffsets = batchOffsetsOf(outShape, outStrides, "output");
  RefValue out;
  out.type = lane.compute;
  out.role = RefRole::COMPUTE;
  out.tile = outShape;
  const LongType outN = elementsOf(outShape);
  const bool leftIntegral = refIsIntegralType(left.type);
  const bool rightIntegral = refIsIntegralType(right.type);
  const auto leftOffsetOf = [&](LongType b, LongType m, LongType k) {
    return leftBatchOffsets[static_cast<size_t>(b)] + m * leftStrides[leftStrides.size() - 2] + k * leftStrides.back();
  };
  const auto rightOffsetOf = [&](LongType b, LongType n, LongType k) {
    const LongType base = rightBatchOffsets[static_cast<size_t>(b)];
    return rightKLast ? base + n * rightStrides[rightStrides.size() - 2] + k * rightStrides.back()
                      : base + k * rightStrides[rightStrides.size() - 2] + n * rightStrides.back();
  };
  const auto outOffsetOf = [&](LongType b, LongType m, LongType n) {
    return outBatchOffsets[static_cast<size_t>(b)] + m * outStrides[outStrides.size() - 2] + n * outStrides.back();
  };
  // An integral accumulator (gemmAccumulator, MatmulContract.cpp: AggregateType<T> for a same-type integer
  // product, INT64 for every other integer mix) is native's integer GEMM. helpers/cpu/MmulHelper.cpp's
  // usualGemm<T, T, T> sums `accum += a * b` in AccT = AggregateType<T3> and stores static_cast<T3>(accum); a
  // mixed integer product casts each operand to INT64 (mixedGemmComputeType), runs that loop in INT64 and assigns
  // the result back; the GEMV and dot helpers sum in the same accumulator. Each step wraps modulo 2^w of the
  // accumulator's width w, and the store wraps modulo the output's width, never wider than w. Modular addition
  // and multiplication are exact, associative and commutative, so whatever order or partial-sum tree native folds
  // in, the stored value is the exact sum of the exact products reduced modulo the output's width. This fold takes
  // that sum in uint64_t, whose wrapping arithmetic is defined and holds every narrower modulus, and stores it into
  // the accumulator through refEncodeInt's wrap; the template's NARROW to storage is INTEGER_WRAP, native's
  // integer conversion (ReferenceArithmetic.h refConvertElement). No association applies: contractLanes and a
  // stated tree change nothing modulo 2^w.
  if (refIsIntegralType(lane.compute)) {
    if (!leftIntegral || !rightIntegral)
      THROW_EXCEPTION("RefWholeLane CONTRACT: an integral accumulator over a floating operand; native's integer "
                      "GEMM reads integer storage only");
    out.bits.assign(static_cast<size_t>(outN), refEncodeInt(0, lane.compute));
    for (LongType b = 0; b < batch; ++b) {
      for (LongType m = 0; m < M; ++m) {
        for (LongType n = 0; n < N; ++n) {
          uint64_t sum = 0;
          for (LongType k = 0; k < K; ++k) {
            const uint64_t lv =
                static_cast<uint64_t>(refDecodeInt(left.bits[static_cast<size_t>(leftOffsetOf(b, m, k))], left.type));
            const uint64_t rv =
                static_cast<uint64_t>(refDecodeInt(right.bits[static_cast<size_t>(rightOffsetOf(b, n, k))], right.type));
            sum += lv * rv;
          }
          out.bits[static_cast<size_t>(outOffsetOf(b, m, n))] = refEncodeInt(static_cast<int64_t>(sum), lane.compute);
        }
      }
    }
    return {out};
  }
  out.bits.assign(static_cast<size_t>(outN), refEncodeFloat(0.0, lane.compute));
  // Native's own K association when it is not the plain ascending chain (TensorTokenArgs::
  // contractLanes): the host attention dot keeps kAttentionHostDotLanes interleaved partial sums,
  // partial l folding the terms k = l (mod lanes) in ascending k from zero, and joins them in
  // attentionHostDotJoin's one fixed tree. A TILED_DOT vendor primitive is free to ignore the
  // request; this lane folds the contraction itself, so it reproduces native's association.
  int partialLanes = args.contractLanes < 1 ? 1 : args.contractLanes;
  // The stated BLOCK_TREE association (KernelLaneTables.h's descriptor; the row states the CUDA
  // kernel's tree): the lowering resolves the artifact's own geometry HERE -- this lane runs on
  // the artifact, and device specifics belong to the lowering, never to describe time.
  bool treeMode = args.associationTree == TensorTokenArgs<RefValue>::AssociationTree::BLOCK_TREE &&
                  args.associationElementsPerBlock > 0;
  const int treeElemsPerBlock = args.associationElementsPerBlock;
#if defined(SD_CUDA)
  if (treeMode) {
    // elemsPerBlock 32 is the one-warp case (the Q8_0 kernel's reduction is 32 chains joined by
    // ONE butterfly -- a property of the format, not the launch geometry); elemsPerBlock 256
    // (Q4_K / Q6_K) folds the blockDim chains of each 256-element block, blockDim read from the
    // SAME LaunchDims key the native kernel itself reads (one source).
    if (treeElemsPerBlock == 32) {
      partialLanes = 32;
    } else if (args.associationBlockDim > 0) {
      partialLanes = args.associationBlockDim;
    } else if (args.associationKey != nullptr) {
      partialLanes = static_cast<int>(getGridStrideLaunchDims(args.associationKey, 1).y);
    } else {
      partialLanes = 0;
    }
    if (partialLanes <= 0)
      THROW_EXCEPTION(("RefWholeLane CONTRACT: the stated block tree resolved no chain count (elemsPerBlock " +
                       std::to_string(treeElemsPerBlock) + ", blockDim " +
                       std::to_string(args.associationBlockDim) + ", key '" +
                       (args.associationKey == nullptr ? "" : args.associationKey) + "')")
                          .c_str());
  }
#else
  if (treeMode) {
    // CPU artifact: native's helper is the serial ascending chain; the row's descriptor states
    // the CUDA kernel's tree, and this lane applies the association of the artifact it runs on.
    treeMode = false;
    partialLanes = 1;
  }
#endif
  if (!treeMode && partialLanes != 1 && partialLanes != kAttentionHostDotLanes) {
    const std::string message = "RefWholeLane CONTRACT: the only interleaved K association native states is the host "
                                "attention dot's " + std::to_string(kAttentionHostDotLanes) +
                                " partial sums, not " + std::to_string(partialLanes);
    THROW_EXCEPTION(message.c_str());
  }
  if (treeMode && partialLanes % 32 != 0)
    THROW_EXCEPTION("RefWholeLane CONTRACT: the stated block tree's chain count is not a multiple of 32");
  for (LongType b = 0; b < batch; ++b) {
    for (LongType m = 0; m < M; ++m) {
      for (LongType n = 0; n < N; ++n) {
        std::vector<double> parts(treeMode ? partialLanes : kAttentionHostDotLanes, 0.0);
        for (LongType k = 0; k < K; ++k) {
          double& acc = treeMode ? parts[static_cast<size_t>((k % treeElemsPerBlock) % partialLanes)]
                                 : parts[static_cast<size_t>(k % partialLanes)];
          const LongType leftOff = leftOffsetOf(b, m, k);
          const LongType rightOff = rightOffsetOf(b, n, k);
          const double lv = leftIntegral ? static_cast<double>(refDecodeInt(left.bits[static_cast<size_t>(leftOff)], left.type))
                                         : refDecodeFloat(left.bits[static_cast<size_t>(leftOff)], left.type);
          const double rv = rightIntegral ? static_cast<double>(refDecodeInt(right.bits[static_cast<size_t>(rightOff)], right.type))
                                          : refDecodeFloat(right.bits[static_cast<size_t>(rightOff)], right.type);
          // A TILED_DOT's ascending K as native's usualGemm writes it (an integral compute type
          // took the exact modular fold above). The float compute type honors this lane's own declared NativeFmaPolicy
          // (lane.table().traits.fmaPolicy) exactly as contractStepGraph/admitFmaSum
          // (KernelTemplates.h / FmaSumContraction.cpp) honor it for the streamed lane's
          // EXPAND-mode K step: CONTRACT_ONE_PRODUCT folds through refFma (single rounding),
          // every other policy (SEPARATE -- the only value either reference table currently
          // declares -- UNSPECIFIED, VENDOR_DECIDES) keeps the two separate roundings native's
          // usualGemm loop compiles to without fusion. SERIAL_FMA's own fma chain is a
          // different, row-level property (MatmulProgramKind, not NativeFmaPolicy) that always
          // EXPANDs and never reaches this primitive.
          if (lane.table().traits.fmaPolicy == kernelspec::NativeFmaPolicy::CONTRACT_ONE_PRODUCT) {
            acc = refFma(lv, rv, acc, lane.compute);
          } else {
            const double product = refDecodeFloat(refEncodeFloat(lv * rv, lane.compute), lane.compute);
            acc = refDecodeFloat(refEncodeFloat(acc + product, lane.compute), lane.compute);
          }
        }
        const double folded = !treeMode
                                  ? (partialLanes == 1
                                         ? parts[0]
                                         : attentionHostDotJoin(RefContractJoinLane{lane.compute}, parts))
                                  : blockTreeJoin(parts, partialLanes);
        out.bits[static_cast<size_t>(outOffsetOf(b, m, n))] = refEncodeFloat(folded, lane.compute);
      }
    }
  }
  return {out};
}

template <typename Lane>
std::vector<typename Lane::Value> tokenPermute(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  // expandRead's "read the whole kept input" path (KernelTemplates.h) issues this
  // PERMUTE with empty operands and args.stream set to the TensorOp::READ it is
  // expanding. That stream is exactly what bindMapStreams / emitPosition's own
  // per-input binder (RowDispatchTemplates.h) already bound for every ordinal the
  // row references, real or synthetic -- a synthetic ordinal is how a
  // usesOffsetRead/lastAxisHalves row (cross; geglu/reglu/swiglu) addresses a
  // shifted/halved read of a REAL input that is not itself a separate supplied
  // input. tokenRead<RefStreamedLane> already consults lane.stream(args.stream)
  // for the identical READ token; falling through to loadTensor(args.stream, {})
  // here instead treated that synthetic ordinal as a literal suppliedInputs index
  // and threw "loadTensor input index out of range" for exactly those rows, on
  // this (whole) lane only -- the streamed lane's own EMIT-mode READ never
  // reaches this function. Only a stream nothing ever bound still falls back to
  // loadTensor (the plain, non-shifted real-input case: bindMapStreams binds
  // those too, through the same pio->read(source, {}), so this is a no-op change
  // there).
  RefValue in;
  if (!args.operands.empty()) {
    in = args.operands.at(0);
  } else {
    const auto& loader = lane.stream(args.stream);
    in = loader ? loader(RefValue{}, args.order) : lane.loadTensor(args.stream, {});
  }
  std::vector<int> axes = args.axes;
  if (axes.empty()) {
    axes.resize(in.tile.size());
    for (size_t i = 0; i < axes.size(); ++i)
      axes[i] = args.order == 'f' ? static_cast<int>(axes.size()) - 1 - static_cast<int>(i) : static_cast<int>(i);
  }
  std::vector<LongType> outShape(axes.size());
  for (size_t d = 0; d < axes.size(); ++d) outShape[d] = in.tile.at(static_cast<size_t>(axes[d]));
  const std::vector<LongType> inStrides = denseCStrides(in.tile);
  const std::vector<LongType> outStrides = denseCStrides(outShape);
  RefValue out;
  out.type = in.type;
  out.role = in.role;
  out.tile = outShape;
  const LongType n = elementsOf(outShape);
  out.bits.resize(static_cast<size_t>(n));
  for (LongType flat = 0; flat < n; ++flat) {
    LongType srcOffset = 0;
    for (size_t d = 0; d < axes.size(); ++d) {
      const LongType coord = outStrides[d] == 0 ? 0 : (flat / outStrides[d]) % outShape[d];
      srcOffset += coord * inStrides.at(static_cast<size_t>(axes[d]));
    }
    const size_t idx = static_cast<size_t>(srcOffset);
    out.bits[static_cast<size_t>(flat)] = idx < in.bits.size() ? in.bits[idx] : 0;
  }
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenPrefix(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  (void)lane;
  const RefValue& in = args.operands.at(0);
  const LongType count = args.bound < 0 ? static_cast<LongType>(in.bits.size()) : args.bound;
  RefValue out;
  out.type = in.type;
  out.role = in.role;
  out.tile = {count};
  const size_t take = std::min<size_t>(static_cast<size_t>(count), in.bits.size());
  out.bits.assign(in.bits.begin(), in.bits.begin() + static_cast<long>(take));
  out.bits.resize(static_cast<size_t>(count), 0ULL);
  return {out};
}
template <typename Lane>
std::vector<typename Lane::Value> tokenIota(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const int axis = args.axes.empty() ? 0 : args.axes.at(0);
  const LongType n = args.shape.at(static_cast<size_t>(axis));
  refRequirePositionSpan("IOTA", lane.compute, {{0, std::max<LongType>(0, n - 1)}});
  RefValue out;
  out.type = lane.compute;
  out.role = RefRole::POSITION;
  out.tile = args.shape;
  const LongType total = elementsOf(args.shape);
  out.bits.resize(static_cast<size_t>(total));
  const std::vector<LongType> strides = denseCStrides(args.shape);
  const bool integral = lane.integral;
  for (LongType flat = 0; flat < total; ++flat) {
    const LongType coord = strides[static_cast<size_t>(axis)] == 0 ? 0 : (flat / strides[static_cast<size_t>(axis)]) % n;
    out.bits[static_cast<size_t>(flat)] =
        integral ? refEncodeInt(coord, lane.compute) : refEncodeFloat(static_cast<double>(coord), lane.compute);
  }
  return {out};
}

// ── the four whole-space norm tokens (U26 unit 2) ───────────────────────────

// WINDOW: the sliding-window view, pure element movement and zero fill (no
// arithmetic, so the bits move unchanged). The output is `args.shape` -- the
// input's shape with the window count W = before + after + 1 appended as a
// new last axis -- and out[..., p, w] holds the input element whose
// axis-`axis` coordinate is clip(p - before + w) to the axis extent, every
// other coordinate the output's own; outside the extent it is zero (raw
// zero bits are 0.0 / 0 / false for every storage type). The windowed NORM
// folds this last axis per position.
template <typename Lane>
std::vector<typename Lane::Value> tokenWindow(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue& in = args.operands.at(0);
  const int axis = args.axes.empty() ? 0 : args.axes.at(0);
  const LongType before = args.bound;
  const LongType after = args.scales.empty() ? 0 : args.scales.at(0);
  const LongType window = before + after + 1;
  const std::vector<LongType>& outShape = args.shape;
  const std::vector<LongType> inShape = in.tile.empty() ? std::vector<LongType>{1} : in.tile;
  refRequireToken(static_cast<int>(outShape.size()) == static_cast<int>(inShape.size()) + 1, lane.rowName, "WINDOW_SHAPE",
                  "the output's rank", std::to_string(outShape.size()));
  for (int d = 0; d < static_cast<int>(inShape.size()); ++d) {
    if (d == axis) continue;
    refRequireToken(outShape.at(static_cast<size_t>(d)) == inShape.at(static_cast<size_t>(d)), lane.rowName,
                    "WINDOW_SHAPE", "a non-axis extent", std::to_string(outShape.at(static_cast<size_t>(d))));
  }
  refRequireToken(outShape.at(static_cast<size_t>(axis)) == inShape.at(static_cast<size_t>(axis)), lane.rowName,
                  "WINDOW_SHAPE", "the axis extent", std::to_string(outShape.at(static_cast<size_t>(axis))));
  refRequireToken(outShape.back() == window, lane.rowName, "WINDOW_SHAPE", "the window count",
                  std::to_string(outShape.back()));
  const std::vector<LongType> outStrides = denseCStrides(outShape);
  const std::vector<LongType> inStrides = denseCStrides(inShape);
  RefValue out;
  out.type = in.type;
  out.role = in.role;
  out.tile = outShape;
  const LongType total = elementsOf(outShape);
  out.bits.resize(static_cast<size_t>(total), 0ULL);
  std::vector<LongType> coords(static_cast<size_t>(outShape.size()), 0);
  for (LongType flat = 0; flat < total; ++flat) {
    // Dense C-order strides: the coordinates come off the outermost axis first (its stride is the largest), each
    // remainder carried inward.
    LongType rest = flat;
    for (int d = 0; d < static_cast<int>(outShape.size()); ++d) {
      const LongType stride = outStrides[static_cast<size_t>(d)];
      coords[static_cast<size_t>(d)] = stride == 0 ? 0 : rest / stride;
      if (stride != 0) rest %= stride;
    }
    const LongType w = coords.back();
    const LongType srcCoord = coords[static_cast<size_t>(axis)] - before + w;
    if (srcCoord < 0 || srcCoord >= inShape.at(static_cast<size_t>(axis))) continue;  // stays the zero fill
    LongType inFlat = 0;
    for (int d = 0; d < static_cast<int>(inShape.size()); ++d)
      inFlat += (d == axis ? srcCoord : coords[static_cast<size_t>(d)]) * inStrides[static_cast<size_t>(d)];
    out.bits[static_cast<size_t>(flat)] = in.bits.at(static_cast<size_t>(inFlat));
  }
  return {out};
}

// TREE_FOLD: the LAST axis of the input folds through the declared
// ReduceBlock tree (args.scales = {lanes, group}: lanes the block width B,
// group the spec's grouping, 0 = one tree over the block), accumulating in
// `args.type` -- the association the row's spec declares, exactly what
// native's own fold runs (ReduceBlock.h's contract, ADR-0141).
//   lanes == 1: the serial ascending fold over the whole extent (the
//               per-position window sum: one thread per position, native's
//               lrn rule; also the B == 1 block's own fold).
//   lanes > 1: thread t folds elements t, t + B, t + 2B, ... in index order
//               from the identity; the partials are padded to the next power
//               of two with the start (which every partial has already
//               joined, so merging it changes no bit), and each merge tree
//               combines position i with i + n/2 (the lower index first),
//               within each `group` threads first (group > 0) and then one
//               tree over the group totals (group 0: one tree over the
//               block). The -0.0-to-+0.0 exact-zero-partial caveat the
//               CONTRACT tree's descriptor states applies here too.
// Float accumulators round to `args.type` after every add (the accumulator's
// own precision; DOUBLE and the integral types accumulate exactly).
template <typename Lane>
std::vector<typename Lane::Value> tokenTreeFold(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue& in = args.operands.at(0);
  const LongType lanes = args.scales.empty() ? 1 : args.scales.at(0);
  const LongType group = args.scales.size() < 2 ? 0 : args.scales.at(1);
  refRequireToken(lanes >= 1 && group >= 0, lane.rowName, "TREE_FOLD_TREE", "the declared lanes/group",
                  std::to_string(lanes) + "/" + std::to_string(group));
  const std::vector<LongType> inShape = in.tile.empty() ? std::vector<LongType>{1} : in.tile;
  const LongType extent = inShape.back();
  refRequireToken(lanes * group >= extent, lane.rowName, "TREE_FOLD_TREE", "the declared tree's capacity",
                  std::to_string(lanes * group));
  const std::vector<LongType> inStrides = denseCStrides(inShape);
  const LongType rows = elementsOf(inShape) / (extent > 0 ? extent : 1);
  const bool integralAcc = refIsIntegralType(args.type);
  RefValue out;
  out.type = args.type == DataType::UNKNOWN ? in.type : args.type;
  out.role = in.role;
  out.tile = inShape;
  out.tile.pop_back();
  const LongType outTotal = elementsOf(out.tile);
  out.bits.resize(static_cast<size_t>(outTotal));
  const auto round = [&](double v) -> double {
    if (integralAcc || args.type == DataType::DOUBLE) return v;
    return refDecodeFloat(refEncodeFloat(v, args.type), args.type);
  };
  // The monoid's update of `acc` with `m` (ReduceContract.cpp's reduceUpdate, the non-NaN-first form): a step folds
  // acc = update(acc, element), a merge lower = update(lower, upper), so MAX keeps sdMax(m, acc) = m > acc ? m : acc
  // and a tie keeps the earlier value. Each fold starts at, and pads with, the monoid's identity.
  const ReduceMonoid monoid = args.monoid;
  refRequireToken(monoid == ReduceMonoid::SUM || monoid == ReduceMonoid::PROD || monoid == ReduceMonoid::MAX ||
                      monoid == ReduceMonoid::MIN,
                  lane.rowName, "TREE_FOLD_MONOID", "SUM, PROD, MAX or MIN", std::to_string(static_cast<int>(monoid)));
  refRequireToken(!(integralAcc && extent == 0 && (monoid == ReduceMonoid::MAX || monoid == ReduceMonoid::MIN)),
                  lane.rowName, "TREE_FOLD_EMPTY", "a non-empty extremum fold into an integral accumulator", "0");
  const double identity = reduceMonoidIdentity(monoid);
  const auto add = [&](double a, double b) -> double {
    switch (monoid) {
      case ReduceMonoid::PROD: return round(a * b);
      case ReduceMonoid::MAX: return b > a ? b : a;
      case ReduceMonoid::MIN: return b < a ? b : a;
      default: return round(a + b);
    }
  };
  std::vector<LongType> inCoords(static_cast<size_t>(inShape.size()), 0);
  for (LongType r = 0; r < rows; ++r) {
    // Row r's base flat in the input (the last-axis coordinate stays 0 here).
    LongType rowBase = 0;
    LongType rest = r;
    for (int d = static_cast<int>(inShape.size()) - 2; d >= 0; --d) {
      const LongType dim = inShape.at(static_cast<size_t>(d));
      inCoords[static_cast<size_t>(d)] = dim == 0 ? 0 : rest % dim;
      rest /= dim;
      rowBase += inCoords[static_cast<size_t>(d)] * inStrides[static_cast<size_t>(d)];
    }
    double folded = identity;
    if (lanes == 1) {
      for (LongType e = 0; e < extent; ++e)
        folded = add(folded, refElementAsDouble(in, static_cast<size_t>(rowBase + e * inStrides.back())));
    } else {
      // The ReduceBlock tree: thread t folds elements t, t + B, ... in index
      // order from the identity; the partials pad to the next power of two
      // with the start, and each merge tree combines i with i + n/2 (the
      // lower index first) -- within each `group` threads first (group > 0),
      // then one tree over the group totals (group 0: one tree over the
      // block).
      std::vector<double> partials(static_cast<size_t>(lanes), identity);
      for (LongType t = 0; t < lanes; ++t)
        for (LongType e = t; e < extent; e += lanes)
          partials[static_cast<size_t>(t)] =
              add(partials[static_cast<size_t>(t)], refElementAsDouble(in, static_cast<size_t>(rowBase + e * inStrides.back())));
      // The padding: the next power of two, the start filling every slot past
      // the block width.
      LongType padded = 1;
      while (padded < lanes) padded *= 2;
      partials.resize(static_cast<size_t>(padded), identity);  // the start: the monoid's identity
      // One binary merge over `n` slots: slot i takes slot i + slot i + n/2.
      const auto mergeLevel = [&](std::vector<double>& slots, LongType n) {
        for (LongType i = 0; i < n / 2; ++i) slots[static_cast<size_t>(i)] = add(slots[static_cast<size_t>(i)], slots[static_cast<size_t>(i + n / 2)]);
      };
      if (group > 0 && group < padded) {
        // The within-group trees first: each aligned group of `group` slots
        // (itself padded to its own power of two with the start) merges to one
        // total at its base; then one tree over the group totals.
        const LongType groupCount = padded / group;
        std::vector<double> totals(static_cast<size_t>(groupCount), identity);
        for (LongType g = 0; g < groupCount; ++g) {
          std::vector<double> slots(partials.begin() + static_cast<long>(g * group),
                                    partials.begin() + static_cast<long>((g + 1) * group));
          LongType n = group;
          LongType p2 = 1;
          while (p2 < n) p2 *= 2;
          slots.resize(static_cast<size_t>(p2), identity);
          for (; p2 > 1; p2 /= 2) mergeLevel(slots, p2);
          totals[static_cast<size_t>(g)] = slots[0];
        }
        LongType n = groupCount;
        LongType p2 = 1;
        while (p2 < n) p2 *= 2;
        totals.resize(static_cast<size_t>(p2), identity);
        for (; p2 > 1; p2 /= 2) mergeLevel(totals, p2);
        folded = totals[0];
      } else {
        for (LongType n = padded; n > 1; n /= 2) mergeLevel(partials, n);
        folded = partials[0];
      }
    }
    out.bits[static_cast<size_t>(r)] = integralAcc ? refEncodeInt(static_cast<int64_t>(folded), args.type)
                                                   : refEncodeFloat(folded, args.type);
  }
  return {out};
}

// GATHER_ROW: the elements of `value` at one per-row data-dependent position
// along `axis` (operands[1] is the already-computed per-row position, whose
// tile is `value`'s with the axis extent 1). The output is `value`'s tile
// with the axis extent 1, holding the gathered element per row; the later
// broadcast extends it along the axis. A position outside the axis extent is
// a contract violation (the loss's own validation rejects it first).
template <typename Lane>
std::vector<typename Lane::Value> tokenGatherRow(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  const RefValue& value = args.operands.at(0);
  const RefValue& position = args.operands.at(1);
  const int axis = args.axes.empty() ? 0 : args.axes.at(0);
  const std::vector<LongType> valueShape = value.tile.empty() ? std::vector<LongType>{1} : value.tile;
  std::vector<LongType> outShape = valueShape;
  outShape.at(static_cast<size_t>(axis)) = 1;
  const std::vector<LongType> posShape = position.tile.empty() ? std::vector<LongType>{1} : position.tile;
  refRequireToken(posShape == outShape, lane.rowName, "GATHER_ROW_SHAPE", "the position tile", "mismatched");
  const std::vector<LongType> valueStrides = denseCStrides(valueShape);
  const std::vector<LongType> posStrides = denseCStrides(posShape);
  RefValue out;
  out.type = value.type;
  out.role = value.role;
  out.tile = outShape;
  const LongType total = elementsOf(outShape);
  out.bits.resize(static_cast<size_t>(total));
  std::vector<LongType> coords(static_cast<size_t>(outShape.size()), 0);
  for (LongType flat = 0; flat < total; ++flat) {
    // Dense C-order strides: the coordinates come off the outermost axis first, as tokenWindow's.
    LongType rest = flat;
    for (int d = 0; d < static_cast<int>(outShape.size()); ++d) {
      const LongType stride = posStrides[static_cast<size_t>(d)];
      coords[static_cast<size_t>(d)] = stride == 0 ? 0 : rest / stride;
      if (stride != 0) rest %= stride;
    }
    LongType posFlat = 0;
    for (int d = 0; d < static_cast<int>(outShape.size()); ++d)
      posFlat += coords[static_cast<size_t>(d)] * posStrides[static_cast<size_t>(d)];
    const int64_t pos = static_cast<int64_t>(refElementAsDouble(position, static_cast<size_t>(posFlat)));
    refRequireToken(pos >= 0 && pos < valueShape.at(static_cast<size_t>(axis)), lane.rowName, "GATHER_ROW_POSITION",
                    "the per-row class position", std::to_string(pos));
    LongType valueFlat = 0;
    for (int d = 0; d < static_cast<int>(valueShape.size()); ++d)
      valueFlat += (d == axis ? pos : coords[static_cast<size_t>(d)]) * valueStrides[static_cast<size_t>(d)];
    out.bits[static_cast<size_t>(flat)] = value.bits.at(static_cast<size_t>(valueFlat));
  }
  return {out};
}

// CLASS_POSITION: the element's own coordinate along `axis` as a value --
// tokenIota's body over the same args (the gradient's hard-label target is
// the same position presentation the IOTA token states).
template <typename Lane>
std::vector<typename Lane::Value> tokenClassPosition(Lane& lane, const TensorTokenArgs<RefValue>& args) {
  return tokenIota(lane, args);
}

// The LOOP/WHEN carry-type rule's (KernelTemplates.h's
// TensorLaneTable::apply/carryTypedBody) lane-generic read of a carried
// slot's declared or produced type: RefValue already carries a real
// sd::DataType directly (`.type`), unlike every other lane's opaque register/
// mlir::Value representation.
template <typename Lane>
DataType refValueType(const Lane&, const RefValue& value) {
  return value.type;
}

// Both reference lanes declare kernelspec::nativeArtifactFoldOrder(): the
// association of the native artifact `runNative` (ReferenceLaneHarness.cpp)
// actually executes in this build. RefWholeLane and RefStreamedLane must
// resolve the SAME native association (dispatchFoldOrder,
// RowDispatchStages.cpp) the harness's own `runNative` call ran, or the
// MODE_DIVERGENCE self-check compares two reference lanes each built to agree
// with a DIFFERENT native artifact than the one on this build's own disk
// (ADR-0141 Cluster E root cause #1).

}  // namespace

const KernelLane<RefWholeLane>& RefWholeLane::table() {
  static const auto exprs = buildExprTable<RefWholeLane>();
  static const auto tensors = [] {
    TensorLaneTable<RefWholeLane> t;
    t.emit(TensorOp::WIDEN, tokenWiden<RefWholeLane>)
        .emit(TensorOp::NARROW, tokenNarrow<RefWholeLane>)
        .emit(TensorOp::FILL, tokenFill<RefWholeLane>)
        .emit(TensorOp::BROADCAST, tokenBroadcast<RefWholeLane>)
        .emit(TensorOp::RESHAPE, tokenReshape<RefWholeLane>)
        .emit(TensorOp::HALVES, tokenHalves<RefWholeLane>)
        .emit(TensorOp::SELECT, tokenTensorSelect<RefWholeLane>)
        .emit(TensorOp::REDUCE, tokenReduceWhole<RefWholeLane>)
        .emit(TensorOp::CONTRACT, tokenContractWhole<RefWholeLane>)
        .emit(TensorOp::TAKE, tokenTake<RefWholeLane>)
        .emit(TensorOp::PERMUTE, tokenPermute<RefWholeLane>)
        .emit(TensorOp::PREFIX, tokenPrefix<RefWholeLane>)
        .emit(TensorOp::IOTA, tokenIota<RefWholeLane>)
        .emit(TensorOp::WHEN, tokenWhen<RefWholeLane>)
        // The four whole-space norm tokens (U26 unit 2): the host realizations
        // are above. admitNorm's two declines stay up until
        // wholeSpaceNormReady() is declared -- with the lowerings -- so
        // mapping the tokens alone never changes a row's routing.
        .emit(TensorOp::WINDOW, tokenWindow<RefWholeLane>)
        .emit(TensorOp::TREE_FOLD, tokenTreeFold<RefWholeLane>)
        .emit(TensorOp::GATHER_ROW, tokenGatherRow<RefWholeLane>)
        .emit(TensorOp::CLASS_POSITION, tokenClassPosition<RefWholeLane>)
        // RefWholeLane's elementwise statements (ReferenceArithmetic.h's
        // refApplyBinary/refSelect) take operands of one shape only -- exact
        // match or a true one-element scalar (refRequireMatchingExtents) --
        // never numpy per-axis broadcasting. Without presentsBroadcast(), an
        // expanded READ of a non-scalar broadcast operand (e.g. biasadd's
        // channel vector, fused_bias_dropout_residual's trailing bias) stops
        // at its own kept/unbroadcast shape (KernelTemplates.h's expandRead),
        // so a MAP body ADDing it against a full-shape operand hands
        // refApplyBinary two non-matching, non-scalar extents and it throws
        // RefContractViolation. presentsBroadcast() makes expandRead finish
        // with the BROADCAST token up to the READ's own shape, exactly the
        // declaration StableHloKernelExprEmitter.cpp's whole-tensor lane
        // already makes for the same reason.
        .presentsBroadcast()
        .expand(TensorOp::READ)
        .expand(TensorOp::OFFSET)
        .expand(TensorOp::BELOW)
        // U26 unit 2: the whole-space NORM lowerings (the windowed families'
        // window-fold path and the row-statistics families' tree/gather path,
        // emitNorm's flag-admitted branches) are implemented on this lane, so
        // admitNorm's two declines lift for it when its token table also maps
        // the four whole-space norm tokens (above).
        .wholeSpaceNormReady()
        .presentsWholeTensors();
    // tokenReduceWhole<RefWholeLane> (above) implements ReduceMonoid::MOMENTS directly -- a plain
    // sequential (n, mean, M2) Welford update, always DOUBLE accumulator regardless of in.type --
    // so unlike the EXPAND-mode lanes' identical-looking declaration, this one really does gate
    // tokenReduceWhole's own EMIT-mode dispatch (TensorLaneTable::monoidTypeRejection only answers
    // "" unconditionally for EXPAND; this table is EMIT for REDUCE).
    t.coversMonoid(ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});
    // The CONTRACT tuples tokenContractWhole implements. A whole-space lane's request is
    // laneContractSignature (RowDispatchTemplates.h), the dense TILED_DOT / NATIVE_DOT tuple
    // denseContractSignature(left, right, compute) states, and contractExpandsFor EXPANDs any request
    // the table does not register -- which a whole-space lane cannot run, so with no registration every
    // GEMM on this lane was a native supply (REFERENCE_DECLINES). tokenContractWhole decodes each operand
    // to double, rounds each product once into the compute type and adds in ascending K rounded per step
    // (fmaPolicy SEPARATE): native's own product exactly when every operand value is representable in the
    // accumulator, so a product of two is exact in double. Each accumulator lists exactly those operand
    // storages. An integral accumulator registers exactly the tuples native's integer GEMM computes
    // (gemmAccumulator, MatmulContract.cpp): a same-type product accumulates in AggregateType<T>
    // (ops/op_types.h; usualGemm<T, T, T>, helpers/cpu/MmulHelper.cpp) -- INT8/INT16 in INT32, UINT8/UINT16
    // in UINT32, INT32/UINT32/INT64/UINT64 in themselves -- and every other integer pair, or a same-type pair
    // stored to another integer type, accumulates in INT64 (mixedGemmComputeType, ops/declarable/helpers/
    // matmul.h; mmulMxMImpl's mixed-storage branch). tokenContractWhole's integral fold is exact modulo the
    // accumulator's width, as each of native's wrapping steps is.
    {
      using kernelspec::ContractSignature;
      using kernelspec::denseContractSignature;
      using kernelspec::denseContractSignatures;
      t.contracts(denseContractSignatures(
          {DataType::DOUBLE, DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::FLOAT8,
           DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16, DataType::INT32,
           DataType::UINT32},
          {DataType::DOUBLE, DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::FLOAT8,
           DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16, DataType::INT32,
           DataType::UINT32},
          {DataType::DOUBLE}));
      t.contracts(denseContractSignatures(
          {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::FLOAT8, DataType::FLOAT8_E5M2,
           DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16},
          {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::FLOAT8, DataType::FLOAT8_E5M2,
           DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16},
          {DataType::FLOAT32}));
      t.contracts(denseContractSignatures(
          {DataType::HALF, DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8},
          {DataType::HALF, DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8},
          {DataType::HALF}));
      t.contracts(denseContractSignatures(
          {DataType::BFLOAT16, DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8},
          {DataType::BFLOAT16, DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::INT8, DataType::UINT8},
          {DataType::BFLOAT16}));
      t.contracts(std::vector<ContractSignature>{
          denseContractSignature(DataType::INT8, DataType::INT8, DataType::INT32),
          denseContractSignature(DataType::INT16, DataType::INT16, DataType::INT32),
          denseContractSignature(DataType::INT32, DataType::INT32, DataType::INT32),
          denseContractSignature(DataType::UINT8, DataType::UINT8, DataType::UINT32),
          denseContractSignature(DataType::UINT16, DataType::UINT16, DataType::UINT32),
          denseContractSignature(DataType::UINT32, DataType::UINT32, DataType::UINT32),
          denseContractSignature(DataType::UINT64, DataType::UINT64, DataType::UINT64)});
      t.contracts(denseContractSignatures(
          {DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16, DataType::INT32, DataType::UINT32,
           DataType::INT64, DataType::UINT64},
          {DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16, DataType::INT32, DataType::UINT32,
           DataType::INT64, DataType::UINT64},
          {DataType::INT64}));
    }
    t.declareValueType(&refValueType<RefWholeLane>);
    t.seal("reference_whole");
    return t;
  }();
  kernelspec::LaneTableTraits traits{/*wholeSpace=*/true, kernelspec::nativeArtifactFoldOrder()};
  // SEPARATE: this interpreter computes exactly its own explicit calls, each
  // primitive rounded on its own and std::fma only where an FMA node says so,
  // and is compiled with -ffp-contract=off (MainBuildFlow.cmake's reference-lane
  // sources) so the host compiler cannot fuse an adjacent multiply and add.
  traits.fmaPolicy = kernelspec::NativeFmaPolicy::SEPARATE;
  // The position region an expanded OFFSET / BELOW enters: RefLaneCore::bindTypes binds every type.
  traits.indexRegionTypes = {DataType::INT32, DataType::INT64};
  // An interpreter: emitDispatch evaluates each stage as it emits it, in stageLaunchOrder, so a repeated
  // stage range (a RowGraph LOOP body) runs its rounds here.
  traits.stageLoops = true;
  // ADR-0194 section 5: an interpreter runs the live dispatch's stage.rows invocations (runInvocations), which
  // dispatchStages proved equal to the product of the stage's SHAPE_TABLE row extents.
  traits.stageRowsFromShapeTable = true;
  static const KernelLane<RefWholeLane> tables{exprs, tensors, traits.declared(kernelspec::LaneKind::LOWERING)};
  return tables;
}

const KernelLane<RefStreamedLane>& RefStreamedLane::table() {
  static const auto exprs = buildExprTable<RefStreamedLane>();
  static const auto tensors = [] {
    TensorLaneTable<RefStreamedLane> t;
    t.emit(TensorOp::WIDEN, tokenWiden<RefStreamedLane>)
        .emit(TensorOp::NARROW, tokenNarrow<RefStreamedLane>)
        .emit(TensorOp::FILL, tokenFill<RefStreamedLane>)
        .emit(TensorOp::BROADCAST, tokenBroadcast<RefStreamedLane>)
        .emit(TensorOp::RESHAPE, tokenReshape<RefStreamedLane>)
        .emit(TensorOp::HALVES, tokenHalves<RefStreamedLane>)
        .emit(TensorOp::BELOW, tokenBelow<RefStreamedLane>)
        .emit(TensorOp::SELECT, tokenTensorSelect<RefStreamedLane>)
        .emit(TensorOp::CHUNK, tokenChunk<RefStreamedLane>)
        .emit(TensorOp::POSITIONS, tokenPositions<RefStreamedLane>)
        .emit(TensorOp::LOOP, tokenLoop<RefStreamedLane>)
        .emit(TensorOp::PRECEDES, tokenPrecedes<RefStreamedLane>)
        .emit(TensorOp::READ, tokenRead<RefStreamedLane>)
        .emit(TensorOp::OFFSET, tokenOffset<RefStreamedLane>)
        .emit(TensorOp::TAKE, tokenTake<RefStreamedLane>)
        .emit(TensorOp::WHEN, tokenWhen<RefStreamedLane>)
        // The fixed-width halving-tree loop (tokenHalvingLoop): every tree of more than one level this lane's
        // expanded REDUCE folds (kernel_templates::foldTrees) runs through it, the way the Vulkan lane's does, and
        // RefWholeLane folds the same reductions through its own REDUCE, so the MODE_DIVERGENCE self-check holds the
        // loop to native's association bit for bit.
        .emit(TensorOp::HALVING_LOOP, tokenHalvingLoop<RefStreamedLane>)
        .expand(TensorOp::REDUCE)
        .expand(TensorOp::CONTRACT)
        .presentsPositions();
    // PER_LANE WHEN (tokenWhen): the region mask every load and store of the region takes, per invocation.
    t.predicates({PredicateScope::PER_LANE});
    t.declareValueType(&refValueType<RefStreamedLane>);
    // LOOP's run-time trip count (ADR-0194): tokenLoop reads it back.
    t.runtimeLoopRounds();
    t.seal("reference_streamed");
    return t;
  }();
  kernelspec::LaneTableTraits traits{/*wholeSpace=*/false, kernelspec::nativeArtifactFoldOrder()};
  traits.contractTile = kernelspec::LaneTableTraits::kMaxContractTile;
  // SEPARATE: the same interpreter arithmetic as RefWholeLane::table().
  traits.fmaPolicy = kernelspec::NativeFmaPolicy::SEPARATE;
  // An interpreter, as RefWholeLane: emitDispatch runs a repeated stage range's rounds in place.
  traits.stageLoops = true;
  // ADR-0194 section 5: as RefWholeLane, the live stage.rows, equal to the product of its SHAPE_TABLE row extents.
  traits.stageRowsFromShapeTable = true;
  static const KernelLane<RefStreamedLane> tables{exprs, tensors, traits.declared(kernelspec::LaneKind::LOWERING)};
  return tables;
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
