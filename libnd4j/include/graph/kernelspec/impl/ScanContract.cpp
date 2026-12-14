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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <helpers/shape.h>

#include <algorithm>
#include <utility>
#include <vector>

// ScanContract.cpp (ADR-0141 M5 INDEX, SCAN and ORDER): the ONE decode of a
// SCAN row's slot every lane calls, mirroring ReduceContract.cpp's split of
// "what a slot folds" (ScanContract) from "the value it computes"
// (ScanProgram). No lane re-derives axes, exclusive/reverse, the whole-array
// case or cumprod_bp's composite from the op's name; every lane reads it off
// this contract.

namespace sd {
namespace kernelspec {

const char* scanMonoidName(ScanMonoid m) {
  switch (m) {
    case ScanMonoid::ADD: return "ADD";
    case ScanMonoid::MUL: return "MUL";
    case ScanMonoid::AFFINE: return "AFFINE";
  }
  return "?";
}

double scanMonoidIdentity(ScanMonoid m) {
  switch (m) {
    case ScanMonoid::ADD: return 0.0;
    case ScanMonoid::MUL: return 1.0;
    case ScanMonoid::AFFINE: return 1.0;
  }
  return 0.0;
}

double scanMonoidIdentityB(ScanMonoid m) {
  switch (m) {
    case ScanMonoid::ADD: return 0.0;
    case ScanMonoid::MUL: return 0.0;
    case ScanMonoid::AFFINE: return 0.0;
  }
  return 0.0;
}

ScanProgram scanProgramOf(ScanMonoid monoid, double start, ExprGraph map, ExprGraph combine) {
  ScanProgram p;
  p.monoid = monoid;
  p.start = start;
  p.map = std::move(map);
  p.combine = std::move(combine);
  return p;
}

ScanProgram scanProgramOfMonoid(ScanMonoid monoid) {
  ExprGraph map = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  ExprGraph combine = exprGraphOf([&](ExprGraph& g) -> Expr {
    Expr acc = g.input(0);
    Expr m = g.input(1);
    return monoid == ScanMonoid::MUL ? acc * m : acc + m;
  });
  return scanProgramOf(monoid, scanMonoidIdentity(monoid), std::move(map), std::move(combine));
}

// The one, centrally-defined AFFINE program -- see ScanContract.h's
// ScanProgram/ScanMonoid::AFFINE doc. map/mapB are plain identity reads of
// a 2-input element (element input 0 -> this step's "a", input 1 -> this
// step's "b"); combine/combineB implement (a2*a1, a2*b1+b2) over the
// 4-input state (accA, accB, a, b).
ScanProgram scanProgramOfAffine() {
  ScanProgram p;
  p.monoid = ScanMonoid::AFFINE;
  p.start = scanMonoidIdentity(ScanMonoid::AFFINE);
  p.startB = scanMonoidIdentityB(ScanMonoid::AFFINE);
  p.map = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  p.mapB = exprGraphOf([](ExprGraph& g) { return g.input(1); });
  p.combine = exprGraphOf([](ExprGraph& g) -> Expr {
    // new a = a2 * a1
    return g.input(2) * g.input(0);
  });
  p.combineB = exprGraphOf([](ExprGraph& g) -> Expr {
    // new b = a2*b1 + b2
    return g.input(2) * g.input(1) + g.input(3);
  });
  p.combineBWhere = exprGraphOf([](ExprGraph& g) -> Expr {
    return select(g.input(4) > 0.0, g.input(2) * g.input(1) + g.input(3), g.input(3));
  });
  return p;
}

ScanContract describeScanContract(const SlotDescriptor& slot) {
  ScanContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  const KernelSpec* row = slotRow(slot);
  if (row == nullptr || row->category != KernelCategory::SCAN) return reject("the op has no SCAN row");
  c.row = row;
  const ScanArgSpec& spec = row->scanArgs;
  // The row's expansion (CUMPROD_BP / CUMPROD_BP_SCAN) must reach every consumer of the
  // resolved contract: scan_stage::planOf and RowDispatch's descriptor both branch on
  // ScanContract::expansion, never on the row. Left at its NONE default, a cumprod_bp row
  // planned as a plain scan of x with the row's default ADD monoid -- cumsum(x), whose first
  // element is x[0] -- and never read gradOut.
  c.expansion = spec.expansion;
  const int n = static_cast<int>(slot.inputs.size());
  const int m = static_cast<int>(slot.outputs.size());

  // Every SCAN row with an expansion (CUMPROD_BP / CUMPROD_BP_SCAN) or a
  // "last input" data operand is a backward row -- cumsum_bp (its single
  // fold IS the gradOut rescan) or a cumprod_bp/cumprod_bp_scan expansion
  // (which names gradOut separately from the forward data operand).
  // A forward row (cumsum/cumprod) never does; its data operand is always
  // input 0 and it has exactly one output.
  const bool backward = spec.dataOperandIndex < 0 || spec.expansion != ScanExpansion::NONE;
  const int minWidth = backward ? 2 : 1;
  if (n != minWidth && n != minWidth + 1)
    return reject("a scan has " + std::to_string(minWidth) + " or " + std::to_string(minWidth + 1) + " inputs");
  const bool axisWired = n == minWidth + 1;
  // backward rows: input 0 is the original x (used only for rank/shape by
  // cumsum_bp; used as the forward MUL rescan's data operand by
  // cumprod_bp/cumprod_bp_scan), the optional axis is input 1, and the
  // last input is always gradOut -- the exact width convention
  // cumsum.cpp/cumprod.cpp both read (`block.width() == 3 ?
  // INPUT_VARIABLE(1) : nullptr`,
  // `block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1)`).
  const int resolvedDataOperand = spec.dataOperandIndex >= 0 ? spec.dataOperandIndex : n - 1;
  if (resolvedDataOperand < 0 || resolvedDataOperand >= n) return reject("the data operand index is out of range");
  // Dispatch-local sources: input i is i, output k is n + k.
  c.dataSrc = resolvedDataOperand;
  if (m < 1) return reject("a scan has at least one output");
  c.outSlot = n;

  // Data, output and gradOut contribute only dtype and shape.
  const SlotOperand& data = slot.inputs[static_cast<size_t>(resolvedDataOperand)];
  const SlotOperand& out = slot.outputs[0];
  c.inputType = operandLiveType(data);
  c.outputType = operandLiveType(out);
  // The dtype native holds each data element in before it folds. A forward scan is prefix_<X, Z> with Z the
  // output (helpers/cpu/prefix.cpp, helpers/cuda/prefix.cu): every X element enters AggregateType<Z> directly
  // (sd_cast<X, AggT>) and only the store narrows to Z, so a FLOAT input to a HALF cumsum is held as 65520.0, never
  // rounded through HALF's +inf first. cumsum_bp (cumsum.cpp) casts gradOut to resultType(output, gradOut), scans
  // that array into itself and assigns it to the output once, so its elements are held in that type. An expansion
  // row overwrites this below.
  c.heldType = backward ? DataTypeUtils::resultType(c.outputType, c.inputType)
                        : DataTypeUtils::accumulatorType(c.outputType);
  c.inputShape = data.shape;
  c.outputShape = out.shape;
  if (c.inputShape != c.outputShape)
    return reject("a scan is shape-preserving; the data operand and output shapes differ");

  if (spec.expansion != ScanExpansion::NONE) {
    // gradOut is always the last wired input (the width convention stated
    // above the `backward`/`resolvedDataOperand` derivation); every lane
    // admitting an expansion reads it via c.gradSrc (RowDispatch.cpp,
    // ScanStageHooks.h's scan_stage::AFFINE_FOLD), so it must be resolved
    // here exactly like c.dataSrc is, not left at its default.
    c.gradSrc = n - 1;
    const SlotOperand& grad = slot.inputs[static_cast<size_t>(n - 1)];
    c.heldType = operandLiveType(grad);
    // The cumprod.cpp broadcast both expansion ops share: a single-element
    // gradOut applies to every output position instead of
    // position-for-position.
    c.gradIsScalarBroadcast = grad.elements() == 1 && out.elements() > 1;
  }

  const std::vector<LongType>& iArgs = slot.iArgs;
  if (iArgs.size() < 2) return reject("a scan requires at least the exclusive/reverse iArgs");
  const bool exclusive = iArgs[0] == 1;
  const bool rawReverse = iArgs[1] == 1;
  c.exclusive = exclusive;
  c.reverse = spec.negateReverse ? !rawReverse : rawReverse;

  const int rank = static_cast<int>(c.inputShape.size());
  if (!axisWired && iArgs.size() == 2) {
    // cumsum.cpp: `block.getIArguments()->size() == 2 && block.width() ==
    // (no axis input)` -- the whole flattened array is one scan line.
    c.wholeArray = true;
    c.dims.clear();
  } else {
    std::vector<LongType> raw;
    if (!axisWired) {
      // Trailing iArgs (iArgs[2:]) are the axes.
      raw.assign(iArgs.begin() + 2, iArgs.end());
    } else {
      // The axes are values every execution shares (a constant or a keyed
      // shape control the descriptor read), the same stable-source rule
      // ReduceContract.cpp states for REDUCE.
      const int axisInputOrdinal = 1;  // axis is always input 1 when wired, forward or backward.
      const SlotOperand& axes = slot.inputs[axisInputOrdinal];
      if (!axes.holdsValues())
        return reject("the axes input is a runtime value; a scan's axes must be a constant or a keyed shape control");
      c.axesFromInput = true;
      c.axesSrc = axisInputOrdinal;
      const DataType axesType = operandLiveType(axes);
      if (!DataTypeUtils::isZ(axesType) && !DataTypeUtils::isR(axesType) && axesType != DataType::BOOL)
        return reject("the axes input is not a numeric or boolean array");
      if (axes.empty()) {
        c.wholeArray = true;
      } else {
        for (double v : axes.values) raw.push_back(static_cast<LongType>(v));
      }
    }
    if (!c.wholeArray) {
      std::vector<int> dims;
      dims.reserve(raw.size());
      for (LongType d : raw) {
        LongType axis = d < 0 ? d + rank : d;
        if (axis < 0 || axis >= rank) return reject("a scan axis is out of range");
        dims.push_back(static_cast<int>(axis));
      }
      std::sort(dims.begin(), dims.end());
      dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
      c.dims = std::move(dims);
      // An explicit axis list naming every rank, or an empty resolved list
      // (a wired axis input that resolved empty, handled above as
      // wholeArray directly), scans the same as the flattened whole-array
      // case -- prefix.cpp's own `dims.empty()` collapse.
      if (c.dims.empty()) c.wholeArray = true;
    }
  }

  // The axis is a discrete argument when wired as input 1: cumsum_bp and
  // cumprod_bp both nullify output 1 for it (`OUTPUT_VARIABLE(1)->nullify()`)
  // rather than compute anything, so a lane admitting those 2-output slots
  // must reproduce that fill, never derive a value for it.
  // cumprod_bp_scan declares exactly one output in every form (cumprod.cpp:
  // 195's `CUSTOM_OP_IMPL(cumprod_bp_scan, 2, 1, ...)` and its shape
  // function's single SHAPELIST entry), so its wired-axis form stays native:
  // there is no axis-gradient output for a lane to fill.
  if (spec.expansion == ScanExpansion::CUMPROD_BP_SCAN && axisWired)
    return reject("cumprod_bp_scan declares one output in every form; its wired-axis form stays native");
  if (backward && axisWired) {
    if (m != 2) return reject("a wired-axis backward scan writes an axis-gradient output");
    c.hasAxisGradientOutput = true;
    c.axisGradientOutSlot = n + 1;
  } else if (m != 1) {
    return reject("a scan writes exactly one output unless the axis is wired as input 1");
  }

  return c;
}

}  // namespace kernelspec
}  // namespace sd
