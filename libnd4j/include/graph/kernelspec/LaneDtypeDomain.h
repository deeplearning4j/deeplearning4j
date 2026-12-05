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

#ifndef LIBND4J_KERNELSPEC_LANEDTYPEDOMAIN_H
#define LIBND4J_KERNELSPEC_LANEDTYPEDOMAIN_H

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>

#include <system/common.h>

namespace sd {
namespace kernelspec {

// The reasons a lane states for the cells of declareCarriedStorageDtypeDomain below that REJECT or are
// STORAGE_ONLY (ExprLaneTable::dtypeDomain requires one for each; the central check reports it verbatim).
struct LaneDtypeDomainReasons {
  // Why an integer-only op (exprOpIsIntegralOnly) is no float node of this lane.
  const char* integerOnlyAtFloat = nullptr;
  // How the lane carries HALF / BFLOAT16 without computing in them.
  const char* narrowFloatCarried = nullptr;
  // How the lane carries the FP8 byte codes (FLOAT8 / FLOAT8_E5M2) without computing in them.
  const char* fp8Carried = nullptr;
};

// The dtype domain (ExprLaneTable::dtypeDomain, KernelExprEmitter.h) of a lane that computes in FLOAT32 and DOUBLE
// and in the fixed-width integers, and carries the narrow floats and the FP8 byte codes as storage only -- the
// NVRTC, PTX and Triton lanes. The central admission reads it for every node of a walk (checkComposedExprLane: the
// node's own type, else the bound compute type, against the op's cell), so the declaration is exactly what those
// lanes admit rather than a list a reader has to trust:
//
//   FLOAT          NATIVE for every op the lane carries, REJECT for an integer-only op (exprOpIsIntegralOnly): the
//                  bitwise ops, shifts and MUL_HI have no float form, so a float walk reads their operands in an
//                  integer scope (composeFloatBitwiseOperands) and the node itself is INTEGER, never FLOAT.
//   INTEGER        NATIVE for every carried op with an integral meaning (exprOpHasIntegralMeaning), in an INTEGRAL
//                  walk and in an integer node scope inside a float walk alike. An op without one reaches an
//                  INTEGRAL walk only through its composition (exprIntegralComposition: float-scoped nodes), so
//                  no INTEGER node of it exists to declare.
//   NARROW_FLOAT   STORAGE_ONLY: HALF / BFLOAT16 are loaded, selected and stored as the values they are
//   FP8            (bindTypes' storage-only binding, LaneTypes::storageOnly) and never computed in -- arithmetic
//                  over them is widened to FLOAT32 centrally before it reaches the lane. The check admits only
//                  the ops that move bits (exprOpMovesBitsOnly) at these classes.
//   BOOL, QUANTIZED  not declared: a boolean node's op decides its own admission, and no lane here holds a
//                  quantized storage.
//
// An op the lane neither maps nor composes (rejected, supplied, ablated, or one the walk resolves before any
// lane sees it) declares nothing, so its cells stay UNDECLARED and its own entry stays the one answer. Called
// once per table, after every map() / compose() and before seal().
template <typename Lane>
void declareCarriedStorageDtypeDomain(ExprLaneTable<Lane>& table, const LaneDtypeDomainReasons& reasons) {
  if (reasons.integerOnlyAtFloat == nullptr || reasons.narrowFloatCarried == nullptr || reasons.fp8Carried == nullptr)
    THROW_EXCEPTION("declareCarriedStorageDtypeDomain: a REJECT / STORAGE_ONLY cell needs its reason");
  DtypeDomainEntry native;
  native.mode = DtypeDomainMode::NATIVE;
  DtypeDomainEntry integerOnly;
  integerOnly.mode = DtypeDomainMode::REJECT;
  integerOnly.reason = reasons.integerOnlyAtFloat;
  DtypeDomainEntry narrowFloat;
  narrowFloat.mode = DtypeDomainMode::STORAGE_ONLY;
  narrowFloat.reason = reasons.narrowFloatCarried;
  DtypeDomainEntry fp8;
  fp8.mode = DtypeDomainMode::STORAGE_ONLY;
  fp8.reason = reasons.fp8Carried;
  for (int ordinal = 0; ordinal < kExprOpCount; ++ordinal) {
    const ExprOp op = static_cast<ExprOp>(ordinal);
    if (table.statement(op) == nullptr && !table.composed(op)) continue;
    table.dtypeDomain(op, DtypeClass::FLOAT, exprOpIsIntegralOnly(op) ? integerOnly : native);
    if (exprOpHasIntegralMeaning(op)) table.dtypeDomain(op, DtypeClass::INTEGER, native);
    table.dtypeDomain(op, DtypeClass::NARROW_FLOAT, narrowFloat);
    table.dtypeDomain(op, DtypeClass::FP8, fp8);
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANEDTYPEDOMAIN_H
