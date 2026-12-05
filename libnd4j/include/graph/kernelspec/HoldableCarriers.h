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

#ifndef LIBND4J_KERNELSPEC_HOLDABLECARRIERS_H
#define LIBND4J_KERNELSPEC_HOLDABLECARRIERS_H

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExpr.h>

#include <array>

// What a whole-tensor vendor lane holds a value of each storage type in, declared once
// (ADR-0161: holdable types are declared data).
//
// A vendor graph (OpenVINO's ov::Model, oneDNN Graph's partition) executes its own element types,
// and a type it cannot compute on without re-typing it -- an unsigned 32-bit integer, a 16-bit
// integer, a boolean -- has to rest at another type between the nodes of one graph. A lane that
// decided that for itself disagreed with the next lane about the same storage. This file states it
// per storage type. A lane that holds a type reads its carrier from here, maps the carrier to its
// own element type, and declines the storage when its vendor has no element type for the carrier.
//
//  * Floating storage and the 64-bit integers rest at their own type. A 64-bit integer is only
//    ever a bit pattern the lane's storage nodes move: a whole-tensor vendor runtime executes no
//    8-byte integer arithmetic.
//  * An integer of 8, 16 or 32 bits rests on the INT32 carrier, in the canonical form of its own
//    type: an 8- or 16-bit value as its exact sign- or zero-extended value, a 32-bit one as its
//    bit pattern. No arithmetic, bitwise, shift or compare node of the type itself (INT8, UINT8,
//    INT16, UINT16, UINT32) is ever built: the type appears only at the storage boundary, as a
//    conversion out of the carrier.
//  * A truth value (BOOL) rests as UINT8 {0, 1}, because a vendor Eltwise has no boolean
//    destination. composeTruthHold produces the held value and composeTruthRelease reads the
//    truth back from it.
//
// The compositions are primitive-parametric over a ConversionLane (ConversionCompositions.h): the
// lane supplies the plain primitives named at each composition and its own Value type. A lane
// that rests integers on the carrier supplies those primitives for the carrier's own element
// type, not for the storage type it carries (the lane's `convert` of a value into INT32 is the
// conversion onto the carrier).

namespace sd {
namespace kernelspec {

// One storage type and the type a whole-tensor lane rests a value of it at.
struct HoldableCarrier {
  DataType storage;
  DataType carrier;
};

// Every storage type a whole-tensor lane may hold. A storage with no row has no stated carrier,
// so no lane holds it: a lane maps each row to its own element types and declines every storage
// it cannot spell (a lane table that maps an element type this table has no row for is a defect).
inline constexpr std::array<HoldableCarrier, 13> kHoldableCarriers = {{
    {DataType::FLOAT32, DataType::FLOAT32},
    {DataType::HALF, DataType::HALF},
    {DataType::BFLOAT16, DataType::BFLOAT16},
    {DataType::DOUBLE, DataType::DOUBLE},
    {DataType::BOOL, DataType::UINT8},
    {DataType::INT8, DataType::INT32},
    {DataType::UINT8, DataType::INT32},
    {DataType::INT16, DataType::INT32},
    {DataType::UINT16, DataType::INT32},
    {DataType::INT32, DataType::INT32},
    {DataType::UINT32, DataType::INT32},
    {DataType::INT64, DataType::INT64},
    {DataType::UINT64, DataType::UINT64}}};

// The carrier of `storage`, or UNKNOWN when the table states none.
inline DataType holdableCarrierOf(DataType storage) {
  for (const HoldableCarrier& row : kHoldableCarriers)
    if (row.storage == storage) return row.carrier;
  return DataType::UNKNOWN;
}

// Whether `type` is an integer that rests on the integer carrier (the carrier INT32 itself rests
// on): an integer of 8, 16 or 32 bits.
inline bool holdsOnIntegerCarrier(DataType type) {
  const DataType carrier = holdableCarrierOf(type);
  return carrier != DataType::UNKNOWN && elementTypeInfo(type).isInteger() &&
         carrier == holdableCarrierOf(DataType::INT32);
}

// A truth value held: `truth` converted into BOOL's carrier, 1 where it holds and 0 elsewhere
// (ConversionRule::FROM_BOOL). The lane supplies
//   Value convert(const Value& x, DataType from, DataType to).
template <typename Lane, typename Value>
Value composeTruthHold(Lane& m, const Value& truth) {
  return m.convert(truth, DataType::BOOL, holdableCarrierOf(DataType::BOOL));
}

// The truth a held value stands for: the held value is nonzero (the integer arm of
// ConversionRule::TO_BOOL), decided on the carrier. The lane supplies
//   Value constant(double value, DataType type) and
//   Value compare(ExprOp op, const Value& a, const Value& b, DataType type)
// for BOOL's carrier, with `compare` accepting CMP_NE.
template <typename Lane, typename Value>
Value composeTruthRelease(Lane& m, const Value& held) {
  const DataType carrier = holdableCarrierOf(DataType::BOOL);
  return m.compare(ExprOp::CMP_NE, held, m.constant(0.0, carrier), carrier);
}

// `whenTrue` where `condition` holds and `whenFalse` elsewhere, for values of the integer `type`
// that rests on the integer carrier: both arms move onto the carrier and the select runs there,
// on operands of one type. The lane supplies
//   Value convert(const Value& x, DataType from, DataType to) and
//   Value select(const Value& p, const Value& a, const Value& b, DataType type)
// for the carrier's own type.
template <typename Lane, typename Value>
Value composeIntegerCarrierSelect(Lane& m, const Value& condition, const Value& whenTrue, const Value& whenFalse,
                                  DataType type) {
  const DataType carrier = holdableCarrierOf(type);
  return m.select(condition, m.convert(whenTrue, type, carrier), m.convert(whenFalse, type, carrier), carrier);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_HOLDABLECARRIERS_H
