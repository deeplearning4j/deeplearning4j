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

#ifndef LIBND4J_KERNELSPEC_SPECIALVALUEBITS_H
#define LIBND4J_KERNELSPEC_SPECIALVALUEBITS_H

#include <array/DataType.h>

#include <cstdint>

// ONE shared source for the exact IEEE-layout storage bits of the four
// special float values a compiled lane's own text/binary emitter has to
// spell (NaN, +Inf, -Inf, -0), for every float ElementTypeTable row (HALF,
// BFLOAT16, FLOAT8 / FLOAT8_E5M2, FLOAT32, DOUBLE).
//
// Before this file, each emitter re-derived these bits locally and they
// disagreed: StableHloKernelExprEmitter.cpp's floatLiteral hardcoded HALF's
// quiet NaN as 0x7E00 (the textbook minimal-payload quiet NaN) with no case
// at all for FLOAT8 / FLOAT8_E5M2 (falling through to its 8-byte DOUBLE
// default, so a non-finite FP8 scalar constant was spelled as a 16-hex-digit
// literal against an 8-bit `f8E4M3FN` / `f8E5M2` StableHLO tensor type --
// wrong width, not just wrong bits). Meanwhile CpuKernelExprLane.cpp's and
// OpenVinoKernelExprLane.cpp's own comments independently record this
// framework's REAL narrowing-conversion NaN (the bits `__float2half_rn` /
// `cpu_float2ihalf_rn` / `bfloat16::operator=(float&)` actually store) as
// 0x7FFF for HALF and 0x7FC0 for BFLOAT16 -- already centralized in
// ElementTypeTable.h's `canonicalNanBits` field, and DIFFERENT from 0x7E00.
// A HALF NaN literal spelled from 0x7E00 therefore disagrees, bit-for-bit,
// with what native execution of the identical graph produces for the same
// constant. This file fixes that by having every emitter read
// `canonicalNanBits` (via `specialValueBits`/`specialValueAsDouble` below)
// instead of a locally hardcoded magic number; FLOAT32/DOUBLE keep the one
// IEEE-754 canonical quiet NaN (`canonicalNanBits == 0` for both: "the
// computed NaN", never pinned), matching `std::numeric_limits<float>` /
// `<double>::quiet_NaN()`.
//
// Each backend keeps only its OWN syntax for writing the returned bits (a
// hex MLIR float attribute, a `bitcast<...>` from an integer constant, a
// raw SPIR-V constant word, ...); this file never emits text itself.

namespace sd {
namespace kernelspec {

enum class SpecialValueKind : uint8_t { QUIET_NAN, POSITIVE_INFINITY, NEGATIVE_INFINITY, NEGATIVE_ZERO };

// False when `type` is not a float ElementTypeTable row, or the row cannot
// represent `kind` at all (FLOAT8 E4M3FN -- ElementTypeInfo::hasInfinity
// false -- has no infinity encoding at all: overflow saturates to its
// largest finite magnitude or converts to NaN, never a bit pattern this
// function could honestly return for POSITIVE_INFINITY / NEGATIVE_INFINITY).
bool specialValueRepresentable(DataType type, SpecialValueKind kind);

// The exact storage bits for `kind` in `type`'s native IEEE-style layout,
// right-justified in a uint64_t (the low ElementTypeInfo::storageBits bits
// are significant, every higher bit zero) -- the same width/justification
// every lane's own bit-pattern spelling already assumes (StableHLO's hex
// literal width, NVRTC/PTX's bitcast-from-integer idiom, SPIR-V's constant
// word, Vulkan's SPIR-V literal word). THROWs, naming `type` and `kind`,
// when specialValueRepresentable is false.
//
// QUIET_NAN: ElementTypeInfo::canonicalNanBits when it is pinned (nonzero:
// HALF 0x7FFF, BFLOAT16 0x7FC0, FLOAT8 0x7F, FLOAT8_E5M2 0x7F -- the exact
// bits this framework's own narrowing conversions store); otherwise
// (FLOAT32, DOUBLE: canonicalNanBits == 0, "keep the computed NaN") the
// standard IEEE-754 quiet NaN (sign 0, exponent all-1s, mantissa MSB set,
// every other mantissa bit 0) -- 0x7FC00000 for FLOAT32,
// 0x7FF8000000000000 for DOUBLE.
//
// POSITIVE_INFINITY / NEGATIVE_INFINITY: sign bit (0 / 1) at bit
// (exponentBits + mantissaBits), exponent field all-1s, mantissa field 0 --
// the one IEEE-754 infinity layout every representable format here shares
// (HALF 0x7C00 / 0xFC00, BFLOAT16 0x7F80 / 0xFF80, FLOAT8_E5M2 0x7C / 0xFC,
// FLOAT32 0x7F800000 / 0xFF800000, DOUBLE 0x7FF0000000000000 /
// 0xFFF0000000000000).
//
// NEGATIVE_ZERO: sign bit alone (bit storageBits - 1 set, every other bit
// 0) -- representable in every float format here, FLOAT8 E4M3FN included.
uint64_t specialValueBits(DataType type, SpecialValueKind kind);

// specialValueBits(type, kind) widened losslessly to a double -- the
// natural operand for a lane that spells its own literal from a C++
// floating value rather than a raw integer bit pattern (MLIR's
// getFloatAttr, a decimal/scientific-notation text literal the target
// compiler parses). Each of these four values widens to FLOAT32 then
// DOUBLE exactly (sign and class preserved; a non-canonical NaN payload
// does not need to survive widening, since this function already returns
// the one canonical bit pattern `specialValueBits` names). THROWs under
// the same condition as specialValueBits.
double specialValueAsDouble(DataType type, SpecialValueKind kind);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPECIALVALUEBITS_H
