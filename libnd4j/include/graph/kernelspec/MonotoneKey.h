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

#ifndef LIBND4J_KERNELSPEC_MONOTONEKEY_H
#define LIBND4J_KERNELSPEC_MONOTONEKEY_H

// The order-preserving integer key of a binary float (ADR-0184): the ONE composition every lane that has to order,
// maximize or minimize floats by integer operations reads -- the Metal MAX / MIN / ARGMAX / ARGMIN of a float row (an
// integer maximum has the NaN rule native's does, a float one differs by device), the ordered sort of a DOUBLE whose
// only carrier is a 64-bit word, and the host catalog self-check that holds both to native.
//
// A float's bit pattern read as an unsigned integer orders its positive values and reverses its negative ones. The key
// sets the sign bit of a non-negative pattern and inverts every bit of a negative one, so the UNSIGNED order of two
// keys is the numeric order of the two floats. Two further rules make that order native's:
//   * every NaN has the same key -- the greatest (`nanLeast` false) or the least (`nanLeast` true) -- so a maximum
//     over keys is NaN when any element is (and its first position wins an argmax tie), and a minimum over keys with
//     `nanLeast` is NaN when any element is: the NaN propagation of native's sd_max / sd_min and of its argmax, which a
//     float max / min instruction does not pin the same way on every device;
//   * +0 and -0 have one key (the key of +0), so they compare equal and a tie keeps its first position.
//
// The words of `Prims` are the SoftFloat64.h ones (a 64-bit word per value, `format`'s pattern zero-extended into it),
// so the key of a FLOAT32 / HALF / BFLOAT16 / binary64 pattern is one run of integer operations whatever the lane.
// Requirements of `Prims`: c, And, Or, Xor, Eq, Ne, Ugt, Sel (the SoftFloat64.h contract).

#include <graph/kernelspec/SoftFloat64.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

// The key of `bits` (a pattern of `format`, zero-extended into the word). Ascending keys are ascending floats.
template <typename Prims>
typename Prims::Value monotoneKey(Prims& m, const typename Prims::Value& bits, const SoftFloatFormat& format,
                                  bool nanLeast) {
  const uint64_t widthMask = format.signBit() | format.magnitude();
  const auto magnitude = m.And(bits, m.c(format.magnitude()));
  const auto negative = m.Ne(m.And(bits, m.c(format.signBit())), m.c(0));
  const auto flipped = m.Sel(negative, m.Xor(bits, m.c(widthMask)), m.Or(bits, m.c(format.signBit())));
  // both zeros are the key of +0, which is the sign bit alone
  const auto key = m.Sel(m.Eq(magnitude, m.c(0)), m.c(format.signBit()), flipped);
  return m.Sel(m.Ugt(magnitude, m.c(format.infBits())), m.c(nanLeast ? uint64_t{0} : widthMask), key);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MONOTONEKEY_H
