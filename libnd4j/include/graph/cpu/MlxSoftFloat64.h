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

#ifndef LIBND4J_GRAPH_CPU_MLXSOFTFLOAT64_H
#define LIBND4J_GRAPH_CPU_MLXSOFTFLOAT64_H

#include <config.h>

#if HAVE_MLX

// The MLX binding of the ONE soft binary64 (kernelspec/SoftFloat64.h, ADR-0184): a device with no f64 (Metal) holds a
// DOUBLE as the uint64 array of its IEEE bit pattern and computes it with integer arrays only, so no float instruction
// executes for a DOUBLE value and the device's float controls (subnormal flushing, contraction) cannot change a result.
// This header is the MLX lane's Prims -- the lane (MlxKernelExprLane.cpp) builds every elementwise statement of a
// DOUBLE through it, and the ordered regions (MlxKernelRegion.cpp) build the unrolled form of a serial step through it
// -- plus the two view primitives the boundary of a region uses, and the order key (kernelspec/MonotoneKey.h) a float
// MAX / MIN / ARGMAX / ARGMIN decides on where the device's float comparisons are not IEEE-exact. The algorithms are the
// shared ones; nothing here transcribes them.

#include <graph/kernelspec/MonotoneKey.h>
#include <graph/kernelspec/SoftFloat64.h>
#include <system/common.h>

#include <mlx/mlx.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace sd {
namespace graph {
namespace mlxsoft {

// One value of the Prims: a lazy MLX array -- a word (a uint64 array, or the narrower unsigned one of an order key) or a
// boolean predicate. mx::array has no default constructor and the Prims contract wants one.
struct Word {
  std::optional<mlx::core::array> held;
  Word() = default;
  Word(const mlx::core::array& a) : held(a) {}
  Word(mlx::core::array&& a) : held(std::move(a)) {}
  const mlx::core::array& value() const { return held.value(); }
};

// SoftFloat64's primitives over lazy uint64 arrays (or, for an order key, another unsigned width). A constant is a
// scalar array, which MLX broadcasts against any operand, so the shape of a result is the shape of its widest operand.
// MLX's integer add / subtract / multiply wrap modulo the word on both backends and a right shift of an unsigned array
// is logical, which is the word arithmetic the algorithms are written against; every shift amount they pass is in [0, 63].
class WordPrims {
 public:
  using Value = Word;

  explicit WordPrims(const mlx::core::Stream& stream, mlx::core::Dtype word = mlx::core::uint64)
      : stream_(stream), word_(word) {}

  Value c(uint64_t bits) const { return mlx::core::array(bits, word_); }
  Value bConst(bool value) const { return mlx::core::array(value); }

  Value Add(const Value& a, const Value& b) const { return mlx::core::add(a.value(), b.value(), stream_); }
  Value Sub(const Value& a, const Value& b) const { return mlx::core::subtract(a.value(), b.value(), stream_); }
  Value Mul(const Value& a, const Value& b) const { return mlx::core::multiply(a.value(), b.value(), stream_); }
  Value And(const Value& a, const Value& b) const { return mlx::core::bitwise_and(a.value(), b.value(), stream_); }
  Value Or(const Value& a, const Value& b) const { return mlx::core::bitwise_or(a.value(), b.value(), stream_); }
  Value Xor(const Value& a, const Value& b) const { return mlx::core::bitwise_xor(a.value(), b.value(), stream_); }
  Value Shl(const Value& a, const Value& amount) const { return mlx::core::left_shift(a.value(), amount.value(), stream_); }
  Value Shru(const Value& a, const Value& amount) const {
    return mlx::core::right_shift(a.value(), amount.value(), stream_);
  }
  // The arithmetic shift is the signed array's shift: the word is viewed as its signed twin, shifted, and viewed back.
  Value Shrs(const Value& a, const Value& amount) const {
    const mlx::core::Dtype s = signedTwin();
    return mlx::core::view(
        mlx::core::right_shift(mlx::core::view(a.value(), s, stream_), mlx::core::astype(amount.value(), s, stream_),
                               stream_),
        word_, stream_);
  }

  Value Eq(const Value& a, const Value& b) const { return mlx::core::equal(a.value(), b.value(), stream_); }
  Value Ne(const Value& a, const Value& b) const { return mlx::core::not_equal(a.value(), b.value(), stream_); }
  Value Ult(const Value& a, const Value& b) const { return mlx::core::less(a.value(), b.value(), stream_); }
  Value Ugt(const Value& a, const Value& b) const { return mlx::core::greater(a.value(), b.value(), stream_); }
  Value Uge(const Value& a, const Value& b) const { return mlx::core::greater_equal(a.value(), b.value(), stream_); }
  Value Slt(const Value& a, const Value& b) const { return mlx::core::less(signedOf(a), signedOf(b), stream_); }
  Value Sle(const Value& a, const Value& b) const { return mlx::core::less_equal(signedOf(a), signedOf(b), stream_); }
  Value Sgt(const Value& a, const Value& b) const { return mlx::core::greater(signedOf(a), signedOf(b), stream_); }
  Value Sge(const Value& a, const Value& b) const {
    return mlx::core::greater_equal(signedOf(a), signedOf(b), stream_);
  }

  Value Sel(const Value& condition, const Value& whenTrue, const Value& whenFalse) const {
    return mlx::core::where(condition.value(), whenTrue.value(), whenFalse.value(), stream_);
  }
  Value bAnd(const Value& a, const Value& b) const { return mlx::core::logical_and(a.value(), b.value(), stream_); }
  Value bOr(const Value& a, const Value& b) const { return mlx::core::logical_or(a.value(), b.value(), stream_); }
  Value bNot(const Value& a) const { return mlx::core::logical_not(a.value(), stream_); }

  // The graph has no loop primitive: the algorithms' fixed-trip loops (63 division rounds, 56 square-root rounds) unroll
  // into it, one copy of the body per round, in a node count that is a function of the algorithm alone.
  std::vector<Value> loop(int64_t trips, const std::vector<Value>& inits,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) const {
    return kernelspec::unrolledLoop<Value>(trips, inits, body);
  }

 private:
  mlx::core::Dtype signedTwin() const {
    if (word_ == mlx::core::uint8) return mlx::core::int8;
    if (word_ == mlx::core::uint16) return mlx::core::int16;
    if (word_ == mlx::core::uint32) return mlx::core::int32;
    return mlx::core::int64;
  }
  mlx::core::array signedOf(const Value& a) const { return mlx::core::view(a.value(), signedTwin(), stream_); }

  // Held by value (a small handle): a reference member would dangle if a Soft were ever built from a temporary stream.
  mlx::core::Stream stream_;
  mlx::core::Dtype word_;
};

// Every binary64 operation at one insertion point, bound to MLX arrays.
using Soft = kernelspec::SoftFloat64<WordPrims>;

// The IEEE binary64 bit pattern of `value`.
inline uint64_t doubleBits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// A float64 array read as its uint64 bit-pattern array, and the pattern array read back. The boundary of a slot on a
// device with no f64 (MlxGraphBackend stages every float64 operand on MLX's CPU stream, the one place the library has
// float64, as MlxIRBuilder.cpp documents) and the host form of a region (a pattern array of a host-memory stream folds
// as the float64 it is) cross it: a view moves no data and no value changes, so it is exact in both directions.
inline mlx::core::array viewAsPattern(const mlx::core::array& values, const mlx::core::Stream& stream) {
  return mlx::core::view(values, mlx::core::uint64, stream);
}
inline mlx::core::array viewAsDouble(const mlx::core::array& pattern, const mlx::core::Stream& stream) {
  return mlx::core::view(pattern, mlx::core::float64, stream);
}

// The order key (kernelspec::monotoneKey) of the elements of `values`, in the unsigned width of their format: a float16,
// bfloat16, float32 or float64 array, or (`soft`) the uint64 pattern array of a DOUBLE. The key is computed on integer
// bits, so no float comparison -- which Metal flushes -- decides an order; ascending keys are ascending floats, +0 and -0
// share a key, and every NaN has the greatest key (`nanLeast` false: MAX / ARGMAX) or the least (`nanLeast` true: MIN /
// ARGMIN), so a first extreme over keys is native's NaN-first one (ADR-0182).
inline mlx::core::array orderKey(const mlx::core::array& values, bool soft, bool nanLeast,
                                 const mlx::core::Stream& stream) {
  kernelspec::SoftFloatFormat format = kernelspec::kSoftF64;
  mlx::core::Dtype word = mlx::core::uint64;
  const mlx::core::Dtype dtype = values.dtype();
  if (soft) {
    if (dtype != mlx::core::uint64) THROW_EXCEPTION("MlxSoftFloat64: a soft binary64 is a uint64 pattern array");
  } else if (dtype == mlx::core::float64) {
    word = mlx::core::uint64;
  } else if (dtype == mlx::core::float32) {
    format = kernelspec::kSoftF32;
    word = mlx::core::uint32;
  } else if (dtype == mlx::core::float16) {
    format = kernelspec::kSoftF16;
    word = mlx::core::uint16;
  } else if (dtype == mlx::core::bfloat16) {
    format = kernelspec::kSoftBF16;
    word = mlx::core::uint16;
  } else {
    THROW_EXCEPTION("MlxSoftFloat64: an order key is the key of a float array");
  }
  const mlx::core::array bits = soft ? values : mlx::core::view(values, word, stream);
  WordPrims prims(stream, word);
  return kernelspec::monotoneKey(prims, Word(bits), format, nanLeast).value();
}

}  // namespace mlxsoft
}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
#endif  // LIBND4J_GRAPH_CPU_MLXSOFTFLOAT64_H
