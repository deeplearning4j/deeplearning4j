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

//
// The MLX lane's exact ordered regions; MlxKernelRegion.h states the contract. Every strategy takes its arithmetic
// from the central step graph it is handed: UNROLL evaluates the graph over MLX arrays, HOST_SCAN reads which
// association it is (an addition or a multiplication) to pick MLX's one-element-at-a-time CPU scan, and
// DEVICE_KERNEL prints the graph into a kernel -- in the CUDA or the Metal dialect, through the one printer below.
//
#include <config.h>

#if HAVE_MLX

#include <graph/cpu/MlxKernelRegion.h>

#include <graph/DspDiagnostics.h>
#include <graph/cpu/MlxSoftFloat64.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/SoftFloat64.h>
#include <system/common.h>

#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/backend/cpu/encoder.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace sd {
namespace graph {
namespace mlxregion {

namespace {

using kernelspec::ExprGraph;
using kernelspec::ExprNode;
using kernelspec::ExprOp;
using kernelspec::ReduceMonoid;
using kernelspec::ScanMonoid;

enum class Dialect : uint8_t { CUDA, METAL };

// MLX builds one GPU backend per process: Metal on Apple silicon, CUDA elsewhere.
Dialect gpuDialect() { return mx::metal::is_available() ? Dialect::METAL : Dialect::CUDA; }

bool isReal(const mx::Dtype& dtype) { return dtype == mx::float32 || dtype == mx::float64; }

std::string hexOf(const std::string& text) {
  char digits[32];
  std::snprintf(digits, sizeof(digits), "%zx", std::hash<std::string>{}(text));
  return std::string(digits);
}

// The element type name a generated kernel declares an input in (the names both dialects share).
bool scalarName(const mx::Dtype& dtype, std::string& name) {
  if (dtype == mx::bool_) name = "bool";
  else if (dtype == mx::int8) name = "int8_t";
  else if (dtype == mx::int16) name = "int16_t";
  else if (dtype == mx::int32) name = "int32_t";
  else if (dtype == mx::int64) name = "int64_t";
  else if (dtype == mx::uint8) name = "uint8_t";
  else if (dtype == mx::uint16) name = "uint16_t";
  else if (dtype == mx::uint32) name = "uint32_t";
  else if (dtype == mx::uint64) name = "uint64_t";
  else if (dtype == mx::float32) name = "float";
  else if (dtype == mx::float64) name = "double";
  else return false;
  return true;
}

// A literal that reads back as exactly `value` in the kernel's floating type: seventeen significant digits round-trip a
// double and nine a float. Every value is parenthesized when negative so it can sit under a unary minus.
std::string realLiteral(double value, bool wide) {
  char digits[64];
  if (wide)
    std::snprintf(digits, sizeof(digits), "%.17g", value);
  else
    std::snprintf(digits, sizeof(digits), "%.9g", static_cast<double>(static_cast<float>(value)));
  std::string text(digits);
  if (text.find_first_of(".eE") == std::string::npos) text += ".0";
  if (!wide) text += "f";
  return std::signbit(value) ? "(" + text + ")" : text;
}

// A literal that reads back as exactly `value` in the kernel's int64 type; false when `value` is no integer in int64's
// range. The L suffix names the first of long and long long that holds it, so the text is valid wherever long is 32
// bits wide and where long long is not a type.
bool integerLiteral(double value, std::string& text) {
  if (!(value >= -9223372036854775808.0 && value < 9223372036854775808.0) || value != std::floor(value)) return false;
  const long long whole = static_cast<long long>(value);
  if (whole == std::numeric_limits<long long>::min())
    text = "(-9223372036854775807L - 1L)";
  else
    text = whole < 0 ? "(" + std::to_string(whole) + "L)" : std::to_string(whole) + "L";
  return true;
}

// ── the soft binary64 as device text ─────────────────────────────────────────────────────────────────────────────────
//
// A device with no f64 (Metal) holds a DOUBLE as its uint64 IEEE bit pattern and computes it with integer words only
// (kernelspec/SoftFloat64.h, TypeLegalization::FP64_SOFT_EXACT). The one algorithm is bound to a printer here: its
// primitives print each word operation as one statement of a device function and its fixed-trip loops as real loops, so
// every soft operation (sd_f64_add, ...) is defined ONCE, from the shared definition, in the header of a kernel whose
// printed step graph calls it -- never a transcription of the algorithm. The text is C over uint64_t / int64_t / bool,
// which both kernel dialects already have.

// A 64-bit word as a literal that is valid wherever unsigned long is 64 bits wide (both dialects' GPU targets).
std::string wordLiteral(uint64_t bits) {
  char digits[48];
  std::snprintf(digits, sizeof(digits), "uint64_t(0x%016llxUL)", static_cast<unsigned long long>(bits));
  return std::string(digits);
}

// One value of the printer's Prims: the C expression naming a device temporary (or a literal) and whether it is a boolean
// predicate rather than a 64-bit word -- decided where the value is made, never re-derived from its text.
struct TextValue {
  std::string text;
  bool predicate = false;
  TextValue() = default;
  TextValue(const char* expression) : text(expression) {}
  TextValue(std::string expression, bool isPredicate = false) : text(std::move(expression)), predicate(isPredicate) {}
};

class TextWordPrims {
 public:
  using Value = TextValue;

  TextWordPrims(std::vector<std::string>& lines, int& counter) : lines_(&lines), counter_(&counter) {}

  Value c(uint64_t bits) const { return Value(wordLiteral(bits)); }
  Value bConst(bool value) const { return Value(value ? "true" : "false", true); }

  Value Add(const Value& a, const Value& b) const { return word("(" + a.text + " + " + b.text + ")"); }
  Value Sub(const Value& a, const Value& b) const { return word("(" + a.text + " - " + b.text + ")"); }
  Value Mul(const Value& a, const Value& b) const { return word("(" + a.text + " * " + b.text + ")"); }
  Value And(const Value& a, const Value& b) const { return word("(" + a.text + " & " + b.text + ")"); }
  Value Or(const Value& a, const Value& b) const { return word("(" + a.text + " | " + b.text + ")"); }
  Value Xor(const Value& a, const Value& b) const { return word("(" + a.text + " ^ " + b.text + ")"); }
  Value Shl(const Value& a, const Value& amount) const { return word("(" + a.text + " << " + amount.text + ")"); }
  Value Shru(const Value& a, const Value& amount) const { return word("(" + a.text + " >> " + amount.text + ")"); }
  Value Shrs(const Value& a, const Value& amount) const {
    return word("static_cast<uint64_t>(static_cast<int64_t>(" + a.text + ") >> " + amount.text + ")");
  }

  Value Eq(const Value& a, const Value& b) const { return flag("(" + a.text + " == " + b.text + ")"); }
  Value Ne(const Value& a, const Value& b) const { return flag("(" + a.text + " != " + b.text + ")"); }
  Value Ult(const Value& a, const Value& b) const { return flag("(" + a.text + " < " + b.text + ")"); }
  Value Ugt(const Value& a, const Value& b) const { return flag("(" + a.text + " > " + b.text + ")"); }
  Value Uge(const Value& a, const Value& b) const { return flag("(" + a.text + " >= " + b.text + ")"); }
  Value Slt(const Value& a, const Value& b) const { return flag(signedPair(a, "<", b)); }
  Value Sle(const Value& a, const Value& b) const { return flag(signedPair(a, "<=", b)); }
  Value Sgt(const Value& a, const Value& b) const { return flag(signedPair(a, ">", b)); }
  Value Sge(const Value& a, const Value& b) const { return flag(signedPair(a, ">=", b)); }

  Value Sel(const Value& condition, const Value& whenTrue, const Value& whenFalse) const {
    const std::string expression = "(" + condition.text + " ? " + whenTrue.text + " : " + whenFalse.text + ")";
    return whenTrue.predicate ? flag(expression) : word(expression);
  }
  Value bAnd(const Value& a, const Value& b) const { return flag("(" + a.text + " && " + b.text + ")"); }
  Value bOr(const Value& a, const Value& b) const { return flag("(" + a.text + " || " + b.text + ")"); }
  Value bNot(const Value& a) const { return flag("(!" + a.text + ")"); }

  // A real loop: the carried words are mutable registers, the body's next values are held in temporaries before any is
  // assigned (a body may return its carried values swapped), and every value the body declares is local to its round.
  std::vector<Value> loop(int64_t trips, const std::vector<Value>& inits,
                          const std::function<std::vector<Value>(const std::vector<Value>&)>& body) const {
    const std::string id = std::to_string((*counter_)++);
    std::vector<Value> carried;
    for (size_t i = 0; i < inits.size(); ++i) {
      carried.push_back(Value("sd_l" + id + "_" + std::to_string(i)));
      lines_->push_back("uint64_t " + carried.back().text + " = " + inits[i].text + ";");
    }
    lines_->push_back("for (int sd_r" + id + " = 0; sd_r" + id + " < " + std::to_string(trips) + "; ++sd_r" + id + ") {");
    const std::vector<Value> next = body(carried);
    if (next.size() != carried.size()) THROW_EXCEPTION("MlxKernelRegion: a soft loop body returns every carried word");
    for (size_t i = 0; i < next.size(); ++i)
      lines_->push_back("const uint64_t sd_n" + id + "_" + std::to_string(i) + " = " + next[i].text + ";");
    for (size_t i = 0; i < next.size(); ++i)
      lines_->push_back(carried[i].text + " = sd_n" + id + "_" + std::to_string(i) + ";");
    lines_->push_back("}");
    return carried;
  }

 private:
  static std::string signedPair(const Value& a, const char* op, const Value& b) {
    return "(static_cast<int64_t>(" + a.text + ") " + op + " static_cast<int64_t>(" + b.text + "))";
  }
  // A 64-bit word held in a named temporary.
  Value word(const std::string& expression) const {
    const std::string name = "sd_w" + std::to_string((*counter_)++);
    lines_->push_back("const uint64_t " + name + " = " + expression + ";");
    return Value(name);
  }
  // A boolean predicate held in a named temporary.
  Value flag(const std::string& expression) const {
    const std::string name = "sd_b" + std::to_string((*counter_)++);
    lines_->push_back("const bool " + name + " = " + expression + ";");
    return Value(name, true);
  }

  std::vector<std::string>* lines_;
  int* counter_;
};

using TextSoft = kernelspec::SoftFloat64<TextWordPrims>;

// One soft operation as an inline device function of two (or one) words.
template <typename Body>
std::string softFunction(const std::string& signature, Body&& body) {
  std::vector<std::string> lines;
  int counter = 0;
  TextSoft soft(lines, counter);
  const TextValue result = body(soft);
  std::string text = "inline " + signature + " {\n";
  for (const std::string& line : lines) text += "  " + line + "\n";
  text += "  return " + result.text + ";\n}\n";
  return text;
}

// The soft binary64 functions a printed step graph calls: arithmetic, the six comparisons (ordered, false on NaN, NE true
// on it: the predicates native's float compare answers) and the integer conversion an OUTPUT_COORD needs. Built once from
// the shared algorithm.
const std::string& softHeader() {
  static const std::string header = [] {
    using kernelspec::SoftFloatPredicate;
    std::string text;
    text += softFunction("uint64_t sd_f64_add(uint64_t a, uint64_t b)", [](TextSoft& s) { return s.add("a", "b"); });
    text += softFunction("uint64_t sd_f64_sub(uint64_t a, uint64_t b)", [](TextSoft& s) { return s.sub("a", "b"); });
    text += softFunction("uint64_t sd_f64_mul(uint64_t a, uint64_t b)", [](TextSoft& s) { return s.mul("a", "b"); });
    text += softFunction("uint64_t sd_f64_div(uint64_t a, uint64_t b)", [](TextSoft& s) { return s.div("a", "b"); });
    const struct {
      const char* name;
      SoftFloatPredicate predicate;
    } comparisons[] = {{"sd_f64_lt", SoftFloatPredicate::OLT}, {"sd_f64_le", SoftFloatPredicate::OLE},
                       {"sd_f64_gt", SoftFloatPredicate::OGT}, {"sd_f64_ge", SoftFloatPredicate::OGE},
                       {"sd_f64_eq", SoftFloatPredicate::OEQ}, {"sd_f64_ne", SoftFloatPredicate::UNE}};
    for (const auto& comparison : comparisons) {
      const SoftFloatPredicate predicate = comparison.predicate;
      text += softFunction(std::string("bool ") + comparison.name + "(uint64_t a, uint64_t b)",
                           [predicate](TextSoft& s) { return s.compare(predicate, "a", "b", kernelspec::kSoftF64); });
    }
    text += softFunction("uint64_t sd_f64_from_i64(int64_t v)",
                         [](TextSoft& s) { return s.fromInteger("static_cast<uint64_t>(v)", true); });
    return text;
  }();
  return header;
}

// ── the two kernel dialects ──────────────────────────────────────────────────────────────────────────────────────────
//
// A generated body is written against the sd_* helpers below and nothing else, so the printer is one piece of code and
// a dialect is only this header plus the thread index. CUDA: nvrtc compiles with fused contraction on, so every add,
// subtract, multiply and divide is its round-to-nearest intrinsic, which no contraction can reach. Metal: kernels are
// compiled in MathMode::Safe, the fp contract pragma forbids fusing a multiply into a sum, and a float comparison is
// decided on the ordered storage bits because Metal's comparisons flush subnormals (a NaN is unordered in every one).

const char* cudaHeader() {
  return R"(__device__ __forceinline__ float sd_add(float x, float y) { return __fadd_rn(x, y); }
__device__ __forceinline__ double sd_add(double x, double y) { return __dadd_rn(x, y); }
__device__ __forceinline__ float sd_sub(float x, float y) { return __fsub_rn(x, y); }
__device__ __forceinline__ double sd_sub(double x, double y) { return __dsub_rn(x, y); }
__device__ __forceinline__ float sd_mul(float x, float y) { return __fmul_rn(x, y); }
__device__ __forceinline__ double sd_mul(double x, double y) { return __dmul_rn(x, y); }
__device__ __forceinline__ float sd_div(float x, float y) { return __fdiv_rn(x, y); }
__device__ __forceinline__ double sd_div(double x, double y) { return __ddiv_rn(x, y); }
__device__ __forceinline__ float sd_abs(float x) { return fabsf(x); }
__device__ __forceinline__ double sd_abs(double x) { return fabs(x); }
__device__ __forceinline__ float sd_fma(float x, float y, float z) { return __fmaf_rn(x, y, z); }
__device__ __forceinline__ double sd_fma(double x, double y, double z) { return __fma_rn(x, y, z); }
__device__ __forceinline__ int64_t sd_iadd(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)); }
__device__ __forceinline__ int64_t sd_isub(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y)); }
__device__ __forceinline__ int64_t sd_imul(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y)); }
__device__ __forceinline__ int64_t sd_iabs(int64_t x) { return x < 0 ? sd_isub(0, x) : x; }
__device__ __forceinline__ int64_t sd_shl(int64_t x, int64_t n) {
  const uint64_t count = static_cast<uint64_t>(n);
  return count >= 64u ? 0 : static_cast<int64_t>(static_cast<uint64_t>(x) << count);
}
__device__ __forceinline__ int64_t sd_shr(int64_t x, int64_t n) {
  const uint64_t count = static_cast<uint64_t>(n);
  return count >= 64u ? (x < 0 ? -1 : 0) : (x >> count);
}
template <typename T> __device__ __forceinline__ bool sd_lt(T x, T y) { return x < y; }
template <typename T> __device__ __forceinline__ bool sd_le(T x, T y) { return x <= y; }
template <typename T> __device__ __forceinline__ bool sd_gt(T x, T y) { return x > y; }
template <typename T> __device__ __forceinline__ bool sd_ge(T x, T y) { return x >= y; }
template <typename T> __device__ __forceinline__ bool sd_eq(T x, T y) { return x == y; }
template <typename T> __device__ __forceinline__ bool sd_ne(T x, T y) { return x != y; }
)";
}

const char* metalHeader() {
  return R"(#pragma METAL fp contract(off)
inline float sd_add(float x, float y) { return x + y; }
inline float sd_sub(float x, float y) { return x - y; }
inline float sd_mul(float x, float y) { return x * y; }
inline float sd_div(float x, float y) { return x / y; }
inline float sd_abs(float x) { return metal::fabs(x); }
inline float sd_fma(float x, float y, float z) { return metal::fma(x, y, z); }
inline int64_t sd_iadd(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)); }
inline int64_t sd_isub(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y)); }
inline int64_t sd_imul(int64_t x, int64_t y) { return static_cast<int64_t>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y)); }
inline int64_t sd_iabs(int64_t x) { return x < 0 ? sd_isub(0, x) : x; }
inline int64_t sd_shl(int64_t x, int64_t n) {
  const uint64_t count = static_cast<uint64_t>(n);
  return count >= 64u ? 0 : static_cast<int64_t>(static_cast<uint64_t>(x) << count);
}
inline int64_t sd_shr(int64_t x, int64_t n) {
  const uint64_t count = static_cast<uint64_t>(n);
  return count >= 64u ? (x < 0 ? -1 : 0) : (x >> count);
}
inline bool sd_lt(int64_t x, int64_t y) { return x < y; }
inline bool sd_le(int64_t x, int64_t y) { return x <= y; }
inline bool sd_gt(int64_t x, int64_t y) { return x > y; }
inline bool sd_ge(int64_t x, int64_t y) { return x >= y; }
inline bool sd_eq(int64_t x, int64_t y) { return x == y; }
inline bool sd_ne(int64_t x, int64_t y) { return x != y; }
inline bool sd_nan(float x) { return !(x == x); }
inline uint sd_key(float x) {
  uint bits = as_type<uint>(x);
  bits = ((bits << 1) == 0u) ? 0u : bits;
  return (bits >> 31) != 0u ? ~bits : (bits | 0x80000000u);
}
inline bool sd_lt(float x, float y) { return !sd_nan(x) && !sd_nan(y) && sd_key(x) < sd_key(y); }
inline bool sd_le(float x, float y) { return !sd_nan(x) && !sd_nan(y) && sd_key(x) <= sd_key(y); }
inline bool sd_gt(float x, float y) { return sd_lt(y, x); }
inline bool sd_ge(float x, float y) { return sd_le(y, x); }
inline bool sd_eq(float x, float y) { return !sd_nan(x) && !sd_nan(y) && sd_key(x) == sd_key(y); }
inline bool sd_ne(float x, float y) { return !sd_eq(x, y); }
)";
}

// The global index of the calling thread (a one-dimensional grid in both dialects).
std::string threadIndex(Dialect dialect) {
  if (dialect == Dialect::METAL) return "static_cast<int64_t>(thread_position_in_grid.x)";
  return "static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x)";
}

// A one-dimensional int64 array holding `values`, the dims input every generated kernel reads its extents from, so a
// kernel's text (and its compiled module) does not depend on a shape.
mx::array int64Array(const std::vector<int64_t>& values) {
  return mx::array(values.data(), mx::Shape{static_cast<mx::ShapeElem>(values.size())}, mx::int64);
}

// One generated kernel: one thread per element of `threads`, MLX's custom-kernel entry for the process's GPU dialect.
// The kernel is named by a hash of its whole text, because MLX caches a compiled kernel by name.
std::vector<mx::array> launch(Dialect dialect, const std::string& tag, const std::string& source,
                              const std::vector<std::string>& inputNames, const std::vector<mx::array>& inputs,
                              const std::vector<std::string>& outputNames, const std::vector<mx::Shape>& outputShapes,
                              const std::vector<mx::Dtype>& outputDtypes, int64_t threads, const mx::Stream& stream,
                              bool soft = false) {
  if (threads < 1 || threads > std::numeric_limits<int32_t>::max())
    THROW_EXCEPTION("MlxKernelRegion: a device region runs between one and 2^31 - 1 threads");
  std::string header = dialect == Dialect::METAL ? metalHeader() : cudaHeader();
  if (soft) {
    // Only a device with no f64 holds a DOUBLE as its bit pattern, and MLX's CUDA backend computes float64.
    if (dialect != Dialect::METAL)
      THROW_EXCEPTION("MlxKernelRegion: the soft binary64 is the legalization of a device with no f64 (the Metal dialect)");
    header += softHeader();
  }
  const std::string name = "sdr_" + tag + "_" + hexOf(header + source);
  const std::tuple<int, int, int> grid(static_cast<int>(threads), 1, 1);
  const std::tuple<int, int, int> group(64, 1, 1);
  const mx::fast::CustomKernelFunction kernel =
      dialect == Dialect::METAL ? mx::fast::metal_kernel(name, inputNames, outputNames, source, header, true, false)
                                : mx::fast::cuda_kernel(name, inputNames, outputNames, source, header, true, 0);
  return kernel(inputs, outputShapes, outputDtypes, grid, group, {}, std::nullopt, false, stream);
}

// ── the printer ──────────────────────────────────────────────────────────────────────────────────────────────────────
//
// Prints an ExprGraph into the statements of a kernel body, one `const T sd_n<i> = ...;` per reachable node, in index
// order (a child's index is below its parent's, KernelExpr.h). The printable set is the one the step graphs and the
// loop bodies are made of: arithmetic (+ - * /, negate, absolute value), comparisons, AND / OR / NOT, SELECT, constants,
// and the four leaves that name a value (INPUT, LOOP_CARRIED, OUTPUT_COORD, INPUT_GATHER); an integer scope adds the
// bitwise operations and the shifts, and drops the division. A numeric node holds the kernel's scalar type (float,
// double, or int64_t in an integer scope); a comparison or a logical node holds bool; a node of any other kind, or one
// scoped to a compute type of its own, is not printable.

struct PrintContext {
  const ExprGraph* graph = nullptr;
  bool wide = false;                    // the floating type is double
  bool integral = false;                // the scalar type is int64_t (an integer scope), not a floating type
  bool soft = false;                    // the scalar type is uint64_t: a binary64 held as its bit pattern (a device with
                                        // no f64), whose arithmetic and comparisons are the sd_f64_* functions
  std::vector<std::string> input;       // an INPUT ordinal's text (a fold or scan step)
  std::vector<std::string> carried;     // a LOOP_CARRIED slot's register
  std::vector<char> carriedTruth;       // whether that slot holds bool
  size_t rank = 0;                      // the iteration rank an OUTPUT_COORD axis indexes
};

struct Printed {
  std::vector<std::string> lines;
  std::vector<std::string> outputs;     // the text of each graph output, root first
  std::vector<char> outputTruth;        // whether each output holds bool
  std::string why;                      // why printing stopped
};

// The 0-based axis an ExprOp::OUTPUT_COORD or ExprOp::OUTPUT_EXTENT node's index names under an iteration of `rank`
// axes (exprOutputCoordAxis, the one encoding of both leaves), or -1. Admission (loopRegionDecline) prints a loop it has
// not built and so has no rank: it passes std::numeric_limits<size_t>::max(), which exprOutputCoordAxis cannot take
// (its int64_t rank is -1, so no index resolves). Every index resolves then, to axis 0 -- admission reads only whether
// the body prints, never the axis text; loopKernel prints the same body with the real rank, and
// alignKernelExprOperands has already declined a node that names no axis of the output.
int32_t printedAxis(int32_t index, size_t rank) {
  return rank == std::numeric_limits<size_t>::max() ? 0 : kernelspec::exprOutputCoordAxis(index, rank);
}

bool printGraph(const PrintContext& ctx, Printed& printed) {
  const ExprGraph& graph = *ctx.graph;
  const std::vector<ExprNode>& nodes = graph.nodes();
  const std::string scalar = ctx.integral ? "int64_t" : ctx.soft ? "uint64_t" : ctx.wide ? "double" : "float";
  const size_t count = nodes.size();
  std::vector<std::string> text(count);
  std::vector<char> truth(count, 0);
  std::vector<char> live(count, 0);

  std::vector<int32_t> pending;
  for (int32_t k = 0; k < graph.outputCount(); ++k) pending.push_back(graph.outputIndex(k));
  while (!pending.empty()) {
    const int32_t at = pending.back();
    pending.pop_back();
    if (at < 0 || static_cast<size_t>(at) >= count || live[static_cast<size_t>(at)] != 0) continue;
    live[static_cast<size_t>(at)] = 1;
    const ExprNode& node = nodes[static_cast<size_t>(at)];
    pending.push_back(node.a);
    pending.push_back(node.b);
    pending.push_back(node.c);
    if (node.op == ExprOp::INPUT_GATHER)
      for (int32_t coordinate : graph.gatherInfo(at).axisValues) pending.push_back(coordinate);
  }

  const auto fail = [&](const std::string& reason) {
    printed.why = reason;
    return false;
  };
  for (size_t i = 0; i < count; ++i) {
    if (live[i] == 0) continue;
    const ExprNode& node = nodes[i];
    const std::string opName = kernelspec::exprOpName(node.op);
    if (node.computeType != DataType::UNKNOWN) return fail(opName + " scoped to a compute type of its own");
    const auto define = [&](const std::string& type, const std::string& expression, bool isTruth) {
      text[i] = "sd_n" + std::to_string(i);
      truth[i] = isTruth ? 1 : 0;
      printed.lines.push_back("const " + type + " " + text[i] + " = " + expression + ";");
    };
    const auto child = [&](int32_t k) -> const std::string& { return text[static_cast<size_t>(k)]; };
    const auto holdsTruth = [&](int32_t k) { return truth[static_cast<size_t>(k)] != 0; };

    switch (node.op) {
      case ExprOp::CONST_F: {
        if (!std::isfinite(node.f)) return fail("a non-finite constant");
        if (ctx.integral) {
          std::string literal;
          if (!integerLiteral(node.f, literal)) return fail("a constant that is no 64-bit integer");
          define(scalar, literal, false);
        } else if (ctx.soft) {
          define(scalar, wordLiteral(mlxsoft::doubleBits(node.f)), false);
        } else {
          define(scalar, realLiteral(node.f, ctx.wide), false);
        }
        break;
      }
      case ExprOp::INPUT: {
        if (node.index < 0 || static_cast<size_t>(node.index) >= ctx.input.size())
          return fail("an input the region does not bind");
        text[i] = ctx.input[static_cast<size_t>(node.index)];
        break;
      }
      case ExprOp::LOOP_CARRIED: {
        if (node.index < 0 || static_cast<size_t>(node.index) >= ctx.carried.size())
          return fail("a carried slot the loop does not hold");
        text[i] = ctx.carried[static_cast<size_t>(node.index)];
        truth[i] = ctx.carriedTruth[static_cast<size_t>(node.index)];
        break;
      }
      case ExprOp::OUTPUT_COORD: {
        // A negative index counts from the end of the iteration rank (printedAxis), so the
        // printed sd_i<axis> names the resolved axis.
        const int coordinateAxis = printedAxis(node.index, ctx.rank);
        if (coordinateAxis < 0) return fail("an output coordinate beyond the iteration rank");
        define(scalar,
               ctx.soft ? "sd_f64_from_i64(sd_i" + std::to_string(coordinateAxis) + ")"
                        : "static_cast<" + scalar + ">(sd_i" + std::to_string(coordinateAxis) + ")",
               false);
        break;
      }
      case ExprOp::OUTPUT_EXTENT: {
        // The extent of the output axis the index names -- the bound the printed sd_i<axis> coordinate stays below.
        // The loop kernel's dims array holds {total, cap, extent of axis 0, extent of axis 1, ...} (loopKernel), and
        // usesCoordinates makes the iteration space the output extent, so the extent is dims[2 + axis]. The axis
        // resolves exactly as OUTPUT_COORD's does (printedAxis), so a negative index counts from the end.
        const int extentAxis = printedAxis(node.index, ctx.rank);
        if (extentAxis < 0) return fail("an output extent beyond the iteration rank");
        const std::string extent = "dims[" + std::to_string(2 + extentAxis) + "]";
        define(scalar, ctx.soft ? "sd_f64_from_i64(" + extent + ")" : "static_cast<" + scalar + ">(" + extent + ")", false);
        break;
      }
      case ExprOp::INPUT_GATHER: {
        // The input's row-major offset from the coordinates (Horner over the input's own extents, which gs<ordinal>
        // holds followed by its element count), kept inside the input so a coordinate the body did not range-check
        // reads an element rather than faulting.
        const kernelspec::ExprGather& gather = graph.gatherInfo(static_cast<int32_t>(i));
        const std::string ordinal = std::to_string(gather.inputOrdinal);
        const std::string flat = "sd_f" + std::to_string(i);
        const std::string total = "gs" + ordinal + "[" + std::to_string(gather.axisValues.size()) + "]";
        printed.lines.push_back("int64_t " + flat + " = 0;");
        for (size_t axis = 0; axis < gather.axisValues.size(); ++axis) {
          const int32_t coordinate = gather.axisValues[axis];
          if (holdsTruth(coordinate)) return fail("a boolean gather coordinate");
          printed.lines.push_back(flat + " = " + flat + " * gs" + ordinal + "[" + std::to_string(axis) +
                                  "] + static_cast<int64_t>(" + child(coordinate) + ");");
        }
        printed.lines.push_back("if (" + flat + " < 0) " + flat + " = 0;");
        printed.lines.push_back("if (" + flat + " >= " + total + ") " + flat + " = " + total + " - 1;");
        define(scalar, "static_cast<" + scalar + ">(g" + ordinal + "[" + flat + "])", false);
        break;
      }
      case ExprOp::ADD:
      case ExprOp::SUB:
      case ExprOp::MUL:
      case ExprOp::DIV: {
        if (holdsTruth(node.a) || holdsTruth(node.b)) return fail(opName + " over a boolean");
        if (ctx.integral && node.op == ExprOp::DIV) return fail(opName + " in an integer scope");
        const char* helper = ctx.integral ? (node.op == ExprOp::ADD   ? "sd_iadd"
                                             : node.op == ExprOp::SUB ? "sd_isub"
                                                                      : "sd_imul")
                             : ctx.soft ? (node.op == ExprOp::ADD   ? "sd_f64_add"
                                           : node.op == ExprOp::SUB ? "sd_f64_sub"
                                           : node.op == ExprOp::MUL ? "sd_f64_mul"
                                                                    : "sd_f64_div")
                                        : (node.op == ExprOp::ADD   ? "sd_add"
                                           : node.op == ExprOp::SUB ? "sd_sub"
                                           : node.op == ExprOp::MUL ? "sd_mul"
                                                                    : "sd_div");
        define(scalar, std::string(helper) + "(" + child(node.a) + ", " + child(node.b) + ")", false);
        break;
      }
      case ExprOp::NEG: {
        if (holdsTruth(node.a)) return fail(opName + " over a boolean");
        // A binary64's sign is its top bit: negation flips it and nothing else, a NaN's payload and a zero's sign included.
        define(scalar,
               ctx.integral ? "sd_isub(0, " + child(node.a) + ")"
               : ctx.soft   ? "(" + child(node.a) + " ^ " + wordLiteral(0x8000000000000000ULL) + ")"
                            : "(-" + child(node.a) + ")",
               false);
        break;
      }
      case ExprOp::ABS: {
        if (holdsTruth(node.a)) return fail(opName + " over a boolean");
        if (ctx.soft)
          define(scalar, "(" + child(node.a) + " & " + wordLiteral(0x7FFFFFFFFFFFFFFFULL) + ")", false);
        else
          define(scalar, std::string(ctx.integral ? "sd_iabs(" : "sd_abs(") + child(node.a) + ")", false);
        break;
      }
      case ExprOp::BIT_AND:
      case ExprOp::BIT_OR:
      case ExprOp::BIT_XOR: {
        if (!ctx.integral) return fail(opName + " outside an integer scope");
        if (holdsTruth(node.a) || holdsTruth(node.b)) return fail(opName + " over a boolean");
        const char* symbol = node.op == ExprOp::BIT_AND ? "&" : node.op == ExprOp::BIT_OR ? "|" : "^";
        define(scalar, "(" + child(node.a) + " " + symbol + " " + child(node.b) + ")", false);
        break;
      }
      case ExprOp::BIT_NOT: {
        if (!ctx.integral) return fail(opName + " outside an integer scope");
        if (holdsTruth(node.a)) return fail(opName + " over a boolean");
        define(scalar, "(~" + child(node.a) + ")", false);
        break;
      }
      case ExprOp::SHL:
      case ExprOp::SHR: {
        if (!ctx.integral) return fail(opName + " outside an integer scope");
        if (holdsTruth(node.a) || holdsTruth(node.b)) return fail(opName + " over a boolean");
        define(scalar, std::string(node.op == ExprOp::SHL ? "sd_shl(" : "sd_shr(") + child(node.a) + ", " + child(node.b) + ")",
               false);
        break;
      }
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE: {
        if (holdsTruth(node.a) || holdsTruth(node.b)) return fail(opName + " over a boolean");
        const char* suffix = node.op == ExprOp::CMP_LT   ? "lt"
                             : node.op == ExprOp::CMP_LE ? "le"
                             : node.op == ExprOp::CMP_GT ? "gt"
                             : node.op == ExprOp::CMP_GE ? "ge"
                             : node.op == ExprOp::CMP_EQ ? "eq"
                                                         : "ne";
        define("bool", std::string(ctx.soft ? "sd_f64_" : "sd_") + suffix + "(" + child(node.a) + ", " + child(node.b) + ")",
               true);
        break;
      }
      case ExprOp::AND:
      case ExprOp::OR: {
        if (!holdsTruth(node.a) || !holdsTruth(node.b)) return fail(opName + " over a number");
        define("bool", "(" + child(node.a) + (node.op == ExprOp::AND ? " && " : " || ") + child(node.b) + ")", true);
        break;
      }
      case ExprOp::NOT: {
        if (!holdsTruth(node.a)) return fail(opName + " over a number");
        define("bool", "(!" + child(node.a) + ")", true);
        break;
      }
      case ExprOp::SELECT: {
        if (!holdsTruth(node.a)) return fail("a select whose condition is a number");
        if (holdsTruth(node.b) != holdsTruth(node.c)) return fail("a select whose branches differ in type");
        define(holdsTruth(node.b) ? "bool" : scalar,
               "(" + child(node.a) + " ? " + child(node.b) + " : " + child(node.c) + ")", holdsTruth(node.b));
        break;
      }
      default: return fail(opName);
    }
  }

  for (int32_t k = 0; k < graph.outputCount(); ++k) {
    const size_t at = static_cast<size_t>(graph.outputIndex(k));
    printed.outputs.push_back(text[at]);
    printed.outputTruth.push_back(truth[at]);
  }
  return true;
}

// Prints `body` as the body of a loop carrying `slots` values at iteration rank `rank`: one register per carried slot
// (bool exactly when the body declares the slot so), the K next values and then the continue flag as its outputs.
// Empty when it prints, otherwise why not. Admission (loopRegionDecline) and the kernel (loopKernel) both read this one
// predicate, so a loop the lane admits is a loop the kernel builds. What it cannot see is what only a built loop holds:
// the dtype of each gathered input and of each initial value. `soft` prints the body over the uint64 pattern words of a
// DOUBLE held as its bit pattern (a device with no f64): the sd_f64_* functions for every operation.
std::string printLoopBody(const ExprGraph& body, size_t slots, bool integral, bool wide, size_t rank, Printed& printed,
                          bool soft) {
  if (body.outputCount() != static_cast<int32_t>(slots) + 1)
    return "a body that does not yield one next value per carried slot and a continue flag";
  PrintContext ctx;
  ctx.graph = &body;
  ctx.integral = integral;
  ctx.wide = wide;
  ctx.soft = soft;
  ctx.rank = rank;
  for (size_t i = 0; i < slots; ++i) {
    ctx.carried.push_back("sd_c" + std::to_string(i));
    ctx.carriedTruth.push_back(body.loopCarriedIsBoolean(static_cast<int32_t>(i)) ? 1 : 0);
  }
  if (!printGraph(ctx, printed)) return printed.why;
  for (size_t i = 0; i < slots; ++i)
    if (printed.outputTruth[i] != ctx.carriedTruth[i]) return "a next value whose type differs from its carried slot";
  if (printed.outputTruth[slots] == 0) return "a continue flag that is not boolean";
  return std::string();
}

// Why a loop computed in any scope but float32, float64 or an int64 integer scope has no device kernel.
std::string loopScopeDecline() { return "the loop computes outside float32, float64 and int64"; }

// Whether the body names the output's own space: a coordinate, an extent of it, or a gather at coordinates. Such a body
// iterates the lane's output extent itself (loopKernel), which is what sd_i<axis> and dims[2 + axis] index.
bool usesCoordinates(const ExprGraph& body) {
  for (const ExprNode& node : body.nodes())
    if (node.op == ExprOp::OUTPUT_COORD || node.op == ExprOp::OUTPUT_EXTENT || node.op == ExprOp::INPUT_GATHER)
      return true;
  return false;
}

struct GatherSource {
  int32_t ordinal = -1;
  size_t rank = 0;
};

// Every input ordinal a body gathers from, with the coordinate count each gather names.
bool collectGathers(const ExprGraph& body, std::vector<GatherSource>& gathers, std::string& why) {
  const std::vector<ExprNode>& nodes = body.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].op != ExprOp::INPUT_GATHER) continue;
    const kernelspec::ExprGather& gather = body.gatherInfo(static_cast<int32_t>(i));
    bool known = false;
    for (const GatherSource& seen : gathers) {
      if (seen.ordinal != gather.inputOrdinal) continue;
      known = true;
      if (seen.rank != gather.axisValues.size()) {
        why = "one input gathered with two different coordinate counts";
        return false;
      }
    }
    if (!known) gathers.push_back(GatherSource{gather.inputOrdinal, gather.axisValues.size()});
  }
  return true;
}

// NumPy broadcasting of `other` into `shape`; false when they do not broadcast.
bool broadcastInto(mx::Shape& shape, const mx::Shape& other) {
  const size_t rank = std::max(shape.size(), other.size());
  mx::Shape result(rank, 1);
  for (size_t d = 0; d < rank; ++d) {
    const size_t fromShape = rank - shape.size();
    const size_t fromOther = rank - other.size();
    const int left = d < fromShape ? 1 : shape[d - fromShape];
    const int right = d < fromOther ? 1 : other[d - fromOther];
    if (left != right && left != 1 && right != 1) return false;
    result[d] = left == 1 ? right : left;
  }
  shape = result;
  return true;
}

// ── the central step graphs ──────────────────────────────────────────────────────────────────────────────────────────

// A fold's one-element update: INPUT(0) the accumulator, INPUT(1) the element (ReduceContract.h reduceStepOf over the
// identity map).
ExprGraph foldStepGraph(ReduceMonoid monoid) {
  ExprGraph element;
  element.setRoot(element.input(0));
  return kernelspec::reduceStepOf(monoid, element);
}

// Whether a step graph is the multiplication (the other association is the addition); anything else is no step a
// serial region folds.
bool stepIsProduct(const ExprGraph& step) {
  const ExprOp op = step.nodes().at(static_cast<size_t>(step.rootIndex())).op;
  if (op == ExprOp::MUL) return true;
  if (op == ExprOp::ADD) return false;
  THROW_EXCEPTION("MlxKernelRegion: a serial step is an addition or a multiplication");
  return false;
}

// One step over MLX arrays: the graph evaluated with INPUT(k) = `inputs[k]`. The unrolled form's whole vocabulary is the
// serial steps' arithmetic (an addition, a subtraction, a multiplication), each node one IEEE operation.
mx::array applyGraph(const ExprGraph& step, const std::vector<mx::array>& inputs, const mx::Stream& stream) {
  const std::vector<ExprNode>& nodes = step.nodes();
  std::vector<std::optional<mx::array>> value(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto child = [&](int32_t k) -> const mx::array& { return value.at(static_cast<size_t>(k)).value(); };
    switch (node.op) {
      case ExprOp::INPUT: {
        if (node.index < 0 || static_cast<size_t>(node.index) >= inputs.size())
          THROW_EXCEPTION("MlxKernelRegion: a serial step reads an input the region does not bind");
        value[i] = inputs[static_cast<size_t>(node.index)];
        break;
      }
      case ExprOp::ADD: value[i] = mx::add(child(node.a), child(node.b), stream); break;
      case ExprOp::SUB: value[i] = mx::subtract(child(node.a), child(node.b), stream); break;
      case ExprOp::MUL: value[i] = mx::multiply(child(node.a), child(node.b), stream); break;
      default: THROW_EXCEPTION("MlxKernelRegion: a serial step uses an operation the unrolled form does not evaluate");
    }
  }
  return value.at(static_cast<size_t>(step.rootIndex())).value();
}

// A fold or scan step: INPUT(0) = `acc` and INPUT(1) = `element`.
mx::array applyStep(const ExprGraph& step, const mx::array& acc, const mx::array& element, const mx::Stream& stream) {
  return applyGraph(step, std::vector<mx::array>{acc, element}, stream);
}

// ── emission size ────────────────────────────────────────────────────────────────────────────────────────────────────
//
// A region's emission is a bounded number of MLX nodes, whatever the element count or the scanned extent: one node per
// step up to kUnrollBound steps, then one primitive, one kernel launch or (a staged loop) one stage at a time. Every
// emission reports how many it built through DSP diagnostics -- category JIT, an "mlx.region" event naming the kind, the
// strategy, the extent and the node count -- so a test (and a user) reads the size of what a region built without a
// debugger. The count walks the arrays reachable from the emission's results and stops at the leaves it was handed, so
// it is a function of the emission alone, and it is taken only when the category is on.

size_t countNodes(const std::vector<mx::array>& results, const std::vector<mx::array>& leaves) {
  std::unordered_set<std::uintptr_t> stop;
  for (const mx::array& leaf : leaves) stop.insert(leaf.id());
  std::unordered_set<std::uintptr_t> seen;
  std::vector<const mx::array*> pending;
  for (const mx::array& result : results) pending.push_back(&result);
  size_t count = 0;
  while (!pending.empty()) {
    const mx::array* at = pending.back();
    pending.pop_back();
    if (stop.count(at->id()) != 0 || !seen.insert(at->id()).second) continue;
    ++count;
    for (const mx::array& input : at->inputs()) pending.push_back(&input);
  }
  return count;
}

const char* strategyName(Strategy strategy) {
  switch (strategy) {
    case Strategy::UNROLL: return "UNROLL";
    case Strategy::HOST_SCAN: return "HOST_SCAN";
    case Strategy::DEVICE_KERNEL: return "DEVICE_KERNEL";
  }
  return "UNKNOWN";
}

void reportRegion(const char* kind, const char* strategy, int64_t extent, size_t nodes, int64_t stages) {
  DSP_DIAG(JIT, "mlx.region kind=%s strategy=%s extent=%lld nodes=%llu stages=%lld", kind, strategy,
           static_cast<long long>(extent), static_cast<unsigned long long>(nodes), static_cast<long long>(stages));
}

// `x` with the single position `at` of `axis` kept (size 1 along it).
mx::array elementAtOrdinal(const mx::array& x, int axis, int64_t at, const mx::Stream& stream) {
  mx::Shape start(static_cast<size_t>(x.ndim()), 0);
  mx::Shape stop = x.shape();
  start[static_cast<size_t>(axis)] = static_cast<mx::ShapeElem>(at);
  stop[static_cast<size_t>(axis)] = static_cast<mx::ShapeElem>(at + 1);
  return mx::slice(x, start, stop, stream);
}

// ── folds ────────────────────────────────────────────────────────────────────────────────────────────────────────────

mx::array foldUnrolled(const ExprGraph& step, double identity, const mx::array& rows, bool seeded,
                       const mx::Stream& stream) {
  const int last = static_cast<int>(rows.ndim()) - 1;
  const int64_t n = rows.shape(last);
  int64_t first = 0;
  std::optional<mx::array> acc;
  if (seeded) {
    mx::Shape kept = rows.shape();
    kept[static_cast<size_t>(last)] = 1;
    acc = mx::broadcast_to(mx::array(identity, rows.dtype()), kept, stream);
  } else {
    acc = elementAtOrdinal(rows, last, 0, stream);
    first = 1;
  }
  for (int64_t j = first; j < n; ++j) acc = applyStep(step, *acc, elementAtOrdinal(rows, last, j, stream), stream);
  return *acc;
}

// MLX's CPU backend folds a cumulative sum or product one element at a time, so the last position of a scan IS the
// fold. A seeded fold scans [identity] ++ rows; MLX copies an inclusive scan's first element unseeded, which is
// exactly the unseeded fold.
mx::array foldHostScan(bool product, const mx::array& rows, bool seeded, const mx::Stream& stream) {
  const size_t rank = static_cast<size_t>(rows.ndim());
  const int axis = static_cast<int>(rank) - 1;
  mx::array line = rows;
  int64_t length = rows.shape(axis);
  if (seeded) {
    const mx::array identity(product ? 1.0 : 0.0, rows.dtype());
    line = mx::pad(rows, std::vector<int>{axis}, mx::Shape{1}, mx::Shape{0}, identity, "constant", stream);
    length += 1;
  }
  const mx::array folded = product ? mx::cumprod(line, axis, false, true, line.dtype(), stream)
                                   : mx::cumsum(line, axis, false, true, line.dtype(), stream);
  return elementAtOrdinal(folded, axis, length - 1, stream);
}

mx::array foldDevice(const ExprGraph& step, double identity, const mx::array& rows, bool seeded,
                     const mx::Stream& stream, bool soft) {
  const size_t rank = static_cast<size_t>(rows.ndim());
  const int last = static_cast<int>(rank) - 1;
  const int64_t n = rows.shape(last);
  mx::Shape kept = rows.shape();
  kept[rank - 1] = 1;
  if (rows.size() == 0) return mx::zeros(kept, rows.dtype(), stream);
  const int64_t slices = static_cast<int64_t>(rows.size()) / n;
  const bool wide = rows.dtype() == mx::float64;
  const std::string scalar = soft ? "uint64_t" : wide ? "double" : "float";

  PrintContext ctx;
  ctx.graph = &step;
  ctx.wide = wide;
  ctx.soft = soft;
  ctx.input = {"sd_acc", "sd_elem"};
  Printed printed;
  if (!printGraph(ctx, printed))
    THROW_EXCEPTION(("MlxKernelRegion: the fold step does not print as a device kernel: " + printed.why).c_str());

  const Dialect dialect = gpuDialect();
  const std::string start = soft ? wordLiteral(mlxsoft::doubleBits(identity)) : realLiteral(identity, wide);
  std::string source;
  source += "const int64_t sd_slice = " + threadIndex(dialect) + ";\n";
  source += "if (sd_slice >= dims[0]) return;\n";
  source += "const int64_t sd_n = dims[1];\n";
  source += scalar + " sd_acc = " + (seeded ? start : std::string("x[sd_slice * sd_n]")) + ";\n";
  source += std::string("for (int64_t sd_k = ") + (seeded ? "0" : "1") + "; sd_k < sd_n; ++sd_k) {\n";
  source += "  const " + scalar + " sd_elem = x[sd_slice * sd_n + sd_k];\n";
  for (const std::string& line : printed.lines) source += "  " + line + "\n";
  source += "  sd_acc = " + printed.outputs[0] + ";\n}\n";
  source += "out[sd_slice] = sd_acc;\n";

  const mx::array flat = mx::reshape(rows, mx::Shape{static_cast<mx::ShapeElem>(slices), static_cast<mx::ShapeElem>(n)}, stream);
  const std::vector<mx::array> result =
      launch(dialect, "fold", source, {"x", "dims"}, {flat, int64Array({slices, n})}, {"out"},
             {mx::Shape{static_cast<mx::ShapeElem>(slices)}}, {rows.dtype()}, slices, stream, soft);
  return mx::reshape(result[0], kept, stream);
}

// ── scans ────────────────────────────────────────────────────────────────────────────────────────────────────────────

// The identity-seeded scan on MLX's CPU backend (backend/cpu/scan.cpp folds one element at a time). An EXCLUSIVE scan
// seeds itself with the identity; an INCLUSIVE scan copies its first element, so one identity is padded in front of the
// line (behind it when reversed) and its own position dropped: the fold stays (identity op x0) op x1 ... exactly, where
// a bare first element would keep a leading -0.0 that native's 0 + -0.0 turns into +0.0.
mx::array scanHost(bool product, const mx::array& x, int axis, bool reverse, bool exclusive, const mx::Stream& stream) {
  const auto scan = [&](const mx::array& line, bool inclusive) {
    return product ? mx::cumprod(line, axis, reverse, inclusive, line.dtype(), stream)
                   : mx::cumsum(line, axis, reverse, inclusive, line.dtype(), stream);
  };
  if (exclusive) return scan(x, false);
  const mx::array identity(product ? 1.0 : 0.0, x.dtype());
  const mx::array seeded =
      mx::pad(x, std::vector<int>{axis}, mx::Shape{static_cast<mx::ShapeElem>(reverse ? 0 : 1)},
              mx::Shape{static_cast<mx::ShapeElem>(reverse ? 1 : 0)}, identity, "constant", stream);
  mx::Shape start(static_cast<size_t>(x.ndim()), 0);
  mx::Shape stop = x.shape();
  if (!reverse) {
    start[static_cast<size_t>(axis)] = 1;
    stop[static_cast<size_t>(axis)] += 1;
  }
  return mx::slice(scan(seeded, true), start, stop, stream);
}

mx::array scanUnrolled(const ExprGraph& step, double identity, const mx::array& x, int axis, bool reverse,
                       bool exclusive, const mx::Stream& stream) {
  const int64_t n = x.shape(axis);
  mx::Shape kept = x.shape();
  kept[static_cast<size_t>(axis)] = 1;
  mx::array acc = mx::broadcast_to(mx::array(identity, x.dtype()), kept, stream);
  std::vector<mx::array> produced;
  produced.reserve(static_cast<size_t>(n));
  for (int64_t j = 0; j < n; ++j) {
    const int64_t at = reverse ? n - 1 - j : j;
    const mx::array next = applyStep(step, acc, elementAtOrdinal(x, axis, at, stream), stream);
    produced.push_back(exclusive ? acc : next);
    acc = next;
  }
  if (reverse) std::reverse(produced.begin(), produced.end());
  return mx::concatenate(produced, axis, stream);
}

mx::array scanDevice(const ExprGraph& step, double identity, const mx::array& x, int axis, bool reverse,
                     bool exclusive, const mx::Stream& stream, bool soft) {
  const int last = static_cast<int>(x.ndim()) - 1;
  const int64_t n = x.shape(axis);
  const int64_t lines = static_cast<int64_t>(x.size()) / n;
  const bool wide = x.dtype() == mx::float64;
  const std::string scalar = soft ? "uint64_t" : wide ? "double" : "float";

  PrintContext ctx;
  ctx.graph = &step;
  ctx.wide = wide;
  ctx.soft = soft;
  ctx.input = {"sd_acc", "sd_elem"};
  Printed printed;
  if (!printGraph(ctx, printed))
    THROW_EXCEPTION(("MlxKernelRegion: the scan step does not print as a device kernel: " + printed.why).c_str());

  const Dialect dialect = gpuDialect();
  std::string source;
  source += "const int64_t sd_line = " + threadIndex(dialect) + ";\n";
  source += "if (sd_line >= dims[0]) return;\n";
  source += "const int64_t sd_n = dims[1];\n";
  source += scalar + " sd_acc = " + (soft ? wordLiteral(mlxsoft::doubleBits(identity)) : realLiteral(identity, wide)) +
            ";\n";
  source += "for (int64_t sd_k = 0; sd_k < sd_n; ++sd_k) {\n";
  source += std::string("  const int64_t sd_at = sd_line * sd_n + ") + (reverse ? "(sd_n - 1 - sd_k)" : "sd_k") + ";\n";
  source += "  const " + scalar + " sd_elem = x[sd_at];\n";
  for (const std::string& line : printed.lines) source += "  " + line + "\n";
  if (exclusive) {
    source += "  out[sd_at] = sd_acc;\n";
    source += "  sd_acc = " + printed.outputs[0] + ";\n";
  } else {
    source += "  sd_acc = " + printed.outputs[0] + ";\n";
    source += "  out[sd_at] = sd_acc;\n";
  }
  source += "}\n";

  const mx::array moved = mx::moveaxis(x, axis, last, stream);
  const mx::Shape movedShape = moved.shape();
  const mx::array flat = mx::reshape(moved, mx::Shape{static_cast<mx::ShapeElem>(lines), static_cast<mx::ShapeElem>(n)}, stream);
  const std::vector<mx::array> result =
      launch(dialect, "scan", source, {"x", "dims"}, {flat, int64Array({lines, n})}, {"out"},
             {mx::Shape{static_cast<mx::ShapeElem>(lines), static_cast<mx::ShapeElem>(n)}}, {x.dtype()}, lines, stream,
             soft);
  return mx::moveaxis(mx::reshape(result[0], movedShape, stream), last, axis, stream);
}

// ── affine scans ─────────────────────────────────────────────────────────────────────────────────────────────────────
//
// cumprod_bp's recurrence S[0] = b[0], S[k] = a[k] * S[k-1] + b[k], the multiply rounded before the add: the b
// component of the central kernelspec::scanProgramOfAffine() combine, whose inputs are INPUT(0) the accumulated a,
// INPUT(1) the accumulated b, INPUT(2) the element's a and INPUT(3) the element's b. S[k] depends on S[k-1] and the
// element alone, so a serial scan never reads INPUT(0); the program is checked for that, and a combine that does read it
// is no recurrence this region folds. The first position has no predecessor and is b[0] itself (the program's
// combineBWhere), so a -0.0 or an inf * 0 never reaches it.

void requireSerialAffineCombine(const ExprGraph& combine) {
  for (const ExprNode& node : combine.nodes())
    if (node.op == ExprOp::INPUT && node.index == 0)
      THROW_EXCEPTION("MlxKernelRegion: the affine combine reads the accumulated a, which a serial scan does not carry");
}

// UNROLL: one slice of a and of b, one multiply and one add per position (the central combine evaluated over MLX
// arrays, each node one IEEE operation, so no device fuses the multiply into the add), and one concatenate. The
// accumulated-a ordinal is bound to the previous accumulated b only so the graph walk holds a value for every ordinal:
// requireSerialAffineCombine proved nothing reads it.
mx::array affineScanUnrolled(const ExprGraph& combine, const mx::array& a, const mx::array& b, int axis,
                             const mx::Stream& stream) {
  const int64_t n = a.shape(axis);
  std::vector<mx::array> produced;
  produced.reserve(static_cast<size_t>(n));
  produced.push_back(elementAtOrdinal(b, axis, 0, stream));
  for (int64_t k = 1; k < n; ++k) {
    const mx::array previous = produced.back();
    produced.push_back(applyGraph(combine,
                                  std::vector<mx::array>{previous, previous, elementAtOrdinal(a, axis, k, stream),
                                                         elementAtOrdinal(b, axis, k, stream)},
                                  stream));
  }
  return n == 1 ? produced.front() : mx::concatenate(produced, axis, stream);
}

template <typename T>
void affineLines(const T* a, const T* b, T* out, size_t lines, size_t n) {
  for (size_t line = 0; line < lines; ++line) {
    const size_t base = line * n;
    T acc = b[base];
    out[base] = acc;
    for (size_t k = 1; k < n; ++k) {
      // The multiply is rounded to the element type before the add: the build forbids contraction (-ffp-contract=off,
      // CompilerOptimizations.cmake) and the two statements are separate, so no fused multiply-add can form.
      const T scaled = a[base + k] * acc;
      acc = scaled + b[base + k];
      out[base + k] = acc;
    }
  }
}

// MLX's CPU backend has no cumulative primitive for an affine recurrence (its cumsum and cumprod fold one monoid), so the
// serial fold is one primitive: it walks every line of the dense operands (the scan axis last) one element at a time.
class AffineScanPrimitive : public mx::Primitive {
 public:
  explicit AffineScanPrimitive(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "AffineScan"; }
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& input : inputs) encoder.set_input_array(input);
    mx::array& output = outputs[0];
    output.set_data(mx::allocator::malloc(output.nbytes()));
    encoder.set_output_array(output);
    encoder.dispatch([a = inputs[0], b = inputs[1], output]() mutable {
      const size_t n = static_cast<size_t>(output.shape(output.ndim() - 1));
      const size_t lines = n == 0 ? 0 : output.size() / n;
      if (output.dtype() == mx::float64)
        affineLines<double>(a.data<double>(), b.data<double>(), output.data<double>(), lines, n);
      else
        affineLines<float>(a.data<float>(), b.data<float>(), output.data<float>(), lines, n);
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    THROW_EXCEPTION("AffineScanPrimitive: the CPU primitive reached GPU execution");
  }
};

mx::array affineScanHost(const mx::array& a, const mx::array& b, int axis, const mx::Stream& stream) {
  const int last = static_cast<int>(a.ndim()) - 1;
  const mx::array movedA = mx::contiguous(mx::moveaxis(a, axis, last, stream), false, stream);
  const mx::array movedB = mx::contiguous(mx::moveaxis(b, axis, last, stream), false, stream);
  const mx::array scanned(movedA.shape(), a.dtype(), std::make_shared<AffineScanPrimitive>(stream),
                          std::vector<mx::array>{movedA, movedB});
  return mx::moveaxis(scanned, last, axis, stream);
}

// DEVICE_KERNEL: one thread per line runs the printed central combine over the line, the multiply and the add spelled
// with their round-to-nearest helpers so no contraction can reach them.
mx::array affineScanDevice(const ExprGraph& combine, const mx::array& a, const mx::array& b, int axis,
                           const mx::Stream& stream, bool soft) {
  const int last = static_cast<int>(a.ndim()) - 1;
  const int64_t n = a.shape(axis);
  const int64_t lines = static_cast<int64_t>(a.size()) / n;
  const bool wide = a.dtype() == mx::float64;
  const std::string scalar = soft ? "uint64_t" : wide ? "double" : "float";

  PrintContext ctx;
  ctx.graph = &combine;
  ctx.wide = wide;
  ctx.soft = soft;
  ctx.input = {"sd_acc", "sd_acc", "sd_a", "sd_b"};
  Printed printed;
  if (!printGraph(ctx, printed))
    THROW_EXCEPTION(("MlxKernelRegion: the affine combine does not print as a device kernel: " + printed.why).c_str());

  const Dialect dialect = gpuDialect();
  std::string source;
  source += "const int64_t sd_line = " + threadIndex(dialect) + ";\n";
  source += "if (sd_line >= dims[0]) return;\n";
  source += "const int64_t sd_n = dims[1];\n";
  source += "const int64_t sd_base = sd_line * sd_n;\n";
  source += scalar + " sd_acc = b[sd_base];\n";
  source += "out[sd_base] = sd_acc;\n";
  source += "for (int64_t sd_k = 1; sd_k < sd_n; ++sd_k) {\n";
  source += "  const " + scalar + " sd_a = a[sd_base + sd_k];\n";
  source += "  const " + scalar + " sd_b = b[sd_base + sd_k];\n";
  for (const std::string& line : printed.lines) source += "  " + line + "\n";
  source += "  sd_acc = " + printed.outputs[0] + ";\n";
  source += "  out[sd_base + sd_k] = sd_acc;\n";
  source += "}\n";

  const mx::array movedA = mx::moveaxis(a, axis, last, stream);
  const mx::array movedB = mx::moveaxis(b, axis, last, stream);
  const mx::Shape movedShape = movedA.shape();
  const mx::Shape flatShape{static_cast<mx::ShapeElem>(lines), static_cast<mx::ShapeElem>(n)};
  const std::vector<mx::array> result =
      launch(dialect, "affine", source, {"a", "b", "dims"},
             {mx::reshape(movedA, flatShape, stream), mx::reshape(movedB, flatShape, stream), int64Array({lines, n})},
             {"out"}, {flatShape}, {a.dtype()}, lines, stream, soft);
  return mx::moveaxis(mx::reshape(result[0], movedShape, stream), last, axis, stream);
}

// ── bounded loops ────────────────────────────────────────────────────────────────────────────────────────────────────

// The loop as the lane's own walk evaluates it, one copy of the body per round: an element that has stopped keeps its
// values (select on `active`), so every element's result is the one its own early exit gives.
std::vector<mx::array> loopUnrolled(const LoopRegion& region, const mx::Stream& stream) {
  std::vector<mx::array> carried = region.initial;
  mx::array active(true);
  for (int64_t round = 0; round < region.cap; ++round) {
    const std::vector<mx::array> next = region.step(carried);
    if (next.size() != carried.size() + 1)
      THROW_EXCEPTION("MlxKernelRegion: a loop body returns the carried values and a continue flag");
    for (size_t i = 0; i < carried.size(); ++i) carried[i] = mx::where(active, next[i], carried[i], stream);
    active = mx::logical_and(active, next.back(), stream);
  }
  return carried;
}

// A loop longer than kUnrollBound on MLX's CPU backend, in stages of kUnrollBound rounds. A stage is the unrolled form's
// rounds over the carried values the previous stage ended with; its end computes the carried values and every element's
// active flag through the lane's own realization (tensorizedRealize), which lets MLX drop the rounds that produced them,
// so the graph holds one stage whatever the cap. The host stops as soon as no element is active: no round after that
// point changes a value (a stopped element keeps its own), so what it returns is the full cap's result. The admission
// probe builds a graph it never evaluates (LoopRegion::evaluates false): its realization hands back placeholders, there
// is no flag to read, and one stage shows everything the stages after it would build over the same shapes, so it stops
// after the first.
// `stages` and `nodes` report what was built: the stages run and the most MLX nodes any one stage held.
std::vector<mx::array> loopStaged(const LoopRegion& region, const mx::Stream& stream, int64_t& stages, size_t& nodes) {
  if (!region.realize)
    THROW_EXCEPTION(
        "MlxKernelRegion: a bounded loop longer than the unroll bound runs in stages and needs the lane's realization");
  const bool measure = DSP_DIAG_ENABLED(JIT);
  std::vector<mx::array> carried = region.initial;
  mx::array active(true);
  int64_t round = 0;
  while (round < region.cap) {
    const int64_t count = std::min<int64_t>(kUnrollBound, region.cap - round);
    std::vector<mx::array> leaves = carried;
    if (measure) {
      leaves.push_back(active);
      for (const mx::array& input : region.inputs) leaves.push_back(input);
    }
    for (int64_t r = 0; r < count; ++r) {
      const std::vector<mx::array> next = region.step(carried);
      if (next.size() != carried.size() + 1)
        THROW_EXCEPTION("MlxKernelRegion: a loop body returns the carried values and a continue flag");
      for (size_t i = 0; i < carried.size(); ++i) carried[i] = mx::where(active, next[i], carried[i], stream);
      active = mx::logical_and(active, next.back(), stream);
    }
    round += count;
    ++stages;
    if (measure) {
      std::vector<mx::array> results = carried;
      results.push_back(active);
      nodes = std::max(nodes, countNodes(results, leaves));
    }
    if (round >= region.cap) break;
    carried.push_back(active);
    carried = region.realize(std::move(carried));
    active = carried.back();
    carried.pop_back();
    if (!region.evaluates) break;
    if (!mx::any(active, false, stream).item<bool>()) break;
  }
  return carried;
}

// The loop as one device kernel: a thread per element holds the carried values in registers, runs the printed body
// until its own continue flag is false (committing that round's values first) or the cap is reached, and writes them.
// False, with `why` naming the reason, when the loop is not one the printer realizes exactly.
bool loopKernel(const LoopRegion& region, const mx::Stream& stream, std::vector<mx::array>& result, std::string& why) {
  const bool integral = region.integral;
  if (integral ? region.scope != mx::int64 : !isReal(region.scope)) {
    why = loopScopeDecline();
    return false;
  }
  // A soft loop (a DOUBLE held as its uint64 pattern, a device with no f64) computes the body through the sd_f64_*
  // functions over the pattern words, in uint64_t registers, on the device like any other loop.
  const bool soft = !integral && region.soft;
  const bool wide = !integral && region.scope == mx::float64;
  const std::string scalar = integral ? "int64_t" : soft ? "uint64_t" : wide ? "double" : "float";
  const ExprGraph& body = *region.body;
  const size_t slots = region.initial.size();
  if (body.outputCount() != static_cast<int32_t>(slots) + 1)
    THROW_EXCEPTION("MlxKernelRegion: a loop body yields one next value per carried slot and a continue flag");

  // The carried values: numeric slots in the scope's type (a floating type, or int64 in an integer scope), truth
  // slots bool.
  std::vector<char> truthSlot(slots, 0);
  std::vector<mx::array> start;
  start.reserve(slots);
  for (size_t i = 0; i < slots; ++i) {
    const mx::array& value = region.initial[i];
    truthSlot[i] = body.loopCarriedIsBoolean(static_cast<int32_t>(i)) ? 1 : 0;
    if (truthSlot[i] != 0) {
      if (value.dtype() != mx::bool_) {
        why = "a truth slot that holds a number";
        return false;
      }
      start.push_back(value);
      continue;
    }
    if (soft) {
      // The slot is the soft binary64's pattern word, already the register's uint64_t; it never converts.
      if (value.dtype() != mx::uint64) {
        why = "a numeric slot that is not the soft binary64's pattern word";
        return false;
      }
      start.push_back(value);
      continue;
    }
    if (integral ? !mx::issubdtype(value.dtype(), mx::integer) : !isReal(value.dtype())) {
      why = integral ? "a numeric slot that is no integer" : "a numeric slot outside float32 and float64";
      return false;
    }
    if (!integral && value.dtype() == mx::float64 && !wide) {
      why = "a numeric slot wider than the loop's scope";
      return false;
    }
    start.push_back(value.dtype() == region.scope ? value : mx::astype(value, region.scope, stream));
  }

  // The tensors a body gathers from.
  std::vector<GatherSource> gathers;
  if (!collectGathers(body, gathers, why)) return false;
  std::vector<mx::array> sources;
  std::vector<std::vector<int64_t>> sourceExtents;
  sources.reserve(gathers.size());
  for (const GatherSource& gather : gathers) {
    if (gather.ordinal < 0 || static_cast<size_t>(gather.ordinal) >= region.inputs.size()) {
      why = "a gather from an input the lane does not hold";
      return false;
    }
    mx::array source = region.inputs[static_cast<size_t>(gather.ordinal)];
    if (static_cast<size_t>(source.ndim()) != gather.rank) {
      why = "a gather whose coordinate count is not its input's rank";
      return false;
    }
    std::vector<int64_t> extents;
    for (int d = 0; d < source.ndim(); ++d) extents.push_back(source.shape(d));
    extents.push_back(static_cast<int64_t>(source.size()));
    if (integral && !mx::issubdtype(source.dtype(), mx::integer) && source.dtype() != mx::bool_) {
      why = "a gather input that is no integer in an integer loop";
      return false;
    }
    if (source.dtype() == mx::float16 || source.dtype() == mx::bfloat16) source = mx::astype(source, mx::float32, stream);
    std::string typeName;
    if (!scalarName(source.dtype(), typeName)) {
      why = "a gather input of an element type the kernel does not declare";
      return false;
    }
    if (source.ndim() == 0) source = mx::reshape(source, mx::Shape{1}, stream);
    sources.push_back(source);
    sourceExtents.push_back(extents);
  }

  // The iteration space: the broadcast of the carried values, which for a body that reads a coordinate is the lane's
  // output extent itself.
  const bool coordinates = usesCoordinates(body);
  mx::Shape shape;
  if (coordinates)
    for (int64_t dim : region.extent) shape.push_back(static_cast<mx::ShapeElem>(dim));
  for (const mx::array& value : start) {
    if (!broadcastInto(shape, value.shape())) {
      why = "carried values that do not broadcast";
      return false;
    }
  }
  if (coordinates) {
    bool same = shape.size() == region.extent.size();
    for (size_t d = 0; same && d < shape.size(); ++d) same = static_cast<int64_t>(shape[d]) == region.extent[d];
    if (!same) {
      why = "a coordinate read over a space other than the output extent";
      return false;
    }
  }
  int64_t total = 1;
  for (size_t d = 0; d < shape.size(); ++d) total *= static_cast<int64_t>(shape[d]);

  std::vector<mx::Dtype> outputDtypes;
  std::vector<mx::Shape> outputShapes;
  std::vector<std::string> outputNames;
  for (size_t i = 0; i < slots; ++i) {
    outputDtypes.push_back(truthSlot[i] != 0 ? mx::bool_ : soft ? mx::uint64 : region.scope);
    outputShapes.push_back(shape);
    outputNames.push_back("out" + std::to_string(i));
  }
  if (total == 0) {
    result.clear();
    for (size_t i = 0; i < slots; ++i) result.push_back(mx::zeros(shape, outputDtypes[i], stream));
    return true;
  }
  if (total > std::numeric_limits<int32_t>::max()) {
    why = "more elements than one launch addresses";
    return false;
  }

  Printed printed;
  why = printLoopBody(body, slots, integral, wide, shape.size(), printed, soft);
  if (!why.empty()) return false;

  // Held in the kernel as a single value when a slot's start is one element, otherwise read at the thread's element.
  std::vector<char> single(slots, 0);
  std::vector<std::string> inputNames;
  std::vector<mx::array> inputs;
  for (size_t i = 0; i < slots; ++i) {
    single[i] = start[i].size() == 1 ? 1 : 0;
    inputNames.push_back("in" + std::to_string(i));
    inputs.push_back(single[i] != 0 ? mx::reshape(start[i], mx::Shape{1}, stream)
                                    : mx::reshape(mx::broadcast_to(start[i], shape, stream),
                                                  mx::Shape{static_cast<mx::ShapeElem>(total)}, stream));
  }
  for (size_t k = 0; k < gathers.size(); ++k) {
    inputNames.push_back("g" + std::to_string(gathers[k].ordinal));
    inputs.push_back(sources[k]);
    inputNames.push_back("gs" + std::to_string(gathers[k].ordinal));
    inputs.push_back(int64Array(sourceExtents[k]));
  }
  std::vector<int64_t> dimsValues{total, region.cap};
  for (size_t d = 0; d < shape.size(); ++d) dimsValues.push_back(static_cast<int64_t>(shape[d]));
  inputNames.push_back("dims");
  inputs.push_back(int64Array(dimsValues));

  const Dialect dialect = gpuDialect();
  const auto typeOf = [&](size_t i) { return truthSlot[i] != 0 ? std::string("bool") : scalar; };
  std::string source;
  source += "const int64_t sd_elem = " + threadIndex(dialect) + ";\n";
  source += "if (sd_elem >= dims[0]) return;\n";
  if (coordinates) {
    source += "int64_t sd_rest = sd_elem;\n";
    for (size_t r = shape.size(); r-- > 0;) {
      source += "const int64_t sd_i" + std::to_string(r) + " = sd_rest % dims[" + std::to_string(2 + r) + "];\n";
      source += "sd_rest /= dims[" + std::to_string(2 + r) + "];\n";
    }
  }
  for (size_t i = 0; i < slots; ++i)
    source += typeOf(i) + " sd_c" + std::to_string(i) + " = in" + std::to_string(i) + "[" +
              (single[i] != 0 ? "0" : "sd_elem") + "];\n";
  source += "for (int64_t sd_round = 0; sd_round < dims[1]; ++sd_round) {\n";
  for (const std::string& line : printed.lines) source += "  " + line + "\n";
  for (size_t i = 0; i < slots; ++i)
    source += "  const " + typeOf(i) + " sd_o" + std::to_string(i) + " = " + printed.outputs[i] + ";\n";
  source += "  const bool sd_more = " + printed.outputs[slots] + ";\n";
  for (size_t i = 0; i < slots; ++i) source += "  sd_c" + std::to_string(i) + " = sd_o" + std::to_string(i) + ";\n";
  source += "  if (!sd_more) break;\n";
  source += "}\n";
  for (size_t i = 0; i < slots; ++i)
    source += "out" + std::to_string(i) + "[sd_elem] = sd_c" + std::to_string(i) + ";\n";

  result = launch(dialect, "loop", source, inputNames, inputs, outputNames, outputShapes, outputDtypes, total, stream,
                  soft);
  return true;
}

// ── the fused multiply-add ───────────────────────────────────────────────────────────────────────────────────────────

// MLX's CPU backend: a * b + c with std::fma's single rounding. The operands arrive dense and of one shape.
class FusedMultiplyAddPrimitive : public mx::Primitive {
 public:
  explicit FusedMultiplyAddPrimitive(mx::Stream stream) : mx::Primitive(stream) {}
  const char* name() const override { return "FusedMultiplyAdd"; }
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    for (const auto& input : inputs) encoder.set_input_array(input);
    mx::array& output = outputs[0];
    output.set_data(mx::allocator::malloc(output.nbytes()));
    encoder.set_output_array(output);
    encoder.dispatch([a = inputs[0], b = inputs[1], c = inputs[2], output]() mutable {
      const size_t n = output.size();
      if (output.dtype() == mx::float64) {
        const double* x = a.data<double>();
        const double* y = b.data<double>();
        const double* z = c.data<double>();
        double* out = output.data<double>();
        for (size_t i = 0; i < n; ++i) out[i] = std::fma(x[i], y[i], z[i]);
      } else {
        const float* x = a.data<float>();
        const float* y = b.data<float>();
        const float* z = c.data<float>();
        float* out = output.data<float>();
        for (size_t i = 0; i < n; ++i) out[i] = std::fma(x[i], y[i], z[i]);
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    THROW_EXCEPTION("FusedMultiplyAddPrimitive: the CPU primitive reached GPU execution");
  }
};

}  // namespace

namespace {

// ── MOMENTS ──────────────────────────────────────────────────────────────────────────────────────────────────────────
//
// native's SummaryStatsReduce online Welford (kernelspec::ReduceMonoid::MOMENTS): the (n, mean, M2) state starts at
// SummaryStatsData::initialize()'s zeros and every element folds in through the three central step graphs
// (kernelspec::momentsPassGraphs: slot s reads INPUT(0..2) = the state before the element and INPUT(3) = the element,
// and yields slot s's next value), one element at a time in index order, rounding every operation to nearest. The state
// is a DOUBLE whatever the row's type (the REDUCE program binds its whole dispatch to the contract's accumulator type).

std::vector<ExprGraph> momentsStepGraphs() {
  std::vector<ExprGraph> steps;
  for (const kernelspec::kernel_templates::PassGraphs& slot : kernelspec::kernel_templates::momentsPassGraphs())
    steps.push_back(slot.step);
  return steps;
}

// One step graph over doubles, node by node: the arithmetic, comparisons, logic and selection the moments steps are written
// in, each one IEEE double operation in the order the graph states (the build forbids contraction, so no multiply-add is
// fused across two nodes). It is the host form of the printer's vocabulary; any other operation is no step this region folds.
double evalStepGraph(const ExprGraph& graph, const double* input, size_t inputs, std::vector<double>& number,
                     std::vector<char>& truth) {
  const std::vector<ExprNode>& nodes = graph.nodes();
  number.assign(nodes.size(), 0.0);
  truth.assign(nodes.size(), 0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    const auto at = [&](int32_t k) { return static_cast<size_t>(k); };
    switch (node.op) {
      case ExprOp::INPUT:
        if (node.index < 0 || static_cast<size_t>(node.index) >= inputs)
          THROW_EXCEPTION("MlxKernelRegion: a moments step reads an input the fold does not bind");
        number[i] = input[node.index];
        break;
      case ExprOp::CONST_F: number[i] = node.f; break;
      case ExprOp::ADD: number[i] = number[at(node.a)] + number[at(node.b)]; break;
      case ExprOp::SUB: number[i] = number[at(node.a)] - number[at(node.b)]; break;
      case ExprOp::MUL: number[i] = number[at(node.a)] * number[at(node.b)]; break;
      case ExprOp::DIV: number[i] = number[at(node.a)] / number[at(node.b)]; break;
      case ExprOp::NEG: number[i] = -number[at(node.a)]; break;
      case ExprOp::ABS: number[i] = std::fabs(number[at(node.a)]); break;
      case ExprOp::CMP_LT: truth[i] = number[at(node.a)] < number[at(node.b)]; break;
      case ExprOp::CMP_LE: truth[i] = number[at(node.a)] <= number[at(node.b)]; break;
      case ExprOp::CMP_GT: truth[i] = number[at(node.a)] > number[at(node.b)]; break;
      case ExprOp::CMP_GE: truth[i] = number[at(node.a)] >= number[at(node.b)]; break;
      case ExprOp::CMP_EQ: truth[i] = number[at(node.a)] == number[at(node.b)]; break;
      case ExprOp::CMP_NE: truth[i] = number[at(node.a)] != number[at(node.b)]; break;
      case ExprOp::AND: truth[i] = truth[at(node.a)] && truth[at(node.b)]; break;
      case ExprOp::OR: truth[i] = truth[at(node.a)] || truth[at(node.b)]; break;
      case ExprOp::NOT: truth[i] = !truth[at(node.a)]; break;
      case ExprOp::SELECT: {
        const size_t taken = truth[at(node.a)] ? at(node.b) : at(node.c);
        number[i] = number[taken];
        truth[i] = truth[taken];
        break;
      }
      default: THROW_EXCEPTION("MlxKernelRegion: a moments step uses an operation the host fold does not evaluate");
    }
  }
  return number.at(static_cast<size_t>(graph.rootIndex()));
}

// MLX's CPU backend: every slice's (n, mean, M2) folded serially on the host over the dense float64 rows (the fold axis
// last), the three step graphs interpreted per element. The three outputs are the state's three slots.
class MomentsFoldPrimitive : public mx::Primitive {
 public:
  MomentsFoldPrimitive(mx::Stream stream, std::vector<ExprGraph> steps)
      : mx::Primitive(stream), steps_(std::move(steps)) {}
  const char* name() const override { return "MomentsFold"; }
  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(inputs[0]);
    for (auto& output : outputs) {
      output.set_data(mx::allocator::malloc(output.nbytes()));
      encoder.set_output_array(output);
    }
    encoder.dispatch([steps = steps_, rows = inputs[0], outputs]() mutable {
      const size_t n = static_cast<size_t>(rows.shape(rows.ndim() - 1));
      const size_t slices = n == 0 ? 0 : rows.size() / n;
      const double* data = rows.data<double>();
      std::vector<double> number;
      std::vector<char> truth;
      for (size_t slice = 0; slice < slices; ++slice) {
        double state[3] = {0.0, 0.0, 0.0};
        for (size_t k = 0; k < n; ++k) {
          const double input[4] = {state[0], state[1], state[2], data[slice * n + k]};
          double next[3];
          for (size_t slot = 0; slot < 3; ++slot) next[slot] = evalStepGraph(steps[slot], input, 4, number, truth);
          state[0] = next[0];
          state[1] = next[1];
          state[2] = next[2];
        }
        for (size_t slot = 0; slot < 3; ++slot) outputs[slot].data<double>()[slice] = state[slot];
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    THROW_EXCEPTION("MomentsFoldPrimitive: the CPU primitive reached GPU execution");
  }

 private:
  std::vector<ExprGraph> steps_;
};

// DEVICE_KERNEL: one thread per slice holds the state in three registers and runs the three printed step graphs per
// element. `soft`: the state is the uint64 bit pattern of a binary64 and the printed graphs call the sd_f64_* functions.
std::vector<mx::array> momentsDevice(const mx::array& rows, bool soft, const mx::Stream& stream) {
  const size_t rank = static_cast<size_t>(rows.ndim());
  const int64_t n = rows.shape(static_cast<int>(rank) - 1);
  mx::Shape kept = rows.shape();
  kept[rank - 1] = 1;
  const int64_t slices = static_cast<int64_t>(rows.size()) / n;
  const std::string scalar = soft ? "uint64_t" : "double";

  const std::vector<ExprGraph> steps = momentsStepGraphs();
  std::vector<Printed> printed(steps.size());
  for (size_t slot = 0; slot < steps.size(); ++slot) {
    PrintContext ctx;
    ctx.graph = &steps[slot];
    ctx.wide = true;
    ctx.soft = soft;
    ctx.input = {"sd_s0", "sd_s1", "sd_s2", "sd_elem"};
    if (!printGraph(ctx, printed[slot]))
      THROW_EXCEPTION(("MlxKernelRegion: the moments step does not print as a device kernel: " + printed[slot].why).c_str());
  }

  const Dialect dialect = gpuDialect();
  const std::string zero = soft ? wordLiteral(0) : realLiteral(0.0, true);
  std::string source;
  source += "const int64_t sd_slice = " + threadIndex(dialect) + ";\n";
  source += "if (sd_slice >= dims[0]) return;\n";
  source += "const int64_t sd_n = dims[1];\n";
  source += scalar + " sd_s0 = " + zero + ";\n" + scalar + " sd_s1 = " + zero + ";\n" + scalar + " sd_s2 = " + zero + ";\n";
  source += "for (int64_t sd_k = 0; sd_k < sd_n; ++sd_k) {\n";
  source += "  const " + scalar + " sd_elem = x[sd_slice * sd_n + sd_k];\n";
  source += "  " + scalar + " sd_t0;\n  " + scalar + " sd_t1;\n  " + scalar + " sd_t2;\n";
  for (size_t slot = 0; slot < steps.size(); ++slot) {
    source += "  {\n";
    for (const std::string& line : printed[slot].lines) source += "    " + line + "\n";
    source += "    sd_t" + std::to_string(slot) + " = " + printed[slot].outputs[0] + ";\n  }\n";
  }
  source += "  sd_s0 = sd_t0;\n  sd_s1 = sd_t1;\n  sd_s2 = sd_t2;\n}\n";
  source += "out0[sd_slice] = sd_s0;\nout1[sd_slice] = sd_s1;\nout2[sd_slice] = sd_s2;\n";

  const mx::array flat = mx::reshape(rows, mx::Shape{static_cast<mx::ShapeElem>(slices), static_cast<mx::ShapeElem>(n)}, stream);
  const mx::Shape lane{static_cast<mx::ShapeElem>(slices)};
  std::vector<mx::array> result =
      launch(dialect, "moments", source, {"x", "dims"}, {flat, int64Array({slices, n})}, {"out0", "out1", "out2"},
             {lane, lane, lane}, {rows.dtype(), rows.dtype(), rows.dtype()}, slices, stream, soft);
  for (mx::array& slot : result) slot = mx::reshape(slot, kept, stream);
  return result;
}

}  // namespace

// ── the public regions ───────────────────────────────────────────────────────────────────────────────────────────────

bool streamIsHost(const mx::Stream& stream) { return stream.device.type == mx::Device::cpu; }

namespace {

// The one read of MLX's default device in the lane: a process-global the lane never changes (MlxGraphBackend.cpp states
// why it cannot be switched per slot). It is made on first use and kept, so the class, the ordinal and the stream
// below are always one device's, the device every stream the backend hands out and every table the lane builds is for.
const mx::Device& processDevice() {
  static const mx::Device device = mx::default_device();
  return device;
}

}  // namespace

bool processDeviceIsHost() { return processDevice().type == mx::Device::cpu; }

int processDeviceOrdinal() { return processDevice().index; }

// MLX keeps a default stream per thread, so it is resolved on every call.
mx::Stream processDefaultStream() { return mx::default_stream(processDevice()); }

Strategy serialStrategy(const mx::Stream& stream, int64_t extent) {
  if (extent <= kUnrollBound) return Strategy::UNROLL;
  return streamIsHost(stream) ? Strategy::HOST_SCAN : Strategy::DEVICE_KERNEL;
}

mx::array orderedFold(ReduceMonoid monoid, const mx::array& rows, bool seeded, const mx::Stream& stream, bool soft) {
  if (monoid != ReduceMonoid::SUM && monoid != ReduceMonoid::PROD)
    THROW_EXCEPTION("MlxKernelRegion: an ordered fold is defined for SUM and PROD");
  if (rows.ndim() < 1) THROW_EXCEPTION("MlxKernelRegion: an ordered fold needs a folded axis");
  const int last = static_cast<int>(rows.ndim()) - 1;
  const int64_t n = rows.shape(last);
  if (n < 1) THROW_EXCEPTION("MlxKernelRegion: an ordered fold needs at least one position");
  if (soft) {
    if (rows.dtype() != mx::uint64) THROW_EXCEPTION("MlxKernelRegion: a soft binary64 fold takes a uint64 pattern array");
    // A host-memory stream computes float64: the pattern array is the float64 it holds, folded by the host strategies and
    // read back, every step one IEEE operation exactly as the soft algorithm defines it.
    if (streamIsHost(stream))
      return mlxsoft::viewAsPattern(orderedFold(monoid, mlxsoft::viewAsDouble(rows, stream), seeded, stream), stream);
    const ExprGraph step = foldStepGraph(monoid);
    const mx::array folded =
        foldDevice(step, kernelspec::reduceMonoidIdentity(monoid), rows, seeded, stream, /*soft=*/true);
    if (DSP_DIAG_ENABLED(JIT)) reportRegion("fold", strategyName(Strategy::DEVICE_KERNEL), n, countNodes({folded}, {rows}), 1);
    return folded;
  }
  if (!isReal(rows.dtype())) {
    // Half precision widens to float32 before the lane computes, so no other floating type reaches a fold.
    if (mx::issubdtype(rows.dtype(), mx::floating))
      THROW_EXCEPTION("MlxKernelRegion: an ordered fold of a floating type runs in float32 or float64");
    const std::vector<int> axes{last};
    return monoid == ReduceMonoid::SUM ? mx::sum(rows, axes, true, stream) : mx::prod(rows, axes, true, stream);
  }
  const ExprGraph step = foldStepGraph(monoid);
  const double identity = kernelspec::reduceMonoidIdentity(monoid);
  const Strategy strategy = serialStrategy(stream, n);
  std::optional<mx::array> folded;
  switch (strategy) {
    case Strategy::UNROLL: folded = foldUnrolled(step, identity, rows, seeded, stream); break;
    case Strategy::HOST_SCAN: folded = foldHostScan(stepIsProduct(step), rows, seeded, stream); break;
    case Strategy::DEVICE_KERNEL: folded = foldDevice(step, identity, rows, seeded, stream, /*soft=*/false); break;
  }
  if (!folded.has_value()) THROW_EXCEPTION("MlxKernelRegion: unknown serial strategy");
  if (DSP_DIAG_ENABLED(JIT))
    reportRegion("fold", strategyName(strategy), n, countNodes({*folded}, {rows}), 1);
  return *folded;
}

std::vector<mx::array> orderedMoments(const mx::array& rows, bool soft, const mx::Stream& stream) {
  if (rows.ndim() < 1) THROW_EXCEPTION("MlxKernelRegion: a moments fold needs a folded axis");
  const int last = static_cast<int>(rows.ndim()) - 1;
  const int64_t n = rows.shape(last);
  if (n < 1) THROW_EXCEPTION("MlxKernelRegion: a moments fold needs at least one position");
  if (rows.dtype() != (soft ? mx::uint64 : mx::float64))
    THROW_EXCEPTION("MlxKernelRegion: a moments fold is a DOUBLE: float64 rows, or the uint64 pattern of a DOUBLE");
  mx::Shape kept = rows.shape();
  kept[static_cast<size_t>(last)] = 1;
  std::vector<mx::array> state;
  Strategy strategy = Strategy::HOST_SCAN;
  if (rows.size() == 0) {
    // No slice: three empty states of the kept shape.
    for (int slot = 0; slot < 3; ++slot) state.push_back(mx::zeros(kept, rows.dtype(), stream));
    strategy = Strategy::UNROLL;
  } else if (streamIsHost(stream)) {
    // The host form: a pattern array is the float64 it holds, folded serially by one primitive, and read back.
    const mx::array doubles = soft ? mlxsoft::viewAsDouble(rows, stream) : rows;
    const mx::array dense = mx::contiguous(doubles, false, stream);
    state = mx::array::make_arrays({kept, kept, kept}, {mx::float64, mx::float64, mx::float64},
                                   std::make_shared<MomentsFoldPrimitive>(stream, momentsStepGraphs()),
                                   std::vector<mx::array>{dense});
    if (soft)
      for (mx::array& slot : state) slot = mlxsoft::viewAsPattern(slot, stream);
  } else {
    strategy = Strategy::DEVICE_KERNEL;
    state = momentsDevice(rows, soft, stream);
  }
  if (DSP_DIAG_ENABLED(JIT)) reportRegion("moments", strategyName(strategy), n, countNodes(state, {rows}), 1);
  return state;
}

mx::array orderedScan(ScanMonoid monoid, const mx::array& x, int axis, bool reverse, bool exclusive,
                      const mx::Stream& stream, bool soft) {
  if (monoid != ScanMonoid::ADD && monoid != ScanMonoid::MUL)
    THROW_EXCEPTION("MlxKernelRegion: an ordered scan is defined for ADD and MUL");
  const int rank = static_cast<int>(x.ndim());
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) THROW_EXCEPTION("MlxKernelRegion: the scan axis is out of range");
  const int64_t n = x.shape(axis);
  if (x.size() == 0 || n == 0) return x;
  const bool product = monoid == ScanMonoid::MUL;
  if (soft) {
    if (x.dtype() != mx::uint64) THROW_EXCEPTION("MlxKernelRegion: a soft binary64 scan takes a uint64 pattern array");
    if (streamIsHost(stream))
      return mlxsoft::viewAsPattern(
          orderedScan(monoid, mlxsoft::viewAsDouble(x, stream), axis, reverse, exclusive, stream), stream);
    const kernelspec::ScanProgram program = kernelspec::scanProgramOfMonoid(monoid);
    if (!program.ok()) THROW_EXCEPTION(("MlxKernelRegion: " + program.error).c_str());
    const mx::array scanned = scanDevice(program.combine, kernelspec::scanMonoidIdentity(monoid), x, axis, reverse,
                                         exclusive, stream, /*soft=*/true);
    if (DSP_DIAG_ENABLED(JIT)) reportRegion("scan", strategyName(Strategy::DEVICE_KERNEL), n, countNodes({scanned}, {x}), 1);
    return scanned;
  }
  if (!isReal(x.dtype())) {
    if (mx::issubdtype(x.dtype(), mx::floating))
      THROW_EXCEPTION("MlxKernelRegion: an ordered scan of a floating type runs in float32 or float64");
    return product ? mx::cumprod(x, axis, reverse, !exclusive, x.dtype(), stream)
                   : mx::cumsum(x, axis, reverse, !exclusive, x.dtype(), stream);
  }
  const kernelspec::ScanProgram program = kernelspec::scanProgramOfMonoid(monoid);
  if (!program.ok()) THROW_EXCEPTION(("MlxKernelRegion: " + program.error).c_str());
  const double identity = kernelspec::scanMonoidIdentity(monoid);
  const Strategy strategy = serialStrategy(stream, n);
  std::optional<mx::array> scanned;
  switch (strategy) {
    case Strategy::UNROLL: scanned = scanUnrolled(program.combine, identity, x, axis, reverse, exclusive, stream); break;
    case Strategy::HOST_SCAN:
      scanned = scanHost(stepIsProduct(program.combine), x, axis, reverse, exclusive, stream);
      break;
    case Strategy::DEVICE_KERNEL:
      scanned = scanDevice(program.combine, identity, x, axis, reverse, exclusive, stream, /*soft=*/false);
      break;
  }
  if (!scanned.has_value()) THROW_EXCEPTION("MlxKernelRegion: unknown serial strategy");
  if (DSP_DIAG_ENABLED(JIT))
    reportRegion("scan", strategyName(strategy), n, countNodes({*scanned}, {x}), 1);
  return *scanned;
}

mx::array orderedAffineScan(const mx::array& a, const mx::array& b, int axis, const mx::Stream& stream, bool soft) {
  if (soft) {
    if (a.dtype() != mx::uint64 || b.dtype() != mx::uint64)
      THROW_EXCEPTION("MlxKernelRegion: a soft binary64 affine scan takes two uint64 pattern arrays");
    if (streamIsHost(stream))
      return mlxsoft::viewAsPattern(
          orderedAffineScan(mlxsoft::viewAsDouble(a, stream), mlxsoft::viewAsDouble(b, stream), axis, stream), stream);
    const std::vector<mx::array> shaped = mx::broadcast_arrays({a, b}, stream);
    const int rank = static_cast<int>(shaped[0].ndim());
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) THROW_EXCEPTION("MlxKernelRegion: the scan axis is out of range");
    const int64_t n = shaped[0].shape(axis);
    if (shaped[0].size() == 0 || n == 0) return shaped[1];
    const kernelspec::ScanProgram program = kernelspec::scanProgramOfAffine();
    if (!program.ok()) THROW_EXCEPTION(("MlxKernelRegion: " + program.error).c_str());
    requireSerialAffineCombine(program.combineB);
    const mx::array scanned = affineScanDevice(program.combineB, shaped[0], shaped[1], axis, stream, /*soft=*/true);
    if (DSP_DIAG_ENABLED(JIT))
      reportRegion("affine_scan", strategyName(Strategy::DEVICE_KERNEL), n, countNodes({scanned}, {a, b}), 1);
    return scanned;
  }
  if (!isReal(a.dtype()) || b.dtype() != a.dtype())
    THROW_EXCEPTION("MlxKernelRegion: an affine scan takes two operands of one float32 or float64 dtype");
  const std::vector<mx::array> shaped = mx::broadcast_arrays({a, b}, stream);
  const int rank = static_cast<int>(shaped[0].ndim());
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) THROW_EXCEPTION("MlxKernelRegion: the scan axis is out of range");
  const int64_t n = shaped[0].shape(axis);
  if (shaped[0].size() == 0 || n == 0) return shaped[1];
  const kernelspec::ScanProgram program = kernelspec::scanProgramOfAffine();
  if (!program.ok()) THROW_EXCEPTION(("MlxKernelRegion: " + program.error).c_str());
  requireSerialAffineCombine(program.combineB);
  const Strategy strategy = serialStrategy(stream, n);
  std::optional<mx::array> scanned;
  switch (strategy) {
    case Strategy::UNROLL: scanned = affineScanUnrolled(program.combineB, shaped[0], shaped[1], axis, stream); break;
    case Strategy::HOST_SCAN: scanned = affineScanHost(shaped[0], shaped[1], axis, stream); break;
    case Strategy::DEVICE_KERNEL:
      scanned = affineScanDevice(program.combineB, shaped[0], shaped[1], axis, stream, /*soft=*/false);
      break;
  }
  if (!scanned.has_value()) THROW_EXCEPTION("MlxKernelRegion: unknown serial strategy");
  if (DSP_DIAG_ENABLED(JIT))
    reportRegion("affine_scan", strategyName(strategy), n, countNodes({*scanned}, {a, b}), 1);
  return *scanned;
}

std::vector<mx::array> boundedLoop(const LoopRegion& region, const mx::Stream& stream) {
  if (region.body == nullptr || !region.step || region.cap < 0)
    THROW_EXCEPTION("MlxKernelRegion: a bounded loop needs its cap, its body and its step");
  const bool measure = DSP_DIAG_ENABLED(JIT);
  const auto leaves = [&]() {
    std::vector<mx::array> held = region.initial;
    for (const mx::array& input : region.inputs) held.push_back(input);
    return held;
  };
  std::vector<mx::array> result;
  if (region.cap <= kUnrollBound) {
    result = loopUnrolled(region, stream);
    if (measure) reportRegion("bounded_loop", "UNROLL", region.cap, countNodes(result, leaves()), 1);
    return result;
  }
  if (streamIsHost(stream)) {
    int64_t stages = 0;
    size_t nodes = 0;
    result = loopStaged(region, stream, stages, nodes);
    reportRegion("bounded_loop", "HOST_STAGED", region.cap, nodes, stages);
    return result;
  }
  std::string why;
  if (!loopKernel(region, stream, result, why))
    why = why.empty() ? std::string("the loop is not one the printer realizes") : why;
  if (!why.empty())
    THROW_EXCEPTION(("MlxKernelRegion: a bounded loop of " + std::to_string(region.cap) +
                     " iterations has no device kernel (" + why + ") and is too long to unroll")
                        .c_str());
  if (measure) reportRegion("bounded_loop", "DEVICE_KERNEL", region.cap, countNodes(result, leaves()), 1);
  return result;
}

std::string loopRegionDecline(const ExprGraph& body, int64_t cap, const mx::Dtype& scope, bool integral, bool host,
                              bool soft) {
  if (host || cap <= kUnrollBound) return std::string();
  if (integral ? scope != mx::int64 : !isReal(scope)) return loopScopeDecline();
  Printed printed;
  const size_t slots = body.outputCount() > 0 ? static_cast<size_t>(body.outputCount()) - 1 : 0;
  return printLoopBody(body, slots, integral, !integral && scope == mx::float64, std::numeric_limits<size_t>::max(),
                       printed, soft);
}

mx::array fusedMultiplyAdd(const mx::array& a, const mx::array& b, const mx::array& c, const mx::Stream& stream) {
  if (!isReal(a.dtype()) || b.dtype() != a.dtype() || c.dtype() != a.dtype())
    THROW_EXCEPTION("MlxKernelRegion: a fused multiply-add takes three operands of one floating dtype");
  const std::vector<mx::array> shaped = mx::broadcast_arrays({a, b, c}, stream);
  const mx::Shape shape = shaped[0].shape();
  if (streamIsHost(stream)) {
    std::vector<mx::array> dense;
    for (const mx::array& operand : shaped) dense.push_back(mx::contiguous(operand, false, stream));
    return mx::array(shape, a.dtype(), std::make_shared<FusedMultiplyAddPrimitive>(stream), dense);
  }
  const int64_t total = static_cast<int64_t>(shaped[0].size());
  if (total == 0) return mx::zeros(shape, a.dtype(), stream);
  const Dialect dialect = gpuDialect();
  std::string source;
  source += "const int64_t sd_i = " + threadIndex(dialect) + ";\n";
  source += "if (sd_i >= dims[0]) return;\n";
  source += "out[sd_i] = sd_fma(a[sd_i], b[sd_i], c[sd_i]);\n";
  const mx::Shape flat{static_cast<mx::ShapeElem>(total)};
  const std::vector<mx::array> result =
      launch(dialect, "fma", source, {"a", "b", "c", "dims"},
             {mx::reshape(shaped[0], flat, stream), mx::reshape(shaped[1], flat, stream),
              mx::reshape(shaped[2], flat, stream), int64Array({total})},
             {"out"}, {flat}, {a.dtype()}, total, stream);
  return mx::reshape(result[0], shape, stream);
}

mx::array exactFmod(const mx::array& a, const mx::array& b, const mx::Stream& stream) {
  if (!isReal(a.dtype()) || b.dtype() != a.dtype())
    THROW_EXCEPTION("MlxKernelRegion: exactFmod takes two operands of one floating dtype");
  const std::vector<mx::array> shaped = mx::broadcast_arrays({a, b}, stream);
  const mx::Shape shape = shaped[0].shape();
  const int64_t total = static_cast<int64_t>(shaped[0].size());
  if (total == 0) return mx::zeros(shape, a.dtype(), stream);
  const Dialect dialect = gpuDialect();
  std::string source;
  source += "const int64_t sd_i = " + threadIndex(dialect) + ";\n";
  source += "if (sd_i >= dims[0]) return;\n";
  if (dialect == Dialect::METAL) {
    if (a.dtype() != mx::float32)
      THROW_EXCEPTION("MlxKernelRegion: Metal exactFmod supports float32 only");
    source += R"(uint hx = as_type<uint>(a[sd_i]);
uint hy = as_type<uint>(b[sd_i]);
const uint sx = hx & 0x80000000u;
hx &= 0x7FFFFFFFu;
hy &= 0x7FFFFFFFu;
if (hy == 0u || hx >= 0x7F800000u || hy > 0x7F800000u) {
  out[sd_i] = as_type<float>(0x7FC00000u);
  return;
}
if (hx < hy) {
  out[sd_i] = a[sd_i];
  return;
}
if (hx == hy) {
  out[sd_i] = as_type<float>(sx);
  return;
}
int ix, iy;
uint mx_sig, my_sig;
if (hx < 0x00800000u) {
  const int shift = static_cast<int>(metal::clz(hx)) - 8;
  ix = -126 - shift;
  mx_sig = hx << shift;
} else {
  ix = static_cast<int>(hx >> 23) - 127;
  mx_sig = (hx & 0x007FFFFFu) | 0x00800000u;
}
if (hy < 0x00800000u) {
  const int shift = static_cast<int>(metal::clz(hy)) - 8;
  iy = -126 - shift;
  my_sig = hy << shift;
} else {
  iy = static_cast<int>(hy >> 23) - 127;
  my_sig = (hy & 0x007FFFFFu) | 0x00800000u;
}
for (int n = ix - iy; n > 0; --n) {
  if (mx_sig >= my_sig) mx_sig -= my_sig;
  mx_sig <<= 1;
}
if (mx_sig >= my_sig) mx_sig -= my_sig;
if (mx_sig == 0u) {
  out[sd_i] = as_type<float>(sx);
  return;
}
while (mx_sig < 0x00800000u) {
  mx_sig <<= 1;
  --iy;
}
uint res;
if (iy >= -126) {
  res = (static_cast<uint>(iy + 127) << 23) | (mx_sig & 0x007FFFFFu);
} else {
  res = mx_sig >> (-126 - iy);
}
out[sd_i] = as_type<float>(res | sx);
)";
  } else {
    source += a.dtype() == mx::float64 ? "out[sd_i] = ::fmod(a[sd_i], b[sd_i]);\n"
                                       : "out[sd_i] = ::fmodf(a[sd_i], b[sd_i]);\n";
  }
  const mx::Shape flat{static_cast<mx::ShapeElem>(total)};
  const std::vector<mx::array> result =
      launch(dialect, "fmod", source, {"a", "b", "dims"},
             {mx::reshape(shaped[0], flat, stream), mx::reshape(shaped[1], flat, stream), int64Array({total})},
             {"out"}, {flat}, {a.dtype()}, total, stream);
  return mx::reshape(result[0], shape, stream);
}

}  // namespace mlxregion
}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
