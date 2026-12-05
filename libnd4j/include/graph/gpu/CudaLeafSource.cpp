/* ******************************************************************************
 * Copyright (c) 2026
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include <graph/gpu/CudaLeafSource.h>
#include <math/LogarithmCompositions.h>

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <type_traits>

namespace sd {
namespace graph {

namespace {

using math::kernel::LogarithmBase;

// A Lane (math/LogarithmCompositions.h) whose primitives print CUDA C instead of evaluating: each call appends one
// `const <word> wN = <expr>;` statement to the body and returns wN. A Value is the name of a word of the compute
// width, read as a float through __uint_as_float / __longlong_as_double exactly where ScalarCompositionLane reads
// its word as a float, so the printed sequence is ScalarCompositionLane's operation for operation. Constants are
// rounded on the host exactly as ScalarCompositionLane::c rounds them (static_cast to the compute width, nearest-even)
// and printed as their bit patterns, so no decimal parse can move them.
template <int Width>
class CudaSourceCompositionLane {
 public:
  static_assert(Width == 32 || Width == 64, "IEEE compute width");
  using Word = std::conditional_t<Width == 64, uint64_t, uint32_t>;
  using SignedWord = std::conditional_t<Width == 64, int64_t, int32_t>;
  using Float = std::conditional_t<Width == 64, double, float>;
  struct Value {
    std::string name;
  };

  explicit CudaSourceCompositionLane(std::ostringstream& body) : body_(body) {}

  // The function argument `x` (a Float) as a word.
  Value argument(const char* parameter) { return emit(asWord(parameter)); }
  // The final word as the function's Float result.
  std::string result(const Value& v) const { return asFloat(v.name); }

  Value c(double value) { return literal(bitsOf(static_cast<Float>(value))); }
  Value cu(unsigned long long word) { return literal(static_cast<Word>(word)); }
  Value ci(long long value) { return literal(static_cast<Word>(static_cast<SignedWord>(value))); }

  Value bits(const Value& x) { return x; }
  Value fromBits(const Value& x) { return x; }

  Value iand(const Value& a, const Value& b) { return emit(a.name + " & " + b.name); }
  Value ior(const Value& a, const Value& b) { return emit(a.name + " | " + b.name); }
  Value iadd(const Value& a, const Value& b) { return emit(a.name + " + " + b.name); }
  Value isub(const Value& a, const Value& b) { return emit(a.name + " - " + b.name); }
  Value ishl(const Value& a, const Value& count) { return emit(a.name + " << " + count.name); }
  Value ishru(const Value& a, const Value& count) { return emit(a.name + " >> " + count.name); }
  Value ishr(const Value& a, const Value& count) {
    return emit("(" + std::string(wordType()) + ")((" + signedType() + ")" + a.name + " >> " + count.name + ")");
  }
  Value iult(const Value& a, const Value& b) { return truth(a.name + " < " + b.name); }
  Value islt(const Value& a, const Value& b) {
    return truth("(" + std::string(signedType()) + ")" + a.name + " < (" + signedType() + ")" + b.name);
  }
  Value ieq(const Value& a, const Value& b) { return truth(a.name + " == " + b.name); }

  Value both(const Value& a, const Value& b) { return truth(a.name + " != 0 && " + b.name + " != 0"); }
  Value either(const Value& a, const Value& b) { return truth(a.name + " != 0 || " + b.name + " != 0"); }
  Value select(const Value& condition, const Value& ifTrue, const Value& ifFalse) {
    return emit(condition.name + " != 0 ? " + ifTrue.name + " : " + ifFalse.name);
  }

  Value add(const Value& a, const Value& b) { return binaryFloat(Width == 64 ? "__dadd_rn" : "__fadd_rn", a, b); }
  Value sub(const Value& a, const Value& b) { return binaryFloat(Width == 64 ? "__dsub_rn" : "__fsub_rn", a, b); }
  Value mul(const Value& a, const Value& b) { return binaryFloat(Width == 64 ? "__dmul_rn" : "__fmul_rn", a, b); }
  Value div(const Value& a, const Value& b) { return binaryFloat(Width == 64 ? "__ddiv_rn" : "__fdiv_rn", a, b); }
  Value neg(const Value& a) { return emit(asWord("-" + asFloat(a.name))); }

  // Integer to float, nearest-even (CUDA C's int -> float conversion is cvt.rn), as ScalarCompositionLane converts.
  Value toFloat(const Value& a) {
    return emit(asWord("(" + std::string(floatType()) + ")(" + signedType() + ")" + a.name));
  }
  Value toUnsignedFloat(const Value& a) { return emit(asWord("(" + std::string(floatType()) + ")" + a.name)); }

 private:
  static constexpr const char* wordType() { return Width == 64 ? "unsigned long long" : "unsigned int"; }
  static constexpr const char* signedType() { return Width == 64 ? "long long" : "int"; }
  static constexpr const char* floatType() { return Width == 64 ? "double" : "float"; }

  static Word bitsOf(Float value) {
    if constexpr (Width == 64) return math::kernel::bitsOfDouble(value);
    else return math::kernel::bitsOfFloat(value);
  }
  static std::string asFloat(const std::string& word) {
    return Width == 64 ? "__longlong_as_double((long long)" + word + ")" : "__uint_as_float(" + word + ")";
  }
  static std::string asWord(const std::string& value) {
    return Width == 64 ? "(unsigned long long)__double_as_longlong(" + value + ")" : "__float_as_uint(" + value + ")";
  }

  Value literal(Word word) {
    char text[32];
    if constexpr (Width == 64)
      std::snprintf(text, sizeof(text), "0x%016llXULL", static_cast<unsigned long long>(word));
    else
      std::snprintf(text, sizeof(text), "0x%08XU", static_cast<unsigned>(word));
    return emit(text);
  }
  Value truth(const std::string& predicate) {
    return emit("(" + predicate + ") ? " + (Width == 64 ? std::string("1ULL : 0ULL") : std::string("1U : 0U")));
  }
  Value binaryFloat(const char* intrinsic, const Value& a, const Value& b) {
    return emit(asWord(std::string(intrinsic) + "(" + asFloat(a.name) + ", " + asFloat(b.name) + ")"));
  }
  Value emit(const std::string& expression) {
    Value v{"w" + std::to_string(next_++)};
    body_ << "  const " << wordType() << " " << v.name << " = " << expression << ";\n";
    return v;
  }

  std::ostringstream& body_;
  int next_ = 0;
};

template <int Width>
std::string leafDefinition(const char* name, LogarithmBase base) {
  std::ostringstream body;
  CudaSourceCompositionLane<Width> m(body);
  using Value = typename CudaSourceCompositionLane<Width>::Value;
  const Value x = m.argument("x");
  const Value r = math::kernel::composeLogarithmInBase<Width>(m, x, base);
  const char* type = Width == 64 ? "double" : "float";
  std::ostringstream definition;
  definition << "__device__ __forceinline__ " << type << " " << name << "(" << type << " x) {\n"
             << body.str() << "  return " << m.result(r) << ";\n}\n";
  return definition.str();
}

std::string expF32LeafDefinition(const char* name) {
  std::ostringstream body;
  CudaSourceCompositionLane<32> m(body);
  using Value = typename CudaSourceCompositionLane<32>::Value;
  const Value x = m.argument("x");
  const Value r = math::kernel::composeExpF32(m, x);
  std::ostringstream definition;
  definition << "__device__ __forceinline__ float " << name << "(float x) {\n"
             << body.str() << "  return " << m.result(r) << ";\n}\n";
  return definition.str();
}

std::string tanhF32LeafDefinition(const char* name) {
  std::ostringstream body;
  CudaSourceCompositionLane<32> m(body);
  using Value = typename CudaSourceCompositionLane<32>::Value;
  const Value x = m.argument("x");
  const Value r = math::kernel::composeTanhF32(m, x);
  std::ostringstream definition;
  definition << "__device__ __forceinline__ float " << name << "(float x) {\n"
             << body.str() << "  return " << m.result(r) << ";\n}\n";
  return definition.str();
}

}  // namespace

const std::string& cudaLogarithmLeafDefinitions() {
  static const std::string text = leafDefinition<32>("sd_log10f", LogarithmBase::TEN) +
                                  leafDefinition<64>("sd_log10", LogarithmBase::TEN) +
                                  leafDefinition<32>("sd_log2f", LogarithmBase::TWO) +
                                  leafDefinition<64>("sd_log2", LogarithmBase::TWO) +
                                  expF32LeafDefinition("sd_expf") +
                                  tanhF32LeafDefinition("sd_tanhf");
  return text;
}

}  // namespace graph
}  // namespace sd
