/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_WINDOWPROGRAM_H
#define LIBND4J_KERNELSPEC_WINDOWPROGRAM_H

#include <graph/kernelspec/KernelLaneTables.h>
#include <limits>

namespace sd {
namespace kernelspec {

// Scalar device-program primitives. A lane implements arithmetic ExprOps,
// conversions, an ordered LOOP and masked TAKE. It does not choose addresses,
// precision, loop bounds, association, or stages. Values may be scalar (SIMT)
// or vectors (Triton); LOOP's round is uniform and TAKE's mask is per value.
namespace window_program {
inline LongType elements(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}
template <typename Lane> class Ops {
 public:
  using V = typename Lane::Value;
  Lane& lane;
  explicit Ops(Lane& value) : lane(value) {}
  V integer(LongType n) { return lane.integer(n); }
  V number(double n, DataType type) { return lane.constant(n, type); }
  V cast(V value, DataType type) { return lane.convert(value, type); }
  V unary(ExprOp op, V x) {
    ExprGraph g;
    g.setRoot(g.unary(op, g.input(0)));
    return lane.expression(g, {x});
  }
  V binary(ExprOp op, V x, V y) {
    ExprGraph g;
    g.setRoot(g.binary(op, g.input(0), g.input(1)));
    return lane.expression(g, {x, y});
  }
  V choose(V condition, V yes, V no) { return lane.select(condition, yes, no); }
  V add(V x, V y) { return binary(ExprOp::ADD, x, y); }
  V sub(V x, V y) { return binary(ExprOp::SUB, x, y); }
  V mul(V x, V y) { return binary(ExprOp::MUL, x, y); }
  V div(V x, V y) { return binary(ExprOp::DIV, x, y); }
  V rem(V x, V y) { return binary(ExprOp::FMOD, x, y); }
  V eq(V x, V y) { return binary(ExprOp::CMP_EQ, x, y); }
  V lt(V x, V y) { return binary(ExprOp::CMP_LT, x, y); }
  V gt(V x, V y) { return binary(ExprOp::CMP_GT, x, y); }
  V both(V x, V y) { return binary(ExprOp::AND, x, y); }
  V either(V x, V y) { return binary(ExprOp::OR, x, y); }
  V min(V x, V y) { return choose(lt(x, y), x, y); }
  V max(V x, V y) { return choose(gt(x, y), x, y); }
  V inRange(V x, LongType extent) {
    return both(binary(ExprOp::CMP_GE, x, integer(0)), lt(x, integer(extent)));
  }
  std::vector<V> coordinates(V item, const std::vector<LongType>& shape) {
    std::vector<V> result(shape.size());
    for (size_t d = shape.size(); d-- > 0;) {
      result[d] = rem(item, integer(shape[d]));
      item = div(item, integer(shape[d]));
    }
    return result;
  }
  V linear(const std::vector<V>& coordinates, const std::vector<LongType>& shape) {
    V item = integer(0);
    for (size_t d = 0; d < shape.size(); ++d)
      item = add(mul(item, integer(shape[d])), coordinates[d]);
    return item;
  }
};

// The native max-pool seed moved to kernelspec::hasNativeMaxSeed /
// kernelspec::nativeMaxSeed (ReduceContract.h), next to reduceMonoidIdentity
// -- the same value, now shared with TokenPrograms.h's token-row max and
// AttentionBpTemplates.h's masked-score sentinel instead of each deriving
// it separately (ADR-0141 "the native max seed -max<T> is derived 3 ways").
}  // namespace window_program
}  // namespace kernelspec
}  // namespace sd
#endif
