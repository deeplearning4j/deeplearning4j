/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch SH: shape-value ops (ShapeConstantStageHooks). See KernelSpecBatchRows.h.
//
// Body-less CONSTANT_GENERATION identity rows: the op's name, arity, category trait (each descriptor states
// OP_TRAIT_CONSTANT_GENERATION) and sample call. Each op's result is a function of its inputs' shapes (and, for
// set_shape, input 1's values): no expression body states it, so every lane declines it and native runs it.
// Admission is the descriptors' (ADR-0203 section 8); .dtypes() is the sweep set.

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

KernelSpecBuilder shapeValueRow(const char* name, int inputs) {
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::CONSTANT_GENERATION)
      .traits(kernelCategoryTrait(KernelCategory::CONSTANT_GENERATION))
      .dtypes(KDT_COMMON_TYPES)
      .inputs(inputs);
  return builder;
}

}  // namespace

bool registerSHRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_shapes_of)
  // shapes_of (shape/shapes.cpp, CUSTOM_OP_IMPL(shapes_of, -1, -1)): output e is input e's shape as an INT64 vector.
  // ANY input. Sample: one [2, 3] input.
  require(shapeValueRow("shapes_of", 1)
              .sampleInputShapes({{2, 3}})
              .notes("shapes_of: output e = shape of input e, INT64 [rank]")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_set_shape)
  // set_shape (shape/shape.cpp, CUSTOM_OP_IMPL(set_shape, 2, 1, true)): x re-viewed under the dims input 1 holds (an
  // INT64 vector of values), x's type and order. Sample: x [2, 3] under {3, 2}.
  require(shapeValueRow("set_shape", 2)
              .sampleInputShapes({{2, 3}, {2}})
              .literalIntInput(1, {3, 2}, DataType::INT64, {2})
              .notes("set_shape: x's elements under the dims input 1 holds (its values), x's type and order")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_meshgrid)
  // meshgrid (broadcastable/meshgrid.cpp, CUSTOM_OP_IMPL(meshgrid, -1, -1)): N vectors -> N grids of their lengths'
  // product shape, each input broadcast along every other axis (iArg 0 swaps the first two, 'xy' indexing). ANY input,
  // same mode. Sample: lengths 3 and 4.
  require(shapeValueRow("meshgrid", 2)
              .sampleInputShapes({{3}, {4}})
              .notes("meshgrid: output i = input i broadcast over the grid of every input's length")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_create_view)
  // create_view (tensor/create_view.cpp, OP_TRAIT_VIEW_PRODUCING): a strided view of input 0 whose layout every
  // further input states as an NDIndex spec VALUE vector (setShapeValueInputs({1..32}); resolveCreateViewLayout).
  // SHAPE_MANIPULATION names no trait. Body-less: no layout expansion reads NDIndex specs (LayoutSliceArgs is
  // BEGIN_SIZE or MASKED_BEGIN_END_STRIDE, from iArgs), so every lane declines it and native runs it. Sample: x [3, 4]
  // under one INTERVAL spec {INTERVAL_TYPE=1, 2 indices, stride header 1, start 1, end 3, stride 1, exclusive} --
  // rows [1, 3), the trailing axis padded with ALL -- a [2, 4] view at offset 4.
  require(KernelSpecBuilder("create_view")
              .category(KernelCategory::SHAPE_MANIPULATION)
              .traits(kernelCategoryTrait(KernelCategory::SHAPE_MANIPULATION))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .sampleInputShapes({{3, 4}, {7}})
              .literalIntInput(1, {1, 2, 1, 1, 3, 1, 0}, DataType::INT64, {7})
              .notes("create_view: a strided view of x under the NDIndex specs its further inputs hold (their values)")
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_broadcastgradientargs)
  // broadcastgradientargs (grad/broadcast_gradient_args.cpp, CUSTOM_OP_IMPL(broadcastgradientargs, 2, 2)): TF's
  // BroadcastGradientArgs. Inputs s0, s1 are shape vectors (ANY type; a floating extent must be integral), read on the
  // host by both the shape function and the op (setShapeValueInputs({0, 1})); outputs r0, r1 are the ascending axes of
  // the trailing-aligned broadcast shape where that operand's extent is 1, in the integer join of the inputs' types
  // (INT64 when either is not integral). Both literals sweep at the probe type. Sample: s0 {2, 1, 4} against s1 {3, 1}
  // (aligned {1, 3, 1}) -> r0 {1}, r1 {0, 2}.
  require(shapeValueRow("broadcastgradientargs", 2)
              .sampleInputShapes({{3}, {2}})
              .literalIntInput(0, {2, 1, 4}, DataType::INT64, {3}, /*atProbeDType*/ true)
              .literalIntInput(1, {3, 1}, DataType::INT64, {2}, /*atProbeDType*/ true)
              .notes("broadcastgradientargs: r0 / r1 = the broadcast axes where s0 / s1 has extent 1 (their values)")
              .registerSpec(&rowErr));
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
