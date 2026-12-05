/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_UPDATERSCATTERROWS_H
#define LIBND4J_KERNELSPEC_UPDATERSCATTERROWS_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OptimizerUpdaterContract.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

namespace sd { namespace kernelspec {
// Called once by registerBuiltinKernelSpecs, alongside the op-table rows. The
// shared transition contract, not a GPU catalog, owns every updater's arity,
// coefficient ordering, formula and role-matched in-place state semantics.
inline void registerUpdaterScatterKernelSpecs() {
  auto insert = [](const KernelSpec& row) {
    std::string error;
    if (!KernelSpecRegistry::getInstance().add(row, &error)) THROW_EXCEPTION(error.c_str());
  };
  auto updater = [&](const char* name, OptimizerUpdaterKind kind) {
    const auto contract = describeOptimizerUpdater(kind);
    KernelSpecBuilder builder(name);
    builder.category(KernelCategory::FUSED_LLM)
        .traits(ops::OP_TRAIT_FULLY_WRITING)
        .inputs(contract.operands)
        .authority("ops/declarable/helpers/{cpu,cuda}/updater*.{cpp,cu}")
        .notes("OptimizerUpdaterContract: all tensors share gradient shape and floating storage; "
               "output i may exactly alias input i; scalar tensor hyperparameters or TArgs; "
               "optional IArg(0) iteration defaults to zero; state stores materialize T");
    // Native updaters (adamUpdater.cpp:57-89, sgdUpdater.cpp:41-52, and the
    // sibling updater*.cpp files) read OptimizerUpdaterContract::tArgs
    // hyperparameters as T_ARG(0..tArgs-1) -- for ADAM that is dLr, dBeta1,
    // dBeta2, dEpsilon in exactly that order, matching
    // emitOptimizerUpdaterCoefficients's lane.hyper(i) indexing above. With
    // zero TArgs declared, block.getTArguments()->size() stays 0 and each
    // op's bParamsSupply/bLearningRate REQUIRE_TRUE ("learning rate ...
    // were not provided") fails before any shape or compute logic runs. A
    // uniform 0.001 default is valid for every hyperparameter index: the
    // TArgs path has no REQUIRE_TRUE on value ranges (only the alternate
    // extra-scalar-input path validates rank), and guardedEpsilon already
    // substitutes 1e-7 for an epsilon of exactly 0. The row has no body, so
    // these are the row's sampleTArgs, not scalar params.
    builder.sampleTArgs(std::vector<double>(static_cast<size_t>(contract.tArgs), 0.001));
    auto row = builder.build();
    row.updaterKind = kind;
    KernelTypeSignature signature;
    signature.inputs.assign(contract.operands, KDT_FLOAT_TYPES);
    signature.sameInputTypes = true;
    signature.output = KDT_FLOAT_TYPES;
    signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    signature.compute = KernelComputeType::NATIVE_FLOAT;
    signature.note = "OptimizerUpdaterContract preserves native T expression and state materialization";
    row.signatures.push_back(signature);
    if (kind == OptimizerUpdaterKind::SGD) row.traits |= ops::OP_TRAIT_UNARY_ELEMENTWISE;
    insert(row);
  };
#if NOT_EXCLUDED(OP_ada_delta_updater)
  updater("ada_delta_updater", OptimizerUpdaterKind::ADA_DELTA);
#endif
#if NOT_EXCLUDED(OP_ada_grad_updater)
  updater("ada_grad_updater", OptimizerUpdaterKind::ADA_GRAD);
#endif
#if NOT_EXCLUDED(OP_ada_max_updater)
  updater("ada_max_updater", OptimizerUpdaterKind::ADA_MAX);
#endif
#if NOT_EXCLUDED(OP_adabelief_updater)
  updater("adabelief_updater", OptimizerUpdaterKind::ADABELIEF);
#endif
#if NOT_EXCLUDED(OP_adam_updater)
  updater("adam_updater", OptimizerUpdaterKind::ADAM);
#endif
#if NOT_EXCLUDED(OP_ams_grad_updater)
  updater("ams_grad_updater", OptimizerUpdaterKind::AMS_GRAD);
#endif
#if NOT_EXCLUDED(OP_nadam_updater)
  updater("nadam_updater", OptimizerUpdaterKind::NADAM);
#endif
#if NOT_EXCLUDED(OP_nesterovs_updater)
  updater("nesterovs_updater", OptimizerUpdaterKind::NESTEROVS);
#endif
#if NOT_EXCLUDED(OP_rms_prop_updater)
  updater("rms_prop_updater", OptimizerUpdaterKind::RMS_PROP);
#endif
#if NOT_EXCLUDED(OP_sgd_updater)
  updater("sgd_updater", OptimizerUpdaterKind::SGD);
#endif
  auto scatter = [&](const char* name, IndexMonoid monoid, bool nd, bool tad = false) {
    IndexMovement movement;
    movement.direction = IndexDirection::SCATTER;
    movement.monoid = monoid;
    movement.indexOperand = tad ? -1 : 1;
    movement.dataOperand = 0;
    movement.updatesOperand = tad ? 1 : 2;
    movement.axis = nd || tad ? -1 : 0;
    movement.indexDepth = nd ? 1 : 0;  // tuple-family marker; runtime K = indices.sizeAt(-1)
    movement.tadIArgs = tad;
    auto builder = KernelSpecBuilder(name).category(KernelCategory::DATA_MOVEMENT)
        .traits(ops::OP_TRAIT_DATA_MOVEMENT).inputs(tad ? 2 : 3)
        .sourceCoordKind(SourceCoordKind::INDIRECT).indexMovement(movement)
        .authority("ops/declarable/helpers/{cpu,cuda}/scatter*.{cpp,cu}")
        .notes("ADR-0128: sorted (target,row) keys; duplicate updates in ascending logical row order; "
               "ADD/SUB fold from +0 in AggregateType, except a singleton axis update applies directly; "
               "ND sums always fold; other monoids round in storage per row; REPLACE last row wins; "
               "negative/out-of-range indices skip unless checkIndices requests pre-write rejection; "
               "max/min propagate NaN; updates convert to ref dtype; output copies or aliases ref");
    // Every scatter_* declarable (scatter_*.cpp DECLARE_TYPES) admits {ALL_INTS, ALL_FLOATS} for the reference,
    // updates and output. An integer ADD / SUB / MUL runs in AggregateType's wrapping twin and narrows once
    // (helpers/cpu/scatter.cpp applyScatterUpdate and the ADD/SUB fold, cuda/scatter.cu alike): modulo 2^bits.
    if (!tad) builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES);
    if (monoid == IndexMonoid::ADD || monoid == IndexMonoid::SUB || monoid == IndexMonoid::MUL)
      builder.integerOverflow(IntegerOverflow::MODULAR);
    if (tad) {
      builder.alias("scatterupdate");
      // scatter_update.cpp's own IArgs ABI (REQUIRE_TRUE numArgs>=2, distinct
      // from the modern IndexMonoid-driven scatter_* family): index 0 is the
      // op code (0=add,1=sub,2=mul,3=div,4=rsub,5=rdiv,6=assign), index 1 is
      // the TAD dimension count, followed by that many dims, then the index
      // count and the indices themselves. numDims=0 means "whole array is one
      // TAD" -- valid for any rank/shape -- so index0=0 is always in range;
      // this sample is correct regardless of the probe's default operand
      // shapes. REPLACE maps to native opcode 6 ("assign").
      builder.iArgDefault("opCode", 0, 6)
          .iArgDefault("numTadDimensions", 1, 0)
          .iArgDefault("numIndices", 2, 1)
          .iArgDefault("index0", 3, 0);
    }
    insert(builder.build());
  };
#if NOT_EXCLUDED(OP_scatter_add)
  scatter("scatter_add", IndexMonoid::ADD, false);
#endif
#if NOT_EXCLUDED(OP_scatter_sub)
  scatter("scatter_sub", IndexMonoid::SUB, false);
#endif
#if NOT_EXCLUDED(OP_scatter_mul)
  scatter("scatter_mul", IndexMonoid::MUL, false);
#endif
#if NOT_EXCLUDED(OP_scatter_div)
  scatter("scatter_div", IndexMonoid::DIV, false);
#endif
#if NOT_EXCLUDED(OP_scatter_max)
  scatter("scatter_max", IndexMonoid::MAX, false);
#endif
#if NOT_EXCLUDED(OP_scatter_min)
  scatter("scatter_min", IndexMonoid::MIN, false);
#endif
#if NOT_EXCLUDED(OP_scatter_upd)
  scatter("scatter_upd", IndexMonoid::REPLACE, false);
#endif
#if NOT_EXCLUDED(OP_scatter_update)
  scatter("scatter_update", IndexMonoid::REPLACE, false, true);
#endif
#if NOT_EXCLUDED(OP_scatter_nd_add)
  scatter("scatter_nd_add", IndexMonoid::ADD, true);
#endif
#if NOT_EXCLUDED(OP_scatter_nd_sub)
  scatter("scatter_nd_sub", IndexMonoid::SUB, true);
#endif
}
} }
#endif
