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

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RecurrentScanContract.h>
#include <helpers/shape.h>

namespace sd {
namespace kernelspec {

// ─────────────────────────────────────────────────────────────────────────
// RecurrentScanProgram
// ─────────────────────────────────────────────────────────────────────────

namespace {

// Every node of `g` rounds separately: the native helpers spell each
// multiply / add / subtract through reproducible::multiply/add/subtract
// (helpers/reproducible_math.h), so no lane may contract a product into a
// following sum.
void markNoContraction(ExprGraph& g) {
  for (size_t i = 0; i < g.nodes().size(); ++i) g.setNodePolicy(Expr(&g, static_cast<int32_t>(i)), DataType::UNKNOWN, true);
}

// The fold/skip addition, the actual-length gate and its step, and the
// in-place commit gate (see RecurrentScanProgram::merge / live / advance /
// commit).
void addSharedGraphs(RecurrentScanProgram& p) {
  const bool storage = p.computePolicy == RecurrentScanComputePolicy::NATIVE_STORAGE;
  p.merge = exprGraphOf([storage](ExprGraph& g) {
    const Expr sum = g.input(0) + g.input(1);
    return storage ? storageRound(sum) : sum;
  });
  if (!storage) markNoContraction(p.merge);
  p.live = exprGraphOf([](ExprGraph& g) { return g.input(0) < g.input(1); });
  p.advance = exprGraphOf([](ExprGraph& g) { return g.input(0) + 1.0; });
  p.commit = exprGraphOf([](ExprGraph& g) { return ne(g.input(0), g.c(0.0)); });
}

// mamba2_ssm (helpers/cpu/mamba2_ssm.cpp, helpers/cuda/mamba2_ssm.cu):
//   A_bar = exp(A[h] * dt[b,t,h])
//   state[r,c] = A_bar * state[r,c] + (B[b,t,r] * dt[b,t,h]) * x[b,t,h*P+c]
//   y[c] = sum_r(C[b,t,r] * state[r,c]) + D[h] * x[b,t,h*P+c]
// ACCUMULATOR. The native helpers run the whole recurrence in
// AccT = kernelspec::DoubleOrFloat32AccT<T> (FLOAT32 for HALF/BFLOAT16/FLOAT,
// DOUBLE for DOUBLE; helpers/cpu/mamba2_ssm.cpp:45, helpers/cuda/mamba2_ssm.cu:60,86):
// the working state is a std::vector<AccT> (cpu :83) / an AccT device buffer (cuda
// :60) carried across all T steps, and every statement above is AccT arithmetic.
// Native rounds to storage T exactly twice per element: each y element once, after
// the skip add (cpu :137, cuda :125), and each stateOut element once (cpu :149-150).
// So no node of these graphs is a storage rounding -- the driver's stores of y and
// stateOut (emitRecurrentScanProgram's g.store) are the only narrowings.
// Contraction: the host native compiles with -ffp-contract=off
// (cmake/CompilerOptimizations.cmake: non-CUDA GNU/Clang), so every multiply and add
// of the lines above rounds separately; the one two-product sum (update) states that
// boundary with materializedSum, and merge is tagged noContraction by addSharedGraphs
// under ACCUMULATOR. The CUDA twin is built with nvcc --fmad=false, so it rounds the
// same way and needs no source-level boundary of its own -- the spec states that order.
// The decay's exp is native's sd_exp<AccT, AccT> (cpu :108, cuda :91), which clamps its
// argument to [-88, 88] (math/templatemath.h): sdExp, the clamp and then the EXP node, never
// the raw exp (which parts from native wherever |A * dt| > 88).
RecurrentScanProgram mamba2SsmProgram() {
  RecurrentScanProgram p;
  p.expansion = RecurrentScanExpansion::MAMBA2_SSM;
  p.computePolicy = RecurrentScanComputePolicy::ACCUMULATOR;
  p.reduceOrder = RecurrentScanReduceOrder::LINEAR;

  p.hasDecayScale = true;
  {
    // aBar = exp(logA * dtVal) -- cpu :108, cuda :91; the product and the exp are
    // both AccT, nothing is rounded to storage.
    ExprGraph g;
    g.setRoot(sdExp(g.input(0) * g.input(1)));
    p.decay = std::move(g);
  }

  p.hasRowScale = true;
  {
    // rowVec(r) = bVal * dtVal in AccT -- cpu :116 (`bDt`), cuda :105's `bVal * dtVal`
    // (left-associated ahead of `* xVal`, the same (B*dt)*x association).
    ExprGraph g;
    g.setRoot(g.input(0) * g.input(1));
    p.rowVec = std::move(g);
  }

  p.hasPreReduce = false;  // mamba2_ssm has no pre-update reduction.

  p.hasBeta = false;
  {
    // colVec(c) = x[c] (INPUT(0)); INPUT(1)/INPUT(2)/INPUT(3) unused.
    ExprGraph g;
    g.setRoot(g.input(0));
    p.colVec = std::move(g);
  }

  {
    // update(r,c) = decay*state_pre[r,c] + rowVec(r)*colVec(c) -- cpu :119
    // `sPtr = aBar * sPtr + bDt * xVal`, cuda :105. All AccT; the carried state is
    // NOT narrowed here (native keeps it in AccT across steps and rounds only at
    // the final stateOut store, cpu :149-150). The two products and the add each
    // round separately on the host native (-ffp-contract=off) -- the same ambiguous
    // two-product ADD FmaSumContraction declines without a stated boundary, which
    // materializedSum states.
    ExprGraph g;
    Expr decayed = g.input(0) * g.input(1);
    Expr term = g.input(2) * g.input(3);
    g.setRoot(materializedSum(decayed, term));
    p.update = std::move(g);
  }

  {
    // outWeight(r) = C[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.outWeight = std::move(g);
  }

  {
    // outReduce map: outWeight(r) * state_post[r,c]; finalize is the identity.
    // cpu :124-129 / cuda :112-117: `yVal += cVal * sPtr[n*P + p]` from yVal = 0, in
    // ascending n (LINEAR), every operand and the running sum AccT. The finalize is the
    // identity (no rounding) because the D-skip add (cpu :132-135) still runs in AccT
    // before y is narrowed once at the store (cpu :137).
    ExprGraph map;
    map.setRoot(map.input(0) * map.input(1));
    ExprGraph finalize;
    finalize.setRoot(finalize.input(0));
    p.outReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasSkip = true;
  {
    // skip = D[head] (INPUT(0)) * x[c] (INPUT(1)) -- cpu :134, cuda :122: the product
    // is AccT and is added into y (merge) before the single narrowing store.
    ExprGraph g;
    g.setRoot(g.input(0) * g.input(1));
    p.skip = std::move(g);
  }
  addSharedGraphs(p);
  return p;
}

// gated_delta_rule (helpers/cpu/gated_delta_rule.cpp, helpers/cuda/gated_delta_rule.cu):
//   decay = exp(gate[b,t,h])
//   prediction[c] = fold_r(k[r] * state_pre[r,c])     (PAIRWISE_BINARY_COUNTER)
//   colVec[c] = beta * (v[c] - decay * prediction[c])
//   state[r,c] = decay * state_pre[r,c] + k[r] * colVec[c]
//   output[c] = fold_r(q[r] * state_post[r,c])        (PAIRWISE_BINARY_COUNTER)
// Intermediates stay in AccT (ACCUMULATOR) and round to storage only at the
// state tile and the two outputs, matching the AccT-templated native helpers.
// Native spells every operation through reproducible::multiply/add/subtract/
// exp, so every graph is marked noContraction and decay is fastExp<AccT>'s
// polynomial (`width` 64 for a DOUBLE AccT, 32 otherwise), not a lane's exp.
RecurrentScanProgram gatedDeltaRuleProgram(int width) {
  RecurrentScanProgram p;
  p.expansion = RecurrentScanExpansion::GATED_DELTA_RULE;
  p.computePolicy = RecurrentScanComputePolicy::ACCUMULATOR;
  p.reduceOrder = RecurrentScanReduceOrder::PAIRWISE_BINARY_COUNTER;

  p.hasDecayScale = false;
  {
    ExprGraph g;
    const Expr x = g.input(0);
    g.setRoot(composeFastExpReproducible(g, x, x, width));
    p.decay = std::move(g);
  }

  p.hasRowScale = false;
  {
    // rowVec(r) = k[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.rowVec = std::move(g);
  }

  p.hasPreReduce = true;
  {
    ExprGraph map;
    map.setRoot(map.input(0) * map.input(1));  // rowVec(r) * state_pre[r,c]
    ExprGraph finalize;
    finalize.setRoot(finalize.input(0));
    p.preReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasBeta = true;
  {
    // colVec(c) = beta * (v[c] - decay * prediction[c])
    //   INPUT(0) = v[c], INPUT(1) = prediction[c], INPUT(2) = decay, INPUT(3) = beta
    ExprGraph g;
    Expr decayedPrediction = g.input(2) * g.input(1);
    Expr delta = g.input(0) - decayedPrediction;
    g.setRoot(g.input(3) * delta);
    p.colVec = std::move(g);
  }

  {
    // update(r,c) = decay*state_pre[r,c] + rowVec(r)*colVec(c). Native keeps
    // the state tile in AccT for the whole sequence (shared/workgroup memory
    // seeded from stateIn once, stored to stateOut/stateIn once after the
    // full T loop -- helpers/cuda/gated_delta_rule.cu's tileState) and rounds
    // to storage ONLY at that one final write, never per step. A lane must
    // therefore keep its own per-step state scratch in `compute` (AccT) and
    // apply STORAGE_ROUND itself exactly once, after the T loop, on the
    // value it writes into stateOut/stateIn -- not here, and not every step.
    ExprGraph g;
    Expr decayed = g.input(0) * g.input(1);
    Expr term = g.input(2) * g.input(3);
    g.setRoot(decayed + term);
    p.update = std::move(g);
  }

  {
    // outWeight(r) = q[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.outWeight = std::move(g);
  }

  {
    // outReduce map: outWeight(r) * state_post[r,c]; finalize rounds to
    // storage, the output boundary.
    ExprGraph map;
    map.setRoot(map.input(0) * map.input(1));
    ExprGraph finalize;
    finalize.setRoot(storageRound(finalize.input(0)));
    p.outReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasSkip = false;
  for (ExprGraph* g : {&p.decay, &p.rowVec, &p.preReduce.map, &p.preReduce.finalize, &p.colVec, &p.update, &p.outWeight,
                       &p.outReduce.map, &p.outReduce.finalize})
    markNoContraction(*g);
  addSharedGraphs(p);
  return p;
}

// rwkv_wkv6 (helpers/cpu/rwkv_wkv.cpp, helpers/cuda/rwkv_wkv.cu):
//   state_pre = state before this step's update (row-major [r, c] tile)
//   decay(r) = td[r]                    (per-row, identity -- no exp)
//   rowVec(r) = k[r]                    (identity)
//   colVec(c) = v[c]                    (identity)
//   state[r,c] = decay(r)*state_pre[r,c] + rowVec(r)*colVec(c)
//   outWeight(r) = r[r]                 (identity; native's "r" receptance)
//   outputBonusWeight(r) = tf[r]        (identity)
//   y[c] = fold_r(outWeight(r) * (state_pre[r,c] +
//                                  outputBonusWeight(r)*rowVec(r)*colVec(c)))
//     -- reads state_pre (the tile BEFORE this step's update), and folds the
//     tf*k*v bonus INSIDE the per-r sum, both unlike mamba2_ssm/gated_delta_rule.
// ACCUMULATOR, like mamba2_ssm: native runs the recurrence in
// AccT = kernelspec::DoubleOrFloat32AccT<T> (helpers/cpu/rwkv_wkv.cpp:45,
// helpers/cuda/rwkv_wkv.cu:52): the state `ss` is a std::vector<AccT> (cpu :59) seeded
// from state once (cpu :60), carried across all T steps, and rounded to T only at the
// final stateOut store (cpu :83); y is accumulated in AccT and narrowed once per
// element (cpu :79, cuda :82). No node of these graphs is a storage rounding. LINEAR
// fold order (ascending i), matching the native CPU/CUDA loops exactly.
// Contraction: as mamba2_ssm -- the host native is -ffp-contract=off so every multiply
// and add rounds separately; the two-product sum (update) states that with
// materializedSum, the single-product sum in the output map (s + tf*kv) is left to the
// lane's policy (every lane is SEPARATE and rounds separately like the host native and
// the CUDA twin, which is nvcc --fmad=false).
RecurrentScanProgram rwkvWkv6Program() {
  RecurrentScanProgram p;
  p.expansion = RecurrentScanExpansion::RWKV_WKV6;
  p.computePolicy = RecurrentScanComputePolicy::ACCUMULATOR;
  p.reduceOrder = RecurrentScanReduceOrder::LINEAR;

  p.decayPerRow = true;
  p.hasDecayScale = false;
  {
    // decay(r) = td[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.decay = std::move(g);
  }

  p.hasRowScale = false;
  {
    // rowVec(r) = k[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.rowVec = std::move(g);
  }

  p.hasPreReduce = false;  // rwkv_wkv6 has no pre-update reduction.

  p.hasBeta = false;
  {
    // colVec(c) = v[c] (INPUT(0)); INPUT(1)/INPUT(2)/INPUT(3) unused.
    ExprGraph g;
    g.setRoot(g.input(0));
    p.colVec = std::move(g);
  }

  {
    // update(r,c) = decay(r)*state_pre[r,c] + rowVec(r)*colVec(c) -- cpu :76
    // `ssRow[j] = tdi * ssRow[j] + kv` with kv = ki * vv[j] (cpu :74), all AccT and the
    // state not narrowed. The two products and the add each round separately on the
    // host native -- the same ambiguous two-product ADD FmaSumContraction declines
    // without a stated boundary, which materializedSum states.
    ExprGraph g;
    Expr decayed = g.input(0) * g.input(1);
    Expr term = g.input(2) * g.input(3);
    g.setRoot(materializedSum(decayed, term));
    p.update = std::move(g);
  }

  {
    // outWeight(r) = r[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.outWeight = std::move(g);
  }

  p.outputReadsPreUpdateState = true;  // y folds over state_pre, not state_post.

  p.hasOutputBonus = true;
  {
    // outputBonusWeight(r) = tf[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.outputBonusWeight = std::move(g);
  }

  {
    // outReduce map: outWeight(r) * (state_used[r,c] +
    //                                outputBonusWeight(r)*rowVec(r)*colVec(c))
    //   INPUT(0) = outWeight(r), INPUT(1) = state_used[r,c],
    //   INPUT(2) = outputBonusWeight(r), INPUT(3) = rowVec(r), INPUT(4) = colVec(c).
    // cpu :74-75: kv = ki*vv[j]; y[j] += ri * (tfi*kv + ssRow[j]) -- every operand and
    // intermediate AccT, accumulated in ascending i from y = 0 (the LINEAR fold of merge).
    ExprGraph map;
    Expr bonus = map.input(2) * (map.input(3) * map.input(4));
    Expr stateTerm = map.input(1) + bonus;
    map.setRoot(map.input(0) * stateTerm);
    ExprGraph finalize;
    finalize.setRoot(finalize.input(0));
    p.outReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasSkip = false;
  addSharedGraphs(p);
  return p;
}

// rwkv_wkv7 (helpers/cpu/rwkv_wkv.cpp, helpers/cuda/rwkv_wkv.cu):
//   state_pre = state before this step's update (row-major [r, c] tile)
//   decay(r) = w[r]                     (per-row, identity -- no exp)
//   rowVec(r) = k[r]                    (identity)
//   colVec(c) = v[c]                    (identity)
//   stateFeedWeight(r) = a[r]           (identity)
//   sa[c] = fold_r(stateFeedWeight(r) * state_pre[r,c])     (LINEAR)
//   secondRowVec(r) = b[r]              (identity)
//   state[r,c] = decay(r)*state_pre[r,c] + rowVec(r)*colVec(c) +
//                secondRowVec(r)*sa[c]
//   outWeight(r) = r[r]                 (identity; native's "r" receptance)
//   y[c] = fold_r(outWeight(r) * state_post[r,c])
//     -- reads state_post (the tile AFTER this step's update), matching the
//     shared default (mamba2_ssm/gated_delta_rule's outputReadsPreUpdateState
//     stays false here too).
// ACCUMULATOR and LINEAR fold order, matching rwkv_wkv6 and the native loops exactly:
// the state, sa and y live in AccT (helpers/cpu/rwkv_wkv.cpp:92,107-109, cuda
// :111-121) and are rounded to T only when y (cpu :132) and the final stateOut (cpu
// :136) are stored. Contraction as rwkv_wkv6: materializedSum on the two-product sum,
// the trailing `+ bi*sa` single-product add left to the lane's policy.
RecurrentScanProgram rwkvWkv7Program() {
  RecurrentScanProgram p;
  p.expansion = RecurrentScanExpansion::RWKV_WKV7;
  p.computePolicy = RecurrentScanComputePolicy::ACCUMULATOR;
  p.reduceOrder = RecurrentScanReduceOrder::LINEAR;

  p.decayPerRow = true;
  p.hasDecayScale = false;
  {
    // decay(r) = w[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.decay = std::move(g);
  }

  p.hasRowScale = false;
  {
    // rowVec(r) = k[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.rowVec = std::move(g);
  }

  p.hasPreReduce = false;  // rwkv_wkv7's state-feeding fold is stateFeedReduce, not preReduce.

  p.hasBeta = false;
  {
    // colVec(c) = v[c] (INPUT(0)); INPUT(1)/INPUT(2)/INPUT(3) unused.
    ExprGraph g;
    g.setRoot(g.input(0));
    p.colVec = std::move(g);
  }

  p.hasStateFeedReduce = true;
  {
    // stateFeedWeight(r) = a[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.stateFeedWeight = std::move(g);
  }
  {
    // stateFeedReduce map: stateFeedWeight(r) * state_pre[r,c]; finalize identity.
    // cpu :119 `sa[j] += ai * ssRow[j]` from sa = 0 in ascending i, AccT.
    ExprGraph map;
    map.setRoot(map.input(0) * map.input(1));
    ExprGraph finalize;
    finalize.setRoot(finalize.input(0));
    p.stateFeedReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasSecondUpdateTerm = true;
  {
    // secondRowVec(r) = b[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.secondRowVec = std::move(g);
  }

  {
    // update(r,c) = decay(r)*state_pre[r,c] + rowVec(r)*colVec(c) +
    //               secondRowVec(r)*stateFeedReduce(c)
    //   INPUT(0) = decay(r), INPUT(1) = state_pre[r,c], INPUT(2) = rowVec(r),
    //   INPUT(3) = colVec(c), INPUT(4) = secondRowVec(r),
    //   INPUT(5) = stateFeedReduce's folded tile for this c.
    // cpu :128 `ssRow[j] = wi * ssRow[j] + ki * vv[j] + bi * sa[j]`, which C++
    // evaluates left-associated as ((wi*s + ki*v) + bi*sa), all AccT, the state not
    // narrowed. The inner two-product sum is the same ambiguous ADD
    // FmaSumContraction declines without a stated boundary, which materializedSum
    // states. The outer add of term2 is unambiguous (its left operand is a sum, not
    // a bare product).
    ExprGraph g;
    Expr decayed = g.input(0) * g.input(1);
    Expr term = g.input(2) * g.input(3);
    Expr term2 = g.input(4) * g.input(5);
    g.setRoot(materializedSum(decayed, term) + term2);
    p.update = std::move(g);
  }

  {
    // outWeight(r) = r[r] (INPUT(0))
    ExprGraph g;
    g.setRoot(g.input(0));
    p.outWeight = std::move(g);
  }

  {
    // outReduce map: outWeight(r) * state_post[r,c]; finalize is the identity.
    // cpu :129 `y[j] += ri * ssRow[j]` (the updated state) from y = 0 in ascending i, AccT.
    ExprGraph map;
    map.setRoot(map.input(0) * map.input(1));
    ExprGraph finalize;
    finalize.setRoot(finalize.input(0));
    p.outReduce = reducePass(ReduceMonoid::SUM, 0.0, std::move(map), std::move(finalize));
  }

  p.hasSkip = false;
  addSharedGraphs(p);
  return p;
}

}  // namespace

RecurrentScanProgram recurrentScanProgramOf(const KernelSpec& row) {
  return recurrentScanProgramOf(row, doubleOrFloat32Accumulator(DataType::FLOAT32));
}

RecurrentScanProgram recurrentScanProgramOf(const KernelSpec& row, DataType accumulator) {
  // reproducible::fastExp<AccT>: the 64-bit polynomial for a DOUBLE accumulator, the 32-bit one otherwise.
  const int width = elementTypeInfo(doubleOrFloat32Accumulator(accumulator)).valueBits;
  switch (row.recurrentScanExpansion) {
    case RecurrentScanExpansion::MAMBA2_SSM: return mamba2SsmProgram();
    case RecurrentScanExpansion::GATED_DELTA_RULE: return gatedDeltaRuleProgram(width);
    case RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX: {
      auto p = gatedDeltaRuleProgram(width);
      p.expansion = row.recurrentScanExpansion;
      p.hasPrefix = true;
      return p;
    }
    case RecurrentScanExpansion::RWKV_WKV6: return rwkvWkv6Program();
    case RecurrentScanExpansion::RWKV_WKV7: return rwkvWkv7Program();
    case RecurrentScanExpansion::NONE: break;
  }
  RecurrentScanProgram p;
  p.error = "row '" + row.name + "' names no RecurrentScanExpansion";
  return p;
}

// The central compute-type rule (ADR-0154 addendum) holds under both policies:
// HALF/BFLOAT16 arithmetic runs in FLOAT32. NATIVE_STORAGE still names the
// program's storage rounding; it never makes a narrow float the compute type.
// No program uses NATIVE_STORAGE today: mamba2_ssm, rwkv_wkv6 and rwkv_wkv7 carry their
// state in the accumulator exactly like gated_delta_rule.
DataType recurrentScanComputeType(const RecurrentScanProgram&, DataType storage) {
  return floatAccumulatorOf(storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

// ─────────────────────────────────────────────────────────────────────────
// RecurrentScanContract
// ─────────────────────────────────────────────────────────────────────────

// ADR-0141: the ONE shared entry point for every shape/dtype/arg-count-
// driven RecurrentScanContract field: batch/seqLen/heads/r/c/qkGroup,
// hasSkip/hasStateIn/hasActualLen/hasCommitFlag, inputType/outputType, the
// *Idx operand-position fields, and the chunked-prefill rejection. It knows
// nothing about NativeSlot/plan wiring or MLIR -- callers that have a
// NativeSlot (describeImpl below) or MLIR memref shapes (Vulkan) or a Triton
// RECURRENT_SCAN section build a RecurrentScanOperandShape[] from their own
// representation and translate the returned *Idx fields into their own
// *Src/operand-position convention themselves. Vulkan's
// vulkanRecurrentScanContractForSlot (VulkanSegmentRecorder.cpp),
// VulkanOpLowerings.cpp's StructuredComputeToSpirv and the NativeSlot-based
// describeRecurrentScanContract below all call this one decode; no lane
// keeps its own copy.
RecurrentScanContract describeRecurrentScanContractFromShapes(
    RecurrentScanExpansion expansion,
    const RecurrentScanOperandShape* inputs, int numInputs,
    int numOutputs,
    int numBArgs, const bool* bArgs,
    int numIArgs, const LongType* iArgs) {
  RecurrentScanContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };

  const int n = numInputs;
  auto rankOf = [&](int i) -> int { return (i >= 0 && i < n) ? inputs[i].rank : -1; };
  auto sizeAt = [&](int i, int d) -> LongType {
    return (i >= 0 && i < n) ? inputs[i].dimAt(d) : -1;
  };
  auto dtypeOf = [&](int i) -> DataType {
    return (i >= 0 && i < n) ? inputs[i].dtype : DataType::UNKNOWN;
  };

  if (numOutputs < 2) return reject("recurrent-scan ops write y/output and stateOut");

  switch (expansion) {
    case RecurrentScanExpansion::MAMBA2_SSM: {
      // x[B,L,D]=0, A[H]=1, B[B,L,N]=2, C[B,L,N]=3, dt[B,L,H]=4,
      // optional D_skip=5 (bArg(0)), optional stateIn=5-or-6 (bArg(1)) --
      // ops/declarable/generic/nn/mamba2_ssm.cpp's own B_ARG(0)/B_ARG(1)
      // reads, with the same width()-based fallback for backward compat.
      if (n < 5) return reject("mamba2_ssm needs x, A, B, C, dt");
      if (rankOf(0) != 3 || rankOf(1) != 1 || rankOf(2) != 3 || rankOf(3) != 3 || rankOf(4) != 3)
        return reject("mamba2_ssm operand ranks do not match [x,A,B,C,dt]");

      const bool hasD = numBArgs > 0 ? bArgs[0] : (n > 5);
      const bool hasStateIn = numBArgs > 1 ? bArgs[1] : (n > 6);
      const int stateInIdx = hasD ? 6 : 5;
      if (hasD && rankOf(5) != 1) return reject("mamba2_ssm D_skip must be rank 1 [H]");
      if (hasStateIn && rankOf(stateInIdx) != 4) return reject("mamba2_ssm stateIn must be rank 4 [B,H,N,P]");

      c.batch = sizeAt(0, 0);
      c.seqLen = sizeAt(0, 1);
      c.heads = sizeAt(1, 0);
      c.r = sizeAt(2, 2);                                // N
      c.c = sizeAt(0, 2) / (c.heads > 0 ? c.heads : 1);  // P = D / H
      c.qkGroup = 1;

      c.decayIdx = 1;       // A
      c.decayScaleIdx = 4;  // dt
      c.rowIdx = 2;         // B
      c.colIdx = 0;         // x (read at flat offset head*P + c)
      c.outWeightIdx = 3;   // C

      c.hasSkip = hasD;
      c.skipIdx = hasD ? 5 : -1;
      c.hasStateIn = hasStateIn;
      c.stateInIdx = hasStateIn ? stateInIdx : -1;

      c.inputType = dtypeOf(0);
      c.outputType = dtypeOf(0);
      break;
    }
    case RecurrentScanExpansion::GATED_DELTA_RULE:
    case RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX: {
      c.hasPrefix = expansion == RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX;
      if (c.hasPrefix && numOutputs != 3)
        return reject("gated_delta_rule_with_prefix requires y, stateOut and prefixOut");
      // Q[B,L,Hqk,D_k]=0, K[B,L,Hqk,D_k]=1, V[B,L,Hv,D_v]=2, beta[B,L,Hv]=3,
      // gate[B,L,Hv]=4. Inputs 5.. are, in either order and disambiguated by
      // rank: stateIn [B,Hv,D_k,D_v] (rank 4) and/or actualLen (rank 0,
      // scalar). The LAST input is the commit flag (rank 0, INT32) only when
      // the row's own IArg(0) == 1 -- ops/declarable/generic/nn/
      // gated_delta_rule.cpp's own block.numI() > 0 && INT_ARG(0) == 1 read.
      if (n < 5) return reject("gated_delta_rule needs Q, K, V, beta, gate");
      if (rankOf(0) != 4 || rankOf(1) != 4 || rankOf(2) != 4 || rankOf(3) != 3 || rankOf(4) != 3)
        return reject("gated_delta_rule operand ranks do not match [Q,K,V,beta,gate]");

      const bool hasCommitFlag = numIArgs > 0 && iArgs[0] == 1;
      const int stateInputsEnd = hasCommitFlag ? n - 1 : n;
      c.hasCommitFlag = hasCommitFlag;
      c.commitFlagIdx = hasCommitFlag ? n - 1 : -1;

      for (int i = 5; i < stateInputsEnd; ++i) {
        const int rk = rankOf(i);
        if (rk == 0) {
          if (c.hasActualLen) return reject("gated_delta_rule: multiple scalar actualLen inputs");
          c.hasActualLen = true;
          c.actualLenIdx = i;
        } else if (rk == 4) {
          if (c.hasStateIn) return reject("gated_delta_rule: multiple recurrent state inputs");
          c.hasStateIn = true;
          c.stateInIdx = i;
        } else {
          return reject("gated_delta_rule: trailing input is neither scalar actualLen nor rank-4 stateIn");
        }
      }

      // The commit form (iArg 0 == 1) writes the final state into stateIn when its runtime flag is nonzero: native
      // CPU assigns it (helpers/cpu/gated_delta_rule.cpp) and CUDA retargets the final store (gatedDeltaStateTarget,
      // helpers/cuda/gated_delta_rule.cu). emitRecurrentScanProgram (ScanTemplates.h) stores it: a streamed region
      // writes each invocation's final rows back under the flag, a tensorized region writes the whole
      // stateIn <- select(flag, F, L) once. Which lane may take the form is the lane's own admission
      // (carried::recurrentScanCommitReason, the RECURRENT_SCAN_COMMIT program-table rows); the contract states only
      // native's own validation of it (gated_delta_rule.cpp), so no lane admits a call native refuses.
      if (c.hasCommitFlag &&
          (!c.hasStateIn || rankOf(c.commitFlagIdx) != 0 || dtypeOf(c.commitFlagIdx) != DataType::INT32))
        return reject("gated_delta_rule: the in-place commit flag must be an INT32 scalar and requires stateIn");

      if (c.hasPrefix && (!c.hasActualLen || dtypeOf(c.actualLenIdx) != DataType::INT64))
        return reject("gated_delta_rule_with_prefix requires an INT64 actualLen scalar");

      const LongType qHeads = sizeAt(0, 2);
      const LongType vHeads = sizeAt(2, 2);
      if (qHeads <= 0 || vHeads <= 0 || vHeads % qHeads != 0)
        return reject("gated_delta_rule: V heads must be a multiple of Q/K heads");

      c.batch = sizeAt(0, 0);
      c.seqLen = sizeAt(0, 1);
      c.heads = vHeads;
      c.qkGroup = vHeads / qHeads;
      c.r = sizeAt(0, 3);  // D_k
      c.c = sizeAt(2, 3);  // D_v

      // Native dispatches to the chunked WY-representation prefill path
      // (useChunked in both helpers/cpu/gated_delta_rule.cpp and
      // helpers/cuda/gated_delta_rule.cu) whenever seqLen is at least the
      // chunk size AND no actualLen is present -- CPU's condition
      // (L >= GDN_CHUNK_CPU=64 && actualLen==nullptr) is the broader of the
      // two backends' gates. This function never implements the chunked
      // algorithm, so admission must honestly reject any shape that would
      // hit it rather than silently running the sequential algorithm and
      // producing a result that disagrees with native. This rejection lives
      // here ONLY -- every caller (DSP plan, Vulkan, Triton) shares it by
      // calling this function instead of re-deriving it.
      static constexpr LongType kGatedDeltaChunkThreshold = 64;
      if (c.seqLen >= kGatedDeltaChunkThreshold && !c.hasActualLen) {
        return reject(
            "gated_delta_rule: seqLen >= chunk threshold with no actualLen "
            "takes native's chunked WY-representation prefill path, which "
            "this contract's sequential-recurrence lanes do not implement");
      }

      c.decayIdx = 4;       // gate
      c.rowIdx = 1;         // K (read at head index outputHead / qkGroup)
      c.colIdx = 2;         // V
      c.outWeightIdx = 0;   // Q (read at head index outputHead / qkGroup)
      c.betaIdx = 3;

      c.inputType = dtypeOf(0);
      c.outputType = dtypeOf(0);
      break;
    }
    case RecurrentScanExpansion::RWKV_WKV6: {
      // k[B,T,H,S]=0, v[B,T,H,S]=1, r[B,T,H,S]=2, tf[H,S]=3, td[B,T,H,S]=4,
      // state[B,H,S,S]=5 -- ops/declarable/generic/nn/rwkv_ops.cpp's own
      // INPUT_VARIABLE order. State is square (r == c == S); state is a
      // mandatory input (unlike mamba2_ssm's optional stateIn).
      if (n < 6) return reject("rwkv_wkv6 needs k, v, r, tf, td, state");
      if (rankOf(0) != 4 || rankOf(1) != 4 || rankOf(2) != 4 || rankOf(3) != 2 || rankOf(4) != 4 ||
          rankOf(5) != 4)
        return reject("rwkv_wkv6 operand ranks do not match [k,v,r,tf,td,state]");

      c.batch = sizeAt(0, 0);
      c.seqLen = sizeAt(0, 1);
      c.heads = sizeAt(0, 2);
      c.r = sizeAt(0, 3);  // S
      c.c = sizeAt(0, 3);  // S (state tile is square)
      c.qkGroup = 1;

      c.rowIdx = 0;          // k
      c.colIdx = 1;          // v
      c.outWeightIdx = 2;    // r
      c.outputBonusIdx = 3;  // tf
      c.decayIdx = 4;        // td
      c.hasStateIn = true;
      c.stateInIdx = 5;  // state (mandatory)

      c.inputType = dtypeOf(0);
      c.outputType = dtypeOf(0);
      break;
    }
    case RecurrentScanExpansion::RWKV_WKV7: {
      // r[B,T,H,S]=0, w[B,T,H,S]=1, k[B,T,H,S]=2, v[B,T,H,S]=3, a[B,T,H,S]=4,
      // b[B,T,H,S]=5, state[B,H,S,S]=6 -- rwkv_ops.cpp's own INPUT_VARIABLE
      // order. State is square (r == c == S); state is a mandatory input.
      if (n < 7) return reject("rwkv_wkv7 needs r, w, k, v, a, b, state");
      if (rankOf(0) != 4 || rankOf(1) != 4 || rankOf(2) != 4 || rankOf(3) != 4 || rankOf(4) != 4 ||
          rankOf(5) != 4 || rankOf(6) != 4)
        return reject("rwkv_wkv7 operand ranks do not match [r,w,k,v,a,b,state]");

      c.batch = sizeAt(0, 0);
      c.seqLen = sizeAt(0, 1);
      c.heads = sizeAt(0, 2);
      c.r = sizeAt(0, 3);  // S
      c.c = sizeAt(0, 3);  // S (state tile is square)
      c.qkGroup = 1;

      c.outWeightIdx = 0;  // r
      c.decayIdx = 1;      // w
      c.rowIdx = 2;        // k
      c.colIdx = 3;        // v
      c.stateFeedIdx = 4;  // a
      c.secondRowIdx = 5;  // b
      c.hasStateIn = true;
      c.stateInIdx = 6;  // state (mandatory)

      c.inputType = dtypeOf(0);
      c.outputType = dtypeOf(0);
      break;
    }
    case RecurrentScanExpansion::NONE:
      return reject("row names no RecurrentScanExpansion");
  }

  // Every native recurrent-scan helper dispatches its data storage over
  // SD_FLOAT_TYPES only (helpers/cpu/mamba2_ssm.cpp, helpers/{cpu,cuda}/
  // gated_delta_rule.*, helpers/{cpu,cuda}/rwkv_wkv.*); the INT operands
  // gated_delta_rule admits are actualLen/commitFlag, never the data tensors.
  // Rejecting here, once, keeps every lane's admission from handing its build
  // an integer storage type it has no lowering for.
  if (!DataTypeUtils::isR(c.inputType))
    return reject("recurrent-scan data storage must be floating; native dispatches SD_FLOAT_TYPES only, got " +
                  DataTypeUtils::asString(c.inputType));

  if (c.batch <= 0 || c.seqLen <= 0 || c.heads <= 0 || c.r <= 0 || c.c <= 0)
    return reject("recurrent-scan contract could not resolve batch/seqLen/heads/r/c from shapes");
  return c;
}

// Delegates every shape/dtype/arg-driven decision to
// describeRecurrentScanContractFromShapes and only adds what that function
// cannot know: the KernelSpec row, this slot's own operand shapes from the
// descriptor, and the dispatch-local sources of the returned *Idx operand
// positions.
RecurrentScanContract describeRecurrentScanContract(const SlotDescriptor& slot) {
  auto reject = [](std::string why) {
    RecurrentScanContract c;
    c.reason = std::move(why);
    return c;
  };

  const int n = static_cast<int>(slot.inputs.size());
  const int m = static_cast<int>(slot.outputs.size());

  const KernelSpec* row = slotRow(slot);
  if (!row) return reject("no op-table row for this slot");
  if (m < 2) return reject("recurrent-scan ops write y/output and stateOut");

  // Materialize this slot's own operand shapes once. Every decision after
  // this point (batch/seqLen/heads/r/c/qkGroup, hasSkip/hasStateIn/
  // hasActualLen/hasCommitFlag, the chunked-prefill rejection) is made by
  // describeRecurrentScanContractFromShapes, the single shared decode also
  // used by Vulkan admission + SPIR-V lowering and the Triton RECURRENT_SCAN
  // section -- this function must not re-derive any of it.
  constexpr int kMaxOperands = 8;
  if (n > kMaxOperands) return reject("recurrent-scan op has more operands than this contract supports");
  RecurrentScanOperandShape shapes[kMaxOperands];
  for (int i = 0; i < n; ++i) {
    const SlotOperand& operand = slot.inputs[static_cast<size_t>(i)];
    shapes[i].rank = static_cast<int>(operand.shape.size());
    shapes[i].dtype = operandLiveType(operand);
    for (int d = 0; d < shapes[i].rank && d < SD_MAX_RANK; ++d) shapes[i].dims[d] = operand.shape[static_cast<size_t>(d)];
  }

  // The shared decode reads the bArgs as bool flags.
  bool* bArgs = new bool[slot.bArgs.empty() ? 1 : slot.bArgs.size()];
  for (size_t i = 0; i < slot.bArgs.size(); ++i) bArgs[i] = slot.bArgs[i] != 0;
  RecurrentScanContract c = describeRecurrentScanContractFromShapes(
      row->recurrentScanExpansion, shapes, n, m, static_cast<int>(slot.bArgs.size()),
      slot.bArgs.empty() ? nullptr : bArgs, static_cast<int>(slot.iArgs.size()),
      slot.iArgs.empty() ? nullptr : slot.iArgs.data());
  delete[] bArgs;
  c.row = row;
  if (!c.reason.empty()) return c;

  // Dispatch-local sources: input i is i, output k is n + k.
  c.outSlot = n;
  c.stateOutSlot = n + 1;
  c.prefixSlot = c.hasPrefix ? n + 2 : -1;

  auto translate = [](int idx) { return idx >= 0 ? idx : -1; };
  c.decaySrc = translate(c.decayIdx);
  c.decayScaleSrc = translate(c.decayScaleIdx);
  c.rowSrc = translate(c.rowIdx);
  c.colSrc = translate(c.colIdx);
  c.outWeightSrc = translate(c.outWeightIdx);
  c.betaSrc = translate(c.betaIdx);
  c.skipSrc = translate(c.skipIdx);
  c.stateInSrc = translate(c.stateInIdx);
  c.actualLenSrc = translate(c.actualLenIdx);
  c.commitFlagSrc = translate(c.commitFlagIdx);
  c.stateFeedSrc = translate(c.stateFeedIdx);
  c.secondRowSrc = translate(c.secondRowIdx);
  c.outputBonusSrc = translate(c.outputBonusIdx);

  return c;
}

}  // namespace kernelspec
}  // namespace sd
