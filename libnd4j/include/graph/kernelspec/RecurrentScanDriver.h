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

#ifndef LIBND4J_KERNELSPEC_RECURRENTSCANDRIVER_H
#define LIBND4J_KERNELSPEC_RECURRENTSCANDRIVER_H

#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RecurrentScanContract.h>

#include <vector>

// A backend-agnostic REFERENCE driver for the RECURRENT_SCAN contract (see
// RecurrentScanContract.h's file banner for the algorithm): a fully eager,
// host-side walk over every (batch, head, t, r, c) index, suitable for a
// Cell whose Value is a plain host scalar (double / float) reading and
// writing ordinary arrays or NDArrays. This is the shape every
// RecurrentScanProgram ExprGraph's INPUT(i) convention is documented
// against, so it doubles as:
//   - a test-side cross-check of RecurrentScanContract.cpp's ExprGraph
//     encoding itself, independent of any GPU lane (platform-tests may
//     instantiate it with Value = double to isolate a math-encoding bug
//     from a lowering-plumbing bug when a lane disagrees with native);
//   - a template for a future CPU/host lane that already runs eagerly.
//
// A GPU lane (Vulkan's StructuredComputeToSpirv, Triton's TritonIRBuilder)
// does NOT instantiate this template: it must keep (batch, head) as a
// parallel launch dimension and `t` as a dynamic, runtime-bounded loop
// (actualLen), neither of which this eager nest expresses. A GPU lane
// instead drives its own loop nest and calls kernelspec::emitExpr
// (KernelExprEmitter.h) directly against each RecurrentScanProgram
// ExprGraph piece, through its own small ExprLaneTable<Lane> -- see
// VulkanRecurrentScanLowering.cpp / TritonRecurrentScanProgram.cpp for that
// structure. Only RecurrentScanContract/RecurrentScanProgram themselves are
// shared with those lanes; this header is not.
//
// A Cell provides:
//   using Value = ...;                       // backend scalar value type
//   int64_t batch() / heads() / seqLen() / r() / c() / qkGroup() const;
//   int64_t timeSteps() const;                // min(seqLen, actualLen) already resolved
//   // Per-(batch, head) setup/teardown hooks (grid/launch bookkeeping); may
//   // be no-ops.
//   void beginBatchHead(int64_t b, int64_t h);
//   void endBatchHead(int64_t b, int64_t h);
//   // State tile I/O. `pre` selects the read that must observe the value
//   // *before* this step's write (update's state_pre); the driver always
//   // reads with pre=true ahead of writing the same (r, c) within a step.
//   Value loadState(int64_t b, int64_t h, int64_t r, int64_t c);
//   void storeState(int64_t b, int64_t h, int64_t r, int64_t c, Value v);
//   void initState(int64_t b, int64_t h, int64_t r, int64_t c);  // stateIn or zero -> storeState
//   // Named source reads, one per RecurrentScanContract::*Src field. `axis`
//   // is -1 for a source with no r/c axis (decaySrc, decayScaleSrc, betaSrc,
//   // skipSrc all vary at most over (b, h, t)), otherwise the r or c index.
//   Value loadDecay(int64_t b, int64_t h, int64_t t);
//   Value loadDecayScale(int64_t b, int64_t h, int64_t t);
//   Value loadRow(int64_t b, int64_t h, int64_t t, int64_t r);
//   Value loadCol(int64_t b, int64_t h, int64_t t, int64_t c);
//   Value loadOutWeight(int64_t b, int64_t h, int64_t t, int64_t r);
//   Value loadBeta(int64_t b, int64_t h, int64_t t);
//   Value loadSkip(int64_t h);
//   void storeOutput(int64_t b, int64_t h, int64_t t, int64_t c, Value v);
//   // ExprGraph evaluation, keyed off the already-sealed, lane-local
//   // ExprLaneTable<Lane> (KernelExprEmitter.h's emitExpr/ExprLaneTable);
//   // `inputs` is positional, matching RecurrentScanProgram's documented
//   // INPUT(i) convention for the graph being evaluated.
//   Value eval(const kernelspec::ExprGraph& graph, const std::vector<Value>& inputs);
//   // y + skip, for the optional additive skip connection (mamba2_ssm's
//   // D-skip). Plain backend addition -- skip's own ExprGraph already
//   // computes the full term, so this is never itself an ExprGraph.
//   Value addSkip(Value y, Value skip);
//   // Reduction fold over r in [0, r()) of `mapGraph`'s two-input map
//   // (INPUT(0) = weight(r), INPUT(1) = state value at (r, c)), in the
//   // program's documented reduceOrder (LINEAR or PAIRWISE_BINARY_COUNTER).
//   // `weight` and `stateAt` are callbacks: Value weight(int64_t r); Value
//   // stateAt(int64_t r).
//   template <typename WeightFn, typename StateFn>
//   Value reduceDot(RecurrentScanReduceOrder order, int64_t count, WeightFn&& weight, StateFn&& stateAt);
//
// The driver never branches on expansion/op name: every shape difference
// comes from the Cell's own dimension accessors (already resolved by
// describeRecurrentScanContract) and every arithmetic difference comes from
// `program`'s ExprGraph pieces.

namespace sd {
namespace kernelspec {

template <typename Cell>
void runRecurrentScanCell(const RecurrentScanContract& contract, const RecurrentScanProgram& program, Cell& cell) {
  using Value = typename Cell::Value;
  if (!contract.supported() || !program.ok()) return;

  const int64_t B = cell.batch();
  const int64_t H = cell.heads();
  const int64_t T = cell.timeSteps();
  const int64_t R = cell.r();
  const int64_t C = cell.c();

  for (int64_t b = 0; b < B; ++b) {
    for (int64_t h = 0; h < H; ++h) {
      cell.beginBatchHead(b, h);

      // state := stateIn (or zero), written straight into the stateOut
      // buffer -- the T loop below reads and rewrites it in place, so no
      // separate scratch tile is ever allocated.
      for (int64_t r = 0; r < R; ++r)
        for (int64_t c = 0; c < C; ++c) cell.initState(b, h, r, c);

      std::vector<Value> rowVec(static_cast<size_t>(R));
      std::vector<Value> colVec(static_cast<size_t>(C));
      std::vector<Value> outWeight(static_cast<size_t>(R));
      std::vector<Value> prediction;
      if (program.hasPreReduce) prediction.resize(static_cast<size_t>(C));

      for (int64_t t = 0; t < T; ++t) {
        // decay = programDecay(decaySrc[b,h,t], decayScaleSrc[b,h,t]?)
        Value decayRaw = cell.loadDecay(b, h, t);
        std::vector<Value> decayInputs{decayRaw};
        if (program.hasDecayScale) decayInputs.push_back(cell.loadDecayScale(b, h, t));
        Value decay = cell.eval(program.decay, decayInputs);

        // rowVec(r) = programRowVec(rowSrc[b,h,t,r], decayScaleSrc[b,h,t]?)
        for (int64_t r = 0; r < R; ++r) {
          std::vector<Value> rowInputs{cell.loadRow(b, h, t, r)};
          if (program.hasRowScale) rowInputs.push_back(cell.loadDecayScale(b, h, t));
          rowVec[static_cast<size_t>(r)] = cell.eval(program.rowVec, rowInputs);
        }

        // prediction(c) = fold_r( map(rowVec(r), state_pre[r, c]) ), state
        // read BEFORE this step's update -- gated_delta_rule only.
        if (program.hasPreReduce) {
          for (int64_t c = 0; c < C; ++c) {
            prediction[static_cast<size_t>(c)] = cell.reduceDot(
                program.reduceOrder, R, [&](int64_t r) { return rowVec[static_cast<size_t>(r)]; },
                [&](int64_t r) { return cell.loadState(b, h, r, c); });
          }
        }

        // colVec(c) = programColVec(colSrc[b,h,t,c], prediction(c)?, decay, betaSrc[b,h,t]?)
        Value beta{};
        if (program.hasBeta) beta = cell.loadBeta(b, h, t);
        for (int64_t c = 0; c < C; ++c) {
          std::vector<Value> colInputs{cell.loadCol(b, h, t, c)};
          if (program.hasPreReduce) colInputs.push_back(prediction[static_cast<size_t>(c)]);
          colInputs.push_back(decay);
          if (program.hasBeta) colInputs.push_back(beta);
          colVec[static_cast<size_t>(c)] = cell.eval(program.colVec, colInputs);
        }

        // state[r, c] = programUpdate(decay, state_pre[r, c], rowVec(r), colVec(c))
        for (int64_t r = 0; r < R; ++r) {
          for (int64_t c = 0; c < C; ++c) {
            Value statePre = cell.loadState(b, h, r, c);
            Value updated = cell.eval(
                program.update, std::vector<Value>{decay, statePre, rowVec[static_cast<size_t>(r)],
                                                     colVec[static_cast<size_t>(c)]});
            cell.storeState(b, h, r, c, updated);
          }
        }

        // outWeight(r) = programOutWeight(outWeightSrc[b,h,t,r])
        for (int64_t r = 0; r < R; ++r)
          outWeight[static_cast<size_t>(r)] = cell.eval(program.outWeight, std::vector<Value>{cell.loadOutWeight(b, h, t, r)});

        // y[c] = fold_r( map(outWeight(r), state_post[r, c]) ) [+ skip(c)]
        for (int64_t c = 0; c < C; ++c) {
          Value y = cell.reduceDot(
              program.reduceOrder, R, [&](int64_t r) { return outWeight[static_cast<size_t>(r)]; },
              [&](int64_t r) { return cell.loadState(b, h, r, c); });
          // D_skip is optional per call: the contract, not the program, says it is bound.
          if (program.hasSkip && contract.hasSkip) {
            Value skip = cell.eval(program.skip, std::vector<Value>{cell.loadSkip(h), cell.loadCol(b, h, t, c)});
            y = cell.addSkip(y, skip);
          }
          cell.storeOutput(b, h, t, c, y);
        }
      }

      cell.endBatchHead(b, h);
    }
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RECURRENTSCANDRIVER_H
