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

#ifndef LIBND4J_KERNELSPEC_PROGRAMIDIOMS_H
#define LIBND4J_KERNELSPEC_PROGRAMIDIOMS_H

#include <graph/kernelspec/RowDispatch.h>

#include <vector>

// Central recognizers over the dispatcher's OWN programs (RowDispatch), for
// every delegation backend (oneDNN, OpenVINO, ACL, NNAPI) that needs to know
// what a row or a short wired chain of rows computes -- for fusion selection,
// precision lineage or quantization boundaries -- without a backend-local
// classifier. Each reads only RowDispatch program data (MAP bodies, REDUCE
// passes, NORM expansions) and SlotOperand::id wiring: never an op name, a
// row hash or a legacy opcode. They are the row-level counterparts of the
// ExprGraph idioms in KernelExpr.h (classifyLogisticIdiom,
// classifySelectCompareIdiom), which they reuse rather than restate.
namespace sd {
namespace kernelspec {

// ── single-row idioms ──────────────────────────────────────────────────────

// The root node of a MAP row's body (RowDispatch::programSpec->body), or null
// when the dispatch is not MAP or has no body.
const ExprNode* mapRootNode(const RowDispatch& dispatch);

// MAP body exactly `op(INPUT, INPUT)`: the plain binary pointwise row (ADD,
// MUL, SUB, DIV, ...) over two tensor operands with no composition under
// either child and no evaluation-scope annotation.
bool mapIsBinaryOverInputs(const RowDispatch& dispatch, ExprOp op);

// MAP body exactly `op(INPUT)` for a unary `op` (SQRT, EXP, ...).
bool mapIsUnaryOverInput(const RowDispatch& dispatch, ExprOp op);

// MAP body whose root is `op` and that reads INPUT ordinals 0 and 1 as its
// two children; one child may instead be a SCALAR_PARAM / CONST_F leaf (an
// `x + eps` row). `dataInput` receives the INPUT ordinal of the tensor child.
bool mapIsBinaryOverInputAndLeaf(const RowDispatch& dispatch, ExprOp op, int& dataInput);

// MAP body that is the logistic sigmoid of a plain INPUT
// (classifyLogisticIdiom plus its documented plain-leaf caller obligation).
bool mapIsLogistic(const RowDispatch& dispatch);

// MAP body that is 1 / sqrt(INPUT): DIV(CONST_F 1, SQRT(INPUT)) or
// POW(INPUT, CONST_F -0.5).
bool mapIsReciprocalSqrt(const RowDispatch& dispatch);

// MAP body that squares one INPUT: MUL(INPUT i, INPUT i) or
// POW(INPUT, CONST_F 2). A MUL row over two operands wired to the same source
// is recognized by squaredSource below, which reads the wiring.
bool mapIsSquareOfInput(const RowDispatch& dispatch);

// REDUCE program that is the arithmetic mean: one SUM pass whose map is the
// identity on INPUT 0 (or absent) and whose finalize is exactly
// DIV(INPUT 0, INPUT 1) -- the accumulator over the element count
// (ReduceContract.h's finalize convention). reduce_mean has no monoid of its
// own, so the division is the only evidence; a bare root-DIV test would also
// accept unrelated finalizers.
bool reduceIsMean(const RowDispatch& dispatch);

// ── cross-row lineage ──────────────────────────────────────────────────────

// The member producing wired source `source` (a SlotOperand::id), or null.
const RowDispatch* producerOf(const std::vector<RowDispatch>& members, LongType source);

// The source a squaring producer squares: MUL over two operands wired to the
// same source, or a mapIsSquareOfInput row. SlotOperand::kUnwiredOperand when
// `dispatch` is not a square.
LongType squaredSource(const RowDispatch& dispatch);

enum class NormalizationLineage : uint8_t { NONE = 0, RMS };

struct NormalizationLineageMatch {
  NormalizationLineage kind = NormalizationLineage::NONE;
  // The normalized data's own source (x in x / sqrt(mean(x*x) + eps)).
  LongType data = SlotOperand::kUnwiredOperand;
  // Whether the matched value is the fused NORMALIZATION row (rms_norm /
  // skip_rms_norm) rather than its decomposed MAP/REDUCE chain.
  bool fusedRow = false;
  // Whether a trailing elementwise scale (gamma) was folded into the match.
  bool scaled = false;
  // Indices into `members` of every row the match consumed, producer order.
  std::vector<size_t> rows;
};

// Whether wired source `source` is an RMS-normalized value, recognized from
// the dispatcher's programs only:
//  - the output of a NORM row whose KernelSpec expands as RMS_NORM or
//    SKIP_RMS_NORM (the fused rms_norm / skip_rms_norm rows), or
//  - the decomposed chain   x / sqrt(mean(x*x) + c)
//    or                     x * rsqrt(mean(x*x) + c)
//    (rsqrt as its own mapIsReciprocalSqrt row), either optionally followed
//    by one elementwise MUL with a further operand (gamma).
// `members` are the dispatched rows of one segment/plan range in wiring order
// (each with its SlotOperand ids). This is the one RMS recognizer every
// delegation backend uses -- for fusion (oneDNN/OpenVINO RMS-norm
// primitives) as well as for precision lineage (NNAPI's signed-int8
// boundary may not quantize an RMS-normalized value).
NormalizationLineageMatch classifyNormalizationLineage(const std::vector<RowDispatch>& members, LongType source);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROGRAMIDIOMS_H
