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

#ifndef LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVELANEPROBE_H
#define LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVELANEPROBE_H

// The per-lane TRANSIENT PRIMITIVE conformance suite. Unlike
// KernelPrimitiveConformance.cpp's Tier 1 (declaration legality) and Tier 2
// (reference-lane-only bit-exactness, never one named production lane), this
// file runs ONE isolating KernelSpec per (ExprOp, dtype) --
// TransientElementwiseRow.h's transientPrimitiveRow, never an existing
// catalog row that merely happens to reach the primitive -- through every
// REGISTERED production lane's REAL execution path
// (RowDispatch.h::registeredLaneTables(), the same registry GraphBackend
// admission reads) and diffs its raw output bits against the reference
// oracle (ReferenceLaneHarness.h::evaluateOnReferenceLane) on the identical
// input sample.
//
// A dtype is probed for a (lane, primitive) pair iff the primitive's
// transient row can carry it (the row's declared `dtypes` mask) and the
// lane's own dtype domain (RegisteredLaneTables::exprDtypeDomain /
// tensorDtypeDomain, RowDispatch.h) does not REJECT it. An UNDECLARED domain
// leaves the answer to the lane's typed admission (KernelExprEmitter.h), so
// the cell is probed and a lane that declines it answers DECLINED:<reason>
// -- never a hand-picked subset, and never a silently absent cell. Each cell
// is computed on first lookup and memoized.
//
// Execution path per lane, in order of preference:
//   1. A lane with its own resolvedRow-aware eager entry (Vulkan's
//      VulkanEagerExecutor::executeResolvedRow) uses it directly, exactly as
//      ReferenceLibmAuthorityVulkan.cpp already does for the libm reference
//      authority.
//   2. Every other lane runs through its own GraphBackend singleton's real
//      canResolveSegment -> compileSegment -> executeSegment, over a
//      one-slot graph::NativeSlot built by
//      kernelspec::reference::buildReferenceSampleInstance (the SAME
//      sample-construction machinery Tier 2 uses) from the transient row --
//      the exact mechanism ops/declarable/platform/mlir/mlirUtils.cpp's own
//      CPU-MLIR eager helper already uses in production --
//      compileHelper/executeMlirHelper, generalized here to every other
//      GraphBackend singleton the build compiles in. This is a real
//      production code path, not a second simplified one: the transient
//      row's synthetic descriptorHash (TransientElementwiseRow.h) resolves
//      through resolveKernelSpec exactly like a registered op's hash would,
//      so compileSegment/executeSegment never know the row is unregistered.
//
// EXPR coverage is complete: all 79 ExprOp ordinals are isolated, including
// ExprOp::REDUCE_POSITION (TransientElementwiseRow.cpp's
// buildReducePositionRow, a FIRST_MATCH REDUCTION row -- the one real
// production path that ever builds a REDUCE_POSITION node,
// ReduceContract.cpp's matchPositionProgram), BOUNDED_LOOP/LOOP_CARRIED/
// LOOP_RESULT (one shared bounded-loop row), the leaves
// POSITION_WORD/OUTPUT_COORD/INPUT_GATHER/INPUT_SHIFTED, and the full
// CONVERT/BITCAST cross-dtype matrix (addConversionMatrixDeclaration below:
// every (from, to) pair of the 13 non-FP8 storage types for CONVERT, every
// same-bit-width pair for BITCAST; dtypeLabel "<from>to<to>", additive beside
// the existing identity-only declaration/cells at dtypeLabel == storage's own
// short code). Tier 2's own CONVERSION_CELL mechanism
// (KernelPrimitiveConformance.h) establishes the reference lane as the oracle
// at the curated edge values of each pair (NaN/+-inf/saturating bounds/an
// unsigned target's upper half/...); this file's matrix runs every pair
// through every REGISTERED PRODUCTION LANE's real execution path against that
// oracle, at the same edge values (ConversionEdgeValues.h) ahead of the
// harness's ordinary structured sample values. A conversion is one shared
// composition over each lane's own convert and constant primitives, and what a
// lane assumes of those primitives is only tested at the type edges.
//
// TensorOp coverage (TransientElementwiseRow.cpp's
// transientPrimitiveTensorRow) reaches ALL 22 ordinals, each proven at
// construction time (this file's own assertRowRequestsTensorToken, called
// from buildProbeResultsLocked's TENSOR loop) to actually request the token
// it claims to isolate, via the same single-token-ablation-against-a-
// recording-table technique /tmp/primitive-closure-tensor.md's Tier 6
// TENSOR-closure derivation uses (ported here rather than called there:
// that mechanism's own helpers are anonymous-namespace in
// KernelPrimitiveConformance.cpp, not reusable across translation units).
// Seven row groups carry them (TransientElementwiseRow.cpp's TensorRowGroup):
// PLAIN_MAP (WIDEN/NARROW/BROADCAST/READ, delegating to the ExprOp::NEG row),
// GATHER (FILL/TAKE/OFFSET/SELECT/IOTA), SUM_REDUCE (REDUCE/CHUNK/LOOP/
// HALVES/BELOW/RESHAPE), ARGMAX_REDUCE (POSITIONS/PRECEDES),
// CONTRACT_MATMUL (CONTRACT), SCAN_WHEN (WHEN) and PAD_REDUCE (PAD, a SUM
// reduction over a rank-1 sample of 6 elements, which an expanded REDUCE
// pads to 8). PERMUTE/PREFIX/IOTA are
// structural prerequisites, never requireTokens() arguments themselves, so
// they are witnessed through the same groups' admission by composition: this
// file's closure probe runs three sweeps per reference lane presentation
// (plain EMIT, REDUCE/CONTRACT EXPANDed, READ/OFFSET/BELOW structurally
// EXPANDed from TensorLaneTable::structuralPrimitives) against BOTH
// RefWholeLane and RefStreamedLane, and ablating a structural prerequisite
// cascades to rejecting the token that needs it -- the identical
// single-token-ablation proof every directly named token uses.

#include <string>

namespace sd {
namespace kernelspec {
namespace reference {

// PRIMITIVE_TRANSIENT_PROBE <EXPR|TENSOR|ROWGRAPH> <primitive-name> <dtypeLabel> <transientRowName>
// (ROWGRAPH: one line per RowGraph composition probe, KernelPrimitiveConformance.h's rowGraphCompositionProbes;
// the primitive name is the probe's name, its cells run at F16, BF16, F32 and F64 and compare every real output.)
// one lane-INDEPENDENT declaration line per primitive this file isolates
// (transientPrimitiveRowSupported) -- the exact 4-field shape
// KernelPrimitiveAllLaneConformanceTest's TRANSIENT_PROBE_LINE regex and
// declaredPrimitiveGapsAreExplicit already expect, matched on family +
// primitive name alone (dtypeLabel/transientRowName are informational). The
// actual per-(lane, dtype) EXECUTION verdict (MATCH / MISMATCH:<byte> /
// DECLINED:<reason> / NOT_REGISTERED / THREW:<what> / NOT_RUN:<reason>) is a
// separate concern, read back one cell at a time through
// primitiveTransientProbeCell / kernelSpecPrimitiveLaneProbe instead of
// being folded into this bulk declaration text. Cached after the first call,
// like every other KernelPrimitiveConformance.cpp report. Appended into
// kernelSpecPrimitiveDeclarationReport()'s own text by
// NativeOps_dsp_shared.cpp, never by editing KernelPrimitiveConformance.cpp
// itself.
std::string formatPrimitiveTransientProbeReport();

// Every lane engine name this build's registeredLaneTables() carries,
// newline-joined, in registration order. Backs the
// kernelSpecPrimitiveProbeEngines() JNI entry so a Java-side parameterized
// test can enumerate lanes without re-deriving RowDispatch.h's own registry.
std::string primitiveTransientProbeEngines();

// One cell of formatPrimitiveTransientProbeReport(), looked up by
// (engine, family in {EXPR, TENSOR}, primitive name, dtype label) instead of
// walked in bulk. Backs the kernelSpecPrimitiveLaneProbe() JNI entry (one
// native call per JUnit parameterized case, rather than parsing the bulk
// report text from Java). Returns "NOT_RUN:no-such-cell" when the
// (engine, family, primitive, dtype) tuple names nothing this file probes --
// never silently empty.
std::string primitiveTransientProbeCell(const std::string& engine, const std::string& family,
                                        const std::string& primitive, const std::string& dtypeLabel);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVELANEPROBE_H
