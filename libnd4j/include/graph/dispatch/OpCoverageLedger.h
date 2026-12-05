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

// ADR-0151 section 3: the native execution ledger. Records, per process-global
// table, which (lane, identity, dtype, mode) cells actually ran during the
// current test -- "admitted" (KernelLaneCoverage's census) is never execution
// evidence; only this table is.
//
// Deliberately lightweight: NO <graph/kernelspec/KernelLaneCoverage.h>,
// <graph/NativeDynamicShapePlan.h> or KernelSpecRegistry include here -- those
// are heavy headers this one does not need. It does need the real
// sd::ops::DeclarableOp type (forward declarations are banned in this
// codebase), so it includes <ops/declarable/DeclarableOp.h>, which every
// DeclarableOp.cpp-adjacent translation unit already pays for.
//
// Recording is off by default and costs one relaxed atomic load when off --
// callers MUST check ledgerEnabled() before constructing any key/string, not
// rely on the record functions themselves to no-op cheaply.
//
// No sync CUDA APIs: every function here is host bookkeeping only (a mutex,
// an unordered_map, string concatenation). Nothing touches device memory,
// streams or events, so it is safe to call from a CUDA graph replay dispatch
// site without breaking capture/replay.

#ifndef LIBND4J_GRAPH_KERNELSPEC_OP_COVERAGE_LEDGER_H
#define LIBND4J_GRAPH_KERNELSPEC_OP_COVERAGE_LEDGER_H

#include <array/DataType.h>
#include <ops/declarable/DeclarableOp.h>

namespace sd {
namespace coverage {

/** dl4j.op-coverage.ledger cell "mode" values (ADR-0151 section 3 / op_coverage.py LEDGER_MODES). */
extern const char* const kModeEmit;
extern const char* const kModeSupply;
extern const char* const kModeNative;
/** The ledger's lane name for native (non-compiled-lane) op execution (op_coverage.py NATIVE_LANE). */
extern const char* const kNativeLane;

/** Whether recording is currently enabled. One relaxed atomic load. */
bool ledgerEnabled();

/** Enables or disables recording. Disabling does not clear the accumulated table. */
void setLedgerEnabled(bool enabled);

/** Clears the accumulated table without returning it. */
void clearLedger();

/**
 * Records one native (non-lane) DeclarableOp or LegacyOp execution.
 *
 * `probeDtype` must be the op's input-0 dtype, or output-0 for a zero-input op --
 * the same rule KernelLaneCoverage.cpp's native identity denominator uses for its
 * dtype mask, so the recorded cell can only ever name a dtype the census also
 * considers. Resolves `op`'s identity key through the shared functions in
 * KernelLaneCoverage.h (declarable primary name, or LegacyOp family + opNum via
 * nativeCoverageLegacyKeyIndex()); silently does nothing if `op` resolves to no
 * census identity, rather than inventing a key the census does not enumerate.
 *
 * `outputDtype` is the dtype output 0 is written at, or UNKNOWN when the execution
 * failed before output 0 had one. The cell's dtype key is
 * nativeCoverageCellKey(row, probeDtype, outputDtype) -- the census's own key
 * function -- so a row whose output type is a call argument (cast, bitcast,
 * ggml_dequantize) records its "<IN>><OUT>" pair and every other row its plain dtype.
 *
 * No-op when !ledgerEnabled().
 */
void recordOpExecution(sd::ops::DeclarableOp* op, sd::DataType probeDtype, sd::DataType outputDtype, bool failed,
                        const char* failureMessage);

/**
 * Records one legacy-op execution reached directly through the NativeOps
 * exec* JNI entry points (Java's Nd4j.exec(Op)/exec(ScalarOp)/exec(BroadcastOp)/
 * exec(ReduceOp)/exec(IndexAccumulation)/exec(Variance)/exec(RandomOp) and
 * their per-backend executioners), never through DeclarableOp::execute() --
 * that path is recorded by recordOpExecution() above and must not be
 * double-counted here.
 *
 * `familyCode` is a sd::graph::LegacyOpTypeCode value (LegacyOpTypeCodes.h);
 * the caller resolves it from the Java-side Op.Type before crossing the JNI
 * boundary, since only Java knows which legacy op class is executing.
 * `dtypeValue` is the sd::DataType ordinal (the same numeric convention
 * org.nd4j.linalg.api.buffer.DataType#toInt()/#fromInt(int) already uses for
 * every other JNI call that crosses a dtype), probed from the op's input 0
 * (or output 0 for a zero-input op) -- the same rule recordOpExecution()
 * uses. Resolves the identity through nativeCoverageLegacyKeyIndex(), the
 * same shared map recordOpExecution() uses for its LegacyOp family lookup, so
 * the two paths can never name a cell differently. Silently does nothing if
 * (familyCode, opNum) resolves to no census identity.
 *
 * No-op when !ledgerEnabled().
 */
void recordLegacyOpExecution(int familyCode, int opNum, int dtypeValue, bool failed,
                              const char* failureMessage);

/**
 * The op-timing identity of one execution of a legacy wrapper (every LegacyXxxOp). All of them construct their
 * descriptor as "LegacyOp", so the (name, hash) pair DeclarableOp::execute reads from the descriptor files every
 * transform, scalar, pairwise, broadcast, reduce, stats, index-reduce and random op under one op-timing row -- and,
 * for a wrapper Node.cpp built (descriptor hash never stamped), under one hash. A legacy op's real identity is its
 * (family, opNum): `label` is the census name of that pair ("<FAMILY>_<opNum>_<Functor>", from
 * nativeCoverageLegacyLabelFor -- the same enumeration recordOpExecution() keys the ledger with), `hash` is
 * graph::legacyOpIdentityHash(family, opNum) (the hash newLegacySlotOp stamps on a plan-owned wrapper, so a plan
 * and a Node-built wrapper of one op file under one row).
 *
 * `blockOpNum` is Context::opNum(): the op number the wrapper's own body runs (a negative value means the
 * wrapper's constructor number runs, exactly as validateAndExecute reads it). The family is the wrapper's concrete
 * type; a family that shares its wrapper class with an "_INT" sibling resolves through the sibling when the census
 * enumerates no such opNum in the primary family (the rule recordOpExecution() applies to its ledger key).
 *
 * Returns false -- `label` and `hash` untouched -- for any op that is not a legacy wrapper and for a (family,
 * opNum) the census enumerates no identity for. `label` points at a process-lifetime string.
 */
bool legacyOpTimingIdentity(sd::ops::DeclarableOp* op, int blockOpNum, const std::string*& label,
                            sd::LongType& hash);

/**
 * Records one compiled-lane (graph backend) cell execution directly: a segment
 * dispatch (first execution or CUDA-graph replay) that covers `identity` x
 * `dtype` on `lane`, in `mode` (kModeEmit or kModeSupply).
 *
 * Host-side bookkeeping only -- call this from the segment dispatch/replay call
 * site, never from inside a captured kernel body (replay re-runs no host code).
 *
 * No-op when !ledgerEnabled().
 */
void recordLaneCell(const char* lane, const char* identity, const char* dtype, const char* mode,
                     bool failed, const char* failureMessage);

/**
 * Drains the accumulated table as a dl4j.op-coverage.ledger `cells` JSON array
 * (same ownership pattern as kernelSpecCatalogReport(): a thread-local string,
 * valid until this thread's next call) and clears the table.
 */
const char* drainLedgerJson();

}  // namespace coverage
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_OP_COVERAGE_LEDGER_H
