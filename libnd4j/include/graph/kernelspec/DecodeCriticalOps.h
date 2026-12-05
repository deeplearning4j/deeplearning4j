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

#ifndef LIBND4J_GRAPH_KERNELSPEC_DECODECRITICALOPS_H
#define LIBND4J_GRAPH_KERNELSPEC_DECODECRITICALOPS_H

// The decode-critical op set (ADR-0151 section 9): the ops a transformer / VLM decode step executes, defined once,
// each with the evidence that put it in. The lane-coverage census (KernelLaneCoverage.cpp) and the row registry
// report (reference/KernelSpecRowRegistry.cpp) both read this one table; neither lists an op of its own.
//
// Evidence (DecodeCriticalEvidence), one rule for the whole table:
//   MEASURED     the op appears in an on-disk op-timing export (platform-tests/op-timing/*.csv) of a decode run
//   DERIVED      the op is in the default-configuration decode graph of EVERY decoder-only builder of the closure (the
//                nd4j-ggml LLaMA, Mistral, Phi, Gemma and LFM2 architectures), built by the builder itself or added
//                by a stage every decode runs
//   CONDITIONAL  anything narrower: an op only some builders emit, or only a model variant or a non-default
//                configuration (quantized KV cache, ModelOpt weights, a sampling filter, MoE routing, an MTP
//                predictor); the condition is the first words of the op's evidence text
// Paths (DecodeCriticalPath): every member is a DECODE op (the single-token decode graph runs it); MTP marks the ops
// the NextN predictor and the multi-position verify window also run, SPECULATIVE the ops the verify / commit loop
// and the prefix-select state restore of draft-token windows depend on.
//
// A member names a KernelSpec row by the row's own name. The set is resolved against the registered rows at report
// time (resolveDecodeCriticalSet), so each member lands in exactly one status:
//   ROW     a registered row of that own name: the census cells and the registry lines describe it
//   NO_ROW  no registered row: the op has no lane program in this build. That is an open gap, never a design choice
//           (ADR-0184 decisions 3 and 4): a missing capability is a primitive every lowering lane implements. The
//           summary states only whether a declarable op answers to the name
//   ALIAS   the name resolves to a row of a different own name: a defect of this table, counted in `problems=` and
//           failed by the platform-tests entry point; the reports themselves never throw on it
//
// Selection: a row selection of the census row sweep and of the registry report may hold the token
// kDecodeCriticalSelection. The token expands, inside the native call, to the own names of the members that have a
// row, so NativeOps and the JNI signatures stay unchanged. Any other token starting with '@' throws.
//
// Report lines. The census writes them (COVERAGE_ prefix, one grammar, read by tools/agent-workflow/coverage_tables.py)
// and the registry report appends the same block before KSREGISTRY_END:
//   COVERAGE_DECODE_CRITICAL <row> evidence=<MEASURED|DERIVED|CONDITIONAL> paths=<DECODE,MTP,SPECULATIVE> because=<text>
//       the marker: one line per member row of a selection, text to the end of the line. The registry report writes the
//       same fields as KSROW_DECODE_CRITICAL <row> ... directly under the row's KSROW line.
//   COVERAGE_DECODE_CRITICAL_SET members=<n> rows=<n> noRow=<n> alias=<n> measured=<n> derived=<n> conditional=<n>
//         problems=<n>
//   COVERAGE_DECODE_CRITICAL_NO_ROW <op> reason=NO_KERNELSPEC_ROW declarable=<yes|no>
//         evidence=<kind> paths=<paths> because=<text>
//   COVERAGE_DECODE_CRITICAL_ALIAS <op> rowName=<the own name the entry resolves to>
//   COVERAGE_DECODE_CRITICAL_LANE <lane> <dtype> cells=<n> admitted=<n> supplied=<n> native=<n> deferred=<n>
//         unverified=<n>
//       one per (registered lane, dtype): over the member rows that have a cell for the dtype, cells= counts those
//       cells (members= on the SET, LANE_TOTAL and END lines counts member rows, not cells) and the other fields say
//       how many are CENTRAL_TYPED_ADMISSION (admitted), SUPPLY (the native op runs as the lane's native region),
//       DECLINE (the lane declines and the native op runs: native), NATIVE_DEFERRED (deferred) and
//       DEVICE_BUILD_UNVERIFIED (unverified). Admission is CENTRAL_TYPED_ADMISSION alone; supplied is reported apart
//       and never added to it.
//   COVERAGE_DECODE_CRITICAL_LANE_TOTAL <lane> members=<n> implemented=<n> nativeRegion=<n> deviceUnverified=<n>
//         nativeDeferred=<n> native=<n> unswept=<n> noRow=<n> alias=<n>
//       per registered lane, the member rows by their COVERAGE_ROW state (the one rule rowCoverageState applies to
//       COVERAGE_ROW as well); unswept is a member row the lane swept no cell of, noRow the members without a row, alias
//       the members whose name is an alias of another row.
//       members = implemented + nativeRegion + deviceUnverified + nativeDeferred + native + unswept + noRow + alias.
//   COVERAGE_DECODE_CRITICAL_END members=<n> rows=<n> noRow=<n> alias=<n>
// Lanes this build does not compile have no line: the registry report names them NOT_IN_ARTIFACT, and the checkable-only
// lanes (ACL and NNAPI projections) keep their own COVERAGE_CHECKABLE_* lines.

#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

enum class DecodeCriticalEvidence : uint8_t { MEASURED = 0, DERIVED = 1, CONDITIONAL = 2 };

const char* decodeCriticalEvidenceName(DecodeCriticalEvidence evidence);

enum DecodeCriticalPath : uint8_t {
  DECODE_PATH_DECODE = 1,
  DECODE_PATH_MTP = 2,
  DECODE_PATH_SPECULATIVE = 4
};

// "DECODE,MTP" for a path mask; paths with no bit set give "-".
std::string decodeCriticalPathNames(uint8_t paths);

struct DecodeCriticalOp {
  const char* row;  // the KernelSpec row's own name
  DecodeCriticalEvidence evidence;
  uint8_t paths;  // DecodeCriticalPath bits
  const char* because;  // the evidence text: what measured or derived the op into the set
};

// The table, in the order the reports list it. One entry per op.
const std::vector<DecodeCriticalOp>& decodeCriticalOps();

// The entry of a row's own name; nullptr when the row is not a member.
const DecodeCriticalOp* findDecodeCriticalOp(const std::string& row);

enum class DecodeCriticalRowStatus : uint8_t { ROW = 0, NO_ROW = 1, ALIAS = 2 };

const char* decodeCriticalRowStatusName(DecodeCriticalRowStatus status);

struct DecodeCriticalMember {
  const DecodeCriticalOp* op = nullptr;
  DecodeCriticalRowStatus status = DecodeCriticalRowStatus::NO_ROW;
  const KernelSpec* row = nullptr;  // ROW only
  std::string aliasOf;              // ALIAS only: the own name of the row the entry resolves to
};

// Registers the built-in rows, then resolves every table entry against the registry (KernelSpecRegistry::find). Never
// throws on a table defect: the defect is the member's ALIAS status and a line of decodeCriticalSetProblems().
std::vector<DecodeCriticalMember> resolveDecodeCriticalSet();

// Every defect of the table itself: a repeated op, an empty evidence text, an empty path mask, an entry that is an
// alias of another row's name. Empty when the table is sound.
std::vector<std::string> decodeCriticalSetProblems();

// "evidence=<kind> paths=<paths> because=<text>": the fields both marker lines carry after the row name.
std::string decodeCriticalMarkerFields(const DecodeCriticalOp& op);

// The row-selection token of the decode-critical set.
extern const char* const kDecodeCriticalSelection;

// True when `rows` holds a set token (any element starting with '@').
bool rowSelectionHasSetToken(const std::set<std::string>& rows);

// `rows` with each set token replaced by the own names of that set's members that have a row; a selection without a
// token is returned unchanged. An unknown token, or a token that resolves no row, throws std::runtime_error: an empty
// result would read as "every row".
std::set<std::string> expandRowSelection(const std::set<std::string>& rows);

// The summary block of the header comment (COVERAGE_DECODE_CRITICAL_SET .. _END), for the whole set, from the census
// cells of the member rows (the shared process-wide cell cache: after a sweep this is a cache hit). Defined in
// impl/KernelLaneCoverage.cpp beside rowCoverageState, the one rule that turns a row's cells on a lane into its state.
std::string formatDecodeCriticalSummary();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_DECODECRITICALOPS_H
