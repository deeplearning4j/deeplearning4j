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

#ifndef LIBND4J_GRAPH_REFERENCE_KERNELSPECROWREGISTRY_H
#define LIBND4J_GRAPH_REFERENCE_KERNELSPECROWREGISTRY_H

// The KernelSpec row registry (ADR-0184): per row, what it is made of, which lowering lanes of this build take it and
// which vendor function serves it -- answered by the code dispatch itself runs, never a source re-parse:
//   form / kinds / primitives  summarizeRowProgram (KernelPrimitiveConformance.h), the row-facts derivation
//   lanes                      collectKernelLaneCoverageCells (KernelLaneCoverage.h), the admission census cells
//   vendors                    derivedDelegationCensus* (DerivedDelegationHelper.h), the eager delegation census
//
// Lines (one block per row, rows in name order):
//   KSREGISTRY artifact=<chip> rows=<n> lanes=<registered lanes,...|-> absentLanes=<lanes of other builds,...|->
//   KSROW <row> form=<BODY|RECIPE|NONE> kinds=<KIND[dtypes];...|-> region=<key[dtypes];...|->
//         bodyInputs=<n|-> outputs=<n> rows=<referenced rows,...|->
//       BODY    the row carries an ExprGraph body: a composition over ExprOps
//       RECIPE  a central program with no body: an op-shaped RowProgramKind whose program a C++ recipe builds
//       NONE    no central program; the next line says why
//   KSROW_NONE <row> <reason>
//   KSROW_PRIMITIVES <row> expr=<ExprOp,...|-> tensor=<TensorOp,...|-> tensorExpanded=<TensorOp,...|->
//         [exprIncomplete=<reason>]
//   KSROW_DECODE_CRITICAL <row> evidence=<MEASURED|DERIVED|CONDITIONAL> paths=<DECODE,MTP,SPECULATIVE> because=<text>
//       only for a row of the decode-critical op set (graph/kernelspec/DecodeCriticalOps.h), after the row's
//       KSROW_NONE / KSROW_PRIMITIVES line; the text runs to the end of the line.
//   KSROW_LANE <row> <lane> <verdict> <dtype,...> [cause=<cause>] [detail=<text>]
//       one line per (lane, verdict, cause) of this build's lanes; verdict is laneCoverageVerdictName (SUPPLY is the
//       native op running in the lane's segment, not a lowering). detail is the first cell's, last on the line.
//   KSROW_LANE <row> <lane> NOT_IN_ARTIFACT
//       a lowering lane this build does not compile; ask the build that does.
//   KSROW_VENDOR <row> <device> engine=<n> <DERIVED|HAND_WRITTEN> call=<api>:<entry> dtypes=<dtype,...|->
//   KSROW_VENDOR_DECLINE <row> <device> <dtype> <reason>
//   KSROW_VENDOR <row> NONE
//       no vendor of this build registers a helper for the row.
//   COVERAGE_DECODE_CRITICAL_SET .. COVERAGE_DECODE_CRITICAL_END
//       the decode-critical set's summary block, in the census grammar (DecodeCriticalOps.h): per registered lane and
//       dtype, how many member rows are admitted / supplied / native, and the members with no row. Only after a
//       selection that names the whole set (the token below).
//   KSREGISTRY_END rows=<n> body=<n> recipe=<n> none=<n>
//
// `rows` empty selects every row. A name that is not a registered row's own name (an alias, a misspelling) throws.
// The token "@decode-critical" (kDecodeCriticalSelection) selects the member rows of the decode-critical set that have a
// row in this build; any other "@" token throws.

#include <set>
#include <string>

namespace sd {
namespace kernelspec {
namespace reference {

std::string formatKernelSpecRowRegistry(const std::set<std::string>& rows);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_KERNELSPECROWREGISTRY_H
