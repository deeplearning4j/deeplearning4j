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

#ifndef LIBND4J_KERNELSPEC_LIBRARYSEMANTICSPROBE_H
#define LIBND4J_KERNELSPEC_LIBRARYSEMANTICSPROBE_H

#include <graph/kernelspec/ReduceContract.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// ADR-0159 G16: a delegation library's LibraryReduceSemantics (ReduceContract.h)
// is declared once per primitive and decided centrally by reduceMonoidLegality.
// When the library's documentation does not state a rule, the declaration is
// UNPROVEN and the primitive declines. This registry turns that declaration
// into something measured: a library registers a probe that runs its own
// reduction on the shared crafted slices below and returns the positions it
// wrote; the core classifies them against native's fold and reports the
// declared fact next to the measured one. A test then fails when the two
// disagree, so a declaration is promoted (or contradicted) by measurement,
// never left UNPROVEN by default.

// One slice the probe reduces, and the position the library wrote for it.
struct IndexReduceProbeSlice {
  std::vector<double> values;
  // True for a slice whose purpose is the NaN rule; false for a tie slice.
  bool nanTrial = false;
};

// Slices of one common length, reduced together as a {slices.size(), length}
// matrix along axis 1.
struct IndexReduceProbeBatch {
  int64_t length = 0;
  std::vector<IndexReduceProbeSlice> slices;
};

// The shared crafted inputs for an ARGMAX / ARGMIN probe: tie slices (every
// element equal; extremes at both ends; extremes spread across warp and block
// boundaries) and NaN slices (NaN before and after a unique extreme, an
// all-NaN slice, NaN interleaved), at lengths that straddle one warp, one
// block and many blocks. ARGMIN's slices mirror ARGMAX's by negation.
std::vector<IndexReduceProbeBatch> indexReduceProbeBatches(ReduceMonoid monoid);

// The fold native's IndexMax / IndexMin ran BEFORE ADR-0182
// (helpers/cpu/indexReductions.hpp): strict improvement on a -inf / +inf seed
// at position 0 -- the first extreme wins a tie, a NaN never wins, and a slice
// with nothing strictly better than the seed reports 0. It is the oracle for
// SKIPS_TO_IDENTITY (a library that matches only this rule) and the tie oracle
// over NaN-free slices; native's current NaN result is the first NaN's position.
int64_t skipNanIndexPosition(ReduceMonoid monoid, const std::vector<double>& values);

struct LibrarySemanticsMeasurement {
  std::string library;    // e.g. "cudnn"
  std::string primitive;  // e.g. "FLATTENED_INDICES"
  std::string version;    // the library's runtime version string
  ReduceMonoid monoid = ReduceMonoid::ARGMAX;
  DataType storage = DataType::FLOAT32;
  LibraryReduceSemantics declared;
  // FIRST / LAST (SKIPS_TO_IDENTITY / PROPAGATES) when every trial agreed
  // with that rule; UNPROVEN when the trials disagreed with every rule.
  LibraryReduceSemantics measured;
  int64_t trials = 0;
  // The first trial that ruled a candidate out, for the report.
  std::string evidence;
};

// Classifies the positions a library wrote against the tie and NaN rules,
// filling measured / trials / evidence. observed[r] holds one position per
// slice of batches[r % batches.size()], so a probe that repeats the whole
// batch list k times appends k * batches.size() entries in batch order.
void classifyIndexReduceProbe(ReduceMonoid monoid, const std::vector<IndexReduceProbeBatch>& batches,
                              const std::vector<std::vector<int64_t>>& observed,
                              LibrarySemanticsMeasurement& measurement);

using LibrarySemanticsProbe = std::vector<LibrarySemanticsMeasurement> (*)();

// Registered from a library's own translation unit (static initializer); the
// probe runs only when the report below is formatted.
bool registerLibrarySemanticsProbe(const char* library, LibrarySemanticsProbe probe);

// LIBRARY_SEMANTICS lines, one per measurement:
//   LIBRARY_SEMANTICS <library> <primitive> <monoid> <storage> version=<v>
//     declared_tie=<r> measured_tie=<r> declared_nan=<r> measured_nan=<r>
//     trials=<n> verdict=<MATCH|PROMOTE|CONTRADICTED> evidence=<text>
// PROMOTE: the declaration is UNPROVEN where the measurement proves a rule.
// CONTRADICTED: the declaration states a rule the measurement disproves.
// A probe that throws reports LIBRARY_SEMANTICS_ERROR <library> <message>.
// Every probe runs once per process; later calls return the cached text.
std::string formatLibrarySemanticsProbeReport();

const char* libraryTieRuleName(LibraryTieRule rule);
const char* libraryNanRuleName(LibraryNanRule rule);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LIBRARYSEMANTICSPROBE_H
