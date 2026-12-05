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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/LibrarySemanticsProbe.h>

#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {

struct RegisteredProbe {
  std::string library;
  LibrarySemanticsProbe probe = nullptr;
};

std::vector<RegisteredProbe>& probeRegistry() {
  static std::vector<RegisteredProbe> registry;
  return registry;
}

std::mutex& probeRegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

// Lengths straddling one warp (32), one 256-thread block, and many blocks, plus
// odd lengths so no slice is a whole number of any partition.
constexpr int64_t kProbeLengths[] = {7, 33, 257, 1025, 4099, 65537};

// The value an ARGMAX slice is built from, mirrored for ARGMIN.
double oriented(ReduceMonoid monoid, double value) { return monoid == ReduceMonoid::ARGMIN ? -value : value; }

// A strictly non-extreme filler that varies along the slice, so a tie is only
// ever between the positions a slice deliberately sets to the extreme.
double filler(int64_t position) { return static_cast<double>(position % 13) - 20.0; }

IndexReduceProbeSlice tieSlice(ReduceMonoid monoid, int64_t length, const std::vector<int64_t>& extremes) {
  IndexReduceProbeSlice slice;
  slice.values.resize(static_cast<size_t>(length));
  for (int64_t i = 0; i < length; ++i) slice.values[static_cast<size_t>(i)] = oriented(monoid, filler(i));
  for (int64_t position : extremes)
    if (position >= 0 && position < length) slice.values[static_cast<size_t>(position)] = oriented(monoid, 5.0);
  return slice;
}

IndexReduceProbeSlice nanSlice(ReduceMonoid monoid, int64_t length, const std::vector<int64_t>& nans,
                               int64_t extreme) {
  IndexReduceProbeSlice slice = tieSlice(monoid, length, {extreme});
  for (int64_t position : nans)
    if (position >= 0 && position < length)
      slice.values[static_cast<size_t>(position)] = std::numeric_limits<double>::quiet_NaN();
  slice.nanTrial = true;
  return slice;
}

// Native's fold over a NaN-free slice, returning the first and last position holding the winning value.
std::pair<int64_t, int64_t> firstAndLastExtreme(ReduceMonoid monoid, const std::vector<double>& values) {
  const int64_t first = skipNanIndexPosition(monoid, values);
  int64_t last = first;
  const double extreme = values.empty() ? 0.0 : values[static_cast<size_t>(first)];
  for (int64_t i = static_cast<int64_t>(values.size()) - 1; i > first; --i) {
    if (values[static_cast<size_t>(i)] == extreme) {
      last = i;
      break;
    }
  }
  return {first, last};
}

int64_t firstNaN(const std::vector<double>& values) {
  for (size_t i = 0; i < values.size(); ++i)
    if (std::isnan(values[i])) return static_cast<int64_t>(i);
  return -1;
}

std::string describeTrial(int64_t length, size_t slice, int64_t observed, const char* rule, int64_t expected) {
  std::ostringstream out;
  out << "length=" << length << "/slice=" << slice << ":observed=" << observed << ",ruled_out_" << rule
      << "(expected=" << expected << ")";
  return out.str();
}

}  // namespace

const char* libraryTieRuleName(LibraryTieRule rule) {
  switch (rule) {
    case LibraryTieRule::FIRST:
      return "FIRST";
    case LibraryTieRule::LAST:
      return "LAST";
    case LibraryTieRule::UNPROVEN:
    default:
      return "UNPROVEN";
  }
}

const char* libraryNanRuleName(LibraryNanRule rule) {
  switch (rule) {
    case LibraryNanRule::PROPAGATES:
      return "PROPAGATES";
    case LibraryNanRule::SKIPS_TO_IDENTITY:
      return "SKIPS_TO_IDENTITY";
    case LibraryNanRule::FIRST_NAN_EXACT:
      return "FIRST_NAN_EXACT";
    case LibraryNanRule::UNPROVEN:
    default:
      return "UNPROVEN";
  }
}

int64_t skipNanIndexPosition(ReduceMonoid monoid, const std::vector<double>& values) {
  const bool max = monoid != ReduceMonoid::ARGMIN;
  double current = max ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
  int64_t position = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    if (max ? v > current : v < current) {
      current = v;
      position = static_cast<int64_t>(i);
    }
  }
  return position;
}

std::vector<IndexReduceProbeBatch> indexReduceProbeBatches(ReduceMonoid monoid) {
  std::vector<IndexReduceProbeBatch> batches;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int64_t length : kProbeLengths) {
    IndexReduceProbeBatch batch;
    batch.length = length;
    const int64_t third = length / 3;
    const int64_t half = length / 2;

    // ── tie slices ──
    IndexReduceProbeSlice constant;
    constant.values.assign(static_cast<size_t>(length), oriented(monoid, 1.0));
    batch.slices.push_back(constant);
    // Every element the "seed" itself: native reports 0 because nothing is
    // strictly better than -inf (+inf for ARGMIN).
    IndexReduceProbeSlice seedOnly;
    seedOnly.values.assign(static_cast<size_t>(length),
                           oriented(monoid, -std::numeric_limits<double>::infinity()));
    batch.slices.push_back(seedOnly);
    batch.slices.push_back(tieSlice(monoid, length, {0, length - 1}));
    batch.slices.push_back(tieSlice(monoid, length, {third, 2 * third, length - 1}));
    batch.slices.push_back(tieSlice(monoid, length, {1, half}));
    std::vector<int64_t> strided;
    for (int64_t p = 31; p < length; p += 32) strided.push_back(p);
    if (strided.size() > 1) batch.slices.push_back(tieSlice(monoid, length, strided));
    std::vector<int64_t> blockEdges;
    for (int64_t p = 255; p < length; p += 256) blockEdges.push_back(p);
    if (blockEdges.size() > 1) batch.slices.push_back(tieSlice(monoid, length, blockEdges));

    // ── NaN slices ──
    batch.slices.push_back(nanSlice(monoid, length, {0}, half));
    batch.slices.push_back(nanSlice(monoid, length, {length - 1}, 1));
    if (length > 2) batch.slices.push_back(nanSlice(monoid, length, {half}, length - 2));
    std::vector<int64_t> everyThird;
    for (int64_t p = 0; p < length; p += 3)
      if (p != length - 2) everyThird.push_back(p);
    batch.slices.push_back(nanSlice(monoid, length, everyThird, length - 2));
    IndexReduceProbeSlice allNaN;
    allNaN.values.assign(static_cast<size_t>(length), nan);
    allNaN.nanTrial = true;
    batch.slices.push_back(allNaN);

    batches.push_back(std::move(batch));
  }
  return batches;
}

void classifyIndexReduceProbe(ReduceMonoid monoid, const std::vector<IndexReduceProbeBatch>& batches,
                              const std::vector<std::vector<int64_t>>& observed,
                              LibrarySemanticsMeasurement& measurement) {
  bool tieFirst = true, tieLast = true, nanSkips = true, nanFirstExact = true;
  bool sawTie = false, sawNaN = false;
  std::string tieEvidence, nanEvidence;
  int64_t trials = 0;
  for (size_t run = 0; run < observed.size(); ++run) {
    const IndexReduceProbeBatch& batch = batches[run % batches.size()];
    const std::vector<int64_t>& positions = observed[run];
    if (positions.size() != batch.slices.size())
      throw std::runtime_error("classifyIndexReduceProbe: a run reported " + std::to_string(positions.size()) +
                               " positions for " + std::to_string(batch.slices.size()) + " slices");
    for (size_t s = 0; s < batch.slices.size(); ++s) {
      const IndexReduceProbeSlice& slice = batch.slices[s];
      const int64_t got = positions[s];
      ++trials;
      if (!slice.nanTrial) {
        sawTie = true;
        const auto ends = firstAndLastExtreme(monoid, slice.values);
        if (got != ends.first && tieFirst) {
          tieFirst = false;
          if (tieEvidence.empty()) tieEvidence = describeTrial(batch.length, s, got, "FIRST", ends.first);
        }
        if (got != ends.second && tieLast) {
          tieLast = false;
          if (tieEvidence.empty()) tieEvidence = describeTrial(batch.length, s, got, "LAST", ends.second);
        }
      } else {
        sawNaN = true;
        const int64_t skip = skipNanIndexPosition(monoid, slice.values);
        if (got != skip && nanSkips) {
          nanSkips = false;
          if (nanEvidence.empty()) nanEvidence = describeTrial(batch.length, s, got, "SKIPS_TO_IDENTITY", skip);
        }
        // ADR-0182: native's position on a NaN slice IS the first NaN's, so matching it on every NaN slice
        // (an all-NaN slice included: first NaN = position 0) proves FIRST_NAN_EXACT.
        const int64_t firstNanPosition = firstNaN(slice.values);
        if (got != firstNanPosition && nanFirstExact) {
          nanFirstExact = false;
          if (nanEvidence.empty()) nanEvidence = describeTrial(batch.length, s, got, "FIRST_NAN_EXACT", firstNanPosition);
        }
      }
    }
  }
  measurement.trials = trials;
  measurement.measured.tie =
      !sawTie ? LibraryTieRule::UNPROVEN
              : tieFirst ? LibraryTieRule::FIRST : tieLast ? LibraryTieRule::LAST : LibraryTieRule::UNPROVEN;
  measurement.measured.nan = !sawNaN ? LibraryNanRule::UNPROVEN
                             : nanSkips ? LibraryNanRule::SKIPS_TO_IDENTITY
                             : nanFirstExact ? LibraryNanRule::FIRST_NAN_EXACT
                                             : LibraryNanRule::UNPROVEN;
  std::string evidence;
  if (measurement.measured.tie == LibraryTieRule::UNPROVEN && !tieEvidence.empty()) evidence = "tie:" + tieEvidence;
  if (measurement.measured.nan == LibraryNanRule::UNPROVEN && !nanEvidence.empty())
    evidence += (evidence.empty() ? "" : ";") + std::string("nan:") + nanEvidence;
  measurement.evidence = evidence.empty() ? "none" : evidence;
}

bool registerLibrarySemanticsProbe(const char* library, LibrarySemanticsProbe probe) {
  if (library == nullptr || probe == nullptr) return false;
  std::lock_guard<std::mutex> lock(probeRegistryMutex());
  probeRegistry().push_back({library, probe});
  return true;
}

namespace {

template <typename Rule>
const char* verdict(Rule declared, Rule measured) {
  if (declared == measured) return "MATCH";
  if (declared == Rule::UNPROVEN) return "PROMOTE";
  return "CONTRADICTED";
}

std::string runAllProbes() {
  std::vector<RegisteredProbe> probes;
  {
    std::lock_guard<std::mutex> lock(probeRegistryMutex());
    probes = probeRegistry();
  }
  std::ostringstream out;
  size_t measurements = 0;
  for (const RegisteredProbe& entry : probes) {
    try {
      for (const LibrarySemanticsMeasurement& m : entry.probe()) {
        ++measurements;
        const char* tieVerdict = verdict(m.declared.tie, m.measured.tie);
        const char* nanVerdict = verdict(m.declared.nan, m.measured.nan);
        const char* overall = std::string(tieVerdict) == "CONTRADICTED" || std::string(nanVerdict) == "CONTRADICTED"
                                  ? "CONTRADICTED"
                              : std::string(tieVerdict) == "PROMOTE" || std::string(nanVerdict) == "PROMOTE"
                                  ? "PROMOTE"
                                  : "MATCH";
        out << "LIBRARY_SEMANTICS " << m.library << " " << m.primitive << " " << reduceMonoidName(m.monoid) << " "
            << DataTypeUtils::asString(m.storage) << " version=" << m.version
            << " declared_tie=" << libraryTieRuleName(m.declared.tie)
            << " measured_tie=" << libraryTieRuleName(m.measured.tie)
            << " declared_nan=" << libraryNanRuleName(m.declared.nan)
            << " measured_nan=" << libraryNanRuleName(m.measured.nan) << " trials=" << m.trials
            << " verdict=" << overall << " evidence=" << m.evidence << "\n";
      }
    } catch (const std::exception& e) {
      out << "LIBRARY_SEMANTICS_ERROR " << entry.library << " " << e.what() << "\n";
    } catch (...) {
      out << "LIBRARY_SEMANTICS_ERROR " << entry.library << " a non-std::exception\n";
    }
  }
  out << "LIBRARY_SEMANTICS_TOTALS probes=" << probes.size() << " measurements=" << measurements << "\n";
  return out.str();
}

}  // namespace

std::string formatLibrarySemanticsProbeReport() {
  static std::once_flag once;
  static std::string report;
  std::call_once(once, [] { report = runAllProbes(); });
  return report;
}

}  // namespace kernelspec
}  // namespace sd
