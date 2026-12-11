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

#include <graph/reference/KernelPrimitiveConformance.h>

#include <graph/reference/ConversionEdgeValues.h>
#include <graph/reference/ReferenceArithmetic.h>
#include <graph/reference/ReferenceKernelLane.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <graph/reference/ReferenceTruthVerdict.h>
#include <graph/reference/ReferenceValue.h>

#include <array/NDArray.h>
#include <system/op_boilerplate.h>
#include <graph/Context.h>
#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/ContractionUlpBounds.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/OperandTypeSample.h>
#include <graph/kernelspec/ProgramPrimitives.h>
#include <graph/kernelspec/RowDispatch.h>
// The lane templates and, through FamilyStageHooks.h, the carried and scan stage hooks this suite
// instantiates on the reference lane.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RowGraphDispatch.h>
#include <graph/kernelspec/RuntimeScalar.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <helpers/BlasHelper.h>
#include <ops/declarable/OpRegistrator.h>

#include <helpers/logger.h>
#include <system/Environment.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// ── Tier 1: declaration catalog helpers ─────────────────────────────────────

void countVerdict(std::map<std::string, int>& totals, const std::string& verdict) {
  const size_t colon = verdict.find(':');
  const std::string key = colon == std::string::npos ? verdict : verdict.substr(0, colon);
  ++totals[key];
}

// The build budget and row filter of the primitive report this thread is building (formatPrimitiveDeclarationReport(
// budgetMs, rows), formatPrimitiveConformanceReport(budgetMs)); none outside such a build. A JNI call cannot be interrupted
// from Java, so a caller's timeout cannot stop a build: the build stops itself. check() throws once the build has run
// longer than its budget, naming the report, the section and the row and cell it was in; std::call_once rethrows and leaves
// its flag unset, so nothing half-built is cached. A budget of 0 is unbounded. The row filter (declaration report only)
// narrows the PRIMITIVE_CLOSURE / row-fact rows; empty is every registered row.
class ReportBuildScope;
thread_local const ReportBuildScope* tlActiveReportBuild = nullptr;

class ReportBuildScope {
 public:
  ReportBuildScope(const char* report, long long budgetMs, std::set<std::string> rows)
      : report_(report),
        budgetMs_(budgetMs),
        rows_(std::move(rows)),
        deadline_(std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs > 0 ? budgetMs : 0)),
        previous_(tlActiveReportBuild) {
    tlActiveReportBuild = this;
  }
  ~ReportBuildScope() { tlActiveReportBuild = previous_; }
  ReportBuildScope(const ReportBuildScope&) = delete;
  ReportBuildScope& operator=(const ReportBuildScope&) = delete;

  bool filtered() const { return !rows_.empty(); }
  bool includes(const std::string& row) const { return rows_.empty() || rows_.count(row) != 0; }
  void check(const char* section, const std::string& row, const std::string& cell) const {
    if (budgetMs_ <= 0 || std::chrono::steady_clock::now() < deadline_) return;
    std::string message = std::string("report ") + report_ + " exceeded its " + std::to_string(budgetMs_) +
                          " ms build budget in section " + section;
    if (!row.empty()) message += " at row " + row;
    if (!cell.empty()) message += " cell " + cell;
    THROW_EXCEPTION(message.c_str());
  }

 private:
  const char* report_;
  long long budgetMs_;
  std::set<std::string> rows_;
  std::chrono::steady_clock::time_point deadline_;
  const ReportBuildScope* previous_;
};

void checkReportBudget(const char* section, const std::string& row, const std::string& cell) {
  if (tlActiveReportBuild != nullptr) tlActiveReportBuild->check(section, row, cell);
}

bool reportIncludesRow(const std::string& row) {
  return tlActiveReportBuild == nullptr || tlActiveReportBuild->includes(row);
}

// REPORT_SECTION_MS <report> <section> <ms>: the host wall time one section of a report took to build (steady_clock
// only: no device query, no synchronization), appended to the report under a prefix no parser matches. A build that
// outlives its caller's timeout never returns its text, so each mark is also printed as it happens when the
// environment is verbose: the last line printed names the section still running.
class ReportSectionClock {
 public:
  ReportSectionClock(std::ostream& out, const char* report)
      : out_(out), report_(report), start_(std::chrono::steady_clock::now()) {}

  void mark(const char* section) {
    const auto now = std::chrono::steady_clock::now();
    const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count();
    out_ << "REPORT_SECTION_MS " << report_ << " " << section << " " << ms << "\n";
    if (sd::Environment::getInstance().isVerbose())
      sd_printf("REPORT_SECTION_MS %s %s %lld\n", report_, section, ms);
    start_ = now;
    checkReportBudget(section, "", "");
  }

 private:
  std::ostream& out_;
  const char* report_;
  std::chrono::steady_clock::time_point start_;
};

// REPORT_CELL_MS <row> <cell> total=<ms> sample=<ms> tokens=<ms> facts=<ms> exprColumns=<ms> checks=<ms> exprPaths=<ms>:
// the host wall time (steady_clock only) one census cell's derivation spent in each stage of the declaration report's
// program_table_closure_rowfacts section (probeRowClosurePaths, recordDtypeProgramPaths), printed when the environment
// is verbose and the cell took kReportCellMsFloor or more, so a section that outgrows its caller's timeout names the
// cells and the stage that hold the time. The report text is unchanged.
struct DerivationStageMs {
  long long sample = 0;
  long long tokens = 0;
  long long facts = 0;
  long long exprColumns = 0;
  long long checks = 0;
  long long exprPaths = 0;
};
constexpr long long kReportCellMsFloor = 250;

// REPORT_STAGE_MS / REPORT_ROW_MS (verbose only): program_table_closure_rowfacts' time summed over EVERY cell and
// row while the section builds, so the cells under kReportCellMsFloor, which together hold most of the section, and
// each row's work outside its cells are counted too. The report text is unchanged.
struct DerivationSectionTotals {
  struct Row {
    long long ms = 0;
    long long cells = 0;
    DerivationStageMs stages;
  };
  DerivationStageMs stages;
  long long cells = 0;
  std::map<std::string, Row> rows;
};
thread_local DerivationSectionTotals* tlDerivationTotals = nullptr;

void addDerivationStages(DerivationStageMs& into, const DerivationStageMs& from) {
  into.sample += from.sample;
  into.tokens += from.tokens;
  into.facts += from.facts;
  into.exprColumns += from.exprColumns;
  into.checks += from.checks;
  into.exprPaths += from.exprPaths;
}

long long derivationStagesSum(const DerivationStageMs& s) {
  return s.sample + s.tokens + s.facts + s.exprColumns + s.checks + s.exprPaths;
}

// Installs `totals` (null: nothing is summed) for the section's lifetime, whatever way it ends.
struct DerivationTotalsScope {
  explicit DerivationTotalsScope(DerivationSectionTotals* totals) { tlDerivationTotals = totals; }
  ~DerivationTotalsScope() { tlDerivationTotals = nullptr; }
  DerivationTotalsScope(const DerivationTotalsScope&) = delete;
  DerivationTotalsScope& operator=(const DerivationTotalsScope&) = delete;
};

// One row's wall time in the section, however its iteration ends (a `continue` included).
class DerivationRowTimer {
 public:
  explicit DerivationRowTimer(const std::string& row)
      : entry_(tlDerivationTotals == nullptr ? nullptr : &tlDerivationTotals->rows[row]),
        start_(std::chrono::steady_clock::now()) {}
  ~DerivationRowTimer() {
    if (entry_ != nullptr)
      entry_->ms +=
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_).count();
  }
  DerivationRowTimer(const DerivationRowTimer&) = delete;
  DerivationRowTimer& operator=(const DerivationRowTimer&) = delete;

 private:
  DerivationSectionTotals::Row* entry_;
  std::chrono::steady_clock::time_point start_;
};

void reportDerivationTotals(const DerivationSectionTotals& totals) {
  const DerivationStageMs& s = totals.stages;
  sd_printf("REPORT_STAGE_MS declaration program_table_closure_rowfacts cells=%lld sample=%lld tokens=%lld facts=%lld "
            "exprColumns=%lld checks=%lld exprPaths=%lld\n",
            totals.cells, s.sample, s.tokens, s.facts, s.exprColumns, s.checks, s.exprPaths);
  long long rowTotal = 0;
  std::vector<std::pair<long long, const std::string*>> ranked;
  for (const auto& kv : totals.rows) {
    rowTotal += kv.second.ms;
    ranked.emplace_back(kv.second.ms, &kv.first);
  }
  sd_printf("REPORT_STAGE_MS declaration program_table_closure_rowfacts rows=%zu rowTotal=%lld outsideCells=%lld\n",
            totals.rows.size(), rowTotal, rowTotal - derivationStagesSum(s));
  std::sort(ranked.begin(), ranked.end(),
            [](const std::pair<long long, const std::string*>& l, const std::pair<long long, const std::string*>& r) {
              return l.first != r.first ? l.first > r.first : *l.second < *r.second;
            });
  constexpr size_t kRankedRows = 25;
  for (size_t i = 0; i < ranked.size() && i < kRankedRows; ++i) {
    const DerivationSectionTotals::Row& row = totals.rows.at(*ranked[i].second);
    sd_printf("REPORT_ROW_MS %s total=%lld cells=%lld outsideCells=%lld sample=%lld tokens=%lld facts=%lld "
              "exprColumns=%lld checks=%lld exprPaths=%lld\n",
              ranked[i].second->c_str(), row.ms, row.cells, row.ms - derivationStagesSum(row.stages),
              row.stages.sample, row.stages.tokens, row.stages.facts, row.stages.exprColumns, row.stages.checks,
              row.stages.exprPaths);
  }
}

// The milliseconds since `since`, which then moves to now.
long long elapsedMsSince(std::chrono::steady_clock::time_point& since) {
  const auto now = std::chrono::steady_clock::now();
  const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count();
  since = now;
  return ms;
}

void reportCellStages(const std::string& row, const std::string& cell, const DerivationStageMs& stages,
                      std::chrono::steady_clock::time_point cellStart) {
  if (tlDerivationTotals != nullptr) {
    addDerivationStages(tlDerivationTotals->stages, stages);
    ++tlDerivationTotals->cells;
    DerivationSectionTotals::Row& entry = tlDerivationTotals->rows[row];
    addDerivationStages(entry.stages, stages);
    ++entry.cells;
  }
  if (!sd::Environment::getInstance().isVerbose()) return;
  const long long total =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - cellStart).count();
  if (total < kReportCellMsFloor) return;
  sd_printf("REPORT_CELL_MS %s %s total=%lld sample=%lld tokens=%lld facts=%lld exprColumns=%lld checks=%lld "
            "exprPaths=%lld\n",
            row.c_str(), cell.c_str(), total, stages.sample, stages.tokens, stages.facts, stages.exprColumns,
            stages.checks, stages.exprPaths);
}

// bit.second whose bit resolves (kernelDTypeBitToDataType) to `type`, or a
// synthetic "DTYPE_<ordinal>" label when `type` is not one of the bits this
// system enumerates (never silently dropped from the report).
std::string dtypeLabel(DataType type) {
  for (const auto& bit : kernelDTypeBitNames()) {
    if (kernelDTypeBitToDataType(bit.first) == type) return bit.second;
  }
  return "DTYPE_" + std::to_string(static_cast<int>(type));
}

// ── Tier 2: curated primitive probes ────────────────────────────────────────
//
// One minimal, name-verified existing KernelSpec row per primitive this suite
// targets (grep-confirmed against KernelSpecOpTable.cpp -- "igammac",
// "gather", "reduce_sum", "rms_norm_linear", "select", "maximum", "minimum"
// all resolve there). A probe whose row name does NOT resolve in a future
// rename reports DECLINED:no-such-row (formatPrimitiveConformanceReport
// below), never a silently-vanished cell.
struct PrimitiveProbe {
  const char* probeName;  // human label: <primitive-under-test>:<row>
  const char* rowName;    // KernelSpec row name (KernelSpecOpTable.cpp)
  DataType dtype;
  // The sample shape this probe's row is built at. Omitted (every probe
  // above) defaults to referenceProbeExtents()'s own [4, 64] "probe" extents
  // -- ProbeExtents{}'s in-class defaults already equal that function's
  // result exactly, so every pre-existing entry above is unchanged by this
  // field's addition. Set explicitly (uniformRows=1, uniformCols=<length>)
  // only by the SHORT_REDUCE_LENGTH probes below, which need an EXACT reduced
  // length instead of the fixed 256/111/1 (probe/odd/degenerate) this table
  // otherwise never varies.
  ProbeExtents extents{};
  // EXP_SCALED (sinh/cosh's magnitude branch) overwrites instance.inputs[0]
  // with these values instead of the generic [-2,2) fill, cycling if the
  // sample is longer. nullptr (every other probe): no overwrite.
  const double* inputValues = nullptr;
  size_t inputValueCount = 0;
  // MULTI_OUTPUT_REGION: poison every declared output before each path runs
  // and require both to have rebound every slot, instead of only hoping a
  // stale/unbound slot would show up as a bit mismatch.
  bool checkOutputBinding = false;
  // SCALAR_COMPARE: overwrites instance.slot.args.tArgs (both paths read the
  // same SlotArgs -- native directly, the reference lane through
  // admitKernelExpr's resolveScalarParam) with these values instead of the
  // row's own declared scalar defaults, cycling if the row has fewer tArgs
  // than this list. nullptr (every other probe): no overwrite.
  const double* tArgValues = nullptr;
  size_t tArgValueCount = 0;
  // LEAF_DIV: the second input's values, paired element by element with
  // inputValues (both cycle with the same period, so element i always holds
  // the pair (inputValues[i % n], input1Values[i % n])). nullptr: no overwrite.
  const double* input1Values = nullptr;
  size_t input1ValueCount = 0;
};

// ── LEAF_*: one probe per arithmetic / math leaf a composition is built from ──
//
// A row is only as exact as the leaves it composes. Each LEAF_* probe runs a
// row whose program is exactly one leaf (divide, sqrt, rsqrt, exp, log,
// lgamma, sin, cos, pow, fmod) on explicit operands that stress that leaf, so a lane
// whose leaf disagrees with the reference fails HERE, named by the leaf,
// instead of later inside whichever composite row first amplifies it
// (fused_gelu_bp's divide by e^88, igamma's 2000-step carried loop, rms_norm's
// per-row 1/sqrt, fused_rope's sin/cos). Operands are normal or exactly
// zero / infinite and every expected result is normal, zero or infinite, so a
// verdict measures the leaf itself, never a device's declared subnormal flush
// (FloatEnvironment), which these tables deliberately keep out of range.
// FMA has no single-leaf row; LEAF_DIV covers it, because the composed
// correctly-rounded divide's residual step is the FMA the lanes emit.
constexpr double kP2m23 = 1.0 / 8388608.0;           // 2^-23
constexpr double kP2m52 = 1.0 / 4503599627370496.0;  // 2^-52
constexpr double kP2_126 = 85070591730234615865843651857942052864.0;   // 2^126
constexpr double kP2_127 = 170141183460469231731687303715884105728.0;  // 2^127
constexpr double kP2m126 = 1.0 / kP2_126;                             // 2^-126, FLOAT32's smallest normal
constexpr double kExp88 = 1.6516362549940018e38;                      // sd_exp's cap e^88
constexpr double kInf = std::numeric_limits<double>::infinity();

// Paired (numerator, divisor): divisors at and beyond both ends of
// [2^-126, 2^126] (the range a device divide is specified for), sd_exp's cap,
// 1 + ulp, and ordinary values; every quotient normal, zero or infinite. The
// last two pairs divide by 1 - ulp/2 (the all-ones significand): 1 / (1 - 2^-p)
// is 1 + 2^-p + 2^-2p, just above the midpoint 1 + 2^-p, so it rounds up to
// 1 + 2^(1-p); a residual step whose correction rounds before it is added ties
// it to even, 1.0 (rsqrt(1 - 2^-24) on Vulkan).
constexpr double kLeafDivNumF32[] = {1.0,  -1.0, 2.0,  1.0,   10.0,  0.1,   1.0,  1.0,  3.0,  1e10, 1e10, -88.5,
                                     1e30, 3e38, 1.0,  1e-10, 1.0,   1e-20, 5.0,  -7.0, 123456.789, 100.0, 3e38,
                                     1.0,  kInf, 0.0,  -104.0, 7.0, 1.0, -3.0, 1.0, 1.0};
constexpr double kLeafDivDenF32[] = {3.0,   3.0,  3.0,  7.0,   7.0,  3.0,   10.0, 0.1,   1.0 + kP2m23, 1.5 * kP2_126,
                                     kP2_127, kExp88, 3e38, 3e38, kP2m126, 1.5 * kP2m126, 1e-30, kP2m126, 9.0, -11.0,
                                     0.7,   3e38, 0.5,  kInf, 3.0,  7.0,  kExp88, 1.0 + kP2m23,
                                     1.0 - kP2m23 / 2.0, 1.0 - kP2m23 / 2.0, 100.0, 1000.0};
constexpr double kLeafDivNumF64[] = {1.0,  -1.0, 2.0,  1.0,   10.0,  0.1,  1.0,  1.0,  3.0,  1e10, 1e10, -88.5,
                                     1.0,  1.0,  1e-290, 1.0, 1.0,  1e-300, 5.0, -7.0, 123456.789, 1e10, 1e308,
                                     1.0,  kInf, 0.0,  -1.5e16, 7.0, 1.0, -3.0, 1.0, 1.0};
constexpr double kLeafDivDenF64[] = {3.0,  3.0,   3.0,   7.0,   7.0,   3.0,  10.0, 0.1,  1.0 + kP2m52, 1.5 * kP2_126,
                                     kP2_127, kExp88, 3e38, 1e300, 1e10, kP2m126, 1e-300, 1e-10, 9.0, -11.0,
                                     0.7,  1e300, 0.5,  kInf,  3.0,  7.0,  kExp88, 1.0 + kP2m52,
                                     1.0 - kP2m52 / 2.0, 1.0 - kP2m52 / 2.0, 100.0, 1000.0};
constexpr size_t kLeafDivCount = sizeof(kLeafDivNumF32) / sizeof(kLeafDivNumF32[0]);
static_assert(sizeof(kLeafDivDenF32) / sizeof(double) == kLeafDivCount &&
                  sizeof(kLeafDivNumF64) / sizeof(double) == kLeafDivCount &&
                  sizeof(kLeafDivDenF64) / sizeof(double) == kLeafDivCount,
              "LEAF_DIV operand tables must pair element by element");

// Positive-domain leaves (sqrt, rsqrt, log): powers of two, 1 +- ulp, both
// ends of the normal range, zero and infinity.
constexpr double kLeafPositiveF32[] = {2.0, 3.0, 0.5, 5.0, 7.0, 10.0, 0.1, 1e-30, 1e30, 3e38, kP2m126, 1.0 + kP2m23,
                                       1.0 - kP2m23 / 2.0, 0.0, kInf, 1e-37, 123.456, 0.7, 1.9, 1e10, kExp88, 4.0};
constexpr double kLeafPositiveF64[] = {2.0, 3.0, 0.5, 5.0, 7.0, 10.0, 0.1, 1e-300, 1e300, 1e308, kP2m126, 1.0 + kP2m52,
                                       1.0 - kP2m52 / 2.0, 0.0, kInf, 1e-37, 123.456, 0.7, 1.9, 1e10, kExp88, 4.0};
// log on DOUBLE: the positive-domain operands plus the binary64 neighbours of
// Gamma(1/2) = sqrt(pi) and of Gamma(3/2) = sqrt(pi) / 2, the arguments the
// retired Cody lgamma took the log of. They stay as log probes in their own
// right; lgamma is now fdlibm's e_lgamma_r and no longer evaluates log(Gamma)
// (ADR-0179, "lgamma leaf").
constexpr double kLeafLogF64[] = {2.0, 3.0, 0.5, 5.0, 7.0, 10.0, 0.1, 1e-300, 1e300, 1e308, kP2m126, 1.0 + kP2m52,
                                  1.0 - kP2m52 / 2.0, 0.0, kInf, 1e-37, 123.456, 0.7, 1.9, 1e10, kExp88, 4.0,
                                  0x1.c5bf891b4ef67p+0, 0x1.c5bf891b4ef68p+0, 0x1.c5bf891b4ef69p+0,
                                  0x1.c5bf891b4ef6ap+0, 0x1.c5bf891b4ef6bp+0, 0x1.c5bf891b4ef6cp+0,
                                  0x1.c5bf891b4ef6dp+0, 0x1.c5bf891b4ef6ep+0, 0x1.c5bf891b4ef6fp+0,
                                  0x1.c5bf891b4ef6ap-1, 0x1.c5bf891b4ef6bp-1, 0x1.c5bf891b4ef6cp-1};
// exp: results normal or infinite (|x| <= 87 keeps FLOAT32's e^x normal).
constexpr double kLeafExpF32[] = {0.5, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 50.0, -50.0, 87.0, -87.0, 88.0,
                                  88.7, 0.1, -0.7, 1e-10, 20.5, -20.5, 89.5, 3.0};
constexpr double kLeafExpF64[] = {0.5, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 50.0, -50.0, 88.0, -88.0, 100.0,
                                  -100.0, 500.0, -500.0, 700.0, -700.0, 709.0, 0.1, -0.7};
// lgamma: near its zeros (1, 2), small and large positive, negative non-integers.
constexpr double kLeafLgammaF32[] = {0.5, 1.0, 2.0, 3.0, 1.5, 2.5, 10.0, 20.5, 100.0, 1e5,
                                     0.1, 1e-5, -0.5, -1.5, -2.5, 4.2, 7.7, 0.9, 1.1, 35.0};
constexpr double kLeafLgammaF64[] = {0.5, 1.0, 2.0, 3.0, 1.5, 2.5, 10.0, 20.5, 100.0, 1e5,
                                     0.1, 1e-5, -0.5, -1.5, -2.5, 4.2, 1e10, 1e100, 1.1, 35.0};
// sin / cos: small arguments and the range-reduction stress of large ones.
// The FLOAT32 tail is the rope sample's own angles, position * inverse
// frequency formed in float as native forms them (helpers/
// rotary_embedding_math.h, AccT = float): positions 1..3 times 1/10, 1/100,
// 1/1000 (width 8, base 10000).
constexpr double kLeafTrigF32[] = {0.5, 1.0, -1.0, 2.0, 3.14159274, 1.57079637, 6.28318548, 10.0, 100.0, 1000.0,
                                   1e4, 1e5, -1e5, 0.1, -0.7, 12345.678, 1e6, 3.0, 22.0, 355.0,
                                   static_cast<double>(2.0f * (1.0f / 10.0f)), static_cast<double>(3.0f * (1.0f / 10.0f)),
                                   static_cast<double>(1.0f / 100.0f), static_cast<double>(2.0f * (1.0f / 100.0f)),
                                   static_cast<double>(3.0f * (1.0f / 100.0f)), static_cast<double>(1.0f / 1000.0f),
                                   static_cast<double>(2.0f * (1.0f / 1000.0f)), static_cast<double>(3.0f * (1.0f / 1000.0f))};
constexpr double kLeafTrigF64[] = {0.5, 1.0, -1.0, 2.0, 3.141592653589793, 1.5707963267948966, 6.283185307179586,
                                   10.0, 100.0, 1e4, 1e5, -1e5, 0.1, -0.7, 1e6, 1e10, 1e15, 1e22, 22.0, 355.0};
// pow, paired (base, exponent): rope's theta^(-2i/d) frequencies (base 10000,
// exponents in [-1, 0)), square / cube roots, and moderate powers either side
// of 1; every result normal. The last three are the rope sample's own
// base^(2 * pair / width) at width 8 (fused_rope / rope divide scale by them):
// 10000^{1/4, 1/2, 3/4} are exactly 10, 100 and 1000, which powf returns exactly.
constexpr double kLeafPowBase[] = {10000.0, 10000.0, 10000.0, 10000.0, 2.0, 10.0,  0.5,  1.0001,
                                   3.0,     7.5,     1e-3,    100.0,   2.0, 1.5,   0.9,  500000.0,
                                   10000.0, 10000.0, 10000.0, 10000.0, 10000.0};
// ... then fused_qk_norm_rope's base^(-2 * pair / width) (ropeSelectedFrequency): 10000^{-1/4, -3/4}.
constexpr double kLeafPowExponent[] = {-0.0625, -0.5, -0.9375, -0.03125, 0.5,  -1.0 / 3.0, 2.5,   10000.0,
                                       7.0,     -2.25, 3.5,    0.3,      -20.0, 40.0,      100.0, -0.125,
                                       0.25,    0.5,   0.75,   -0.25,    -0.75};
constexpr size_t kLeafPowCount = sizeof(kLeafPowBase) / sizeof(kLeafPowBase[0]);
static_assert(sizeof(kLeafPowExponent) / sizeof(double) == kLeafPowCount,
              "LEAF_POW operand tables must pair element by element");
// fmod, paired (numerator, divisor): angles reduced by 2 pi and pi (rope's
// position * frequency), signed operands, and an exact large quotient; every
// result normal or zero.
constexpr double kLeafFmodNumerator[] = {100.0, 12345.678, -7.5, 1e10, 3.0,    1000.0,
                                         0.7,   -100.0,    6.5,  1e6,  22.0,   355.0};
constexpr double kLeafFmodDivisor[] = {6.2831855, 6.2831855, 2.0,  3.0,       7.0,       6.2831855,
                                       0.1,       6.2831855, -2.5, 6.2831855, 6.2831855, 3.14159274};
constexpr size_t kLeafFmodCount = sizeof(kLeafFmodNumerator) / sizeof(kLeafFmodNumerator[0]);
static_assert(sizeof(kLeafFmodDivisor) / sizeof(double) == kLeafFmodCount,
              "LEAF_FMOD operand tables must pair element by element");
template <size_t N>
constexpr size_t leafCount(const double (&)[N]) { return N; }

// EXP_SCALED:sinh/cosh's boundary-value sample (kProbes[] below), hoisted to
// file scope so PrimitiveProbe::inputValues can point at it directly instead
// of each probe row owning a copy.
constexpr double kExpScaledBoundaryValues[] = {87.0, -87.0, 88.5, -88.5, 89.0, -89.0, 89.3, -89.3};
constexpr size_t kExpScaledBoundaryValueCount = sizeof(kExpScaledBoundaryValues) / sizeof(kExpScaledBoundaryValues[0]);

// ── Tier 2b: composition probes (ADR-0156 RowGraph, dispatchRowGraph) ──────
//
// Unlike kProbes[] above (one registered KernelSpec row's own primitive),
// these graphs are never registered (no KernelSpec::composite wiring, no
// KernelSpecOpTable.cpp row): dispatchRowGraph (RowGraphDispatch.h) runs
// `graph` directly against a file-local KernelSpec carrying only `.name` --
// describeRowGraph/finishRowDispatch never read anything else off a
// synthetic spec -- and runRowGraphNatively (ReferenceLaneHarness.h) is the
// composite's own native ground truth, each node run through its own row
// (the exact mechanism rowGraphNativeReplayDisagreement already drives,
// generalized off plain input/output vectors since a composition probe has
// no registered row's sample to hold them). Each graph proves a lane
// correctly STAGES one op's result into the next op's operand across a real
// dependency, not just a single row in isolation.
constexpr LongType kRowGraphProbeM = 4, kRowGraphProbeK = 8, kRowGraphProbeN = 6, kRowGraphProbeR = 5;

// P1: matmul -> mul_scalar(0.5)
const RowGraph kP1MatmulMulScalarGraph = {
    "composition_p1_matmul_mul_scalar", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"matmul", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
        {"mul_scalar", {RowValue::node(0)}, RowValue::output(0), {}, {ArgBinding::literal(0.5)}, {}},
    },
};

// P1i: P1 over integer storage, scaled by 3 -- an integer mul_scalar casts its scalar to the storage type, so
// P1's 0.5 would zero every element and prove nothing about the contraction.
const RowGraph kP1IntMatmulMulScalarGraph = {
    "composition_p1i_matmul_mul_scalar_int", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"matmul", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
        {"mul_scalar", {RowValue::node(0)}, RowValue::output(0), {}, {ArgBinding::literal(3.0)}, {}},
    },
};

// P2: matmul -> add(node, c)
const RowGraph kP2MatmulAddGraph = {
    "composition_p2_matmul_add", /*realInputs=*/3, /*realOutputs=*/1, /*rank=*/2,
    {
        {"matmul", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
        {"add", {RowValue::node(0), RowValue::input(2)}, RowValue::output(0), {}, {}, {}},
    },
};

// P3: matmul -> reduce_sum(axis 1, keepDims) -> add_scalar(0.25)
const RowGraph kP3MatmulReduceSumAddScalarGraph = {
    "composition_p3_matmul_reduce_add_scalar", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"matmul", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
        {"reduce_sum", {RowValue::node(0)}, RowValue::node(1),
         {ArgBinding::literal(static_cast<LongType>(1))}, {}, {ArgBinding::literalBoolArg(true)}},
        {"add_scalar", {RowValue::node(1)}, RowValue::output(0), {}, {ArgBinding::literal(0.25)}, {}},
    },
};

// P4: gather(table, ids, axis 0) -> matmul(node, b)
const RowGraph kP4GatherMatmulGraph = {
    "composition_p4_gather_matmul", /*realInputs=*/3, /*realOutputs=*/1, /*rank=*/2,
    {
        {"gather", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literal(static_cast<LongType>(0))}, {}, {ArgBinding::literalBoolArg(false)}},
        {"matmul", {RowValue::node(0), RowValue::input(2)}, RowValue::output(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
    },
    /*inputRanks=*/{2, 1, 2},
};

// P5: reshape(a[M*K] -> [M,K]) -> multiply(node, c)
const RowGraph kP5ReshapeMultiplyGraph = {
    "composition_p5_reshape_multiply", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"reshape", {RowValue::input(0)}, RowValue::node(0),
         {ArgBinding::literal(static_cast<LongType>(kRowGraphProbeM)),
          ArgBinding::literal(static_cast<LongType>(kRowGraphProbeK))}, {}, {}},
        {"multiply", {RowValue::node(0), RowValue::input(1)}, RowValue::output(0), {}, {}, {}},
    },
    /*inputRanks=*/{1, 2},
};

// P6: mul_scalar(a, 3.0) -> mul_scalar(node, 1/3.0) -- proves scratch rounds to the output's own storage
const RowGraph kP6ScratchRoundingGraph = {
    "composition_p6_scratch_rounding", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"mul_scalar", {RowValue::input(0)}, RowValue::node(0), {}, {ArgBinding::literal(3.0)}, {}},
        {"mul_scalar", {RowValue::node(0)}, RowValue::output(0), {}, {ArgBinding::literal(1.0 / 3.0)}, {}},
    },
};

// P7: matmul -> reduce_max(axis 1, keepDims) -- a REDUCTION row other than
// reduce_sum, dispatched through a RowGraph node. Exercises classifyRowGraphNode's
// contract-based REDUCE classification and stagedReducePart's dispatch through the
// node's OWN row identity (RowDispatchSelect.cpp) rather than the old reduce_sum-only
// identity lookup: a lane that silently fell back to summing instead of taking the
// max would MISMATCH here, not just DECLINE.
const RowGraph kP7MatmulReduceMaxGraph = {
    "composition_p7_matmul_reduce_max", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"matmul", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false), ArgBinding::literalBoolArg(false)},
         {ArgBinding::literal(1.0)}, {}},
        {"reduce_max", {RowValue::node(0)}, RowValue::output(0),
         {ArgBinding::literal(static_cast<LongType>(1))}, {}, {ArgBinding::literalBoolArg(true)}},
    },
};

// P8: mul_scalar(a, 2.0) -> output(0) [node 0, bound to the graph's FIRST real
// output]; add_scalar(node(0), 0.5) -> output(1) [node 1, bound to the graph's
// SECOND real output] -- node 1's operand names node 0 AFTER node 0 is already
// bound to a real output, the exact shape kDoraMatmulBackwardGraph needed a
// relay node to work around before RowGraphOperandValue's real-output tier
// existed (RowGraph.h's RowValue::Kind::NODE doc; RowDispatch.h's
// matmulOperandIsRealOutput/matmulRealOutputIndex/matmulRealOutputEncode;
// RowDispatchTemplates.h's real-output RangeSource branches in the
// matmulPartOf and REDUCE emission blocks; RowGraphWalk.h recording
// `nodes[i]` unconditionally). Node 1's own result is now bound to real
// output 1 -- CompositionProbe/buildRowGraphProbeInstance (ReferenceSampleInstance.h,
// RowDispatchDescribe.cpp) build one real output per outputShapes entry, so
// both the real-output-bound producer (output 0) and its downstream reader
// (output 1) are externally checkable: a lane that resolves the real-output
// read via a wrong/unrounded value, or skips the read and recomputes from the
// un-stored 2.0*x instead of the stored output 0, MISMATCHes output 1 against
// native here (native computes output 1 by running add_scalar over the SAME
// stored output-0 tensor, at that tensor's own storage rounding) instead of
// merely proving the read resolves without being declined or crashing.
const RowGraph kP8OutputReadbackGraph = {
    "composition_p8_output_readback", /*realInputs=*/1, /*realOutputs=*/2, /*rank=*/2,
    {
        {"mul_scalar", {RowValue::input(0)}, RowValue::output(0), {}, {ArgBinding::literal(2.0)}, {}},
        {"add_scalar", {RowValue::node(0)}, RowValue::output(1), {}, {ArgBinding::literal(0.5)}, {}},
    },
};

// P12: mul_scalar(x, 2.0) -> scratch; reduce_max(node(0), axis 1, keepDims) -> output(0). A REDUCE-family
// staged part (stagedReducePart) writing a real output as part 1 over one real output -- P7's shape with
// no GEMM, so the reference pair reaches the REDUCE stage. The part names its real output through
// MatmulAddressing::outputIndex and its outSlot its own output 0 (rebaseStagedReducePart); a part that
// wired output stage.part (1, past the row's one output) or wrote outSlot's unresolved slot THROWs here.
// Pc1 / Pc2 (ADR-0194 BOUND_WORDS x RowGraph, ruling 3e999c05): clipbyvalue(x, lo, hi) as one row-call node. Pc1's
// bounds are graph literals, constants of the composite, so its part bakes them (RowDispatchSelect.cpp's
// bakeRowCallBoundWords) and every cell must MATCH the graph's native replay. Pc2 is the same clip with each bound a
// live parent tArg (its fallback the same value): no per-part BOUND_WORDS stager exists, so every cell must be
// DECLINED with the parentTArg reason, never MATCH through a baked live value. The deterministic [-4, 4] fill crosses
// both bounds.
const RowGraph kPc1ClipLiteralBoundsGraph = {
    "composition_pc1_clip_literal_bounds", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"clipbyvalue", {RowValue::input(0)}, RowValue::output(0), {},
         {ArgBinding::literal(-1.5), ArgBinding::literal(2.0)}, {}},
    },
};
const RowGraph kPc2ClipParentBoundsGraph = {
    "composition_pc2_clip_parent_targ_bounds", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"clipbyvalue", {RowValue::input(0)}, RowValue::output(0), {},
         {ArgBinding::parentTArg(0, -1.5), ArgBinding::parentTArg(1, 2.0)}, {}},
    },
};

const RowGraph kP12MulScalarReduceMaxGraph = {
    "composition_p12_mul_scalar_reduce_max", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"mul_scalar", {RowValue::input(0)}, RowValue::node(0), {}, {ArgBinding::literal(2.0)}, {}},
        {"reduce_max", {RowValue::node(0)}, RowValue::output(0),
         {ArgBinding::literal(static_cast<LongType>(1))}, {}, {ArgBinding::literalBoolArg(true)}},
    },
};

// ── The three ADR-0184 building-block probes (U7 rowgraph-loop). ──

// P9: LOOP(x += one, 3 rounds) == x + 3*one. The body is SELF-CONTAINED
// (RowGraph.h's LOOP doc): real input 0 is the carried state, real input 1
// the parent-passed addend; one `add` call per round. The parent's LOOP node
// carries {x, one} with carriedInputs 1, no ordinal input, a LITERAL trip
// count of 3, and stores the final carried state into real output 0.
const RowGraph kP9LoopAddBodyGraph = {
    "composition_p9_loop_add_body", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"add", {RowValue::input(0), RowValue::input(1)}, RowValue::output(0), {}, {}, {}},
    },
};
const RowGraph kP9LoopAddGraph = {
    "composition_p9_loop_add", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"", {RowValue::input(0), RowValue::input(1)}, RowValue::output(0),
         {ArgBinding::literal(static_cast<LongType>(3))}, {}, {}, RowGraphNode::Kind::LOOP, {kP9LoopAddBodyGraph}, 1,
         1, -1},
    },
};
const RowGraph kP9LoopAddEquivalentGraph = {
    "composition_p9_loop_add_equivalent", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"add", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0), {}, {}, {}},
        {"add", {RowValue::node(0), RowValue::input(1)}, RowValue::node(1), {}, {}, {}},
        {"add", {RowValue::node(1), RowValue::input(1)}, RowValue::output(0), {}, {}, {}},
    },
};

// P10: STORE_AT(add_scalar(x, 0.5), at {0,0}) into a one-element output ==
// add_scalar(x, 0.5) written directly. A one-element output is the whole
// store: every element of the output is the stored cell, so the two native
// replays compare bit for bit with no uninitialized-remainder ambiguity.
const RowGraph kP10StoreAtGraph = {
    "composition_p10_store_at", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"add_scalar", {RowValue::input(0)}, RowValue::node(0), {}, {ArgBinding::literal(0.5)}, {}},
        {"", {RowValue::node(0)}, RowValue::output(0), {}, {}, {}, RowGraphNode::Kind::STORE_AT, {}, 0, 0, -1,
         {ArgBinding::literal(static_cast<LongType>(0)), ArgBinding::literal(static_cast<LongType>(0))}},
    },
};
const RowGraph kP10StoreAtEquivalentGraph = {
    "composition_p10_store_at_equivalent", /*realInputs=*/1, /*realOutputs=*/1, /*rank=*/2,
    {
        {"add_scalar", {RowValue::input(0)}, RowValue::output(0), {}, {ArgBinding::literal(0.5)}, {}},
    },
};

// ADR-0205 P16: LOOP carrying state c initialized to x (`[1, 2]`), adding `step` (`[1, 2]`) each round,
// and storing each round's updated slice into parent output 0 at `{ROUND_ORDINAL, 0}` via slice STORE_AT.
const RowGraph kP16LoopSliceStoreBodyGraph = {
    "composition_p16_loop_slice_store_body", /*realInputs=*/3, /*realOutputs=*/1, /*rank=*/2,
    {
        {"add", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0), {}, {}, {}},
        {"identity", {RowValue::node(0)}, RowValue::output(0), {}, {}, {}},
        {"", {RowValue::node(0)}, RowValue::output(0), {}, {}, {}, RowGraphNode::Kind::STORE_AT, {}, 0, 0, -1,
         {ArgBinding::roundOrdinal(), ArgBinding::literal(static_cast<LongType>(0))}},
    },
};
const RowGraph kP16LoopSliceStoreGraph = {
    "composition_p16_loop_slice_store", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literal(static_cast<LongType>(2))}, {}, {}, RowGraphNode::Kind::LOOP,
         {kP16LoopSliceStoreBodyGraph}, /*carriedInputs=*/1, /*carriedOutputs=*/1, /*ordinalInput=*/2},
    },
};

// Q2 ruling C: ArgBinding typeMaximum, the bound of real output 0's symmetric grid (the codes' qmax) as the accumulator
// of real input 0 holds it, read by every lane as an ordinary tArg scalar leaf. Output 1 = x * qmax at the probe dtype
// (the leaf's value itself); output 0 = the codes, cast(clipbyvalue(x * qmax, -qmax, qmax)) (the leaf as a clamp's two
// bounds, negated and not). The extent rule states the binding's domain with native's own reason.
std::string typeMaximumProbeExtent(const OperandExtentCall& call) {
  if (call.inputTypes == nullptr || call.outputTypes == nullptr) return "the call wires no operand types";
  double bound = 0.0;
  return rowGraphTypeMaximumDefect(ArgBinding::typeMaximumOfOutput(0, {0}), *call.inputTypes, *call.outputTypes, bound);
}
RowGraph buildTypeMaximumProbeGraph() {
  RowGraph graph = {
      "composition_c_type_maximum", /*realInputs=*/1, /*realOutputs=*/2, /*rank=*/2,
      {
          {"mul_scalar", {RowValue::input(0)}, RowValue::output(1), {}, {ArgBinding::typeMaximumOfOutput(0, {0})}, {}},
          {"mul_scalar", {RowValue::input(0)}, RowValue::node(1), {}, {ArgBinding::typeMaximumOfOutput(0, {0})}, {}},
          {"clipbyvalue", {RowValue::node(1)}, RowValue::node(2), {},
           {ArgBinding::typeMaximumOfOutput(0, {0}, /*negative=*/true), ArgBinding::typeMaximumOfOutput(0, {0})}, {}},
          {"cast", {RowValue::node(2)}, RowValue::output(0), {ArgBinding::typeOfOutput(0)}, {}, {}},
      },
  };
  graph.operandExtent = &typeMaximumProbeExtent;
  return graph;
}
const RowGraph kTypeMaximumProbeGraph = buildTypeMaximumProbeGraph();
// |x| up to 2, so x * qmax leaves the grid and the clamp engages at both bounds; zeros of both signs.
const std::vector<double> kTypeMaximumProbeValues = {0.5,  -1.25, 1.0,   -1.0, 0.0,    -0.0, 0.75, -0.125,
                                                     1.5,  -1.5,  0.25,  -0.5, 0.0625, 2.0,  -2.0, 0.9921875};

// Q2 graph 3 (fused_norm_quantize) stated values: a gamma and a beta of eight features with both signs, a zero of each
// sign and a non-unit magnitude; and a gamma of tiny values, so a HALF row scale (amax / 127 near 1e-9) rounds to 0 in
// the scales' type and native's zero-scale rule (+0 codes) is the path taken.
const std::vector<double> kFusedNormGamma8 = {1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 1.25, -2.0};
const std::vector<double> kFusedNormBeta8 = {0.5, -0.25, 0.0, -0.0, 1.0, -1.0, 0.125, 2.0};
const std::vector<double> kFusedNormTinyGamma8 = {1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7};

// C's native witness: the typeMaximum rule against the op whose bound it states. For every code type and the three
// input dtypes whose accumulators differ (HALF and FLOAT32 accumulate in FLOAT32, DOUBLE in DOUBLE), the rule's verdict
// next to whether native fused_norm_quantize RUNS with those codes (its D_ARG and its codes output); AGREE when the
// rule binds exactly the cells native runs. One line per cell:
//   TYPE_MAXIMUM_CELL <codes> <input> <AGREE|DISAGREE> <BOUND:<qmax>|REJECT> <RAN|THREW|EXCLUDED> [<reason>]
void reportTypeMaximumCells(std::ostream& out) {
  const DataType codeTypes[] = {DataType::BOOL,   DataType::INT8,     DataType::UINT8,  DataType::INT16,
                                DataType::UINT16, DataType::INT32,    DataType::UINT32, DataType::INT64,
                                DataType::UINT64, DataType::HALF,     DataType::BFLOAT16, DataType::FLOAT32,
                                DataType::DOUBLE, DataType::FLOAT8,   DataType::FLOAT8_E5M2};
  const DataType inputTypes[] = {DataType::HALF, DataType::FLOAT32, DataType::DOUBLE};
  const std::vector<double> values = {0.5, -1.25, 1.0, -1.0, 0.25, 2.0, -0.75, 0.125};
  const auto oneLine = [](std::string text) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    return text;
  };
  for (const DataType input : inputTypes) {
    for (const DataType codes : codeTypes) {
      double bound = 0.0;
      const std::string defect =
          rowGraphTypeMaximumDefect(ArgBinding::typeMaximumOfOutput(0, {0}), {input}, {codes}, bound);
      std::string rule = "REJECT";
      if (defect.empty()) {
        std::ostringstream text;
        text.precision(17);
        text << "BOUND:" << bound;
        rule = text.str();
      }
      std::string native = "EXCLUDED";
      std::string nativeReason;
#if NOT_EXCLUDED(OP_fused_norm_quantize)
      ::sd::ops::DeclarableOp* op = ::sd::ops::OpRegistrator::getInstance().getOperation("fused_norm_quantize");
      std::vector<NDArray*> arrays;
      if (op == nullptr) {
        native = "THREW";
        nativeReason = "fused_norm_quantize is not a registered op";
      } else {
        try {
          LaunchContext* launch = LaunchContext::defaultContext();
          std::vector<LongType> rowsShape = {2, 4};
          std::vector<LongType> featureShape = {4};
          std::vector<LongType> scaleShape = {2};
          NDArray* x = new NDArray('c', rowsShape, input, launch);
          arrays.push_back(x);
          for (size_t i = 0; i < values.size(); ++i) writeDoubleElement(x, static_cast<LongType>(i), values[i]);
          NDArray* gamma = new NDArray('c', featureShape, input, launch);
          arrays.push_back(gamma);
          NDArray one = runtimeScalar(1.0, input, launch);
          gamma->assign(&one);
          NDArray* quantized = new NDArray('c', rowsShape, codes, launch);
          arrays.push_back(quantized);
          NDArray* scales = new NDArray('c', scaleShape, input, launch);
          arrays.push_back(scales);
          ::sd::graph::Context ctx(1);
          ctx.setInputArray(0, x);
          ctx.setInputArray(1, gamma);
          ctx.setOutputArray(0, quantized);
          ctx.setOutputArray(1, scales);
          ctx.setIArguments(std::vector<LongType>{0});
          ctx.setDArguments(std::vector<DataType>{codes});
          ctx.allowHelpers(false);
          const Status status = op->execute(&ctx);
          native = status == Status::OK ? "RAN" : "THREW";
          if (status != Status::OK)
            nativeReason = "fused_norm_quantize returned native status " + std::to_string(static_cast<int>(status));
        } catch (const std::exception& e) {
          native = "THREW";
          nativeReason = e.what();
        }
      }
      for (NDArray* array : arrays) delete array;
#endif
      const bool agree = defect.empty() ? native == "RAN" : native == "THREW";
      out << "TYPE_MAXIMUM_CELL " << DataTypeUtils::asString(codes) << " " << DataTypeUtils::asString(input) << " "
          << (agree ? "AGREE" : "DISAGREE") << " " << rule << " " << native;
      const std::string reason = oneLine(!defect.empty() ? defect : nativeReason);
      if (!reason.empty()) out << " " << reason;
      out << "\n";
    }
  }
}

// P11: KEYED_FOLD(values[V], keys[V] INT64, 3 classes, key axis 0) -> the
// per-class fold row, reshaped to [3]. The keys come straight from a
// fixed-dtype INT64 probe input within [0, 3) (fixedDtypeRange). There is no
// hand-unrolled equivalent: keyed selection is not row-composition, so this
// probe's verdict is its native replay running plus the dispatch's named
// carrier decline until UNIT 3 routes a carried row onto the machinery.
const RowGraph kP11KeyedFoldGraph = {
    "composition_p11_keyed_fold", /*realInputs=*/2, /*realOutputs=*/1, /*rank=*/2,
    {
        {"", {RowValue::input(0), RowValue::input(1)}, RowValue::node(0),
         {ArgBinding::literal(static_cast<LongType>(3)), ArgBinding::literal(static_cast<LongType>(0))}, {}, {},
         RowGraphNode::Kind::KEYED_FOLD, {}, 0, 0, -1},
        {"reshape", {RowValue::node(0)}, RowValue::output(0), {ArgBinding::literal(static_cast<LongType>(3))}, {}, {}},
    },
    /*inputRanks=*/{1, 1},
};

// ── ADR-0184 D2: the multi-result node ──
// One swish_mul_bp call -- a two-result MAP row (dL/dx, dL/dy), both pointwise
// at x's shape when y and dL/dz share it -- as ONE node. P13 writes both
// results to real outputs; P14 writes result 0 to a real output and reads
// result 1 from its scratch in a later node (RowValue::nodeResult); P15 is the
// mirror (result 0 in scratch, read later; result 1 a real output), so both
// sink kinds are proved at both result positions. The node's moreResults is
// set after the positional declaration (it is the struct's last member).
RowGraphNode swishMulBpTwoResultNode(RowValue first, RowValue second) {
  RowGraphNode node{"swish_mul_bp", {RowValue::input(0), RowValue::input(1), RowValue::input(2)}, first, {}, {}, {}};
  node.moreResults = {second};
  return node;
}

const RowGraph kP13TwoResultGraph = {
    "composition_p13_two_results", /*realInputs=*/3, /*realOutputs=*/2, /*rank=*/2,
    {swishMulBpTwoResultNode(RowValue::output(0), RowValue::output(1))},
};

const RowGraph kP14ResultOneReadGraph = {
    "composition_p14_result_one_read", /*realInputs=*/3, /*realOutputs=*/2, /*rank=*/2,
    {
        swishMulBpTwoResultNode(RowValue::output(0), RowValue::nodeResult(0, 1)),
        {"mul_scalar", {RowValue::nodeResult(0, 1)}, RowValue::output(1), {}, {ArgBinding::literal(3.0)}, {}},
    },
};

const RowGraph kP15ResultZeroReadGraph = {
    "composition_p15_result_zero_read", /*realInputs=*/3, /*realOutputs=*/2, /*rank=*/2,
    {
        swishMulBpTwoResultNode(RowValue::node(0), RowValue::output(1)),
        {"mul_scalar", {RowValue::node(0)}, RowValue::output(0), {}, {ArgBinding::literal(3.0)}, {}},
    },
};

// Q2 bitcast witness: real input 0's INT8 bytes reinterpreted as FLOAT8 (E4M3) and back (real output 0), and as
// FLOAT8_E5M2 and back (real output 1). Each bitcast is a same-width reinterpretation (its own BUFFER_BYTES program,
// never an alias that converts), so every byte -- the FP8 NaN codes 0x7F / 0xFF, E5M2's 0x7D / 0xFD, the signed
// zeros -- must come back bit for bit on every lane.
const RowGraph kQ2BitcastFp8BytesGraph = {
    "composition_q2_bitcast_fp8_bytes", /*realInputs=*/1, /*realOutputs=*/2, /*rank=*/2,
    {
        {"bitcast", {RowValue::input(0)}, RowValue::node(0),
         {ArgBinding::literal(static_cast<LongType>(DataType::FLOAT8))}, {}, {}},
        {"bitcast", {RowValue::node(0)}, RowValue::output(0), {ArgBinding::literal(static_cast<LongType>(DataType::INT8))},
         {}, {}},
        {"bitcast", {RowValue::input(0)}, RowValue::node(2),
         {ArgBinding::literal(static_cast<LongType>(DataType::FLOAT8_E5M2))}, {}, {}},
        {"bitcast", {RowValue::node(2)}, RowValue::output(1), {ArgBinding::literal(static_cast<LongType>(DataType::INT8))},
         {}, {}},
    },
};

// The dtypes every Q2 probe runs at (the four float storages; CompositionProbe::dtypes' default, stated because the
// probe rows set the fields after it).
const std::vector<DataType> kQ2ProbeDtypes = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE};
// Every Q2 quantize composite's outputs: INT8 codes, FLOAT32 scales.
const std::vector<DataType> kQ2CodesAndScales = {DataType::INT8, DataType::FLOAT32};
const double kQ2Nan = std::numeric_limits<double>::quiet_NaN();
const double kQ2Inf = std::numeric_limits<double>::infinity();
// The Q2 exceptional rows (coordinator ruling A(i)): row 0 finite; row 1 NaN-first (its first NaN, at column 1, ahead
// of the larger 100 -- the NaN must win the fold -- and a second NaN later); row 2 only +-0 (alternating signs: the
// fold keeps its first element's stored magnitude, the scale is 1 and the codes keep each zero's sign); row 3 -inf
// (an infinite scale). Eight columns, and the first seven of each row for the odd INT4 row length.
const std::vector<double> kQ2ExceptionalRows8 = {1.0,  -2.0,    3.5,  -0.25, 0.5,  7.0, -6.0, 0.125,
                                                 1.0,  kQ2Nan,  100.0, -3.0, kQ2Nan, 2.0, 0.0, -1.0,
                                                 0.0,  -0.0,    0.0,  -0.0,  -0.0, 0.0, 0.0,  -0.0,
                                                 1.0,  -kQ2Inf, 2.0,  -3.0,  4.0,  5.0, -6.0, 7.0};
const std::vector<double> kQ2ExceptionalRows7 = {1.0, -2.0,    3.5,   -0.25, 0.5,    7.0, -6.0,
                                                 1.0, kQ2Nan,  100.0, -3.0,  kQ2Nan, 2.0, 0.0,
                                                 0.0, -0.0,    0.0,   -0.0,  -0.0,   0.0, 0.0,
                                                 1.0, -kQ2Inf, 2.0,   -3.0,  4.0,    5.0, -6.0};
// The bitcast witness bytes (as INT8 values): 0xFF, 0x7F, 0xFE, 0x7E, 0x00, 0x80, 0x01, 0x81, 0x78, 0xF8, 0x40,
// 0xC0, 0x7D, 0xFD, 0x07, 0x08.
const std::vector<double> kQ2Fp8Bytes = {-1.0, 127.0, -2.0, 126.0, 0.0,   -128.0, 1.0, -127.0,
                                         120.0, -8.0, 64.0, -64.0, 125.0, -3.0,   7.0, 8.0};

// Every INT8 code, -128..127: every FP8 byte of both formats (NaN payloads, infinities, -0, subnormals), so the
// bitcast composite's scratch edges (an INT8 -> FP8 write through a view, an FP8 -> INT8 read through one; ADR-0141
// storage views across scratch) are checked bit for bit over the whole code space.
const std::vector<double> kQ2AllInt8Codes = [] {
  std::vector<double> codes;
  for (int code = -128; code <= 127; ++code) codes.push_back(static_cast<double>(code));
  return codes;
}();

struct CompositionProbe {
  const char* probeName;
  const RowGraph* graph;
  std::vector<std::vector<LongType>> inputShapes;
  std::vector<DataType> fixedDtypeInputs;  // DataType::UNKNOWN per slot = use the probe's own dtype
  LongType fixedDtypeRange;                // 0 when no slot is fixed-dtype
  // One shape per real output, in RowValue::output(k) order (graph.realOutputs
  // entries); every probe below but P8 declares exactly one.
  std::vector<std::vector<LongType>> outputShapes;
  // U7 rowgraph-loop: the hand-unrolled CALL-graph equivalent of a probe
  // whose graph carries a LOOP/STORE_AT/KEYED_FOLD building block. The
  // dispatch declines those kinds (RowDispatchSelect.cpp's pass-2 carrier
  // rule), so the declined graph's own native replay -- runRowGraphNatively,
  // the same self-proving path every composition probe grounds truth with --
  // is compared BIT FOR BIT against this equivalent's native replay when the
  // probe declares one: a LOOP against its unrolled add chain, a STORE_AT
  // against the direct write. A KEYED_FOLD has no CALL-graph equivalent
  // (keyed selection is not row-composition), so its probe stays a
  // DECLINED-verdict replay-runs proof until UNIT 3's carrier lands.
  // Never a substitute for the lane; nullptr for every probe below but the
  // three building-block ones.
  const RowGraph* equivalent = nullptr;
  // The dtypes the probe runs at: the four float storages unless the probe states its own.
  std::vector<DataType> dtypes = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE};
  // Integer data the probe needs over the deterministic fill (its small [-4, 4] range cannot reach an
  // accumulator's width): every element of every input held at an integer probe dtype cycles through these
  // values (placeIntegerProbeValues). Empty keeps the deterministic fill.
  std::vector<LongType> integerValues = {};
  // Each real output's storage type, by position (UNKNOWN or beyond the list: the probe's dtype): a graph whose
  // outputs are not at its inputs' dtype (a quantizer's INT8 codes, its FLOAT32 scales). Empty for every probe that
  // writes at the probe dtype.
  std::vector<DataType> fixedDtypeOutputs = {};
  // Stated input values, one list per real input in row-major order (empty, or an empty list: the deterministic fill):
  // a probe of exceptional values (a NaN row, a row of +-0, +-inf, exact bytes).
  std::vector<std::vector<double>> inputValues = {};
  // The registered op this probe's graph is the program of, or nullptr: when set, the report also runs the op natively
  // on the probe's own inputs and integer arguments (runProbeNativeOp) and requires the graph's native replay to equal
  // it bit for bit, so a stated-value cell proves the graph against the op itself, not only against its own nodes.
  const char* nativeOp = nullptr;
};

// The probe call's integer arguments: the graph's own sample iArgs at their ordinals (RowGraph::sampleIArgs; a graph
// states every ordinal up to the highest it sets), so an operandExtent rule that reads one admits the call.
void bindGraphSampleIArgs(const RowGraph& graph, SlotDescriptor& call) {
  for (const auto& arg : graph.sampleIArgs) {
    if (arg.first < 0) continue;
    const size_t at = static_cast<size_t>(arg.first);
    if (call.iArgs.size() <= at) call.iArgs.resize(at + 1, 0);
    call.iArgs[at] = arg.second;
  }
}

// CompositionProbe::integerValues over `inputs`, the ones at the probe's own integer `dtype` (a fixed-dtype index
// operand is left as built).
void placeIntegerProbeValues(const CompositionProbe& probe, DataType dtype, const std::vector<NDArray*>& inputs) {
  if (probe.integerValues.empty() || !refIsIntegralType(dtype)) return;
  for (size_t i = 0; i < inputs.size(); ++i) {
    NDArray* input = inputs[i];
    if (input == nullptr || input->dataType() != dtype) continue;
    if (i < probe.fixedDtypeInputs.size() && probe.fixedDtypeInputs[i] != DataType::UNKNOWN) continue;
    for (LongType e = 0; e < input->lengthOf(); ++e)
      input->p(e, probe.integerValues[static_cast<size_t>(e) % probe.integerValues.size()]);
  }
}

const CompositionProbe kCompositionProbes[] = {
    {"COMPOSITION:P1_matmul_mul_scalar", &kP1MatmulMulScalarGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeN}}},
    {"COMPOSITION:P2_matmul_add", &kP2MatmulAddGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}, {kRowGraphProbeM, kRowGraphProbeN}},
     {}, 0, {{kRowGraphProbeM, kRowGraphProbeN}}},
    {"COMPOSITION:P3_matmul_reduce_add_scalar", &kP3MatmulReduceSumAddScalarGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0, {{kRowGraphProbeM, 1}}},
    {"COMPOSITION:P4_gather_matmul", &kP4GatherMatmulGraph,
     {{kRowGraphProbeR, kRowGraphProbeK}, {kRowGraphProbeM}, {kRowGraphProbeK, kRowGraphProbeN}},
     {DataType::UNKNOWN, DataType::INT32, DataType::UNKNOWN}, kRowGraphProbeR, {{kRowGraphProbeM, kRowGraphProbeN}}},
    {"COMPOSITION:P5_reshape_multiply", &kP5ReshapeMultiplyGraph,
     {{kRowGraphProbeM * kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeK}}},
    {"SCRATCH_DTYPE:P6_scratch_rounding", &kP6ScratchRoundingGraph, {{kRowGraphProbeM, kRowGraphProbeK}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeK}}},
    {"COMPOSITION:P7_matmul_reduce_max", &kP7MatmulReduceMaxGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0, {{kRowGraphProbeM, 1}}, nullptr,
     {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE, DataType::INT8, DataType::INT32}},
    // ── Integer contractions (native's integer GEMM: AggregateType<T> accumulator for a same-type product,
    // INT64 for a mix; every step and the store wrap). P1i/P7 run the deterministic fill; the overflow probes
    // state magnitudes whose products leave the accumulator's range on every step. ──
    {"COMPOSITION:P1i_matmul_mul_scalar_int", &kP1IntMatmulMulScalarGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeN}}, nullptr, {DataType::INT8, DataType::INT32}},
    // INT32 accumulates in INT32: 46341^2 = 2147488281 > INT32_MAX, so every product and every partial sum wraps.
    {"COMPOSITION:P1o_int32_accumulator_overflow", &kP1IntMatmulMulScalarGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeN}}, nullptr, {DataType::INT32}, {46341, 46341, -46341, 46341, 46340}},
    // INT64 accumulates in INT64: 3037000500^2 > INT64_MAX (and past 2^53, where a double fold is inexact).
    {"COMPOSITION:P7o_int64_accumulator_overflow", &kP7MatmulReduceMaxGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0, {{kRowGraphProbeM, 1}},
     nullptr, {DataType::INT64}, {3037000500LL, 3037000500LL, -3037000500LL, 3037000499LL, 3037000500LL}},
    // INT8 accumulates in INT32 (K * 128^2 stays inside it) and the store wraps to INT8.
    {"COMPOSITION:P7s_int8_store_wrap", &kP7MatmulReduceMaxGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeK, kRowGraphProbeN}}, {}, 0, {{kRowGraphProbeM, 1}},
     nullptr, {DataType::INT8}, {-128, 127, -128, -127, 127}},
    {"COMPOSITION:P8_output_readback", &kP8OutputReadbackGraph, {{kRowGraphProbeM, kRowGraphProbeN}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeN}, {kRowGraphProbeM, kRowGraphProbeN}}},
    // Its own probe class: KernelPrimitiveConformanceTest's MUST_RUN_PROBE_CLASSES requires every cell to MATCH.
    {"ROWGRAPH_REDUCE_OUTPUT:P12_mul_scalar_reduce_max", &kP12MulScalarReduceMaxGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}}, {}, 0, {{kRowGraphProbeM, 1}}},
    // Their own probe classes: KernelPrimitiveConformanceTest requires every ROWGRAPH_BAKED_BOUND cell to MATCH
    // (MUST_RUN_PROBE_CLASSES) and every ROWGRAPH_LIVE_BOUND cell to be DECLINED with the parentTArg reason
    // (MUST_DECLINE_PROBE_CLASSES).
    {"ROWGRAPH_BAKED_BOUND:Pc1_clip_literal_bounds", &kPc1ClipLiteralBoundsGraph, {{kRowGraphProbeM, kRowGraphProbeK}},
     {}, 0, {{kRowGraphProbeM, kRowGraphProbeK}}},
    {"ROWGRAPH_LIVE_BOUND:Pc2_clip_parent_targ_bounds", &kPc2ClipParentBoundsGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}}, {}, 0, {{kRowGraphProbeM, kRowGraphProbeK}}},
    // ── Q2 graph 3: fused_norm_quantize's four graphs (RowGraph.cpp), QUANTIZE_ROWGRAPH like the other quantize
    // composites, each against the op itself (nativeOp) as well as on every lane. Each graph serves both grids, the
    // codes' type choosing the snap (RowValue::GuardSource::OUTPUT_INTEGRAL): every graph is probed at INT8 (the
    // integer grid) and FLOAT8 (the floating grid), and the RMSNorm graph also at INT16, FLOAT8_E5M2, HALF and FLOAT32
    // codes, so each side of the guard is compared with native per code type. Scales at the probe dtype; each call
    // carries its graph's normType (sampleIArgs). The beta probes fold a rank-3 input. Fields after outputShapes:
    // equivalent, dtypes, integerValues, fixedDtypeOutputs, inputValues, nativeOp. ──
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_int8", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_fp8", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_int16", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT16}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_fp8_e5m2", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8_E5M2}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_half", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::HALF}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_float", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT32}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_beta_int8", &kFusedNormQuantizeBetaGraph, {{2, 3, 8}, {8}, {8}},
     {}, 0, {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_beta_fp8", &kFusedNormQuantizeBetaGraph,
     {{2, 3, 8}, {8}, {8}}, {}, 0, {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8}, {},
     "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_layer_int8", &kFusedNormQuantizeLayerGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_layer_fp8", &kFusedNormQuantizeLayerGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8}, {}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_layer_beta_int8", &kFusedNormQuantizeLayerBetaGraph,
     {{2, 3, 8}, {8}, {8}}, {}, 0, {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8}, {},
     "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_layer_beta_fp8", &kFusedNormQuantizeLayerBetaGraph,
     {{2, 3, 8}, {8}, {8}}, {}, 0, {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8}, {},
     "fused_norm_quantize"},
    // The exceptional rows (A(i): finite, NaN-first, +-0, -inf) under both norms and both grids, with a signed beta;
    // and the tiny gamma, whose HALF scales round to 0 (native's +0 codes).
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_beta_int8_exceptional", &kFusedNormQuantizeBetaGraph,
     {{4, 8}, {8}, {8}}, {}, 0, {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8},
     {kQ2ExceptionalRows8, kFusedNormGamma8, kFusedNormBeta8}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_layer_beta_fp8_exceptional", &kFusedNormQuantizeLayerBetaGraph,
     {{4, 8}, {8}, {8}}, {}, 0, {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::FLOAT8},
     {kQ2ExceptionalRows8, kFusedNormGamma8, kFusedNormBeta8}, "fused_norm_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fused_norm_quantize_rms_int8_tiny_gamma", &kFusedNormQuantizeGraph, {{4, 8}, {8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8}, {{}, kFusedNormTinyGamma8}, "fused_norm_quantize"},
    // ADR-0184 D2, its own probe class: KernelPrimitiveConformanceTest's MUST_RUN_PROBE_CLASSES requires every
    // cell to MATCH (native replay of the one swish_mul_bp call == the reference lane's staged part).
    {"ROWGRAPH_MULTI_RESULT:P13_two_results", &kP13TwoResultGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}, {},
     0, {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}},
    {"ROWGRAPH_MULTI_RESULT:P14_result_one_read", &kP14ResultOneReadGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}, {},
     0, {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}},
    {"ROWGRAPH_MULTI_RESULT:P15_result_zero_read", &kP15ResultZeroReadGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}, {},
     0, {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}},
    // ── The Q2 quantize composites (RowGraph.cpp's "quantize composites"), their own probe class: every
    // QUANTIZE_ROWGRAPH cell must MATCH (KernelPrimitiveConformanceTest's MUST_RUN_PROBE_CLASSES), so a decline of an
    // admitted cell fails rather than being logged. An AMax fold node, MAP encode nodes, INT8 codes and FLOAT32
    // scales; each call carries its graph's own sample iArgs (format, mode, layout). The kv probes fold a rank-3 input
    // (and, INT8, a rank-1 one) to rows; the INT4 probes pack an even and an odd row. Fields after outputShapes:
    // equivalent, dtypes, integerValues, fixedDtypeOutputs, inputValues, nativeOp. ──
    {"QUANTIZE_ROWGRAPH:Q2_fp8_quantize_e4m3", &kFp8QuantizeGraph, {{3, 8}}, {}, 0, {{3, 8}, {3}}, nullptr,
     kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_fp8_quantize_e5m2", &kFp8QuantizeE5M2Graph, {{3, 8}}, {}, 0, {{3, 8}, {3}}, nullptr,
     kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int8", &kKvCacheQuantizeInt8Graph, {{2, 3, 8}}, {}, 0, {{2, 3, 8}, {2, 3}},
     nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int8_rank1", &kKvCacheQuantizeInt8Graph, {{8}}, {}, 0, {{8}, {1}}, nullptr,
     kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_fp8_e4m3", &kKvCacheQuantizeFp8E4M3Graph, {{2, 3, 8}}, {}, 0,
     {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_fp8_e5m2", &kKvCacheQuantizeFp8E5M2Graph, {{2, 3, 8}}, {}, 0,
     {{2, 3, 8}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int4", &kKvCacheQuantizeInt4Graph, {{2, 3, 8}}, {}, 0, {{2, 3, 4}, {2, 3}},
     nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int4_odd", &kKvCacheQuantizeInt4OddGraph, {{2, 3, 7}}, {}, 0,
     {{2, 3, 4}, {2, 3}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales},
    // The exceptional rows (A(i)): against the op itself (nativeOp) as well as on every lane, bit for bit.
    {"QUANTIZE_ROWGRAPH:Q2_fp8_quantize_e4m3_exceptional", &kFp8QuantizeGraph, {{4, 8}}, {}, 0, {{4, 8}, {4}}, nullptr,
     kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows8}, "fp8_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_fp8_quantize_e5m2_exceptional", &kFp8QuantizeE5M2Graph, {{4, 8}}, {}, 0, {{4, 8}, {4}},
     nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows8}, "fp8_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int8_exceptional", &kKvCacheQuantizeInt8Graph, {{4, 8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows8}, "kv_cache_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_fp8_e4m3_exceptional", &kKvCacheQuantizeFp8E4M3Graph, {{4, 8}}, {}, 0,
     {{4, 8}, {4}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows8}, "kv_cache_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int4_exceptional", &kKvCacheQuantizeInt4Graph, {{4, 8}}, {}, 0,
     {{4, 4}, {4}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows8}, "kv_cache_quantize"},
    {"QUANTIZE_ROWGRAPH:Q2_kv_cache_quantize_int4_odd_exceptional", &kKvCacheQuantizeInt4OddGraph, {{4, 7}}, {}, 0,
     {{4, 4}, {4}}, nullptr, kQ2ProbeDtypes, {}, kQ2CodesAndScales, {kQ2ExceptionalRows7}, "kv_cache_quantize"},
    // The bitcast witness (B): the stated bytes through both same-width FP8 reinterprets and back, exact.
    {"QUANTIZE_ROWGRAPH:Q2_bitcast_fp8_bytes", &kQ2BitcastFp8BytesGraph, {{2, 8}}, {DataType::INT8}, 0,
     {{2, 8}, {2, 8}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8, DataType::INT8}, {kQ2Fp8Bytes}},
    // The same composite over every byte: both scratch storage-view edges, every FP8 code of both formats.
    {"QUANTIZE_ROWGRAPH:Q2_bitcast_fp8_all_codes", &kQ2BitcastFp8BytesGraph, {{16, 16}}, {DataType::INT8}, 0,
     {{16, 16}, {16, 16}}, nullptr, kQ2ProbeDtypes, {}, {DataType::INT8, DataType::INT8}, {kQ2AllInt8Codes}},
    // ── The three ADR-0184 building blocks (U7 rowgraph-loop). The dispatch
    // declines these kinds (RowDispatchSelect.cpp's pass-2 carrier rule), so
    // each probe's verdict is its native replay -- P9/P10 against their
    // declared hand-unrolled equivalent, bit for bit; P11's keyed selection
    // has no CALL-graph equivalent, so it is a replay-runs DECLINED proof
    // until UNIT 3's carrier lands. ──
    {"COMPOSITION:P9_loop_add", &kP9LoopAddGraph,
     {{kRowGraphProbeM, kRowGraphProbeK}, {kRowGraphProbeM, kRowGraphProbeK}}, {}, 0,
     {{kRowGraphProbeM, kRowGraphProbeK}}, &kP9LoopAddEquivalentGraph},
    {"COMPOSITION:P10_store_at", &kP10StoreAtGraph, {{1, 1}}, {}, 0, {{1, 1}}, &kP10StoreAtEquivalentGraph},
    {"ROWGRAPH_SLICE_STORE:P16_loop_slice_store", &kP16LoopSliceStoreGraph, {{1, 2}, {1, 2}}, {}, 0, {{2, 2}}},
    {"COMPOSITION:P11_keyed_fold", &kP11KeyedFoldGraph, {{8}, {8}}, {DataType::UNKNOWN, DataType::INT64}, 3, {{3}}},
    // ── Q2 ruling C: the typeMaximum tArg leaf on every lane (QUANTIZE_ROWGRAPH, so every cell must MATCH). Codes
    // whose qmax every probe dtype holds exactly (127, 448, 57344), so no probe dtype rounds a bound. ──
    // Fields after `equivalent`: dtypes (the four float storages), integerValues (none), fixedDtypeOutputs (the codes
    // at their type, output 1 at the probe dtype), inputValues (the stated row).
    {"QUANTIZE_ROWGRAPH:C_type_maximum_int8", &kTypeMaximumProbeGraph, {{2, 8}}, {}, 0, {{2, 8}, {2, 8}}, nullptr,
     {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE}, {},
     {DataType::INT8, DataType::UNKNOWN}, {kTypeMaximumProbeValues}},
    {"QUANTIZE_ROWGRAPH:C_type_maximum_fp8_e4m3", &kTypeMaximumProbeGraph, {{2, 8}}, {}, 0, {{2, 8}, {2, 8}}, nullptr,
     {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE}, {},
     {DataType::FLOAT8, DataType::UNKNOWN}, {kTypeMaximumProbeValues}},
    {"QUANTIZE_ROWGRAPH:C_type_maximum_fp8_e5m2", &kTypeMaximumProbeGraph, {{2, 8}}, {}, 0, {{2, 8}, {2, 8}}, nullptr,
     {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE}, {},
     {DataType::FLOAT8_E5M2, DataType::UNKNOWN}, {kTypeMaximumProbeValues}},
};

// SCALAR_COMPARE:thresholdedrelu_bp's own boundary sample (kProbes[] below):
// 0.5 and its storage-adjacent neighbors, one triple per probed dtype --
// HALF/BFLOAT16's own ULP just below/above 0.5 differs from FLOAT32/
// DOUBLE's, so no single offset lands on all four grids at once. Every
// value is a plain arithmetic expression over an exact power of two (never
// std::nextafter, which neither HALF nor BFLOAT16 overload, and which is
// not a constant expression in the language version this file builds
// under): 0.5 and 2^-k are both exactly representable and far enough apart
// in exponent that the add/subtract itself rounds to nothing, so each
// triple's outer two entries are the exact adjacent representable value at
// that storage type, not a rounded approximation of it.
constexpr double kScalarCompareHalfInputs[] = {0.5 - 1.0 / 4096.0, 0.5, 0.5 + 1.0 / 2048.0};
constexpr double kScalarCompareBfloat16Inputs[] = {0.5 - 1.0 / 512.0, 0.5, 0.5 + 1.0 / 256.0};
constexpr double kScalarCompareFloat32Inputs[] = {0.5 - 1.0 / 33554432.0, 0.5, 0.5 + 1.0 / 16777216.0};
constexpr double kScalarCompareDoubleInputs[] = {0.5 - 1.0 / 18014398509481984.0, 0.5,
                                                 0.5 + 1.0 / 9007199254740992.0};
constexpr size_t kScalarCompareInputCount = 3;

// The three tArg thresholds every SCALAR_COMPARE:thresholdedrelu_bp dtype
// probes: just below, just above, and exactly at the 0.5 boundary the input
// triples above straddle. 1073741824.0 == 2^30 exactly, so (as above) the
// add/subtract is exact in a double, matching this row's own K2 hand-check
// (floorToStorage/ceilToStorage's doc comments in KernelExprEmitter.cpp).
constexpr double kScalarCompareThetaBelow = 0.5 - 1.0 / 1073741824.0;
constexpr double kScalarCompareThetaAbove = 0.5 + 1.0 / 1073741824.0;
constexpr double kScalarCompareThetaEqual = 0.5;

constexpr PrimitiveProbe kProbes[] = {
    // FP-contraction policy (noContraction / materializedSum vs an explicit
    // FMA node): igammac's continued-fraction composer is exactly the
    // concept-probe case the task calls out (CPU-MLIR must NOT contract this
    // into a native fma even where it legally could elsewhere).
    {"FMA_POLICY:igammac", "igammac", DataType::DOUBLE},
    {"FMA_POLICY:igammac", "igammac", DataType::FLOAT32},
    // GEMM-epilogue contraction (MatmulArgSpec::rmsNormContractions) -- a
    // DIFFERENT contraction knob than the one above (ContractTemplates.cpp /
    // MatmulContract.cpp), probed separately so the two are never conflated.
    {"GEMM_CONTRACTION:rms_norm_linear", "rms_norm_linear", DataType::DOUBLE},
    {"GEMM_CONTRACTION:rms_norm_linear", "rms_norm_linear", DataType::FLOAT32},
    // TensorOp::TAKE must honor the requested position, not re-broadcast the
    // untouched whole tensor (the exact historical ReferenceKernelLane.cpp
    // tokenTake bug this suite exists to catch as a regression probe).
    {"TAKE_POSITIONS:gather", "gather", DataType::DOUBLE},
    // Association-sensitive SUM fold (ReduceBlock / rowBlockFold) vs the
    // row's own native tree order, at two precisions (narrow precision is
    // where fold-order differences are most visible as a bit mismatch).
    {"SUM_FOLD_ORDER:reduce_sum", "reduce_sum", DataType::FLOAT32},
    {"SUM_FOLD_ORDER:reduce_sum", "reduce_sum", DataType::DOUBLE},
    // SHORT_REDUCE_LENGTH: the reduceKernelBlock()-driven fold (ReduceBlock.h
    // / KernelTemplates.h's foldTrees, read by nativeReduceOrder/
    // nativeLossOrder for every REDUCE and LOSS_REDUCTION row) pads a
    // reduced length up to its tier's full power-of-two width (32/64/128/256,
    // kernelspec::reduceKernelBlock()) with the fold's identity and runs one
    // flat top-down binary tree over that width. Native CUDA's
    // aggregatePartials (loops/cuda/reduce/reduce_same.cu and the long/float/
    // bool siblings) instead computes floorPow2 = the largest power of two
    // <= the ACTUAL length, folds the "overflow" remainder (indices
    // [floorPow2, length)) pairwise into [0, length - floorPow2), then runs
    // the same binary tree over just those floorPow2 slots. These two
    // descriptions sound different but are the SAME association: padding any
    // power of two N >= length with a true identity element and running the
    // top-down tree is, level by level, provably identical to native's
    // floorPow2-fold-then-tree -- the padded tree's first level pairs index i
    // with i + N'/2 (N' = 2^ceil(log2(length))), which is real+real for
    // i < remainder (matching native's remainder fold exactly), real+identity
    // for i in [remainder, N'/2) (leaving that slot unchanged, exactly as
    // native's untouched slots stay unchanged), and every level above N'
    // folds pure identity into pure identity (changes nothing). Hand-worked
    // for length=5/7/13 against a 32-wide tier in the derivation that added
    // this probe: both sides produce the literal same parenthesization,
    // e.g. length=5: ((a0(+)a4)(+)a2) (+) (a1(+)a3) on both the native and
    // the declared side. This probe exists to pin that proof down as a real
    // bit-exact regression gate instead of a derivation that only lives in a
    // comment: every OTHER sample this table or ReferenceSampleInstance.cpp
    // builds (today's 4x64=256-element "probe" extent, the 3x37=111-element
    // "odd" extent, the 1x1 "degenerate" extent) either lands exactly on a
    // tier's power-of-two boundary or is never reached by this probe loop in
    // the first place (kProbes always builds at probe.extents, never the
    // degenerate/odd variants), so none of them actually exercises the
    // non-power-of-two-length remainder-fold step this comment describes.
    // uniformRows=1 so the reduced length is exactly uniformCols: 1 and 2
    // sit below the first tier's smallest non-trivial fold (no remainder
    // step at all); 3, 5, 7, 13, 31 each straddle a non-power-of-two point
    // strictly inside the 32-wide tier; 33 is the first length that crosses
    // into the next (64-wide) tier.
    {"SUM_FOLD_ORDER:reduce_sum#len1", "reduce_sum", DataType::FLOAT32, ProbeExtents{1, 1, 8, 16, 6, 64, 64, "short1"}},
    {"SUM_FOLD_ORDER:reduce_sum#len2", "reduce_sum", DataType::FLOAT32, ProbeExtents{1, 2, 8, 16, 6, 64, 64, "short2"}},
    {"SUM_FOLD_ORDER:reduce_sum#len3", "reduce_sum", DataType::FLOAT32, ProbeExtents{1, 3, 8, 16, 6, 64, 64, "short3"}},
    {"SUM_FOLD_ORDER:reduce_sum#len5", "reduce_sum", DataType::FLOAT32, ProbeExtents{1, 5, 8, 16, 6, 64, 64, "short5"}},
    {"SUM_FOLD_ORDER:reduce_sum#len7", "reduce_sum", DataType::FLOAT32, ProbeExtents{1, 7, 8, 16, 6, 64, 64, "short7"}},
    {"SUM_FOLD_ORDER:reduce_sum#len13", "reduce_sum", DataType::FLOAT32,
     ProbeExtents{1, 13, 8, 16, 6, 64, 64, "short13"}},
    {"SUM_FOLD_ORDER:reduce_sum#len31", "reduce_sum", DataType::FLOAT32,
     ProbeExtents{1, 31, 8, 16, 6, 64, 64, "short31"}},
    {"SUM_FOLD_ORDER:reduce_sum#len33", "reduce_sum", DataType::FLOAT32,
     ProbeExtents{1, 33, 8, 16, 6, 64, 64, "short33"}},
    // A NORM row's per-row block fold (nativeCpuNormOrder -> nativeOrderOf's
    // {lanes, group} tree, native CPU's RowBlockFold.h rowBlockFold, the
    // whole lane's foldReduceOrdered, the streamed lane's foldTrees), one row
    // per sample so a row length is exactly uniformCols. rms_norm is the
    // one-pass block (SUM of x*x); softmax adds a MAX pass before its SUM.
    // 33/37/100/129 straddle the tree widths, 64 sits on one; 3x37 is the
    // catalog's own "odd" extent.
    {"NORM_ROW_FOLD:rms_norm#len33", "rms_norm", DataType::FLOAT32, ProbeExtents{1, 33, 8, 16, 6, 64, 64, "row33"}},
    {"NORM_ROW_FOLD:rms_norm#len37", "rms_norm", DataType::FLOAT32, ProbeExtents{1, 37, 8, 16, 6, 64, 64, "row37"}},
    {"NORM_ROW_FOLD:rms_norm#len64", "rms_norm", DataType::FLOAT32, ProbeExtents{1, 64, 8, 16, 6, 64, 64, "row64"}},
    {"NORM_ROW_FOLD:rms_norm#len100", "rms_norm", DataType::FLOAT32,
     ProbeExtents{1, 100, 8, 16, 6, 64, 64, "row100"}},
    {"NORM_ROW_FOLD:rms_norm#len129", "rms_norm", DataType::FLOAT32,
     ProbeExtents{1, 129, 8, 16, 6, 64, 64, "row129"}},
    {"NORM_ROW_FOLD:rms_norm#rows3x37", "rms_norm", DataType::FLOAT32,
     ProbeExtents{3, 37, 8, 16, 6, 64, 64, "rows3x37"}},
    {"NORM_ROW_FOLD:softmax#len33", "softmax", DataType::FLOAT32, ProbeExtents{1, 33, 8, 16, 6, 64, 64, "row33"}},
    {"NORM_ROW_FOLD:softmax#len37", "softmax", DataType::FLOAT32, ProbeExtents{1, 37, 8, 16, 6, 64, 64, "row37"}},
    {"NORM_ROW_FOLD:softmax#len64", "softmax", DataType::FLOAT32, ProbeExtents{1, 64, 8, 16, 6, 64, 64, "row64"}},
    {"NORM_ROW_FOLD:softmax#len100", "softmax", DataType::FLOAT32,
     ProbeExtents{1, 100, 8, 16, 6, 64, 64, "row100"}},
    {"NORM_ROW_FOLD:softmax#len129", "softmax", DataType::FLOAT32,
     ProbeExtents{1, 129, 8, 16, 6, 64, 64, "row129"}},
    {"NORM_ROW_FOLD:softmax#rows4x64", "softmax", DataType::FLOAT32,
     ProbeExtents{4, 64, 8, 16, 6, 64, 64, "rows4x64"}},
    // Storage-round placement (ExprOp::STORAGE_ROUND) for a narrow compute
    // dtype: HALF forces every lane's token handling through an actual
    // round-trip instead of a no-op identity conversion.
    {"STORAGE_ROUND:reduce_sum", "reduce_sum", DataType::HALF},
    {"STORAGE_ROUND:igammac", "igammac", DataType::HALF},
    // Ordered-pick select-compare idiom (SELECT / MAX / MAX_SWAPPED idiom
    // detection -- KernelExprEmitter.h's selectCompareIdiom machinery).
    {"SELECT_IDIOM:select", "select", DataType::DOUBLE},
    {"SELECT_IDIOM:select", "select", DataType::FLOAT32},
    // Integer-type MIN/MAX identities: must NOT build a +-inf sentinel for an
    // integral storage type (the exact historical OpenVINO arg-reduce bug
    // class this suite exists to catch as a regression probe).
    {"INT_MINMAX_IDENTITY:maximum", "maximum", DataType::INT32},
    {"INT_MINMAX_IDENTITY:minimum", "minimum", DataType::INT32},
    // AXIS_TAD_PLACEMENT: KernelOperandAlignment::AXIS_TAD alone, the legacy
    // broadcast operand read along the iArg dimensions
    // (kernelCoverageAxisTadDims: broadcastAxis 1 -> dims {0}, 0 -> {1}, none
    // -> every axis). ReverseSubtract is non-commutative, so a y placed on
    // the wrong axis cannot pass. The square extents are the case a trailing
    // read would silently get wrong (a [4] y over dims {0} of [4, 4] lines up
    // with axis 1 too); the odd extents make the axes' lengths differ. The
    // one-element case is a rank-2 [1, 1] y, which native's broadcast loop
    // once classified as neither a scalar nor a vector and never wrote z for.
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#all", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{4, 4, 8, 16, 6, 64, 64, "square_all"}},
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#one_element", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{1, 1, 8, 16, 6, 64, 64, "one_element"}},
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#dim0", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{4, 4, 8, 16, 6, 64, 64, "square_dim0", 1}},
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#dim1", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{4, 4, 8, 16, 6, 64, 64, "square_dim1", 0}},
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#odd_dim0", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{3, 37, 8, 16, 6, 64, 64, "odd_dim0", 1}},
    {"AXIS_TAD_PLACEMENT:broadcast/ReverseSubtract#odd_dim1", "broadcast/ReverseSubtract", DataType::DOUBLE,
     ProbeExtents{3, 37, 8, 16, 6, 64, 64, "odd_dim1", 0}},
    // SCALAR_MEETS_TILE: a per-row scalar (a reduce-pass finalize result)
    // combined with a vectorized K tile in the SAME statement.
    // fused_rms_norm_swiglu's leftPrologue (categoryRow MATMUL,
    // FUSED_GEMM_SWIGLU, KernelSpecOpTable.cpp:2108) is exactly this shape:
    // the RMS-norm finalize scalar broadcasts into the GEMM's K-tile before
    // the multiply. CPU-MLIR used to verifier-abort here (a bare scalar fed
    // where a vector operand was required) and then regressed the other way
    // (splatting too early, before the finalize scalar was actually ready) --
    // see kexprBroadcast's own history (ReferenceKernelLane.h/.cpp doc
    // comments). Probed at both precisions the row declares.
    {"SCALAR_MEETS_TILE:fused_rms_norm_swiglu", "fused_rms_norm_swiglu", DataType::FLOAT32},
    {"SCALAR_MEETS_TILE:fused_rms_norm_swiglu", "fused_rms_norm_swiglu", DataType::DOUBLE},
    // CARRIED_LOOP: TensorOp::LOOP / ExprOp::BOUNDED_LOOP rows that thread a
    // carried value across rounds -- a lane bug here is "the loop body never
    // actually sees the previous round's result", which a single-round
    // comparison cannot catch. gru (denseRecurrenceExpansion::GRU,
    // KernelSpecOpTable.cpp:3146) carries its hidden state across time steps;
    // random_poisson (ConstantGenRngKind::POISSON, KernelSpecOpTable.cpp:1770)
    // carries its RNG draw sequence; igamma (binaryExpressionRow,
    // KernelSpecOpTable.cpp:2558) carries its continued-fraction/series state
    // exactly like igammac above, but through the OTHER branch of the shared
    // IGAMMA composer (ExprOp::IGAMMA direct vs igammac's 1-minus-complement).
    {"CARRIED_LOOP:gru", "gru", DataType::FLOAT32},
    // random_poisson (ConstantGenRngKind::POISSON) is the Knuth shape this
    // class exists to catch: a bounded REPEAT that carries a running
    // product and a running count across iterations, exiting early through
    // a runtime predicate (product drops below a per-element threshold)
    // instead of a fixed trip count -- an early-exit SELECT folded into the
    // loop body, not a plain counted loop. The CPU-MLIR random_poisson
    // divergence under active investigation is suspected to be exactly this
    // mechanism: a carried value that is live across the early-exit branch
    // getting dropped or stale-read on one side of the select.
    // random_gamma (ConstantGenRngKind::GAMMA, KernelSpecOpTable.cpp:1780,
    // Marsaglia-Tsang) carries a different pair of values (a boost factor
    // and an acceptance state) across a different bounded-attempt loop, but
    // through the SAME schedule kind -- a runtime-predicate early exit
    // inside a bounded REPEAT, not a fixed trip count -- so a lane bug in
    // how the early-exit select threads carried state is exercised by both
    // rows independently rather than only by whichever one a future fix
    // happens to target first.
    {"CARRIED_LOOP:random_poisson", "random_poisson", DataType::FLOAT32},
    {"CARRIED_LOOP:random_gamma", "random_gamma", DataType::FLOAT32},
    {"CARRIED_LOOP:igamma", "igamma", DataType::DOUBLE},
    // MULTI_OUTPUT_REGION: a stateful, multi-output native-region row.
    // dropout (ConstantGenRngKind::DROPOUT, KernelSpecOpTable.cpp:1834)
    // writes an output AND a mask from the same RNG draw -- a lane whose
    // region path indexes only output 0 (or overruns into it) is exactly the
    // bug class this probe exists to catch, since evaluateOnReferenceLane
    // diffs every positional output, not just the first. This probe class
    // additionally poisons every declared output slot before each run and
    // requires the poison be completely gone afterward (see poisonArrayBits/
    // stillPoisoned below): a lane that binds output 0 twice and never
    // touches output 1 is caught deterministically, not by hoping output 1's
    // pre-existing buffer content does not already coincidentally match.
    {"MULTI_OUTPUT_REGION:dropout", "dropout", DataType::FLOAT32, {}, nullptr, 0, /*checkOutputBinding=*/true},
    // NARROW_LANE_DTYPE: the SAME row at a precision some lane's hardware
    // does not natively carry (e.g. MLX has no float64), probed alongside a
    // narrow precision -- a lane that mis-sizes its DOUBLE region instead of
    // cleanly declining it is a silent wrong-shape bug, not a correctness
    // bug a MATCH/MISMATCH diff alone would have caught if the shape itself
    // were wrong; reusing rms_norm_linear (already a GEMM_CONTRACTION probe
    // above) at DOUBLE here is deliberate -- the dtype-sizing failure mode
    // this class targets is orthogonal to that probe's contraction-policy
    // concern, so the same row is a feature, not a duplicate.
    {"NARROW_LANE_DTYPE:rms_norm_linear", "rms_norm_linear", DataType::DOUBLE},
    {"NARROW_LANE_DTYPE:rms_norm_linear", "rms_norm_linear", DataType::HALF},
    // EXP_SCALED: sinh/cosh's narrow-width branch (composeSinhScalar/
    // composeCoshScalar, KernelExprMath.cpp) reaches ExprOp::EXP_SCALED at
    // float32 width, in the "magnitude" branch (|x| >= 1.0, not the
    // small-|x| Taylor series). That branch folds a final halving into the
    // exponent's own power-of-two construction (exp(|x|) * 2^-1), which
    // stays finite up to ln(2 * FLT_MAX) ~= 89.4 -- past where a plain
    // exp(|x|) alone would already be +-inf. Probed at FLOAT32 with
    // explicit boundary inputs bracketing that threshold (this probe
    // class's own refinement below, the overflow/underflow boundary the
    // generic [-2, 2) sample fill would never reach) instead of the default
    // fill, so native's narrow-width algorithm is checked bit-for-bit
    // against the independent host-libm oracle exactly where the fused
    // rescale this token carries matters.
    {"EXP_SCALED:sinh", "sinh", DataType::FLOAT32, {}, kExpScaledBoundaryValues, kExpScaledBoundaryValueCount},
    {"EXP_SCALED:cosh", "cosh", DataType::FLOAT32, {}, kExpScaledBoundaryValues, kExpScaledBoundaryValueCount},
    // REDUCE_MOMENTS: reduce_variance's MOMENTS pass (ReduceContract.cpp's
    // momentsVarianceProgram -- the 3-slot (n, mean, M2) FoldState) at two
    // precisions, the RefWholeLane whole-tensor Welford fold (
    // ReferenceKernelLane.cpp's tokenReduceWhole) against RefStreamedLane's
    // shared momentsUpdateMean/momentsUpdateM2 expansion and native's own
    // online SummaryStatsReduce.
    {"REDUCE_MOMENTS:reduce_variance", "reduce_variance", DataType::DOUBLE},
    {"REDUCE_MOMENTS:reduce_variance", "reduce_variance", DataType::FLOAT32},
    // REDUCE_FIRST_MATCH / REDUCE_LAST_MATCH: the legacy FirstIndex/LastIndex
    // rows (KernelSpecOpTable.cpp's matchIndexRows), the only rows that
    // expand to these two monoids -- position of the first/last positive
    // mapped element, -1 when none (ReduceContract.h's FIRST_MATCH/LAST_MATCH
    // doc comment).
    {"REDUCE_FIRST_MATCH:indexreduce/FirstIndex", "indexreduce/FirstIndex", DataType::FLOAT32},
    {"REDUCE_LAST_MATCH:indexreduce/LastIndex", "indexreduce/LastIndex", DataType::FLOAT32},
    // SCALAR_COMPARE:thresholdedrelu_bp -- thresholdReluDerivative_'s
    // "x > theta ? dL/dz : 0" at the one boundary a rounded theta can get
    // wrong: x pinned to 0.5 and its storage-adjacent neighbors (the input
    // triples above), theta just below/above/exactly at 0.5 (the threshold
    // constants above). Native always compares in double (activations.cpp's
    // CPU LAMBDA_TT, relu.cu's CUDA GateGrad<T, double>, both fixed
    // alongside this row); the reference lane rounds theta through
    // exactCompare's floorToStorage (ScalarParamSpec::exactCompare,
    // KernelExprEmitter.cpp). Every (dtype, theta) pair below must still
    // read MATCH: that is this probe class's entire point, not an
    // incidental side effect of some other check.
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_below", "thresholdedrelu_bp", DataType::HALF, {},
     kScalarCompareHalfInputs, kScalarCompareInputCount, false, &kScalarCompareThetaBelow, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_above", "thresholdedrelu_bp", DataType::HALF, {},
     kScalarCompareHalfInputs, kScalarCompareInputCount, false, &kScalarCompareThetaAbove, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_equal", "thresholdedrelu_bp", DataType::HALF, {},
     kScalarCompareHalfInputs, kScalarCompareInputCount, false, &kScalarCompareThetaEqual, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_below", "thresholdedrelu_bp", DataType::BFLOAT16, {},
     kScalarCompareBfloat16Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaBelow, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_above", "thresholdedrelu_bp", DataType::BFLOAT16, {},
     kScalarCompareBfloat16Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaAbove, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_equal", "thresholdedrelu_bp", DataType::BFLOAT16, {},
     kScalarCompareBfloat16Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaEqual, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_below", "thresholdedrelu_bp", DataType::FLOAT32, {},
     kScalarCompareFloat32Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaBelow, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_above", "thresholdedrelu_bp", DataType::FLOAT32, {},
     kScalarCompareFloat32Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaAbove, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_equal", "thresholdedrelu_bp", DataType::FLOAT32, {},
     kScalarCompareFloat32Inputs, kScalarCompareInputCount, false, &kScalarCompareThetaEqual, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_below", "thresholdedrelu_bp", DataType::DOUBLE, {},
     kScalarCompareDoubleInputs, kScalarCompareInputCount, false, &kScalarCompareThetaBelow, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_above", "thresholdedrelu_bp", DataType::DOUBLE, {},
     kScalarCompareDoubleInputs, kScalarCompareInputCount, false, &kScalarCompareThetaAbove, 1},
    {"SCALAR_COMPARE:thresholdedrelu_bp/theta_equal", "thresholdedrelu_bp", DataType::DOUBLE, {},
     kScalarCompareDoubleInputs, kScalarCompareInputCount, false, &kScalarCompareThetaEqual, 1},
    // LEAF_*: one arithmetic / math leaf per row, on the operand tables above
    // (see their comment): a leaf a lane computes differently from the
    // reference fails here, named by the leaf, before any composite row
    // amplifies it.
    {"LEAF_DIV:divide", "divide", DataType::FLOAT32, {}, kLeafDivNumF32, kLeafDivCount, false, nullptr, 0,
     kLeafDivDenF32, kLeafDivCount},
    {"LEAF_DIV:divide", "divide", DataType::DOUBLE, {}, kLeafDivNumF64, kLeafDivCount, false, nullptr, 0,
     kLeafDivDenF64, kLeafDivCount},
    {"LEAF_SQRT:sqrt", "sqrt", DataType::FLOAT32, {}, kLeafPositiveF32, leafCount(kLeafPositiveF32)},
    {"LEAF_SQRT:sqrt", "sqrt", DataType::DOUBLE, {}, kLeafPositiveF64, leafCount(kLeafPositiveF64)},
    {"LEAF_RSQRT:rsqrt", "rsqrt", DataType::FLOAT32, {}, kLeafPositiveF32, leafCount(kLeafPositiveF32)},
    {"LEAF_RSQRT:rsqrt", "rsqrt", DataType::DOUBLE, {}, kLeafPositiveF64, leafCount(kLeafPositiveF64)},
    {"LEAF_LOG:log", "log", DataType::FLOAT32, {}, kLeafPositiveF32, leafCount(kLeafPositiveF32)},
    {"LEAF_LOG:log", "log", DataType::DOUBLE, {}, kLeafLogF64, leafCount(kLeafLogF64)},
    {"LEAF_EXP:exp", "exp", DataType::FLOAT32, {}, kLeafExpF32, leafCount(kLeafExpF32)},
    {"LEAF_EXP:exp", "exp", DataType::DOUBLE, {}, kLeafExpF64, leafCount(kLeafExpF64)},
    {"LEAF_LGAMMA:lgamma", "lgamma", DataType::FLOAT32, {}, kLeafLgammaF32, leafCount(kLeafLgammaF32)},
    {"LEAF_LGAMMA:lgamma", "lgamma", DataType::DOUBLE, {}, kLeafLgammaF64, leafCount(kLeafLgammaF64)},
    {"LEAF_SIN:sin", "sin", DataType::FLOAT32, {}, kLeafTrigF32, leafCount(kLeafTrigF32)},
    {"LEAF_SIN:sin", "sin", DataType::DOUBLE, {}, kLeafTrigF64, leafCount(kLeafTrigF64)},
    {"LEAF_COS:cos", "cos", DataType::FLOAT32, {}, kLeafTrigF32, leafCount(kLeafTrigF32)},
    {"LEAF_COS:cos", "cos", DataType::DOUBLE, {}, kLeafTrigF64, leafCount(kLeafTrigF64)},
    {"LEAF_POW:pairwise/Pow", "pairwise/Pow", DataType::FLOAT32, {}, kLeafPowBase, kLeafPowCount, false, nullptr,
     0, kLeafPowExponent, kLeafPowCount},
    {"LEAF_POW:pairwise/Pow", "pairwise/Pow", DataType::DOUBLE, {}, kLeafPowBase, kLeafPowCount, false, nullptr,
     0, kLeafPowExponent, kLeafPowCount},
    {"LEAF_FMOD:pairwise/FMod", "pairwise/FMod", DataType::FLOAT32, {}, kLeafFmodNumerator, kLeafFmodCount, false,
     nullptr, 0, kLeafFmodDivisor, kLeafFmodCount},
    {"LEAF_FMOD:pairwise/FMod", "pairwise/FMod", DataType::DOUBLE, {}, kLeafFmodNumerator, kLeafFmodCount, false,
     nullptr, 0, kLeafFmodDivisor, kLeafFmodCount},
};

// Maps a kProbes entry to the single declared ExprOp/TensorOp primitive it isolates, when its own
// comment above names exactly one. Returns {"EXPR"|"TENSOR", <name>} for that case -- `name`
// always produced by calling exprOpName()/tensorOpName() directly (never a hand-copied string
// literal) so this can never drift from the exact spelling formatPrimitiveDeclarationReport's own
// PRIMITIVE_DECL lines use (exprOpName is lower_snake_case, e.g. "storage_round"; tensorOpName is
// UPPER_CASE, e.g. "TAKE" -- the two are NOT consistently cased with each other, which is exactly
// why this calls the real functions instead of hardcoding either convention). Otherwise returns
// {"STRUCTURAL", probeClass} -- a deliberately honest "this probe exercises a codegen/structural
// property (FP-contraction policy, GEMM-epilogue contraction, reduce fold association,
// scalar/tile broadcast shape, multi-output region binding), not one single declared primitive"
// answer, never a guessed mapping. Keyed on (probeClass, rowName) because INT_MINMAX_IDENTITY's
// two rows ("maximum"/"minimum") are the only case in this table where the same class resolves to
// two different primitives. Consumed only by formatPrimitiveConformanceReport's
// PRIMITIVE_PROBE_TARGET lines below -- see that call site's own comment for why this is additive
// and safe.
std::pair<std::string, std::string> primitiveProbeTarget(const std::string& probeClass,
                                                          const std::string& rowName) {
  if (probeClass == "STORAGE_ROUND") return {"EXPR", exprOpName(ExprOp::STORAGE_ROUND)};
  if (probeClass == "SELECT_IDIOM") return {"EXPR", exprOpName(ExprOp::SELECT)};
  if (probeClass == "EXP_SCALED") return {"EXPR", exprOpName(ExprOp::EXP_SCALED)};
  if (probeClass == "CARRIED_LOOP") return {"EXPR", exprOpName(ExprOp::BOUNDED_LOOP)};
  if (probeClass == "TAKE_POSITIONS") return {"TENSOR", tensorOpName(TensorOp::TAKE)};
  if (probeClass == "LEAF_DIV") return {"EXPR", exprOpName(ExprOp::DIV)};
  if (probeClass == "LEAF_SQRT") return {"EXPR", exprOpName(ExprOp::SQRT)};
  // LEAF_RSQRT has no single leaf: its row is 1 / storageRound(sqrt(x)), a
  // DIV over a SQRT, so it stays STRUCTURAL (the reciprocal-of-root pair).
  if (probeClass == "LEAF_LOG") return {"EXPR", exprOpName(ExprOp::LOG)};
  if (probeClass == "LEAF_EXP") return {"EXPR", exprOpName(ExprOp::EXP)};
  if (probeClass == "LEAF_LGAMMA") return {"EXPR", exprOpName(ExprOp::LGAMMA)};
  if (probeClass == "LEAF_SIN") return {"EXPR", exprOpName(ExprOp::SIN)};
  if (probeClass == "LEAF_COS") return {"EXPR", exprOpName(ExprOp::COS)};
  if (probeClass == "LEAF_POW") return {"EXPR", exprOpName(ExprOp::POW)};
  if (probeClass == "LEAF_FMOD") return {"EXPR", exprOpName(ExprOp::FMOD)};
  if (probeClass == "INT_MINMAX_IDENTITY") {
    if (rowName == "maximum") return {"EXPR", exprOpName(ExprOp::MAX)};
    if (rowName == "minimum") return {"EXPR", exprOpName(ExprOp::MIN)};
  }
  return {"STRUCTURAL", probeClass};
}

// `array`'s elements, encoded the same way ReferenceLaneHarness.cpp's
// refValueFromArray does (NDArray's own typed accessor, never a raw byte
// copy), but as a bare bit vector -- this harness only ever needs to diff
// two encodings, never carry type/role/tile metadata past that.
std::vector<uint64_t> encodeArrayBits(NDArray* array) {
  std::vector<uint64_t> bits;
  const LongType n = array->lengthOf();
  bits.resize(static_cast<size_t>(n));
  const DataType type = array->dataType();
  const bool integral = refIsIntegralType(type);
  for (LongType i = 0; i < n; ++i) {
    bits[static_cast<size_t>(i)] =
        integral ? refEncodeInt(array->e<int64_t>(i), type) : refEncodeFloat(array->e<double>(i), type);
  }
  return bits;
}

// A bit pattern no legitimate probe output would ever carry by chance: an
// out-of-band sentinel, not merely "whatever this buffer happened to already
// contain" (an NDArray's allocation need not be zeroed, so an unbound slot
// can already coincidentally differ from native/reference -- that is what
// the ordinary MATCH/MISMATCH diff already requires -- but, in a vanishingly
// rare case, it could also coincidentally equal the right answer). Writing
// this fixed value into every element of a declared output slot and then
// requiring it be completely GONE afterward proves the slot was actually
// bound, deterministically rather than probabilistically: a lane that binds
// output 0 twice and never touches output 1 fails this every time, not only
// on an unlucky draw.
constexpr double kPoisonFloat = 1.2345678901234567e30;
constexpr int64_t kPoisonInt = -8070450532247928832LL;

void poisonArrayBits(NDArray* array) {
  const LongType n = array->lengthOf();
  const bool integral = refIsIntegralType(array->dataType());
  for (LongType i = 0; i < n; ++i) {
    if (integral) array->p<int64_t>(i, kPoisonInt);
    else writeDoubleElement(array, i, kPoisonFloat);
  }
}

// Non-empty (naming the first offending element) when any element of
// `array` still carries the exact sentinel poisonArrayBits wrote: the
// declared output slot `label` names was never actually bound/stored to by
// whichever path (native or reference-lane) ran since the last poison.
std::string stillPoisoned(NDArray* array, const std::string& label) {
  const LongType n = array->lengthOf();
  const bool integral = refIsIntegralType(array->dataType());
  for (LongType i = 0; i < n; ++i) {
    const bool poisoned = integral ? (array->e<int64_t>(i) == kPoisonInt) : (array->e<double>(i) == kPoisonFloat);
    if (poisoned) return label + " element " + std::to_string(i) + " was never bound (still carries the poison sentinel)";
  }
  return "";
}

// The registry's own primary-name-or-alias lookup, the resolution a RowGraph node's rowName gets at
// runtime. A name-only scan here missed alias references (dora_matmul's "mul_scalar"/"add_scalar",
// aliases of the legacy scalar rows), so the Tier 6 closure reported real, resolvable rows as
// unknown.
const KernelSpec* findRowByName(const char* name) {
  return name == nullptr ? nullptr : KernelSpecRegistry::getInstance().find(std::string(name));
}

// ── Tier 2b: geometry-derivation consistency ────────────────────────────────
//
// A family geometry function (CarriedStageHooks.cpp's *GeometryOf --
// triangularSolveGeometryOf / denseRecurrenceGeometryOf, the one standalone
// function per carried-region family: grep `GeometryOf(` under
// graph/kernelspec to find every one that exists) derives extents (hidden,
// n, columns, ...) FROM the row's own declared operand shapes by
// construction. That derivation can still silently disagree with what the
// op's own declared contract says those operands mean -- an inexact integer
// division (Wx's gate axis not an exact multiple of numGates), an operand
// read at the wrong rank -- without ever producing a wrong BIT, only a wrong
// SIZE, which Tier 2's bit-exact MATCH/MISMATCH diff above never exercises
// (it only runs the geometry function was already given the SAME wrong
// extent to both native and the reference lane). This reruns each geometry
// function against the SAME harness sample instance and cross-checks its
// result against the row's declared operand shapes directly and
// independently of the geometry function's own arithmetic, so a silent
// wrong-extent bug fails here even when every bit downstream still happens
// to agree.
struct GeometryProbe {
  const char* family;   // "DENSE_RECURRENCE" | "TRIANGULAR_SOLVE"
  const char* rowName;  // KernelSpec row name (KernelSpecOpTable.cpp)
  DataType dtype;
};

constexpr GeometryProbe kGeometryProbes[] = {
    // lstmLayer/gru/sru (KernelSpecOpTable.cpp:3124/3146/3158): three
    // different DenseRecurrenceOpKind schedules (different numGates, hasC,
    // SRU's transposed [bS, inSize, time] layout), each exercising the same
    // geometry function from a different operand shape.
    {"DENSE_RECURRENCE", "lstmLayer", DataType::FLOAT32},
    {"DENSE_RECURRENCE", "gru", DataType::FLOAT32},
    {"DENSE_RECURRENCE", "sru", DataType::FLOAT32},
    {"TRIANGULAR_SOLVE", "triangular_solve", DataType::FLOAT32},
};

// "" and `shapeOut` filled when `operands[ordinal]` exists and has at least
// `minRank` axes; otherwise the mechanism-naming reason a bad ordinal/rank
// itself is, so a geometry bug that points at a nonexistent or too-narrow
// operand reads as a named failure, never an out-of-bounds read.
std::string geometryOperandShape(const std::vector<SlotOperand>& operands, int ordinal, int minRank,
                                 const char* what, std::vector<LongType>& shapeOut) {
  if (ordinal < 0) return std::string(what) + " is not a kernel operand on this dispatch";
  if (static_cast<size_t>(ordinal) >= operands.size())
    return std::string(what) + " ordinal " + std::to_string(ordinal) + " is out of range on this dispatch";
  const std::vector<LongType>& shape = operands[static_cast<size_t>(ordinal)].shape;
  if (static_cast<int>(shape.size()) < minRank)
    return std::string(what) + " has rank " + std::to_string(shape.size()) + ", expected >= " +
           std::to_string(minRank);
  shapeOut = shape;
  return "";
}

std::string shapeToString(const std::vector<LongType>& shape) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < shape.size(); ++i) out << (i ? ", " : "") << shape[i];
  out << "]";
  return out.str();
}

// DENSE_RECURRENCE: hidden*numGates == Wx's gate axis (the division
// denseRecurrenceGeometryOf itself performs, re-verified by multiplying
// back rather than trusting its quotient); hInit/cInit == [batch, hidden];
// hSeq/cSeq == the family's own TNS/SRU full-sequence layout; hLast/cLast ==
// [batch, hidden]. One mismatch is enough to fail the row -- the message
// names which exact invariant broke.
std::string checkDenseRecurrenceGeometry(const RowDispatch& d) {
  const DenseRecurrenceGeometry s = carried::denseRecurrenceGeometryOf(d);
  if (s.hidden <= 0 || s.batch <= 0 || s.seqLen <= 0)
    return "DENSE_RECURRENCE geometry has an empty seqLen/batch/hidden extent";

  const bool sru = d.denseRecurrence.program.kind == DenseRecurrenceOpKind::SRU;
  const LongType numGates = d.denseRecurrence.program.numGates;
  if (numGates <= 0) return "DENSE_RECURRENCE declares numGates <= 0";

  std::vector<LongType> wxShape;
  std::string reason = geometryOperandShape(d.slot.inputs, s.wx, 2, "DENSE_RECURRENCE Wx", wxShape);
  if (!reason.empty()) return reason;
  const LongType gateAxis = sru ? wxShape.front() : wxShape.back();
  if (gateAxis != s.hidden * numGates)
    return "DENSE_RECURRENCE hidden*numGates (" + std::to_string(s.hidden) + "*" + std::to_string(numGates) +
           "=" + std::to_string(s.hidden * numGates) + ") != Wx gate axis (" + std::to_string(gateAxis) + ")";

  const std::vector<LongType> batchHidden{s.batch, s.hidden};
  for (const auto& named : {std::make_pair(s.hInit, "hInit"), std::make_pair(s.cInit, "cInit"),
                            std::make_pair(s.hLast, "hLast (output)"), std::make_pair(s.cLast, "cLast (output)")}) {
    if (named.first < 0) continue;
    std::vector<LongType> shape;
    const bool output = std::string(named.second).find("output") != std::string::npos;
    reason = geometryOperandShape(output ? d.slot.outputs : d.slot.inputs, named.first, 2,
                                  (std::string("DENSE_RECURRENCE ") + named.second).c_str(), shape);
    if (!reason.empty()) return reason;
    if (shape != batchHidden)
      return "DENSE_RECURRENCE " + std::string(named.second) + " shape " + shapeToString(shape) +
             " != derived [batch, hidden] " + shapeToString(batchHidden);
  }

  if (s.hSeq >= 0) {
    std::vector<LongType> hSeqShape;
    reason = geometryOperandShape(d.slot.outputs, s.hSeq, 3, "DENSE_RECURRENCE hSeq output", hSeqShape);
    if (!reason.empty()) return reason;
    const std::vector<LongType> expected =
        sru ? std::vector<LongType>{s.batch, s.hidden, s.seqLen} : std::vector<LongType>{s.seqLen, s.batch, s.hidden};
    if (hSeqShape != expected)
      return "DENSE_RECURRENCE hSeq output shape " + shapeToString(hSeqShape) + " != derived " +
             (sru ? std::string("[batch, hidden, seqLen] ") : std::string("[seqLen, batch, hidden] ")) +
             shapeToString(expected);
  }
  if (sru && s.cSeq >= 0) {
    std::vector<LongType> cSeqShape;
    reason = geometryOperandShape(d.slot.outputs, s.cSeq, 3, "DENSE_RECURRENCE cSeq output", cSeqShape);
    if (!reason.empty()) return reason;
    const std::vector<LongType> expected{s.batch, s.hidden, s.seqLen};
    if (cSeqShape != expected)
      return "DENSE_RECURRENCE cSeq output shape " + shapeToString(cSeqShape) +
             " != derived [batch, hidden, seqLen] " + shapeToString(expected);
  }
  return "";
}

// TRIANGULAR_SOLVE: A's trailing [n, n], b's trailing [n, columns], output's
// trailing [n, columns], and A's own leading batch dims equal to the
// geometry's own batchShape -- every operand this family's geometry names,
// cross-checked against the shapes the row's own sample instance declares.
std::string checkTriangularSolveGeometry(const RowDispatch& d) {
  const TriangularSolveGeometry s = carried::triangularSolveGeometryOf(d);
  if (s.n <= 0 || s.columns <= 0) return "TRIANGULAR_SOLVE geometry has an empty n/columns extent";

  std::vector<LongType> aShape, bShape, outShape;
  std::string reason = geometryOperandShape(d.slot.inputs, s.a, 2, "TRIANGULAR_SOLVE A", aShape);
  if (!reason.empty()) return reason;
  reason = geometryOperandShape(d.slot.inputs, s.b, 2, "TRIANGULAR_SOLVE b", bShape);
  if (!reason.empty()) return reason;
  reason = geometryOperandShape(d.slot.outputs, s.output, 2, "TRIANGULAR_SOLVE output", outShape);
  if (!reason.empty()) return reason;

  const std::vector<LongType> aTail(aShape.end() - 2, aShape.end());
  const std::vector<LongType> nn{s.n, s.n};
  if (aTail != nn)
    return "TRIANGULAR_SOLVE A's trailing shape " + shapeToString(aTail) + " != derived [n, n] " + shapeToString(nn);

  const std::vector<LongType> bTail(bShape.end() - 2, bShape.end());
  const std::vector<LongType> nColumns{s.n, s.columns};
  if (bTail != nColumns)
    return "TRIANGULAR_SOLVE b's trailing shape " + shapeToString(bTail) + " != derived [n, columns] " +
           shapeToString(nColumns);

  const std::vector<LongType> outTail(outShape.end() - 2, outShape.end());
  if (outTail != nColumns)
    return "TRIANGULAR_SOLVE output's trailing shape " + shapeToString(outTail) + " != derived [n, columns] " +
           shapeToString(nColumns);

  const std::vector<LongType> aBatch(aShape.begin(), aShape.end() - 2);
  if (aBatch != s.batchShape)
    return "TRIANGULAR_SOLVE A's leading batch shape " + shapeToString(aBatch) +
           " != geometry's own derived batchShape " + shapeToString(s.batchShape);
  return "";
}

// ── Tier 3: one centrally-derived minimal isolating row per declared primitive ──
//
// formatPrimitiveDeclarationReport's own PRIMITIVE_DECL lines (below) say
// whether a lane's translation table ASSIGNS a given ExprOp/TensorOp token
// at all. They say nothing about whether this suite has a real catalog row
// that lets a test actually RUN that one token through the production DSP
// path, isolated from every neighbouring primitive. The PRIMITIVE_ROW lines
// this section adds close that gap: for every ExprOp/TensorOp, the smallest
// REGISTERED KernelSpec row (registerBuiltinKernelSpecs; never a new row)
// whose own program isolates it. A primitive with no such row reports
// NONE:<reason> -- a visible, explained gap, never a silently skipped cell.

// Whether `op`, reached while isolating `target` in an ExprGraph walk, is
// allowed beside it: `target` itself, a leaf (INPUT/SCALAR_PARAM/CONST_F),
// or the STORAGE_ROUND conversion boundary, every one of them composable
// with anything per the task's own isolation rule. LOOP_RESULT's only child
// is the BOUNDED_LOOP node it reads a frozen carried value from (KernelExpr.h's
// own doc comment on LOOP_RESULT) -- a structural prerequisite of the op
// itself, not a neighbouring primitive mixed into the same program, so it is
// the one target-specific exception.
bool isolationAllowsAccompanying(ExprOp op, ExprOp target) {
  if (op == target) return true;
  if (op == ExprOp::INPUT || op == ExprOp::SCALAR_PARAM || op == ExprOp::CONST_F || op == ExprOp::STORAGE_ROUND)
    return true;
  if (target == ExprOp::LOOP_RESULT && op == ExprOp::BOUNDED_LOOP) return true;
  return false;
}

// Every node reachable from `graph`'s own output roots (ExprGraph::outputCount/
// outputIndex) through ExprNode::a/b/c, deduplicated (a DAG may share one node
// under more than one parent). Never descends into a BOUNDED_LOOP node's own
// nested loop-body sub-graph: BOUNDED_LOOP "is leaf-like: no ordinary a/b/c
// children" (KernelExpr.h's own doc comment), so this walk already treats it
// exactly like every other node -- `target` itself, isolationAllowsAccompanying's
// exception, or a disqualifying "something else". Returns the reachable count
// when every visited node qualifies and at least one is `target`; -1 when the
// graph is empty, or a disqualifying node was reached, or `target` never
// appears at all.
int32_t isolatingReachableCount(const ExprGraph& graph, ExprOp target) {
  if (graph.empty()) return -1;
  const std::vector<ExprNode>& nodes = graph.nodes();
  std::vector<bool> visited(nodes.size(), false);
  std::vector<int32_t> stack;
  const int32_t outputs = graph.outputCount();
  for (int32_t k = 0; k < outputs; ++k) stack.push_back(graph.outputIndex(k));
  bool sawTarget = false;
  int32_t count = 0;
  while (!stack.empty()) {
    const int32_t idx = stack.back();
    stack.pop_back();
    if (idx < 0 || static_cast<size_t>(idx) >= nodes.size() || visited[static_cast<size_t>(idx)]) continue;
    visited[static_cast<size_t>(idx)] = true;
    const ExprNode& node = nodes[static_cast<size_t>(idx)];
    if (!isolationAllowsAccompanying(node.op, target)) return -1;
    if (node.op == target) sawTarget = true;
    ++count;
    if (node.a >= 0) stack.push_back(node.a);
    if (node.b >= 0) stack.push_back(node.b);
    if (node.c >= 0) stack.push_back(node.c);
  }
  return sawTarget ? count : -1;
}

// One (row, reachable node count) pick; row == nullptr means none found yet.
struct IsolatingRowPick {
  const KernelSpec* row = nullptr;
  int32_t size = -1;
};

void considerIsolatingPick(IsolatingRowPick& best, const KernelSpec* row, int32_t size) {
  if (size < 0 || row == nullptr) return;
  if (best.row == nullptr || size < best.size) {
    best.row = row;
    best.size = size;
  }
}

// The smallest registered row whose own `body` isolates `target` -- or, for
// LOOP_CARRIED specifically (a leaf valid only inside a BOUNDED_LOOP's own
// nested loop-body sub-graph, never in a row's top-level body: see
// ExprGraph::loopCarried's doc comment), the smallest such nested loop body
// across every BOUNDED_LOOP node any row's `body` contains. `graph.loopBody(i)`
// takes the BOUNDED_LOOP node's own position in `nodes()` -- confirmed against
// every real call site (e.g. KernelExprEmitter.cpp's `graph.loopBody(node.a)`,
// LOOP_RESULT.a already being that position), never ExprNode::index.
IsolatingRowPick smallestIsolatingExprRow(ExprOp target) {
  IsolatingRowPick best;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || !row->hasBody) continue;
    if (target == ExprOp::LOOP_CARRIED) {
      const std::vector<ExprNode>& nodes = row->body.nodes();
      for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].op != ExprOp::BOUNDED_LOOP) continue;
        const ExprLoopBody& loop = row->body.loopBody(static_cast<int32_t>(i));
        considerIsolatingPick(best, row, isolatingReachableCount(loop.body, ExprOp::LOOP_CARRIED));
      }
      continue;
    }
    considerIsolatingPick(best, row, isolatingReachableCount(row->body, target));
  }
  return best;
}

// Program-size proxy for a TENSOR-primitive catalog pick: a row's own `body`
// node count when it has one, otherwise -- every KernelCategory the enum's
// own doc comment calls a "body-less op-table row" (MATMUL onward; REDUCTION/
// SCAN's own program lives in dedicated fields, not `body`) -- `numInputs` as
// the next-best, honestly coarser, measure, scaled well above any real body
// size so a row that DOES have a body always wins a tie against one that does
// not.
int64_t rowProgramSize(const KernelSpec& row) {
  if (row.hasBody) return static_cast<int64_t>(row.body.nodes().size());
  return static_cast<int64_t>(row.numInputs) * 1000;
}

const KernelSpec* smallestRowWithCategory(KernelCategory category) {
  const KernelSpec* best = nullptr;
  int64_t bestSize = 0;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || row->category != category) continue;
    const int64_t size = rowProgramSize(*row);
    if (best == nullptr || size < bestSize) {
      best = row;
      bestSize = size;
    }
  }
  return best;
}

const KernelSpec* smallestRowNamed(const std::vector<const char*>& names) {
  const KernelSpec* best = nullptr;
  int64_t bestSize = 0;
  for (const char* name : names) {
    const KernelSpec* row = findRowByName(name);
    if (row == nullptr) continue;
    const int64_t size = rowProgramSize(*row);
    if (best == nullptr || size < bestSize) {
      best = row;
      bestSize = size;
    }
  }
  return best;
}

// One ExprOp/TensorOp primitive's isolating-row verdict: either a real row
// name (`noneReason` empty) or a reason why none exists -- never silently
// skipped.
//
// PRIMITIVE_ROW is the REGISTRY-tier answer only: the smallest REGISTERED
// KernelSpec row whose own program isolates the primitive. When no registered
// row does (the common case for every leaf/control/conversion primitive and
// every lane-presentation TensorOp token), the reason string ends with
// "; isolated transiently by <transientRowName> (TRANSIENT_PROBE,
// KernelPrimitiveLaneProbe.cpp)" naming the exact TRANSIENT isolation row
// that file builds and value-checks per lane (TransientElementwiseRow.cpp's
// transientPrimitiveRow / transientPrimitiveTensorRow), so a coverage tool
// reading PRIMITIVE_ROW alone can attribute the primitive's real probe
// without parsing PRIMITIVE_TRANSIENT_PROBE separately. The line grammar is
// unchanged (still "PRIMITIVE_ROW <EXPR|TENSOR> <primitive> <row-or-NONE:reason>",
// one line per primitive); only the reason's content carries the attribution.
struct PrimitiveRowPick {
  std::string rowName;
  std::string noneReason;
};

PrimitiveRowPick pickExprRowFor(ExprOp op) {
  const IsolatingRowPick pick = smallestIsolatingExprRow(op);
  if (pick.row != nullptr) return PrimitiveRowPick{pick.row->name, ""};
  // Fail-closed, never a guessed fallback: if this factory cannot isolate the
  // op either, the reason stays the plain registry-tier explanation and the
  // gap remains visible as NONE with no false attribution.
  if (transientPrimitiveRowSupported(op)) {
    return PrimitiveRowPick{"", std::string("no registered row's body (or, for LOOP_CARRIED, a nested "
                                            "BOUNDED_LOOP body) reaches ") +
                                        exprOpName(op) + " with only a leaf/STORAGE_ROUND besides it; isolated "
                                        "transiently by " +
                                        transientPrimitiveRow(op, DataType::FLOAT32, DataType::UNKNOWN)->name +
                                        " (TRANSIENT_PROBE, KernelPrimitiveLaneProbe.cpp)"};
  }
  return PrimitiveRowPick{"", std::string("no registered row's body (or, for LOOP_CARRIED, a nested "
                                          "BOUNDED_LOOP body) reaches ") +
                                      exprOpName(op) + " with only a leaf/STORAGE_ROUND besides it"};
}

PrimitiveRowPick pickTensorRowFor(TensorOp op) {
  switch (op) {
    case TensorOp::REDUCE:
    case TensorOp::HALVES:
    case TensorOp::SELECT:
    case TensorOp::BELOW: {
      // KernelTemplates.h's own tensor-token doc comment: "exactly as an
      // expanded REDUCE is built from HALVES / SELECT / BELOW" -- the
      // smallest REDUCTION-category row is the one shared isolating case
      // this direct quote names for all four tokens.
      const KernelSpec* row = smallestRowWithCategory(KernelCategory::REDUCTION);
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", std::string("no registered REDUCTION-category row exists to isolate ") +
                                      tensorOpName(op)};
    }
    case TensorOp::CONTRACT: {
      const KernelSpec* row = smallestRowWithCategory(KernelCategory::MATMUL);
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", "no registered MATMUL-category row exists to isolate CONTRACT"};
    }
    case TensorOp::FILL: {
      // TensorOp doc: "FILL `constant` in the compute type, of `shape`" --
      // exactly CONSTANT_GENERATION's own category purpose.
      const KernelSpec* row = smallestRowWithCategory(KernelCategory::CONSTANT_GENERATION);
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", "no registered CONSTANT_GENERATION-category row exists to isolate FILL"};
    }
    case TensorOp::TAKE:
    case TensorOp::OFFSET: {
      // "An index read (ADR-0128, MapTemplates.h) addresses its inputs
      // through positions it computes ...: OFFSET ... TAKE ..." -- the
      // TensorOp doc comment groups both under the same mechanism, so the
      // same row isolates both: "gather", this suite's own existing
      // TAKE_POSITIONS probe target (kProbes above).
      const KernelSpec* row = findRowByName("gather");
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", "the \"gather\" row (this suite's own ADR-0128 index-read probe target) "
                                  "is not registered"};
    }
    case TensorOp::PRECEDES: {
      // TensorOp doc: "An index fold's tie-break" -- the legacy FirstIndex/
      // LastIndex rows' sole purpose (already this suite's own
      // REDUCE_FIRST_MATCH/REDUCE_LAST_MATCH probe targets above).
      const KernelSpec* row = smallestRowNamed({"indexreduce/FirstIndex", "indexreduce/LastIndex"});
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", "neither \"indexreduce/FirstIndex\" nor \"indexreduce/LastIndex\" "
                                  "is registered"};
    }
    case TensorOp::LOOP: {
      // TensorOp doc: "`bound` rounds of `body` over the carried `operands`"
      // -- exactly the carried-state recurrence this suite's own
      // CARRIED_LOOP/DENSE_RECURRENCE probes above already target.
      const KernelSpec* row = smallestRowNamed({"lstmLayer", "gru", "sru"});
      if (row != nullptr) return PrimitiveRowPick{row->name, ""};
      return PrimitiveRowPick{"", "none of \"lstmLayer\"/\"gru\"/\"sru\" (this suite's own "
                                  "DENSE_RECURRENCE geometry probe rows) is registered"};
    }
    default:
      break;
  }
  // Every remaining token (WIDEN, NARROW, READ, BROADCAST, CHUNK, POSITIONS,
  // WHEN, PERMUTE, PREFIX, IOTA) is, per KernelTemplates.h's own tensor-token
  // doc comment, a lane-presentation or sub-program addressing primitive:
  // reached by nearly every row that has any body at all (WIDEN/NARROW/READ/
  // BROADCAST), or only inside another token's own expansion (CHUNK/POSITIONS
  // inside a streamed REDUCE; WHEN inside TokenPrograms.h's row-parameter-
  // gated branch; PERMUTE/PREFIX/IOTA inside a lane's own layout/scan/range
  // addressing) -- never a distinguishing feature of one specific catalog row
  // the way REDUCE/CONTRACT/TAKE/OFFSET/LOOP/PRECEDES/FILL above are. Not
  // derivable as a standalone isolating row from the public KernelSpec
  // catalog without inspecting each lane's own admission templates, which
  // this additive report does not attempt.
  //
  // Fail-closed attribution, mirroring pickExprRowFor: when the transient
  // TensorOp factory (TransientElementwiseRow.cpp) does isolate the token,
  // the reason names that row's name so the coverage tools can attribute the
  // primitive's real per-lane transient probe; when it does not, the plain
  // lane-presentation explanation stands and the gap stays visible.
  const std::string presentationReason =
      std::string(tensorOpName(op)) +
      " is a lane-presentation/sub-program addressing primitive with no single "
      "catalog row that isolates it apart from the token it serves";
  if (transientPrimitiveTensorRowSupported(op)) {
    return PrimitiveRowPick{"", presentationReason + "; isolated transiently by " +
                                     transientPrimitiveTensorRow(op, DataType::FLOAT32)->name +
                                     " (TRANSIENT_PROBE, KernelPrimitiveLaneProbe.cpp)"};
  }
  return PrimitiveRowPick{"", presentationReason};
}

// ── Tier 4: catalog-derived per-primitive witness ───────────────────────────
//
// Tier 3 above answers "is there a row that ISOLATES this primitive" (only
// `target` plus a leaf/STORAGE_ROUND beside it) -- a strict criterion that
// reports NONE for every TensorOp token pickTensorRowFor's own doc comment
// calls "reached by nearly every row that has any body at all" (WIDEN,
// NARROW, READ, BROADCAST, ...), because no row isolates them. This tier
// instead answers the weaker, task-motivating question a Triton-CPU
// arith.negf legalization gap actually needed caught: "is there a row whose
// REAL program reaches this primitive at all when it actually runs, so
// running that row on a lane actually exercises it" -- the smallest such row
// (fewest body nodes via rowProgramSize, then name order for determinism), at
// one representative dtype per DtypeClass the row declares (every class
// dtypeClassOf can return, including FP8/QUANTIZED when a row admits them --
// never fewer than that). A primitive with no witness at all reports NONE --
// visible, never a silently-skipped cell. See formatPrimitiveDeclarationReport's
// PRIMITIVE_WITNESS lines below for how this is surfaced, and
// KernelPrimitiveLaneTierTest.java for how a real named lane consumes it.
//
// Both witness kinds below are implemented AFTER computeRowClosure/
// computeRowTensorClosure (this file's Tier 6), which they reuse directly
// rather than re-deriving:
//   - EXPR: smallestExprWitnessRow walks computeRowClosure(row).expr -- the
//     row's COMPLETE own ExprOp program (every ExprGraph field, transitively
//     through composite/compositeAlternatives ROW references), independent
//     of `hasBody` (hasBody is true only for per-element rows -- a
//     REDUCTION/MATMUL/ATTENTION/RECURRENT row's MAX/MIN/FMA/... usage lives
//     in `reduction.combine`/`matmulEpilogue`/`positionBias`/... instead of
//     `body`, which the OLD body-only, hasBody-gated walk here could never
//     see, reporting every such primitive NONE even though a registered row
//     plainly uses it).
//   - TENSOR: smallestTensorWitnessRow walks computeRowTensorClosure(dispatch)
//     -- the SAME admission-probed closure Tier 6's PRIMITIVE_CLOSURE TENSOR/
//     TENSOR_EXPANDED fields already derive generically for every row, not
//     the KernelCategory heuristic pickTensorRowFor above (kept only for
//     Tier 3's PRIMITIVE_ROW line, which predates this closure machinery).
//     Unlike Tier 6's own report (which leaves per-element rows TENSOR "-"
//     because their body already states their complete per-element
//     computation), the witness search below runs the SAME probe over EVERY
//     row, per-element included: a per-element row's own MAP admission
//     (admitStage/admitSlot, RowDispatchTemplates.h) reaches requireTokens()
//     for WIDEN/NARROW/READ/BROADCAST/CHUNK/... exactly like every other
//     category, so excluding per-element rows from the witness search would
//     silently drop every lane-presentation primitive pickTensorRowFor's own
//     doc comment already admits has "no single catalog row that isolates
//     it" -- the admission probe, not a hand-picked row, is the only thing
//     that can name one.

// One short dtype label (kernelDTypeBitNames()'s own vocabulary, e.g. "F32")
// per distinct DtypeClass `row` declares, in kernelDTypeBitNames()'s fixed
// canonical order -- which, combined with dtypeClassOf's own fixed mapping,
// makes the representative per class deterministic: F32 for FLOAT, F16 for
// NARROW_FLOAT, I32 for INTEGER, BOOL for BOOL, and whichever bit
// kernelDTypeBitNames() lists first for FP8/QUANTIZED when a row admits one
// (never excluded: a row that declares an FP8/QUANTIZED bit gets a witness
// cell for it, exactly like every other class).
std::vector<std::string> witnessDtypeLabels(const KernelSpec& row) {
  std::vector<std::string> out;
  std::set<DtypeClass> seen;
  const uint32_t admitted = effectiveKernelSpecDtypes(&row);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type == DataType::UNKNOWN) continue;
    const DtypeClass cls = dtypeClassOf(type);
    if (cls == DtypeClass::COUNT) continue;
    if (!seen.insert(cls).second) continue;
    out.push_back(bit.second);
  }
  return out;
}

// ── Tier 2c: CONVERSION_RULE block (ADR-0165 Decision 4) ───────────────────
//
// Lane-free: every (from, to) pair this probes runs through the row's own
// native "cast" op and the reference lane's evaluation of that SAME row
// (dispatchSlot/evaluateOnReferenceLane, RefWholeLane vs RefStreamedLane --
// identical machinery to kProbes above), never a second conversion
// implementation. The 13 DataTypes below are exactly the ones "cast"
// (cast.cpp's isCastStorageType) and conversionRuleOf (ConversionCompositions.h)
// both admit as a non-FP8 source/destination -- BOOL, every INT*/UINT*, HALF,
// BFLOAT16, FLOAT32, DOUBLE.
constexpr DataType kConversionDtypes[] = {
    DataType::BOOL,     DataType::INT8,     DataType::INT16,    DataType::INT32,    DataType::INT64,
    DataType::UINT8,    DataType::UINT16,   DataType::UINT32,   DataType::UINT64,   DataType::HALF,
    DataType::BFLOAT16, DataType::FLOAT32,  DataType::DOUBLE,
};

// Exact [lo, hi] of an integer DataType, as int64_t. UINT64's `hi` is the
// int64_t BIT-REINTERPRETATION of UINT64_MAX (0xFFFF...FFFF, i.e. -1), the
// same convention refEncodeInt/refDecodeInt and NDArray::p<int64_t> already
// use for an unsigned 64-bit storage element -- never a lossy double.
void integerDtypeBounds(DataType type, int64_t& lo, int64_t& hi) {
  switch (type) {
    case DataType::BOOL: lo = 0; hi = 1; break;
    case DataType::INT8: lo = std::numeric_limits<int8_t>::min(); hi = std::numeric_limits<int8_t>::max(); break;
    case DataType::UINT8: lo = 0; hi = std::numeric_limits<uint8_t>::max(); break;
    case DataType::INT16: lo = std::numeric_limits<int16_t>::min(); hi = std::numeric_limits<int16_t>::max(); break;
    case DataType::UINT16: lo = 0; hi = std::numeric_limits<uint16_t>::max(); break;
    case DataType::INT32: lo = std::numeric_limits<int32_t>::min(); hi = std::numeric_limits<int32_t>::max(); break;
    case DataType::UINT32: lo = 0; hi = std::numeric_limits<uint32_t>::max(); break;
    case DataType::INT64: lo = std::numeric_limits<int64_t>::min(); hi = std::numeric_limits<int64_t>::max(); break;
    case DataType::UINT64: lo = 0; hi = -1; break;
    default: lo = 0; hi = 0; break;
  }
}

// The task's curated integer-source edge set (min, max, -1, 0, 1, 255, 256,
// 65535, 65536, 2^31-1, 2^31, 2^53+1), filtered to what `from` actually
// represents: a literal outside [lo, hi] (e.g. 2^31 for an INT32 source) is
// dropped rather than silently wrapped, so every emitted value is a real,
// representable element of `from`, never a reinterpreted overflow. UINT64 is
// never range-filtered against `hi` (which is itself the -1 bit
// reinterpretation above, not a usable upper compare bound) -- every
// non-negative literal already fits a 64-bit unsigned range.
std::vector<int64_t> integerEdgeCandidates(DataType from) {
  int64_t lo = 0, hi = 0;
  integerDtypeBounds(from, lo, hi);
  const bool unsignedSrc = refIsUnsignedType(from);
  std::vector<int64_t> out = {lo, hi};
  constexpr int64_t kLiterals[] = {-1,         0,          1,          255,        256,
                                    65535,      65536,      2147483647LL, 2147483648LL, 9007199254740993LL};
  for (int64_t v : kLiterals) {
    if (unsignedSrc && v < 0) continue;
    if (from != DataType::UINT64 && (v < lo || v > hi)) continue;
    out.push_back(v);
  }
  std::vector<int64_t> deduped;
  for (int64_t v : out)
    if (std::find(deduped.begin(), deduped.end(), v) == deduped.end()) deduped.push_back(v);
  return deduped;
}

// The task's curated float-source edge set (NaN, +-inf, +-max/lowest, +-0,
// smallest subnormal, 0.5/1.5/2.5/-0.5/-1.5 round-half cases), each value
// exact in `from`'s OWN storage width -- never approximated through a wider
// or narrower float's constants, which is why this is four explicit cases
// rather than one templated helper (HALF/BFLOAT16 promote through `float`;
// DOUBLE must not be narrowed through `float` at all).
std::vector<double> floatEdgeCandidates(DataType from) {
  switch (from) {
    case DataType::HALF: {
      using L = std::numeric_limits<float16>;
      return {static_cast<double>(static_cast<float>(L::quiet_NaN())),
              static_cast<double>(static_cast<float>(L::infinity())),
              -static_cast<double>(static_cast<float>(L::infinity())),
              static_cast<double>(static_cast<float>(L::max())),
              static_cast<double>(static_cast<float>(L::lowest())),
              0.0, -0.0,
              static_cast<double>(static_cast<float>(L::denorm_min())),
              0.5, 1.5, 2.5, -0.5, -1.5};
    }
    case DataType::BFLOAT16: {
      using L = std::numeric_limits<bfloat16>;
      return {static_cast<double>(static_cast<float>(L::quiet_NaN())),
              static_cast<double>(static_cast<float>(L::infinity())),
              -static_cast<double>(static_cast<float>(L::infinity())),
              static_cast<double>(static_cast<float>(L::max())),
              static_cast<double>(static_cast<float>(L::lowest())),
              0.0, -0.0,
              static_cast<double>(static_cast<float>(L::denorm_min())),
              0.5, 1.5, 2.5, -0.5, -1.5};
    }
    case DataType::FLOAT32: {
      using L = std::numeric_limits<float>;
      return {static_cast<double>(L::quiet_NaN()), static_cast<double>(L::infinity()),
              -static_cast<double>(L::infinity()), static_cast<double>(L::max()),
              static_cast<double>(L::lowest()), 0.0, -0.0, static_cast<double>(L::denorm_min()),
              0.5, 1.5, 2.5, -0.5, -1.5};
    }
    case DataType::DOUBLE: {
      using L = std::numeric_limits<double>;
      return {L::quiet_NaN(), L::infinity(), -L::infinity(), L::max(), L::lowest(), 0.0, -0.0,
              L::denorm_min(), 0.5, 1.5, 2.5, -0.5, -1.5};
    }
    default:
      return {};
  }
}

// floatEdgeCandidates(from) plus two kinds of DESTINATION-aware values this
// probe's row-level framing (one input array, one target dtype) needs added
// per (from, to) rather than per `from` alone:
//   - half/bf16 round-to-even midpoints, only for FLOAT32/DOUBLE -> HALF/
//     BFLOAT16: exactly halfway between two adjacent representable values at
//     1.0 (1.0 + 2^-11 for HALF's 10 mantissa bits, 1.0 + 2^-8 for BFLOAT16's
//     7), where round-to-nearest-even must land on 1.0 (mantissa LSB 0) and
//     a plain round-half-up implementation would not.
//   - the saturating-int destination's own min/max/min-1/max+1, read
//     directly from saturatingConversionPlan (ConversionCompositions.h) --
//     never re-derived -- so "target max" is the SAME constant
//     composeSaturatingFloatToInt itself clamps to.
std::vector<double> conversionFloatEdgeValues(DataType from, DataType to) {
  std::vector<double> values = floatEdgeCandidates(from);
  if ((to == DataType::HALF || to == DataType::BFLOAT16) &&
      (from == DataType::FLOAT32 || from == DataType::DOUBLE)) {
    const double midpoint = to == DataType::HALF ? (1.0 + 1.0 / 2048.0) : (1.0 + 1.0 / 256.0);
    values.push_back(midpoint);
    values.push_back(-midpoint);
  }
  const SaturatingConversionPlan plan = saturatingConversionPlan(from, to);
  if (plan.valid) {
    values.push_back(plan.clampHigh);       // target max, in the float domain the rule clamps in
    values.push_back(plan.upperExclusive);  // target max + 1 (the exact saturation threshold)
    values.push_back(plan.lower);           // target min
    values.push_back(plan.lower - 1.0);     // target min - 1
    // An unsigned target's upper half starts at the sign bit of the same-width
    // signed integer: a conversion carried through that signed type is exact
    // below 2^(bits - 1) and, unless the lane states the upper half itself,
    // wrong from it (measured: OpenVINO FLOAT32 -> UINT32).
    if (refIsUnsignedType(plan.destination)) values.push_back(plan.upperExclusive / 2.0);
  }
  return values;
}

// `bits` (of `type`) formatted for a CONVERSION_CELL detail field: the plain
// decoded number, through the SAME refDecodeInt/refDecodeFloat every
// comparison in this block already uses -- an unsigned 64-bit value is
// printed as its true non-negative magnitude (refDecodeInt's own
// bit-reinterpretation convention would otherwise print UINT64_MAX as "-1").
// A float value also carries its raw bits: every NaN decodes to "nan", so the
// payload two sides disagree on is visible only there.
std::string formatConversionValue(uint64_t bits, DataType type) {
  if (!refIsIntegralType(type)) {
    std::ostringstream s;
    s << refDecodeFloat(bits, type) << "(0x" << std::hex << bits << ")";
    return s.str();
  }
  if (refIsUnsignedType(type)) return std::to_string(static_cast<uint64_t>(refDecodeInt(bits, type)));
  return std::to_string(refDecodeInt(bits, type));
}

// ── Tier 2d: REINTERPRET block ("bitcast" at every source/target pair) ─────
//
// The storage types "bitcast" is driven at: kConversionDtypes and the two FP8
// types. bitcast.cpp admits any storage type and compares element sizes only.
constexpr DataType kReinterpretDtypes[] = {
    DataType::BOOL,     DataType::INT8,    DataType::INT16,  DataType::INT32,  DataType::INT64,
    DataType::UINT8,    DataType::UINT16,  DataType::UINT32, DataType::UINT64, DataType::HALF,
    DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE, DataType::FLOAT8, DataType::FLOAT8_E5M2,
};

// The float source values of a REINTERPRET cell: floatEdgeCandidates' set, and
// for an FP8 source (which that set does not state) values both FP8 formats
// hold exactly.
std::vector<double> reinterpretFloatValues(DataType from) {
  std::vector<double> values = floatEdgeCandidates(from);
  if (values.empty())
    values = {std::numeric_limits<double>::quiet_NaN(), 0.0, -0.0, 0.5, 1.0, 1.5, 2.5, -0.5, -1.0, -1.5};
  return values;
}

// encodeArrayBits reads through NDArray's typed accessors, and those give
// every NaN of a float type one pattern: a NaN's payload is not observable
// there. Two encodings of one `type` element are the same element when their
// bits are equal or, for a float type, both are NaN.
bool sameEncodedElement(uint64_t a, uint64_t b, DataType type) {
  if (a == b) return true;
  if (refIsIntegralType(type)) return false;
  return std::isnan(refDecodeFloat(a, type)) && std::isnan(refDecodeFloat(b, type));
}

// True when `got` -- a `to` element as encodeArrayBits encodes it -- is the
// stored pattern `raw`. A BOOL element is encoded as the truth of its byte
// (refEncodeInt), so `raw` is taken through the same rule first.
bool reinterpretedElementMatches(uint64_t got, uint64_t raw, DataType to) {
  return sameEncodedElement(got, refIsIntegralType(to) ? refEncodeInt(refDecodeInt(raw, to), to) : raw, to);
}

std::string formatElementBits(uint64_t bits) {
  std::ostringstream s;
  s << "0x" << std::hex << bits;
  return s.str();
}

// One encoded `type` element as a mismatch detail prints it: the decoded value
// at round-trip precision (17 significant digits, so values that differ in the
// last bit never print alike) and its raw bits.
std::string formatMismatchElement(uint64_t bits, DataType type) {
  std::ostringstream s;
  s.precision(17);
  if (refIsIntegralType(type))
    s << refDecodeInt(bits, type);
  else
    s << refDecodeFloat(bits, type);
  s << "(" << formatElementBits(bits) << ")";
  return s.str();
}

// The element that decides a bit-exact PRIMITIVE_CELL verdict: the first
// output k and element j where native's encoding differs from the reference
// lane's, as "output<k>:<j>:native=<value>:reference=<value>" (or the two
// lengths when they differ). Empty when every output agrees. Both PRIMITIVE
// comparison sites state it, so a MISMATCH carries its own evidence: every
// input of the output's length (an elementwise operand) appends its element j
// as ":in<i>=<value>", the operands that produced the differing element.
std::string elementOperands(const std::vector<NDArray*>& inputs, size_t length, size_t j) {
  std::string text;
  for (size_t i = 0; i < inputs.size(); ++i) {
    NDArray* input = inputs[i];
    if (input == nullptr || static_cast<size_t>(input->lengthOf()) != length) continue;
    const std::vector<uint64_t> bits = encodeArrayBits(input);
    if (j < bits.size()) text += ":in" + std::to_string(i) + "=" + formatMismatchElement(bits[j], input->dataType());
  }
  return text;
}

std::string firstOutputMismatch(const std::vector<std::vector<uint64_t>>& nativeBits,
                                const std::vector<NDArray*>& outputs, const std::vector<NDArray*>& inputs) {
  for (size_t k = 0; k < outputs.size() && k < nativeBits.size(); ++k) {
    const std::vector<uint64_t> laneBits = encodeArrayBits(outputs[k]);
    if (laneBits == nativeBits[k]) continue;
    const std::string output = "output" + std::to_string(k) + ":";
    if (laneBits.size() != nativeBits[k].size())
      return output + "length:native=" + std::to_string(nativeBits[k].size()) +
             ":reference=" + std::to_string(laneBits.size());
    const DataType type = outputs[k]->dataType();
    for (size_t j = 0; j < laneBits.size(); ++j) {
      if (laneBits[j] == nativeBits[k][j]) continue;
      return output + std::to_string(j) + ":native=" + formatMismatchElement(nativeBits[k][j], type) +
             ":reference=" + formatMismatchElement(laneBits[j], type) + elementOperands(inputs, laneBits.size(), j);
    }
  }
  return "";
}

// The comparator one cell is judged by (INC-6a8e4357f777: one cell, one verdict). ContractionUlpBounds.h /
// ADR-0184 decision 5: two results owe each other their bits only when both contraction folds are FRAMEWORK
// (contractionOrdersOweBits); every other pair is a vendor- or target-ordered fold, for which equal bits would be
// luck. A cell whose dispatch contracts nothing (no MATMUL program) has no K fold and is judged on its bits.
//
// Native here is runReferenceNative / runRowGraphNatively, which run every op under a
// BlasHelper::ThreadDelegationOff (ReferenceLaneHarness.cpp runSampleWith and runRowNatively), so native's order is
// nativeContractionOrder asked under that same scope: on a host build BlasHelper::hasGEMM is false for every type
// there, so helpers/cpu/MmulHelper.cpp's mmulMxM skips sgemm/dgemm and runs usualGemm (AggregateType accumulator,
// ascending K, -ffp-contract=off); on a CUDA build the vendor GEMMs are off the same way. The reference lanes are
// interpreters whose CONTRACT (tokenContractWhole, and every expanded K chain) folds the framework's ascending
// chain: FRAMEWORK. A contracting cell whose pair owes no bits is ORDER_UNOWED, which fails the cell, never a
// raw-bit verdict.
struct CellComparator {
  bool rawBits = true;
  std::string text;
};

CellComparator cellComparator(const RowDispatch& dispatch, DataType outputType) {
  if (dispatch.kind != RowProgramKind::MATMUL) return {true, "RAW_BITS:no-contraction"};
  ContractionOrder native;
  {
    const BlasHelper::ThreadDelegationOff ownGemm;
    native = nativeContractionOrder(outputType);
  }
  const ContractionOrder lane = ContractionOrder::FRAMEWORK;
  const bool owed = contractionOrdersOweBits(native, lane);
  return {owed, std::string(owed ? "RAW_BITS" : "ORDER_UNOWED") + ":native=" + contractionOrderName(native) +
                    ",lane=" + contractionOrderName(lane)};
}

DataType cellOutputType(const std::vector<NDArray*>& outputs) {
  return outputs.empty() || outputs.front() == nullptr ? DataType::UNKNOWN : outputs.front()->dataType();
}

// Runs the registered op `opName` natively over the probe instance's inputs and integer arguments into fresh outputs of
// the instance's own output shapes and dtypes (libnd4j's own kernel: platform helpers off, as runRowNatively runs a
// node), and fills `bits` with each output's encoding. "" when it ran, else why it did not.
std::string runProbeNativeOp(const char* opName, const RowGraphProbeInstance& instance,
                             std::vector<std::vector<uint64_t>>& bits) {
  ::sd::ops::DeclarableOp* op = ::sd::ops::OpRegistrator::getInstance().getOperation(opName);
  if (op == nullptr) return std::string(opName) + " is not a registered op";
  std::vector<NDArray*> outputs;
  std::string error;
  try {
    graph::Context ctx(1);
    for (size_t i = 0; i < instance.inputs.size(); ++i) ctx.setInputArray(static_cast<int>(i), instance.inputs[i]);
    for (size_t k = 0; k < instance.outputs.size(); ++k) {
      NDArray* like = instance.outputs[k];
      std::vector<LongType> shape(like->shapeOf(), like->shapeOf() + like->rankOf());
      outputs.push_back(new NDArray('c', shape, like->dataType(), LaunchContext::defaultContext()));
      ctx.setOutputArray(static_cast<int>(k), outputs.back());
    }
    if (!instance.descriptor.iArgs.empty()) ctx.setIArguments(instance.descriptor.iArgs);
    ctx.allowHelpers(false);
    const Status status = op->execute(&ctx);
    if (status != Status::OK) error = std::string(opName) + " returned native status " + std::to_string(static_cast<int>(status));
  } catch (const std::exception& e) {
    error = std::string(opName) + " threw natively: " + e.what();
  }
  if (error.empty())
    for (NDArray* output : outputs) bits.push_back(encodeArrayBits(output));
  for (NDArray* output : outputs) delete output;
  return error;
}

// ── Tier 6: PRIMITIVE_CLOSURE (op -> primitive closure) ─────────────────────
//
// The reverse of PRIMITIVE_ROW/PRIMITIVE_WITNESS above (primitive -> one
// representative row): for every registered row, the complete ExprOp/
// TensorOp/referenced-row set its OWN declared program is built from.
// Derived from the exact structures a row's program already lives in
// (KernelSpec.h's ExprGraph-typed fields, RowGraph.h's RowGraphNode ROW
// CALLs) -- never a second, hand-maintained catalog. Native op identity ->
// row resolution is not repeated here: the catalog census already reports it
// (COVERAGE_NATIVE lines, KernelLaneCoverage.cpp), and this report stays free
// of the full lane-coverage computation so it remains cheap to produce.

// Generalizes exprGraphUsesOp above: the SAME reachable-from-outputs walk,
// including recursing into a BOUNDED_LOOP node's own nested loop-body
// sub-graph at any depth, but collecting every distinct ExprOp encountered
// instead of testing membership of one target op.
void collectExprOpsUsed(const ExprGraph& graph, std::set<ExprOp>& out) {
  if (graph.empty()) return;
  const std::vector<ExprNode>& nodes = graph.nodes();
  std::vector<bool> visited(nodes.size(), false);
  std::vector<int32_t> stack;
  const int32_t outputs = graph.outputCount();
  for (int32_t k = 0; k < outputs; ++k) stack.push_back(graph.outputIndex(k));
  while (!stack.empty()) {
    const int32_t idx = stack.back();
    stack.pop_back();
    if (idx < 0 || static_cast<size_t>(idx) >= nodes.size() || visited[static_cast<size_t>(idx)]) continue;
    visited[static_cast<size_t>(idx)] = true;
    const ExprNode& node = nodes[static_cast<size_t>(idx)];
    out.insert(node.op);
    if (node.op == ExprOp::BOUNDED_LOOP) collectExprOpsUsed(graph.loopBody(idx).body, out);
    if (node.a >= 0) stack.push_back(node.a);
    if (node.b >= 0) stack.push_back(node.b);
    if (node.c >= 0) stack.push_back(node.c);
  }
}

// Every ExprGraph-typed field KernelSpec.h declares on a row (body, plus the
// category-specific argument/epilogue/rotation/position-bias programs it
// also carries as plain ExprGraph members, PLUS the REDUCTION triple's own
// init/combine/finalize (+extras), the index-reduction indexMap, each
// multi-output epilogue, and the convolution epilogue builder): walking all
// of them, not just `body`, is what makes this a row's COMPLETE own ExprOp
// program rather than only its per-element body. A REDUCTION row's monoid
// (SUM/PROD/MAX/MIN/...) is the root node of `reduction.combine` itself
// (ReduceContract.cpp's decodeCombineMonoid reads root.op directly off this
// SAME field), so MAX/MIN/ADD/MUL never show up in `body` for those rows --
// only here. collectExprOpsUsed's own `.empty()` guard makes walking a field
// a row's category never populates (e.g. `positionBias` on a non-ATTENTION
// row, or `reduction` on a non-REDUCTION row) a no-op, so no per-category
// gating is needed here.
//
// ROWFACTS_FORMAT 2: this walk is no longer the source of any printed EXPR list. The EXPR of PRIMITIVE_CLOSURE ROW and
// the ROWEXPR / ROWEXPR_TEMPLATE lines are DERIVED from the graphs the row's own dispatch asks
// (recordExprColumns); this field walk remains (a) the transitive closure the witness index and the isolating-row
// search read, and (b) the cross-check that the derived list is a superset (the closure writer). With
// `includeReductionInits` false it is the field set of (b): a reduction's init graph is read as the pass's START
// NUMBER (ReduceContract.cpp:873-897: the root must be CONST_F and only its `.f` is kept), never handed to an
// expression table, so no admission walk can ask it and the derivation cannot be expected to contain it.
void collectRowOwnExprOps(const KernelSpec& row, std::set<ExprOp>& out, bool includeReductionInits = true) {
  collectExprOpsUsed(row.body, out);
  collectExprOpsUsed(row.argumentBody, out);
  collectExprOpsUsed(row.lastAxisHalves, out);
  collectExprOpsUsed(row.matmulEpilogue, out);
  collectExprOpsUsed(row.positionBias, out);
  collectExprOpsUsed(row.rotationElement, out);
  collectExprOpsUsed(row.rotationAngle, out);
  if (includeReductionInits) collectExprOpsUsed(row.reduction.init, out);
  collectExprOpsUsed(row.reduction.combine, out);
  collectExprOpsUsed(row.reduction.finalize, out);
  for (const ReductionExtraTripleSpec& extra : row.reduction.extras) {
    if (includeReductionInits) collectExprOpsUsed(extra.init, out);
    collectExprOpsUsed(extra.combine, out);
  }
  collectExprOpsUsed(row.reduceArgs.indexMap, out);
  for (const KernelOutputSpec& output : row.outputs) collectExprOpsUsed(output.epilogue, out);
  // Called at both widths production actually uses (ConvolutionContract.cpp:
  // 32-bit accumulator or 64-bit), so a width-gated primitive (e.g. the
  // narrow-vs-wide EXP/EXP_SCALED split) is found regardless of which width a
  // probe's own representative dtype would have picked.
  if (row.convolutionEpilogue) {
    collectExprOpsUsed(row.convolutionEpilogue(32), out);
    collectExprOpsUsed(row.convolutionEpilogue(64), out);
  }
}

// The `rowName` of every RowGraphNode in `graph`, in declared order,
// deduplicated against `seen` (shared across every RowGraph a row carries --
// `composite` plus every `compositeAlternatives` entry -- so the same
// referenced row is listed once even if more than one of this row's graphs
// calls it).
// A reference that resolves (findRowByName: primary name or alias) is recorded under the resolved
// row's canonical name -- the name its own PRIMITIVE_CLOSURE ROW line carries -- so an alias call
// site and a canonical one dedupe to one entry; an unresolvable name stays as written for the
// missing-row finding.
// Non-CALL nodes (LOOP, STORE_AT, KEYED_FOLD) name no row of their own, so they contribute nothing;
// a LOOP's body graphs are this row's own program, so their row calls are collected here as well.
void collectDirectRowRefs(const RowGraph* graph, std::vector<std::string>& out, std::set<std::string>& seen) {
  if (graph == nullptr) return;
  for (const RowGraphNode& node : graph->nodes) {
    if (node.nodeKind != RowGraphNode::Kind::CALL) {
      if (node.nodeKind == RowGraphNode::Kind::LOOP) {
        for (const RowGraph& body : node.loopBodies) collectDirectRowRefs(&body, out, seen);
      }
      continue;
    }
    const KernelSpec* resolved = findRowByName(node.rowName.c_str());
    const std::string& name = resolved != nullptr ? resolved->name : node.rowName;
    if (seen.insert(name).second) out.push_back(name);
  }
}

struct RowClosure {
  std::set<ExprOp> expr;
  std::vector<std::string> directRows;   // this row's OWN composite/compositeAlternatives references
  std::vector<std::string> missingRows;  // a referenced row name that does not resolve (a finding, not silently dropped)
};

// `row`'s own ExprOp program unioned, transitively, with the ExprOp program
// of every row its `composite`/`compositeAlternatives` RowGraphs call --
// "a node referencing another row contributes that row's closure,
// transitively" (this round's own task comment). `directRows` on the
// returned closure is always just THIS row's own direct references (never
// the transitive set), so a reader can follow the chain itself; `visiting`
// guards a cycle (shared across one top-level call's whole recursion) by
// skipping further expansion through a row already on the current path --
// its own direct data is still collected before that guard, so a cycle never
// drops a row's own ROWS field, only the recursion through it a second time.
RowClosure computeRowClosure(const KernelSpec& row, std::set<std::string>& visiting) {
  RowClosure result;
  collectRowOwnExprOps(row, result.expr);
  std::set<std::string> seenRefs;
  collectDirectRowRefs(row.composite, result.directRows, seenRefs);
  for (const RowGraph* alt : row.compositeAlternatives) collectDirectRowRefs(alt, result.directRows, seenRefs);
  if (!visiting.insert(row.name).second) return result;
  for (const std::string& refName : result.directRows) {
    const KernelSpec* refRow = findRowByName(refName.c_str());
    if (refRow == nullptr) {
      if (std::find(result.missingRows.begin(), result.missingRows.end(), refName) == result.missingRows.end())
        result.missingRows.push_back(refName);
      continue;
    }
    const RowClosure refClosure = computeRowClosure(*refRow, visiting);
    for (ExprOp op : refClosure.expr) result.expr.insert(op);
    for (const std::string& missing : refClosure.missingRows)
      if (std::find(result.missingRows.begin(), result.missingRows.end(), missing) == result.missingRows.end())
        result.missingRows.push_back(missing);
  }
  visiting.erase(row.name);
  return result;
}

// ── Tier 6 TENSOR closure: admission-probed TensorOp derivation ────────────
//
// EXPR above is read straight out of the row's own declared ExprGraph
// fields (computeRowClosure): purely structural, no admission needed.
// TensorOp requirements are NOT declared on the row at all -- they are
// imperative admission logic, `requireTokens(tables.tensors, {...})` call
// sites scattered across KernelTemplates.h/MapTemplates.h/ReduceContract.h/
// MatmulContract/TokenPrograms.h, reached only when a *lane's* table admits
// the row's actual program. Deriving the TensorOp closure therefore means
// running that SAME admission path and recording which tokens it asked for,
// never re-deriving the rule by hand.
//
// Mechanism (single-token ablation against a RECORDING table):
//  1. Build a TensorLaneTable<RefWholeLane> that EMITs every TensorOp
//     (buildClosureProbeTable, hasAblated=false): maximally permissive, so
//     admitDispatch's own walk of the row's actual program (dispatchSlot's
//     RowDispatch, built once per row by describeRowSample+dispatchSlot --
//     the SAME row-generic, device-free sample construction
//     KernelLaneCoverage.cpp's centralLaneCoverage and this file's own Tier 2
//     already use, reused rather than re-derived) never fails for lack of a
//     token the row does not even use.
//  2. If that baseline run admits (empty rejection), every requireTokens()
//     call the row's real admission reaches has already succeeded -- the
//     baseline is a complete, successful walk of the row's own path.
//  3. For every TensorOp X, rebuild the SAME table with X alone REJECTed
//     (every other op still EMIT) and rerun admission on the UNCHANGED
//     RowDispatch. X is in the row's TensorOp closure iff this ablated run
//     now FAILS: legality(X) is the only thing that changed between the two
//     runs, so a new failure can only come from a requireTokens() call
//     along the row's own path that named X.
// This never instruments TensorLaneTable/KernelTemplates.h (both read-only
// here) and never executes a single TensorOp/ExprOp statement (admission
// reads table DATA -- mode()/legality() -- only; RowDispatchTemplates.h's
// own doc comment states every admission predicate "never calls an emission
// hook"), so a non-null-but-never-invoked stub statement is safe for every
// EMIT entry. admitDispatch's own try/catch (RowDispatchTemplates.h) turns
// any internal throw into a returned rejection string, so a probing mistake
// here surfaces as an honest UNDERIVED reason, never a crash.
//
// EMIT vs EXPAND (the two sweeps below): REDUCE and CONTRACT are the only
// two tokens a lane may EXPAND from its OTHER tokens instead of emitting
// directly (TensorLaneTable::expand's own contract) through an invocation
// order (ReduceOrder/ContractOrder), not a seal()-enforced fixed primitive
// list the way READ/OFFSET/BELOW's structural expansion is -- so which
// admission function runs (admitReduce/admitMatmul's direct form vs
// admitStreamedReduce/the streamed CONTRACT form) depends on
// tables.tensors.mode(REDUCE)/mode(CONTRACT) alone, exactly the fact that
// distinguishes the two real reference lanes (RefWholeLane EMITs both,
// RefStreamedLane EXPANDs both -- ReferenceKernelLane.h's own doc comment).
// The EMIT sweep (buildClosureProbeTable's default) answers the TENSOR
// field, matching RefWholeLane's shape; a second EXPAND sweep
// (expandReduceContract=true: REDUCE/CONTRACT forced EXPAND, every other
// token still EMIT) answers the optional TENSOR_EXPANDED field, matching
// RefStreamedLane's shape, when that sweep's own baseline admits. READ/
// OFFSET/BELOW's structural EXPAND is deliberately NOT swept the same way:
// unlike REDUCE/CONTRACT, seal() ties an EXPANDed BELOW to a REJECTed CHUNK
// (an EXPANDed BELOW walks a constant IOTA, which cannot follow a bound that
// moves with a streamed fold's LOOP rounds), so a table forcing BELOW=EXPAND
// cannot also offer CHUNK=EMIT -- one more independent axis this round
// scopes out rather than conflates with the REDUCE/CONTRACT sweep (see
// /tmp/primitive-closure-tensor.md).

// Never invoked: every EMIT entry in a probe table needs a non-null
// Statement (TensorLaneTable::emit's own null check), but admission itself
// -- the only thing any probe table here is used for -- reads mode()/
// legality() table data and never calls a token's statement (that only
// happens inside real emission, which this file's Tier 6 never reaches).
// Throws instead of fabricating a value, so a future admission path that
// starts calling EMIT statements during admission is caught immediately
// rather than silently miscounted.
std::vector<RefValue> unreachableTensorProbeStatement(RefWholeLane&, const TensorTokenArgs<RefValue>&) {
  THROW_EXCEPTION("PRIMITIVE_CLOSURE probe: a TensorOp statement ran during admission-only recording");
  return {};  // throwException is not declared noreturn: no path may fall off a value-returning function
}

// Every TensorOp EMITted (with the never-invoked stub statement above),
// except: `ablated` (only when `hasAblated`) is REJECTed instead, and, when
// `expandReduceContract`, REDUCE/CONTRACT are EXPANDed instead of EMITted.
// `ablated`'s own REJECT always wins over the expand request when the two
// coincide (REDUCE or CONTRACT itself as the ablated op): that IS the
// ablation of the expanded form's own token, same as ablating any other op.
TensorLaneTable<RefWholeLane> buildClosureProbeTable(bool expandReduceContract, bool hasAblated, TensorOp ablated) {
  TensorLaneTable<RefWholeLane> table;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (hasAblated && op == ablated) {
      table.ablate(op, "PRIMITIVE_CLOSURE ablation probe");
      continue;
    }
    if (expandReduceContract && (op == TensorOp::REDUCE || op == TensorOp::CONTRACT)) {
      table.expand(op);
      continue;
    }
    table.emit(op, unreachableTensorProbeStatement);
  }
  // The probe mirrors the real reference lane's whole-space NORM readiness (ReferenceKernelLane.cpp's
  // wholeSpaceNormReady()): without it admitNorm declines the windowed and row-statistics families before it
  // asks for WINDOW / TREE_FOLD / GATHER_ROW / CLASS_POSITION, and no row could witness those tokens.
  if (RefWholeLane::table().tensors.isWholeSpaceNormReady()) table.wholeSpaceNormReady();
  // The probe answers the tokens a program asks on a lane that meets every lane prerequisite the program-primitive
  // table names. ADR-0194's run-time LOOP rounds is one (LANE_RUNTIME_LOOP_ROUNDS, required by RUNTIME_ROW_LOOPS),
  // so the probe lowers them, as reference_streamed does (ReferenceKernelLane.cpp): without it requireRuntimeLoop
  // declines the all-EMIT baseline and every such row is underived instead of stating the prerequisite.
  table.runtimeLoopRounds();
  table.seal("PRIMITIVE_CLOSURE_PROBE");
  return table;
}

// `dispatch`'s admission answer against a probe table built by
// buildClosureProbeTable above, on a fresh default-constructed RefWholeLane
// -- the SAME "default-constructed Lane" admission runs on in production
// (RowDispatchTemplates.h's erasedAdmit<Lane>) -- reusing RefWholeLane's own
// real, already-registered ExprLaneTable (Tier 6 derives EXPR structurally
// already, above; nothing here probes EXPR legality, so a second permissive
// ExprLaneTable would add risk for no benefit).
std::string admitAgainstClosureProbe(const RowDispatch& dispatch, bool expandReduceContract, bool hasAblated,
                                     TensorOp ablated) {
  const TensorLaneTable<RefWholeLane> tensors = buildClosureProbeTable(expandReduceContract, hasAblated, ablated);
  const KernelLane<RefWholeLane> tables(RefWholeLane::table().exprs, tensors, RefWholeLane::table().traits);
  const AdmissionLaneTraitsScope traitsScope(tables.traits);
  RefWholeLane lane{};
  return admitDispatch(lane, tables, dispatch).text();
}

struct RowTensorClosure {
  std::set<TensorOp> emitted;
  std::set<TensorOp> expanded;
  bool emittedDerived = false;
  bool expandedDerived = false;
  // Set iff !emittedDerived: the baseline (all-EMIT) admission's own
  // rejection, so a derivation failure is always a nameable, specific
  // reason -- never the generic placeholder this replaces.
  std::string underivedReason;
};

// `reason` (an admission rejection) is free text and may contain spaces --
// the PRIMITIVE_CLOSURE line this feeds (formatPrimitiveClosureReport below)
// embeds it after "UNDERIVED:" as that line's LAST field, and both the line's
// own grammar and platform-tests' CLOSURE_ROW_LINE regex
// (KernelPrimitiveConformanceTest.java) require every field to be a single
// whitespace-free token. Replace whitespace with '_' rather than truncate or
// drop the reason: the category prefix up to the first ':' is what callers
// classify on, but the full sentence after it stays available for a human
// reading the report.
std::string tokenSafeReason(const std::string& reason) {
  std::string safe = reason;
  for (char& c : safe)
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = '_';
  return safe;
}

// `dispatch`'s TensorOp closure, by the two ablation sweeps documented
// above. The EXPAND sweep's own closure is reported (expandedDerived) only
// when ITS OWN baseline admits; a row whose program never reaches an
// EXPANDed REDUCE/CONTRACT at all (most non-REDUCTION/MATMUL categories)
// legitimately fails that baseline, and TENSOR_EXPANDED is simply omitted
// for it -- not an error.
RowTensorClosure computeRowTensorClosure(const RowDispatch& dispatch) {
  RowTensorClosure result;
  const std::string emitBaseline = admitAgainstClosureProbe(dispatch, false, false, TensorOp::WIDEN);
  if (!emitBaseline.empty()) {
    result.underivedReason = "admission-declined-with-every-token-emitted:" + tokenSafeReason(emitBaseline);
    return result;
  }
  result.emittedDerived = true;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (!admitAgainstClosureProbe(dispatch, false, true, op).empty()) result.emitted.insert(op);
  }

  const std::string expandBaseline = admitAgainstClosureProbe(dispatch, true, false, TensorOp::WIDEN);
  if (expandBaseline.empty()) {
    result.expandedDerived = true;
    for (int i = 0; i < kTensorOpCount; ++i) {
      const TensorOp op = static_cast<TensorOp>(i);
      if (!admitAgainstClosureProbe(dispatch, true, true, op).empty()) result.expanded.insert(op);
    }
  }
  return result;
}

// The row's own first admitted DataType, in kernelDTypeBitNames()'s fixed
// order (the same order witnessDtypeLabels above reads) -- ONE representative
// sample dtype, used only by the Tier 4 witness search (rowTensorWitnessClosure
// above), which needs just a witness row per primitive, never a complete
// closure. It is NOT a statement that TensorOp admission is dtype independent:
// token requirements are dtype-keyed. RowDispatchTemplates.h:1599-1677 requires
// WIDEN/NARROW only while storage != compute (and per CAST step),
// NARROW only when the storage type differs from the updater's compute type (the live
// statement is updater_stage::Walk in UpdaterStageHooks.h, which drives
// emitOptimizerUpdaterProgram in OptimizerUpdaterContract.h; OptimizerUpdaterTemplates.h
// is a dead header no TU includes), KvCacheStageHooks.h:450/511 and
// PagedKvAppendStageHooks.h:80 NARROW only for a source != target type, and
// SpatialTransformStageHooks.h:381 NARROW only when compute != storage. Tier 6's
// PRIMITIVE_CLOSURE therefore sweeps EVERY admitted dtype (admittedKernelSpecDtypes
// below) and unions the result. UNKNOWN when the row declares no admitted dtype
// at all.
DataType representativeKernelSpecDtype(const KernelSpec& row) {
  const uint32_t admitted = effectiveKernelSpecDtypes(&row);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type != DataType::UNKNOWN) return type;
  }
  return DataType::UNKNOWN;
}

// `row`'s admission-probed TensorOp closure (computeRowTensorClosure's EMIT
// union EXPAND sets), against the SAME host-only "reference" DeviceProfile
// Tier 6's own PRIMITIVE_CLOSURE block uses -- called for EVERY row,
// per-element included, unlike Tier 6's own report (which leaves a
// per-element row's TENSOR field "-" because that row's body already states
// its complete per-element computation for REPORTING purposes; a per-element
// row's MAP admission still reaches requireTokens() for WIDEN/NARROW/READ/
// BROADCAST/CHUNK/... exactly like every other category, so a WITNESS search
// must not exclude it -- see the Tier 4 doc comment above). Returns an empty,
// not-derived closure when the row has no admitted dtype, no valid sample, or
// no program -- the same causes Tier 6 names as UNDERIVED; a witness search
// only needs the op set, not the reason, so those cases simply contribute no
// ops here.
RowTensorClosure rowTensorWitnessClosure(const KernelSpec& row) {
  DeviceProfile device;
  device.engine = "reference";
  device.hostMemory = true;
  device.ordinal = -1;
  device.storage8 = true;
  const DataType sampleDtype = representativeKernelSpecDtype(row);
  if (sampleDtype == DataType::UNKNOWN) return RowTensorClosure();
  const SlotDescriptor sample = describeRowSample(row, sampleDtype, device);
  if (!sample.rejection.empty()) return RowTensorClosure();
  const RowDispatch dispatch = dispatchSlot(sample);
  if (!dispatch.hasProgram()) return RowTensorClosure();
  return computeRowTensorClosure(dispatch);
}

// ── Tier 6 TENSOR closure per PATH (presentation x REDUCE mode x CONTRACT mode) ──
//
// computeRowTensorClosure above probes ONE shape of lane: RefWholeLane with
// every TensorOp EMITted (and, second, REDUCE/CONTRACT EXPANDed). A row whose
// program only exists on a per-position / streamed lane (matmul, gru, cumsum,
// in_top_k, flash_attention_bp, token_sample, legacy_shuffle: the census's
// `REFERENCE_CELL <row> ... probe streamed MATCH` beside a whole
// REFERENCE_DECLINES) was therefore reported UNDERIVED although the real
// streamed reference lane runs it. The two reference lane presentations
// (ReferenceKernelLane.h) are the two shapes every real production lane answers
// one or the other way (ADR-0141), so a row's closure is derived per PATH:
//
//   presentation  whole    = RefWholeLane   (whole-tensor Values)
//                 streamed = RefStreamedLane (per-position Values)
//   REDUCE        emit | expand   (tables.tensors.mode(REDUCE))
//   CONTRACT      emit | expand   (tables.tensors.mode(CONTRACT))
//
// 8 paths. For a path, every TensorOp is EMITted through a never-invoked stub
// except REDUCE/CONTRACT EXPANDed as the path says, and the SAME single-token
// ablation as computeRowTensorClosure runs against the row's own RowDispatch:
// the baseline must admit, and a token is in the path's closure iff REJECTing
// that token alone makes admission fail. Each path runs on that presentation's
// own real `Lane::table().exprs` and `Lane::table().traits` (the ExprOp half and
// the lane traits are the lane's own; only the TensorLaneTable half is probed),
// exactly like KernelPrimitiveLaneProbe.cpp's closure ablation this mirrors.
//
// The probe table must be maximally permissive for everything that is not the
// token under test, or a baseline declines for a coverage reason that real
// registered lanes satisfy by DECLARATION and the row is reported UNDERIVED for a
// reason that has nothing to do with its tokens:
//  - MOMENTS monoid coverage. TensorLaneTable::monoidTypeRejection declines an
//    emitted REDUCE of a coupled monoid (MOMENTS) whose table declares no
//    coverage. The probe declares coversMonoid(MOMENTS, {FLOAT32, DOUBLE}),
//    exactly the declaration RefWholeLane::table() (ReferenceKernelLane.cpp:2441),
//    cpu_mlir (CpuKernelExprMetadata.h SD_CPU_TENSOR_CAPABILITIES), Triton
//    (TritonKernelExprLane.cpp), JitSimtLane.h and StableHLO make. Guarded by
//    LaneAccumulator<Lane>::reported (coversMonoid static_asserts it).
//    ONLINE_SOFTMAX is NOT declared: no registered lane table declares it.
//  - CONTRACT signatures. An EMITted CONTRACT is admitted only when the lane's
//    table offers the exact request tuple (TensorLaneTable::contractRejection ->
//    contractExpandsFor), else the dispatcher EXPANDs it and a whole-space lane
//    declines ("its CONTRACT statement does not take these operand/accumulator
//    types on this device", wholeContractExpansionReason). The probe registers,
//    through the same contracts(const std::vector<ContractSignature>&) call every
//    real lane uses, (a) denseContractSignature tuples over the storage types the
//    dispatch itself states x {its compute type, FLOAT32, DOUBLE} accumulators
//    (the tuple family cpu_mlir/Vulkan/ACL/NNAPI register through
//    denseContractSignatures; the conv GEMM, attention-backward and carried
//    einsum request sites all build exactly this dense tuple), and (b) for a
//    MATMUL dispatch the tuple dispatchContractSignature states for each right
//    operand -- the tuple admission requests verbatim (laneContractSignature
//    equals it for a table that declares no covers(CONTRACT, ...), which the
//    probe never does, so every storage is covered). Each tuple is checked with
//    contractSignatureDefect first, so a malformed one is skipped instead of
//    throwing out of the whole report.
// covers(op, types) is deliberately left undeclared (== every type), and
// quantized-storage coverage (covers(op, {(type, QuantFormat)})) is not declared:
// no registered lane table uses that overload, so there is nothing proven to mirror.
//
// Dtype: token requirements are dtype keyed (see representativeKernelSpecDtype),
// so a path's closure is the UNION over every admitted dtype. Per additional dtype
// a path runs the baseline and ablates only the tokens not already in the path's
// closure. A path is derived when its baseline admits for at least one dtype.
//
// Cost: when a presentation's (emit, emit) path is derived for a dtype and that
// dtype's closure there does not contain REDUCE (CONTRACT), the reduce (contract)
// = expand paths equal the corresponding emit paths for that dtype and reuse their
// memoized runs. When (emit, emit) declines, every other path is probed for real.
// Reuse is decided from a per-dtype ablation of REDUCE/CONTRACT on the (emit, emit)
// path that is always run (never skipped by the already-in-closure shortcut), so the
// decision is exact.

constexpr int kClosurePresentationCount = 2;  // 0 = whole (RefWholeLane), 1 = streamed (RefStreamedLane)
constexpr int kClosurePathCount = kClosurePresentationCount * 4;

// Fixed output order: whole before streamed, REDUCE emit before expand, CONTRACT
// emit before expand.
int closurePathIndex(int presentation, bool reduceExpand, bool contractExpand) {
  return presentation * 4 + (reduceExpand ? 2 : 0) + (contractExpand ? 1 : 0);
}

const char* closurePresentationName(int presentation) { return presentation == 0 ? "whole" : "streamed"; }

// Never invoked, for the same reason as unreachableTensorProbeStatement above
// (admission reads table DATA only); a template so it fits either lane's Statement.
template <typename Lane>
std::vector<typename Lane::Value> unreachablePathProbeStatement(Lane&, const TensorTokenArgs<typename Lane::Value>&) {
  THROW_EXCEPTION("PRIMITIVE_CLOSURE path probe: a TensorOp statement ran during admission-only recording");
  return {};  // as unreachableTensorProbeStatement: no path may fall off a value-returning function
}

// The non-token coverage a path's probe tables declare, derived once per dispatch.
struct ClosureProbeCoverage {
  std::vector<ContractSignature> contracts;
};

void addProbeContract(std::vector<ContractSignature>& into, const ContractSignature& signature) {
  if (!contractSignatureDefect(signature).empty()) return;
  if (std::find(into.begin(), into.end(), signature) == into.end()) into.push_back(signature);
}

ClosureProbeCoverage closureProbeCoverageOf(const RowDispatch& dispatch) {
  ClosureProbeCoverage coverage;

  std::vector<DataType> storages;
  const auto noteStorage = [&storages](DataType type) {
    if (type == DataType::UNKNOWN) return;
    if (std::find(storages.begin(), storages.end(), type) == storages.end()) storages.push_back(type);
  };
  for (const SlotOperand& operand : dispatch.slot.inputs) noteStorage(operand.type);
  for (const SlotOperand& operand : dispatch.slot.outputs) noteStorage(operand.type);
  noteStorage(dispatch.compute);
  noteStorage(dispatch.storage);

  // Accumulators: the dispatch's own compute type, then the two wider float types (never narrower).
  std::vector<DataType> accumulators;
  const auto noteAccumulator = [&accumulators](DataType type) {
    if (type == DataType::UNKNOWN) return;
    if (std::find(accumulators.begin(), accumulators.end(), type) == accumulators.end()) accumulators.push_back(type);
  };
  noteAccumulator(dispatch.compute);
  noteAccumulator(DataType::FLOAT32);
  noteAccumulator(DataType::DOUBLE);

  for (DataType accumulator : accumulators)
    for (DataType left : storages)
      for (DataType right : storages) addProbeContract(coverage.contracts, denseContractSignature(left, right, accumulator));

  if (dispatch.kind == RowProgramKind::MATMUL && dispatch.matmulAddressing.supported()) {
    const MatmulAddressing& a = dispatch.matmulAddressing;
    const size_t inputs = dispatch.slot.inputs.size();
    if (a.leftInput >= 0 && static_cast<size_t>(a.leftInput) < inputs) {
      for (size_t right = 0; right < a.rightInputs.size(); ++right) {
        const int input = a.rightInputs[right];
        if (input < 0 || static_cast<size_t>(input) >= inputs) continue;
        try {
          addProbeContract(coverage.contracts, dispatchContractSignature(dispatch, right));
        } catch (const std::exception&) {
          // A request tuple this dispatch cannot even state is admission's own finding; the
          // dense tuples above still stand.
        }
      }
    }
  }
  return coverage;
}

// One path's probe table: see the block comment above. `ablated` (when `hasAblated`) is
// REJECTed instead of emitted/expanded, exactly as buildClosureProbeTable does.
template <typename Lane>
TensorLaneTable<Lane> buildClosurePathProbeTable(const char* laneName, bool reduceExpand, bool contractExpand,
                                                 const ClosureProbeCoverage& coverage, bool hasAblated,
                                                 TensorOp ablated) {
  TensorLaneTable<Lane> table;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (hasAblated && op == ablated) {
      table.ablate(op, "PRIMITIVE_CLOSURE path ablation probe");
      continue;
    }
    if ((reduceExpand && op == TensorOp::REDUCE) || (contractExpand && op == TensorOp::CONTRACT)) {
      table.expand(op);
      continue;
    }
    table.emit(op, unreachablePathProbeStatement<Lane>);
  }
  if constexpr (LaneAccumulator<Lane>::reported) table.coversMonoid(ReduceMonoid::MOMENTS, {DataType::FLOAT32, DataType::DOUBLE});
  table.contracts(coverage.contracts);
  // A WHEN over a per-lane predicate region is declined by predicateRejection unless the table
  // declares the scope ("WHEN has no declared per-lane predicate region": sampling_penalties,
  // typical_p_filter, xtc_filter on the streamed presentation). It is table data, not a token:
  // cpu_mlir (CpuKernelExprMetadata.h SD_CPU_TENSOR_CAPABILITIES), Vulkan (VulkanLaneMetadata.h),
  // JitSimtLane.h and Triton (TritonKernelExprLane.cpp) all declare exactly this.
  table.predicates({PredicateScope::PER_LANE});
  // The path mirrors its lane's whole-space NORM readiness, as buildClosureProbeTable does.
  if (Lane::table().tensors.isWholeSpaceNormReady()) table.wholeSpaceNormReady();
  // ... and its run-time LOOP rounds (ADR-0194, LANE_RUNTIME_LOOP_ROUNDS).
  if (Lane::table().tensors.lowersRuntimeLoopRounds()) table.runtimeLoopRounds();
  // ... and its bits TAKE (admitTakeBits).
  if (Lane::table().tensors.takesStorageBits()) table.storageBitsTake();
  table.seal(laneName);
  return table;
}

// Marks an admission answer that is a probe-construction failure, never an admission rejection:
// an ablated run answering with it is evidence of NOTHING about the ablated token -- neither
// that it is required nor that it is not -- so the path it belongs to is reported UNDERIVED
// with this reason (ClosurePathResult::probeFailure) instead of a closure missing a token.
constexpr const char* kClosureProbeBuildFailure = "probe-table-build-failed:";

bool isClosureProbeBuildFailure(const std::string& answer) { return answer.rfind(kClosureProbeBuildFailure, 0) == 0; }

// `dispatch`'s admission answer on a fresh default-constructed `Lane` (the same one production
// admission runs on) against the path's probe table, with `Lane`'s own real ExprLaneTable and
// traits. Empty: admitted.
template <typename Lane>
std::string admitClosurePathProbe(const char* laneName, const RowDispatch& dispatch, bool reduceExpand,
                                  bool contractExpand, const ClosureProbeCoverage& coverage, bool hasAblated,
                                  TensorOp ablated) {
  try {
    const TensorLaneTable<Lane> tensors =
        buildClosurePathProbeTable<Lane>(laneName, reduceExpand, contractExpand, coverage, hasAblated, ablated);
    const KernelLane<Lane> tables(Lane::table().exprs, tensors, Lane::table().traits);
    const AdmissionLaneTraitsScope traitsScope(tables.traits);
    Lane lane{};
    return admitDispatch(lane, tables, dispatch).text();
  } catch (const std::exception& e) {
    return std::string(kClosureProbeBuildFailure) + tokenSafeReason(e.what());
  }
}

// The memoized admission runs of ONE dispatch (one row at one dtype) across all 8 paths.
class DtypeClosurePathProbe {
 public:
  explicit DtypeClosurePathProbe(const RowDispatch& dispatch)
      : dispatch_(dispatch), coverage_(closureProbeCoverageOf(dispatch)) {}

  // Empty: the path's baseline (no ablation) admits. Otherwise the decline.
  const std::string& baselineDecline(int presentation, bool reduceExpand, bool contractExpand) {
    Memo& memo = memoOf(presentation, reduceExpand, contractExpand);
    if (!memo.baselineRun) {
      memo.baselineDecline = admit(presentation, reduceExpand, contractExpand, false, TensorOp::WIDEN);
      memo.baselineRun = true;
    }
    return memo.baselineDecline;
  }

  // What REJECTing `op` alone does to the (already admitting) path: kTokenRequired when the
  // path now declines, kTokenNotRequired when it still admits, kTokenUnknown when the ablated
  // probe table itself could not be built (no evidence either way).
  static constexpr signed char kTokenRequired = 1;
  static constexpr signed char kTokenNotRequired = 2;
  static constexpr signed char kTokenUnknown = 3;
  signed char tokenState(int presentation, bool reduceExpand, bool contractExpand, TensorOp op) {
    Memo& memo = memoOf(presentation, reduceExpand, contractExpand);
    signed char& known = memo.token[static_cast<int>(op)];
    if (known == 0) {
      const std::string answer = admit(presentation, reduceExpand, contractExpand, true, op);
      known = answer.empty() ? kTokenNotRequired : (isClosureProbeBuildFailure(answer) ? kTokenUnknown : kTokenRequired);
    }
    return known;
  }

  // The reuse rule of the block comment: a presentation whose (emit, emit) path admits and whose
  // closure there provably lacks REDUCE (CONTRACT) answers the reduce (contract) = expand path
  // with the emit one. Left untouched when (emit, emit) declines, and when the ablation gave no
  // evidence (kTokenUnknown): the expand path is then probed for real.
  void canonicalize(int presentation, bool& reduceExpand, bool& contractExpand) {
    if (!baselineDecline(presentation, false, false).empty()) return;
    if (reduceExpand && tokenState(presentation, false, false, TensorOp::REDUCE) == kTokenNotRequired) reduceExpand = false;
    if (contractExpand && tokenState(presentation, false, false, TensorOp::CONTRACT) == kTokenNotRequired)
      contractExpand = false;
  }

 private:
  struct Memo {
    bool baselineRun = false;
    std::string baselineDecline;
    signed char token[kTensorOpCount] = {};  // 0 not run, else kTokenRequired / kTokenNotRequired / kTokenUnknown
  };

  Memo& memoOf(int presentation, bool reduceExpand, bool contractExpand) {
    return memo_[presentation][(reduceExpand ? 2 : 0) + (contractExpand ? 1 : 0)];
  }

  std::string admit(int presentation, bool reduceExpand, bool contractExpand, bool hasAblated, TensorOp ablated) const {
    if (presentation == 0)
      return admitClosurePathProbe<RefWholeLane>("PRIMITIVE_CLOSURE_PROBE", dispatch_, reduceExpand, contractExpand,
                                                 coverage_, hasAblated, ablated);
    return admitClosurePathProbe<RefStreamedLane>("PRIMITIVE_CLOSURE_PROBE_STREAMED", dispatch_, reduceExpand,
                                                  contractExpand, coverage_, hasAblated, ablated);
  }

  const RowDispatch& dispatch_;
  ClosureProbeCoverage coverage_;
  Memo memo_[kClosurePresentationCount][4];
};

struct ClosurePathResult {
  bool derived = false;
  std::set<TensorOp> closure;
  // The first dtype's decline (dtype order), kept only to report a path that never admits.
  std::string firstDecline;
  // Set when an ablated probe table could not be built for some token of this path: the
  // closure may then be missing that token, so the path is reported UNDERIVED with this reason.
  std::string probeFailure;

  // The closure is a complete answer: the baseline admitted and every ablation gave evidence.
  bool usable() const { return derived && probeFailure.empty(); }
  // Why the path is not usable(); empty when it is.
  std::string underivedReason() const {
    if (!probeFailure.empty()) return probeFailure;
    return derived ? std::string() : firstDecline;
  }
};

struct RowPathClosure {
  // At least one admitted dtype produced a valid sample whose dispatch has a program.
  bool probed = false;
  // Set iff !probed: why no dtype could be probed.
  std::string preProbeReason;
  ClosurePathResult paths[kClosurePathCount];

  bool anyDerived() const {
    for (const ClosurePathResult& path : paths)
      if (path.usable()) return true;
    return false;
  }
};

// Every DataType `row` admits, in kernelDTypeBitNames()'s fixed order, deduplicated.
// The first entry is representativeKernelSpecDtype's.
std::vector<DataType> admittedKernelSpecDtypes(const KernelSpec& row) {
  std::vector<DataType> types;
  const uint32_t admitted = effectiveKernelSpecDtypes(&row);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type == DataType::UNKNOWN) continue;
    if (std::find(types.begin(), types.end(), type) == types.end()) types.push_back(type);
  }
  return types;
}

// Folds one dtype's dispatch into the path (presentation, reduceExpand, contractExpand).
void accumulateClosurePath(DtypeClosurePathProbe& probe, int presentation, bool reduceExpand, bool contractExpand,
                           ClosurePathResult& result) {
  bool reduceMode = reduceExpand;
  bool contractMode = contractExpand;
  probe.canonicalize(presentation, reduceMode, contractMode);
  const std::string& decline = probe.baselineDecline(presentation, reduceMode, contractMode);
  if (!decline.empty()) {
    if (result.firstDecline.empty()) result.firstDecline = decline;
    return;
  }
  result.derived = true;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (result.closure.count(op) != 0) continue;
    const signed char state = probe.tokenState(presentation, reduceMode, contractMode, op);
    if (state == DtypeClosurePathProbe::kTokenRequired) {
      result.closure.insert(op);
    } else if (state == DtypeClosurePathProbe::kTokenUnknown && result.probeFailure.empty()) {
      result.probeFailure = std::string(kClosureProbeBuildFailure) + "while-ablating-" + tensorOpName(op);
    }
  }
}

// ── EXPR check: the expression graphs the table declares, against a RECORDING run of real admission ─────────────
//
// The token half above probes TensorOps by ablation. The expression half does not list ExprOps per kind: the table
// (programExprSources) declares, per dispatch, the expression GRAPHS admission hands the lane's ExprLaneTable, and the
// op set a lane is asked is derived by the central walk. This block checks that statement against what admission
// really asks, per (row, dtype, path) of the same 8-path grid:
//   RECORDED  the ops ExprLaneTable::legality was asked for while the REAL admission (admitDispatch, the call the token
//             probe makes, on the path's own tensor table) ran on a RECORDING expression table;
//   DERIVED   the ops the central walk asks when every graph of programExprSources(...) for the path's lane set is
//             admitted (kernel_templates::admitGraph, bound to the source's compute type) on a fresh recording table.
// The recording table maps EVERY op the walk can ask (composites included) to a statement that throws if it is ever
// run and to an admission that records the ask and admits; it maps no idiom, so a SELECT over a comparison asks both
// (the superset a lane must meet through a composition, an idiom or the primitive itself), and it has a node policy
// that records and forwards, or an annotated node would decline for want of one. It replaces ONLY the expression table
// of the KernelLane the token path probe builds: the tensor table and the traits stay the path's own. No matcher and
// no walk is re-implemented here: both sides run the framework's own.
//   MISSING  recorded, not derived: a source the declaration omits
//   EXTRA    derived, not recorded: a source the declaration states that admission did not ask on this path
// What a recording run cannot see: a graph the templates emit and never ask (Emitter::below's `less`,
// positionCarrierFoldValue's start literal); an ask hidden behind the first decline of a path (a path that declines is
// UNOBSERVED); the mapped route (the probe tables declare no API mapping); an ask only a lane with its own
// probeEmission reaches; and whatever a lane's own table does with an op (its composition, idiom, dtype domain).

struct ExprAskSink {
  std::vector<uint8_t> asked = std::vector<uint8_t>(static_cast<size_t>(kExprOpCount), 0);
};

thread_local ExprAskSink* tlExprAskSink = nullptr;

class ExprAskScope {
 public:
  explicit ExprAskScope(ExprAskSink* sink) : previous_(tlExprAskSink) { tlExprAskSink = sink; }
  ~ExprAskScope() { tlExprAskSink = previous_; }
  ExprAskScope(const ExprAskScope&) = delete;
  ExprAskScope& operator=(const ExprAskScope&) = delete;

 private:
  ExprAskSink* previous_;
};

// Never invoked: admission reads table DATA and runs only the Admission below. Throws, like
// unreachablePathProbeStatement, so a future admission that runs statements is caught as a probe-build failure.
template <typename Lane>
typename Lane::Value exprRecordingStatement(Lane&, const ExprStatementArgs<typename Lane::Value>&) {
  THROW_EXCEPTION("PRIMITIVE_CLOSURE expr probe: an ExprOp statement ran during admission-only recording");
  return typename Lane::Value{};
}

template <typename Lane>
RouteVerdict exprRecordingAdmission(const Lane&, const ExprNode& node) {
  if (tlExprAskSink != nullptr) tlExprAskSink->asked[static_cast<size_t>(node.op)] = 1;
  return RouteVerdict();
}

// A node that carries its own compute type or a contraction boundary is asked through the table's node policy
// (ExprLaneTable::legality), which forwards to the op's own admission: that records it.
template <typename Lane>
typename Lane::Value exprRecordingNodeStatement(Lane& lane, const ExprStatementArgs<typename Lane::Value>& args,
                                                typename ExprLaneTable<Lane>::Statement original) {
  return original(lane, args);
}

template <typename Lane>
RouteVerdict exprRecordingNodeAdmission(const Lane& lane, const ExprNode& node,
                                        typename ExprLaneTable<Lane>::Admission original) {
  if (tlExprAskSink != nullptr) tlExprAskSink->asked[static_cast<size_t>(node.op)] = 1;
  return original != nullptr ? original(lane, node) : RouteVerdict();
}

// Built once per name (exprRecordingTable below): an ExprLaneTable cannot be assigned twice, and a table shared across
// runs carries no state. An op the walk resolves centrally (INPUT_SHIFTED, LOOP_*, the integral rotations) is never asked of a table
// and is left unassigned, as every registered lane leaves it.
template <typename Lane>
ExprLaneTable<Lane> buildExprRecordingTable(const char* laneName) {
  ExprLaneTable<Lane> table;
  table.nodePolicy(&exprRecordingNodeStatement<Lane>, &exprRecordingNodeAdmission<Lane>, false);
  for (int i = 0; i < kExprOpCount; ++i) {
    const ExprOp op = static_cast<ExprOp>(i);
    if (ExprLaneTable<Lane>::resolvedCentrally(op)) continue;
    table.map(op, &exprRecordingStatement<Lane>, &exprRecordingAdmission<Lane>);
  }
  table.seal(laneName);
  return table;
}

// The recording table sealed under `laneName`, built on first use and kept for the process: it holds no state (every
// ask goes to the thread's ExprAskSink, never into the table) and no member changes after seal(), so one sealed table
// answers every run exactly as a fresh one does. Keyed by name because the table's own name is part of its decline
// texts. Building and sealing a fresh one per run (up to 16 per census cell) was most of the exprPaths stage.
template <typename Lane>
const ExprLaneTable<Lane>& exprRecordingTable(const char* laneName) {
  static std::mutex mutex;
  static std::map<std::string, const ExprLaneTable<Lane>*> sealed;  // process lifetime, never deleted
  const std::lock_guard<std::mutex> guard(mutex);
  const auto found = sealed.find(laneName);
  if (found != sealed.end()) return *found->second;
  const ExprLaneTable<Lane>* table = new ExprLaneTable<Lane>(buildExprRecordingTable<Lane>(laneName));
  sealed.emplace(laneName, table);
  return *table;
}

struct ExprRecordRun {
  std::string decline;      // empty: admission admitted the dispatch on the recording table
  std::set<ExprOp> asked;   // every op ExprLaneTable::legality was asked for during that admission
};

// One REAL admission of `dispatch` (admitDispatch) on a fresh default-constructed Lane, the TensorLaneTable half exactly
// as admitClosurePathProbe builds it (no ablation), the ExprLaneTable half the recording table. No API mappings: a
// resolving mapped route skips the template walk (admitSlot) and would hide it.
template <typename Lane>
ExprRecordRun recordExprAdmission(const char* laneName, const RowDispatch& dispatch, bool reduceExpand,
                                  bool contractExpand, const ClosureProbeCoverage& coverage) {
  ExprRecordRun result;
  try {
    const TensorLaneTable<Lane> tensors =
        buildClosurePathProbeTable<Lane>(laneName, reduceExpand, contractExpand, coverage, false, TensorOp::WIDEN);
    const ExprLaneTable<Lane>& exprs = exprRecordingTable<Lane>(laneName);
    const KernelLane<Lane> tables(exprs, tensors, Lane::table().traits);
    const AdmissionLaneTraitsScope traitsScope(tables.traits);
    ExprAskSink sink;
    {
      const ExprAskScope scope(&sink);
      Lane lane{};
      result.decline = admitDispatch(lane, tables, dispatch).text();
    }
    for (int i = 0; i < kExprOpCount; ++i)
      if (sink.asked[static_cast<size_t>(i)] != 0) result.asked.insert(static_cast<ExprOp>(i));
  } catch (const std::exception& e) {
    result.decline = std::string(kClosureProbeBuildFailure) + tokenSafeReason(e.what());
  }
  return result;
}

// The memoized recording runs of ONE dispatch (one row at one dtype) across the 8 paths. The path index is the
// CANONICAL one the token probe settled on (DtypeClosurePathProbe::canonicalize): when REDUCE (CONTRACT) is provably not
// asked on the (emit, emit) path no pass is admitted, so the expand path's run is the emit path's, and it is not run
// again.
class DtypeExprRecordProbe {
 public:
  explicit DtypeExprRecordProbe(const RowDispatch& dispatch)
      : dispatch_(dispatch), coverage_(closureProbeCoverageOf(dispatch)) {}

  const ExprRecordRun& run(int presentation, bool reduceExpand, bool contractExpand) {
    Memo& memo = memos_[closurePathIndex(presentation, reduceExpand, contractExpand)];
    if (!memo.done) {
      memo.run = presentation == 0
                     ? recordExprAdmission<RefWholeLane>("PRIMITIVE_CLOSURE_EXPR_PROBE", dispatch_, reduceExpand,
                                                         contractExpand, coverage_)
                     : recordExprAdmission<RefStreamedLane>("PRIMITIVE_CLOSURE_EXPR_PROBE_STREAMED", dispatch_,
                                                            reduceExpand, contractExpand, coverage_);
      memo.done = true;
    }
    return memo.run;
  }

  const ClosureProbeCoverage& coverage() const { return coverage_; }

 private:
  struct Memo {
    bool done = false;
    ExprRecordRun run;
  };

  const RowDispatch& dispatch_;
  ClosureProbeCoverage coverage_;
  Memo memos_[kClosurePathCount];
};

struct ExprDerivedRun {
  bool declared = false;    // programExprSources states the dispatch's sources (see its `declared`)
  std::string failure;      // empty, or why the derivation did not complete (a table did not build, a bind threw)
  // H3: the walk stops at the FIRST source the lane declines (the same stop admission makes). Empty: every source
  // admitted. Otherwise the site of the declining source and the decline; `asked` then holds every op asked up to and
  // including that source, the set a recording run of the same declined admission holds.
  std::string declinedAt;
  std::string declineReason;
  std::set<ExprOp> asked;   // every op the central walk asked over the sources
};

// The per-call LANE facts programExprSources reads beside the token check's lane conditions, ONE template for every kind
// that states one, each decided by the very function the token check's provider (recordDtypeProgramPaths' answerOnLane)
// and admission ask, over the path's own baseline table `tables`. `call` is the dispatch, or one part of a staged one
// (programExprSources asks the provider per part). Every other kind states none here.
//   MATMUL, EINSUM         CONTRACT_EXPANDED_FOR_CALL (the call's contraction expands on this lane)
//   ATTENTION (projected), ATTENTION_BP
//                          CONTRACT_EXPANDED_FOR_CALL, by attention_bp_stage::contractExpands over the program's
//                          CONTRACT steps (admitStagedProgram's own ask); a whole-space lane declines ATTENTION_BP
//                          before any step and states none
//   ATTENTION (whole-space lane, a row attention_whole::planOf composes)
//                          CONTRACT_EXPANDED_FOR_CALL, by attention_whole::contractExpands (the composition's dense
//                          tile product: attention_whole::admit's own ask)
//   COMPACTION             on a whole-space lane, exactly one of the two selection forms of a selection-form call, by
//                          indexed_write::wholeOperandSelection (admitFamilyStage's own ask). The coordinate gather's
//                          LANE_WHOLE_SPACE_COORDINATES_FOR_CALL is not stated: it changes no source (the stage asks the
//                          lane's coordinates hook only).
//   CONVOLUTION            CONTRACT_EXPANDED_FOR_CALL, by convolutionGemmExpands over each planned stage's GEMM use (the
//                          groups==1 trial admitScheduledConvolution makes); a call with no GEMM use states none. The token
//                          half's provider (recordDtypeProgramPaths' answerOnLane) is not asked for this kind: its table
//                          entries name no per-call condition.
// The stage a MATMUL call's own contraction runs in on `tables`' lane (dispatchStages over the lane): its
// presentation decides the contraction's geometry (matmulStreamedContractOrder), exactly as admitStage reads it.
// A call whose stages fail is declined on that rejection before any contraction fact is read, so its plain
// positions stage states the same answer admission would never reach.
template <typename Lane>
KernelStage matmulConformanceStage(const KernelLane<Lane>& tables, const RowDispatch& call) {
  const KernelStages planned = dispatchStages(call, tables);
  return planned.stages.empty() ? KernelStage{} : planned.stages.front();
}

template <typename Lane>
void addExprPerCallLaneConditions(const KernelLane<Lane>& tables, const RowDispatch& call,
                                  std::vector<ProgramCondition>& perCall) {
  if (call.kind == RowProgramKind::MATMUL || call.kind == RowProgramKind::EINSUM) {
    bool expands = false;
    if (call.kind == RowProgramKind::EINSUM)
      expands = dispatchExpandsContract(tables, call, ContractGeometry::POSITION_VECTORS);
    else if constexpr (LaneWholeSpace<Lane>::value)
      expands = !call.matmulAddressing.rightInputs.empty() &&
                !row_dispatch::wholeContractExpansionReason(tables, call, std::vector<uint8_t>(), 0).empty();
    else
      expands = matmulStreamedContractOrder(tables, call, matmulConformanceStage(tables, call)).expand;
    if (expands) perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
    return;
  }
  if (call.kind == RowProgramKind::ATTENTION || call.kind == RowProgramKind::ATTENTION_BP) {
    if constexpr (!LaneWholeSpace<Lane>::value) {
      if (call.kind == RowProgramKind::ATTENTION && !attentionForwardRunsStagedProgram(call.attention)) return;
      const AttentionBpStages program = call.kind == RowProgramKind::ATTENTION
                                            ? dispatchAttentionFwdStages(call, tables.traits)
                                            : dispatchAttentionBpStages(call, tables.traits);
      for (const AttentionBpStep& step : program.steps)
        if (step.math.primitive == TensorOp::CONTRACT && attention_bp_stage::contractExpands(tables, call, step)) {
          perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
          break;
        }
    } else if (call.kind == RowProgramKind::ATTENTION) {
      if (attention_whole::planOf(call).ok() &&
          attention_whole::contractExpands(tables, call, attention_whole::computeOf(call)))
        perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
    }
    return;
  }
  if (call.kind == RowProgramKind::SCAN) {
    if constexpr (LaneWholeSpace<Lane>::value) {
      const Lane probe{};
      if (scan_stage::tensorized::runsSerialFold(probe)) perCall.push_back(ProgramCondition::LANE_SERIAL_SCAN);
      if (scan_stage::tensorized::runsSerialAffineFold(probe))
        perCall.push_back(ProgramCondition::LANE_SERIAL_AFFINE_SCAN);
    }
    return;
  }
  if (call.kind == RowProgramKind::COMPACTION) {
    if constexpr (LaneWholeSpace<Lane>::value) {
      const CompactionProgram program = dispatchCompactionProgram(call);
      if (!program.supported() || program.form != CompactionProgram::Form::SELECT) return;
      perCall.push_back(indexed_write::wholeOperandSelection(tables, program, CompactionPart::SELECT)
                            ? ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL
                            : ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL);
    }
    return;
  }
  if (call.kind == RowProgramKind::CONVOLUTION) {
    // The groups==1 GEMM trial's one lane fact: convolutionGemmExpands, the very function admitScheduledConvolution asks
    // (through convolutionGemmContractOrder), over the verdict stage and its programPresentation, on this path's table.
    // The planner is asked with the lane's own traits like admission; the stages of one call share the answer (a staged
    // row's epilogue part takes its CONTRACT part's verdict), and a call states the condition when its trial expands on
    // any stage that has one.
    const KernelStages planned = dispatchStages(call, tables.traits);
    if (!planned.ok()) return;
    for (const KernelStage& stage : planned.stages) {
      const row_dispatch::ConvolutionStageUses uses = row_dispatch::convolutionGraphUses(call, stage);
      for (const row_dispatch::ConvolutionGraphUse& use : uses.uses) {
        if (use.kind != row_dispatch::ConvolutionUseKind::GEMM) continue;
        if (row_dispatch::convolutionGemmExpands(tables, call, row_dispatch::stageConvolutionSchedule(call, stage),
                                                 programPresentation(tables, use.verdict), use.verdict)) {
          perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
          return;
        }
      }
    }
  }
}

// DERIVED for one path: the sources the table states for `shape` and the path's lane set (`baseLane`, the LANE
// conditions of the token check, plus OFFSET_EXPANDED / BELOW_EXPANDED when the path's tensor table EXPANDs OFFSET /
// BELOW), each admitted on a
// fresh recording table through kernel_templates::admitGraph with a lane bound to the source's own LaneTypes (the struct
// the admission site binds), in source order and stopping at the first source the lane declines, under the admission
// scopes admitDispatch / admitSlot set (traits, device, gather sources).
template <typename Lane>
ExprDerivedRun deriveExprAsks(const char* laneName, const RowDispatch& dispatch, ProgramLanePresentation shape,
                              const std::vector<ProgramCondition>& baseLane, bool reduceExpand, bool contractExpand,
                              const ClosureProbeCoverage& coverage) {
  ExprDerivedRun result;
  try {
    const TensorLaneTable<Lane> tensors =
        buildClosurePathProbeTable<Lane>(laneName, reduceExpand, contractExpand, coverage, false, TensorOp::WIDEN);
    const ExprLaneTable<Lane>& exprs = exprRecordingTable<Lane>(laneName);
    const KernelLane<Lane> tables(exprs, tensors, Lane::table().traits);
    std::set<ProgramCondition> laneSet(baseLane.begin(), baseLane.end());
    if (tensors.mode(TensorOp::OFFSET) == TensorTokenMode::EXPAND) laneSet.insert(ProgramCondition::OFFSET_EXPANDED);
    if (tensors.mode(TensorOp::BELOW) == TensorTokenMode::EXPAND) laneSet.insert(ProgramCondition::BELOW_EXPANDED);
    // The whole-space norm tokens' compositions (U26 unit 2), read the same way from the path's own table.
    if (tensors.mode(TensorOp::TREE_FOLD) == TensorTokenMode::EXPAND)
      laneSet.insert(ProgramCondition::TREE_FOLD_EXPANDED);
    if (tensors.mode(TensorOp::GATHER_ROW) == TensorTokenMode::EXPAND)
      laneSet.insert(ProgramCondition::GATHER_ROW_EXPANDED);
    if (tensors.mode(TensorOp::CLASS_POSITION) == TensorTokenMode::EXPAND)
      laneSet.insert(ProgramCondition::CLASS_POSITION_EXPANDED);
    const ProgramLaneConditionProvider callConditions = [&tables](const RowDispatch& call) {
      std::vector<ProgramCondition> perCall;
      addExprPerCallLaneConditions<Lane>(tables, call, perCall);
      return perCall;
    };
    const std::vector<ProgramExprSource> sources =
        programExprSources(dispatch, shape, laneSet, callConditions, &result.declared);
    if (!result.declared) return result;
    const AdmissionLaneTraitsScope traitsScope(tables.traits);
    AdmissionDeviceScope deviceScope(row_dispatch::admissionDevice(dispatch));
    // admitDispatch's gather sources, over the operands the lane's emission reads.
    const std::vector<int> normalized = guardNormalizedControlInputs(dispatch, tables.traits);
    std::vector<SlotOperand> presented;
    if (!normalized.empty()) {
      presented = dispatch.slot.inputs;
      for (int input : normalized) presented.at(static_cast<size_t>(input)).type = DataType::INT32;
    }
    ExprGatherSourcesScope gathered(dispatchGatherSources(tables, normalized.empty() ? dispatch.slot.inputs : presented));
    ExprAskSink sink;
    const ExprAskScope scope(&sink);
    // H1: each source binds exactly the LaneTypes the admission site binds (ProgramExprSource::types, built by
    // programExprSources from the same functions admission calls), verbatim: no default of this harness is applied.
    // H3: the walk stops at the first source the lane declines, as admission does, and records where.
    for (size_t s = 0; s < sources.size(); ++s) {
      const ProgramExprSource& source = sources[s];
      Lane lane{};
      const std::string bound = lane.bindTypes(source.types);
      if (!bound.empty()) {
        result.declinedAt = source.site;
        result.declineReason = "bind:" + tokenSafeReason(bound);
        break;
      }
      const RouteVerdict why =
          kernel_templates::admitGraph(lane, exprs, source.graph, source.inputs, source.predicate,
                                       source.inputBounds.empty() ? nullptr : &source.inputBounds);
      if (!why.empty()) {
        result.declinedAt = source.site;
        result.declineReason = "graph:" + tokenSafeReason(why.text());
        break;
      }
    }
    for (int i = 0; i < kExprOpCount; ++i)
      if (sink.asked[static_cast<size_t>(i)] != 0) result.asked.insert(static_cast<ExprOp>(i));
  } catch (const std::exception& e) {
    result.failure = std::string("derive-threw:") + tokenSafeReason(e.what());
  }
  return result;
}

// ── Stage 0 program-primitive check: the per-dtype record (ProgramPrimitives.h) ────────────────────
//
// The union above answers PRIMITIVE_CLOSURE_PATH. The program-primitive table is declared per
// dispatch, so it is checked per dtype: for the dtype's own DtypeClosurePathProbe (the object
// accumulateClosurePath just used, its memoized admission runs intact) this records, for each of the
// 8 paths, the dtype's OWN token closure and what programTokens declares for the same dispatch and the
// same lane shape. No admission is run twice: a baseline or an ablation is memoized in the probe, and
// an ablation the union skipped (the token was already in the path's closure from an earlier dtype) is
// run here once, then memoized like every other.
//
// What "observed" means. observed(dtype, path) = { X : with every TensorOp EMITted except REDUCE /
// CONTRACT as the path says (EXPANDed), the lane's real ExprLaneTable and traits, dense CONTRACT
// signatures over the dispatch's storage types, MOMENTS coverage and the PER_LANE predicate scope,
// REJECTing X alone makes admitDispatch decline }. A token under an expanded REDUCE / CONTRACT is
// observed like any other: the path forces mode(REDUCE) (mode(CONTRACT)) to EXPAND, so the sub-tokens
// that expansion asks (HALVES, CHUNK, LOOP, PAD, ...) are observed exactly when the expanded
// admission code asks for them, and REDUCE / CONTRACT themselves when REJECT replacing EXPAND
// declines. READ / OFFSET / BELOW stay EMIT in every path (seal() ties an EXPANDed BELOW to a REJECTed
// CHUNK), so the structural primitives of their expansion (PERMUTE, PREFIX, IOTA, ...) are never
// observed -- and are not declared either: the table lists READ / OFFSET / BELOW and the lane's own
// expansion rule applies on top.
//
// By construction observed is a SUBSET of "every token the code could ask on some lane" in these
// cases (an ablation cannot see a token that a parallel alternative satisfies):
//   1. a token only a NON-FATAL alternative asks: the CONVOLUTION GEMM variant (RowDispatchTemplates.h
//      :1210-1227) keeps the MAC loop when its admission declines, so ablating a GEMM-only token never
//      declines the row, and the CONVOLUTION table declares no GEMM-only token for the same reason.
//   2. the mapped route: the probe tables declare no API mapping, so a row whose mapping would resolve
//      is observed on the translated route only -- the route the table transcribes.
//   3. a token only EMISSION asks (admission never requires it): invisible to admission, so neither
//      observed nor declared. That is an admission == build defect to be fixed in the admission code,
//      not a table entry.
//   4. a token only probeRowEmission's dry-run emission reaches (RowDispatchTemplates.h:1872): observed
//      only if the probed reference lane has a probeEmission (UNKNOWN; not read).
//   5. a check gated by a probe-table feature the probe leaves undeclared (covers(op, types), quantized
//      covers, conversionPairs, device capability requirements): the probe is permissive there.
//   6. the REDUCE (CONTRACT) = expand paths reuse the emit run when REDUCE (CONTRACT) is provably not in
//      the (emit, emit) closure (DtypeClosurePathProbe::canonicalize): observed under expand then equals
//      observed under emit for that dtype.
// So MISSING (observed, not declared) is a real over-claim by the table; EXTRA (declared, not observed)
// is either a table over-declaration or one of the cases above, and is reported, not failed.
struct ProgramPathCheck {
  // The path's baseline admitted for this dtype and every ablation gave evidence.
  bool observed = false;
  // Set iff !observed: why (whitespace-free).
  std::string unobservedReason;
  // This dtype's own observed closure.
  std::set<TensorOp> closure;
  // programTokens' answer for the same dispatch and lane shape.
  bool declared = false;
  std::set<TensorOp> expected;
  // Set when computing `expected` threw: the check then fails closed (UNOBSERVED), never MATCH.
  std::string expectedFailure;
  // The table says this path's lane does not run the dispatch by translation: the dispatch's own contract, plan
  // or program carries a reason (programConditionsOf holds DISPATCH_DECLINED: set on every path of the record,
  // whatever the kind's declaration), or programAnswer is a declined state for this path (a declined part, a
  // presentation the kind declines on, a lane prerequisite the path's lane lacks). A path that admits the
  // dispatch anyway is reported MISSING; a path that declines it is DECLINED, the claim confirmed.
  bool declinedByDispatch = false;
  // The LANE conditions this path's lane holds (REDUCE_EXPANDED when the path expands REDUCE, plus the facts of the
  // lane type), the statement the token check passed to programAnswer; the EXPR check passes the same set to
  // programExprSources. Empty when the dispatch's conditions threw.
  std::vector<ProgramCondition> laneSet;
};

// One path of the EXPR check (see the block above DtypeExprRecordProbe).
struct ExprPathCheck {
  // Set when the check could not be made (the dispatch's conditions threw): UNOBSERVED with this reason.
  std::string failure;
  // The token check's statement that this path's lane does not run the dispatch by translation.
  bool declinedByDispatch = false;
  // programExprSources states the dispatch's sources for this path.
  bool declared = false;
  // The recording run of real admission admitted the dispatch; the reason it did not, whitespace-free.
  bool observed = false;
  std::string unobservedReason;
  // H3: the recording run's own decline (admitDispatch's), empty when it admitted; `recorded` then holds the asks made up
  // to that decline. The derived walk's first declining source and its reason, empty when every source admitted;
  // `derived` then holds the asks up to and including that source. Only two runs that both stopped, or both completed,
  // are comparable.
  std::string recordedDecline;
  std::string derivedDeclinedAt;
  std::string derivedDeclineReason;
  // Set when the derivation did not complete (a table did not build, a bind threw).
  std::string deriveFailure;
  std::set<ExprOp> recorded;
  std::set<ExprOp> derived;
};

struct DtypeProgramRecord {
  std::string label;
  RowProgramKind kind = RowProgramKind::NATIVE;
  // Set when programConditionsOf threw.
  std::string conditionsFailure;
  std::vector<ProgramCondition> conditions;
  ProgramPathCheck paths[kClosurePathCount];
  // The EXPR check, per path (the same grid as `paths`).
  ExprPathCheck exprPaths[kClosurePathCount];
  // Row facts (ROWFACT / ROWTOKENS lines): per presentation, the table's answer under each subset of the
  // LANE conditions the dispatch's entries name, held as a constant statement about the lane (the subset
  // applies to the dispatch and to each of its parts alike). Subsets in mask order over the canonical
  // condition order: none first.
  struct FactAnswer {
    std::vector<ProgramCondition> laneSet;
    ProgramAnswer answer;
  };
  std::vector<FactAnswer> facts[kProgramLanePresentationCount];
  // The monoid facts (ROWMONOID lines): per presentation, the REDUCE legality pairs programFolds says admission asks
  // under each subset of the LANE conditions programFoldLaneConditionsNamed names (none first), already spelled
  // (`-`, UNDECLARED, DECLINED:DISPATCH or MONOID@ACCUMULATOR,...).
  struct MonoidAnswer {
    std::vector<ProgramCondition> laneSet;
    std::string text;
  };
  std::vector<MonoidAnswer> monoids[kProgramLanePresentationCount];
  // The expression half of the row facts (ROWEXPR / ROWEXPR_TEMPLATE lines), DERIVED from the program this dtype's
  // dispatch builds: per presentation, per subset of the LANE conditions programExprLaneConditionsNamed names (none
  // first), the ExprOps of the graphs programExprSources states admission asks, split by who builds the graph:
  //   own        the row's own program: graphs its contract or its KernelSpec authors (exprSiteIsRowOwn)
  //   templated  graphs a central template builder constructs from structure (the fold step and merge of a monoid, the
  //              BELOW and OFFSET index graphs, a contraction tile, ...), minus the ops `own` already holds under the
  //              same lane set, so own and templated together are exactly the ops the lane's expression table is asked
  struct ExprColumnAnswer {
    std::vector<ProgramCondition> laneSet;
    std::set<ExprOp> own;
    std::set<ExprOp> templated;
  };
  std::vector<ExprColumnAnswer> exprColumns[kProgramLanePresentationCount];
  // true exactly where the derivation succeeded for this dtype: every (presentation, lane set) was asked and the kind
  // states its sources. When false `exprColumns` is empty and `expressionColumnsReason` (whitespace-free) says why.
  bool expressionColumnsDeclared = false;
  std::string expressionColumnsReason;
  // Every ExprOp any (presentation, lane set) of this dtype asks, own or templated: the row-level EXPR of
  // PRIMITIVE_CLOSURE ROW is the union of it over the row's dtypes.
  std::set<ExprOp> derivedExprOps;
  // The dispatch's central region key (dispatchProgramMetadata: the key a delegation mapping's
  // ProgramApiMapping::semantic must equal), or NONE:<the projection's reason>. Whitespace-free.
  std::string region;
  // The same for each part of a staged dispatch, in d.matmulParts order (empty when not staged): the mapped
  // route resolves a part through its own mapping (RowDispatchTemplates.h admitStage's staged-part branch,
  // `mappedCall(tables, *part, ...)`, and the emission of the part's stages).
  std::vector<std::string> partRegions;
  // The dispatch's own compute and storage types (RowDispatch::compute / ::storage, dtypeLabel spelling): the
  // pair a delegation mapping is resolved under (resolveProgramRegionMapping's compute / storage arguments).
  std::string compute;
  std::string storage;
  // The same pair for each part of a staged dispatch, in d.matmulParts order (empty when not staged).
  std::vector<std::pair<std::string, std::string>> partTypes;
  // Set when computing the facts threw; `facts` is then empty.
  std::string factsFailure;
};

// `dispatch`'s central region key, or NONE:<the projection's reason>. Whitespace-free.
std::string rowRegionText(const RowDispatch& dispatch) {
  const DispatchProgramMetadata metadata = dispatchProgramMetadata(dispatch);
  if (!metadata.semantic.empty()) return tokenSafeReason(metadata.semantic);
  return "NONE:" + (metadata.reason.empty() ? std::string("unspecified") : tokenSafeReason(metadata.reason));
}

// A ROWMONOID answer: `-` when admission asks no monoid legality, UNDECLARED when the kind's folds are not stated for
// the lane set, else MONOID@ACCUMULATOR,... in programFolds' order (monoid ordinal, accumulator ordinal), the
// accumulator in the dtype labels the row-facts file already uses. A question that carries no accumulator (the call's
// REDUCE EXPANDs: legality(REDUCE, monoid) alone, ProgramFold::accumulatorAsked false) is spelled MONOID@ANY.
std::string programFoldListText(const std::vector<ProgramFold>& folds, bool declared) {
  if (!declared) return "UNDECLARED";
  std::string text;
  for (const ProgramFold& fold : folds) {
    if (!text.empty()) text += ",";
    text += std::string(reduceMonoidName(fold.monoid)) + "@" +
            (fold.accumulatorAsked ? std::string(dtypeLabel(fold.accumulator)) : std::string("ANY"));
  }
  return text.empty() ? std::string("-") : text;
}

// `record.facts` / `record.monoids` for `dispatch` (see DtypeProgramRecord). No probe table and no admission: the
// answers are programAnswer / programFolds over declared data alone.
void recordRowFacts(const RowDispatch& dispatch, DtypeProgramRecord& record) {
  try {
    for (int p = 0; p < kProgramLanePresentationCount; ++p) {
      const ProgramLanePresentation shape = static_cast<ProgramLanePresentation>(p);
      // A dispatch (or a part of it) the table declines on every lane states no fold: DECLINED:DISPATCH, one line.
      const bool declinedByDispatch =
          programAnswer(dispatch, shape, std::vector<ProgramCondition>(), ProgramLaneConditionProvider()).state ==
          ProgramAnswerState::DISPATCH_DECLINED;
      const std::vector<ProgramCondition> foldNamed = programFoldLaneConditionsNamed(dispatch, shape);
      const size_t foldSubsets = static_cast<size_t>(1) << foldNamed.size();
      for (size_t mask = 0; mask < foldSubsets; ++mask) {
        DtypeProgramRecord::MonoidAnswer fact;
        for (size_t i = 0; i < foldNamed.size(); ++i)
          if (((mask >> i) & 1) != 0) fact.laneSet.push_back(foldNamed[i]);
        if (declinedByDispatch) {
          fact.text = "DECLINED:DISPATCH";
        } else {
          bool declared = false;
          const std::vector<ProgramFold> folds = programFolds(
              dispatch, shape, std::set<ProgramCondition>(fact.laneSet.begin(), fact.laneSet.end()), &declared);
          fact.text = programFoldListText(folds, declared);
        }
        record.monoids[p].push_back(fact);
      }
    }
    for (int p = 0; p < kProgramLanePresentationCount; ++p) {
      const ProgramLanePresentation shape = static_cast<ProgramLanePresentation>(p);
      const std::vector<ProgramCondition> named = programLaneConditionsNamed(dispatch, shape);
      const size_t subsets = static_cast<size_t>(1) << named.size();
      for (size_t mask = 0; mask < subsets; ++mask) {
        DtypeProgramRecord::FactAnswer fact;
        for (size_t i = 0; i < named.size(); ++i)
          if (((mask >> i) & 1) != 0) fact.laneSet.push_back(named[i]);
        fact.answer = programAnswer(dispatch, shape, fact.laneSet, ProgramLaneConditionProvider());
        record.facts[p].push_back(fact);
      }
    }
    record.region = rowRegionText(dispatch);
    for (const RowDispatch& part : dispatch.matmulParts) record.partRegions.push_back(rowRegionText(part));
    record.compute = dtypeLabel(dispatch.compute);
    record.storage = dtypeLabel(dispatch.storage);
    for (const RowDispatch& part : dispatch.matmulParts)
      record.partTypes.emplace_back(dtypeLabel(part.compute), dtypeLabel(part.storage));
  } catch (const std::exception& e) {
    record.factsFailure = tokenSafeReason(e.what());
    for (int p = 0; p < kProgramLanePresentationCount; ++p) {
      record.facts[p].clear();
      record.monoids[p].clear();
    }
    record.partRegions.clear();
    record.partTypes.clear();
  }
}

// Whether a source's graph is authored by the row itself, as opposed to built by a central template from structure. The
// site (ProgramExprSource::site, the admission function and branch that asks the graph) is the one thing the table
// states about it, so this is a closed list of the sites that ask a graph the row or its contract authors (a MAP body and
// epilogue, a pass's map and finalize, a norm or loss program's graphs, a contraction program's prologue and epilogue,
// the staged attention program's graphs, the position kinds' own body graphs, a recurrent scan's value and gate graphs,
// and the token, window, convolution and random programs' own use lists). Every other site asks a graph a central builder
// constructs (reduceStepOf / reduceMergeOf, the index-pick masks, positionStepOf and the position carrier literals,
// belowLessGraph, affineOffsetGraph, shiftedMapReadGraph, the contraction tile graphs, matmulCombineGraph, the einsum and
// triangular-solve step graphs, the scan combine, and the cache / scatter / spatial stage builders). The split only
// labels which column a lane's expression ask is printed in; the join reads both columns as one asked set, so a site this
// list does not know is printed as templated, never dropped.
bool exprSiteIsRowOwn(const char* site) {
  static const char* const kOwnSites[] = {"admitBody:body",
                                          "admitBody:epilogue",
                                          "admitIndexRead:address",
                                          "admitPasses:map",
                                          "admitPasses:index-map",
                                          "admitPasses:position-map",
                                          "admitPasses:extra-map",
                                          "admitPasses:finalize",
                                          "admitPositionGraphs:finalize",
                                          "admitNormProgram:prologue",
                                          "admitNormProgram:epilogue",
                                          "admitNormProgram:parameter-gradient",
                                          "admitFamilyStage:LOSS-element",
                                          "admitFamilyStage:LOSS-epilogue",
                                          "admitContractProgramGraphs:leftPrologue",
                                          "admitContractProgramGraphs:epilogue",
                                          "admitStreamedContract:epilogue",
                                          "admitFamilyStage:dense-recurrence-graph",
                                          "admitStagedProgram:body",
                                          "admitStagedProgram:operand-map",
                                          "admitStagedProgram:predicate",
                                          "admitRotation:element",
                                          "admitRotation:angle",
                                          "admitPositionBias:bias",
                                          "admitPosition:body",
                                          "admitOneHot:body",
                                          "admitSequenceMask:body",
                                          "admitFamilyStage:RECURRENT_SCAN-gate-graph",
                                          "admitFamilyStage:RECURRENT_SCAN-value-graph"};
  // Sites that carry a per-use suffix (internedExprSite) or no branch at all: the program's own use list.
  static const char* const kOwnPrefixes[] = {"admitTokenStage:", "admitTokenProgram:", "window_family::Walk::map:",
                                             "admitConvolutionUses:", "random_family::Walk::mapAll"};
  const std::string text(site == nullptr ? "" : site);
  for (const char* own : kOwnSites)
    if (text == own) return true;
  for (const char* prefix : kOwnPrefixes)
    if (text.compare(0, std::char_traits<char>::length(prefix), prefix) == 0) return true;
  return false;
}

// `record.exprColumns` for `dispatch` (see DtypeProgramRecord): programExprSources under every subset of the LANE
// conditions programExprLaneConditionsNamed names, on both presentations, read from that search's own answers through
// its subset visitor (a subset the search asked is not derived again), each source's graph walked by
// collectExprOpsUsed (every ExprOp reachable from its outputs, nested loop bodies included). The sources are the graphs the
// program dispatchSlot built for this dtype's sample hands the lane's expression table: the stages' own graphs, the
// contract-built ones (a loss element program, a norm program) and the template-added ones, so a program a contract
// builds is derived exactly like a field of the row. No admission runs and no table is built. A dispatch the table
// declines on every lane, a kind whose sources are not declared (programExprSources `*declared` false) and a throw each
// leave the columns undeclared with a named reason; nothing is guessed from the row's fields.
void recordExprColumns(const RowDispatch& dispatch, DtypeProgramRecord& record) {
  const auto undeclared = [&record](const std::string& reason) {
    record.expressionColumnsDeclared = false;
    record.expressionColumnsReason = reason;
    record.derivedExprOps.clear();
    for (int p = 0; p < kProgramLanePresentationCount; ++p) record.exprColumns[p].clear();
  };
  if (std::find(record.conditions.begin(), record.conditions.end(), ProgramCondition::DISPATCH_DECLINED) !=
      record.conditions.end()) {
    undeclared("dispatch-declined");
    return;
  }
  try {
    for (int p = 0; p < kProgramLanePresentationCount; ++p) {
      const ProgramLanePresentation shape = static_cast<ProgramLanePresentation>(p);
      bool subsetUndeclared = false;
      programExprLaneConditionsNamed(
          dispatch, shape,
          [&](const std::vector<ProgramCondition>& laneSet, bool declared,
              const std::vector<ProgramExprSource>& sources) {
            if (!declared) {
              subsetUndeclared = true;
              return false;
            }
            DtypeProgramRecord::ExprColumnAnswer column;
            column.laneSet = laneSet;
            std::set<ExprOp> built;
            for (const ProgramExprSource& source : sources)
              collectExprOpsUsed(source.graph, exprSiteIsRowOwn(source.site) ? column.own : built);
            for (ExprOp op : built)
              if (column.own.count(op) == 0) column.templated.insert(op);
            record.derivedExprOps.insert(column.own.begin(), column.own.end());
            record.derivedExprOps.insert(column.templated.begin(), column.templated.end());
            record.exprColumns[p].push_back(std::move(column));
            return true;
          });
      if (subsetUndeclared) {
        undeclared(std::string("expr-sources-undeclared:") + rowProgramKindName(record.kind));
        return;
      }
    }
    record.expressionColumnsDeclared = true;
    record.expressionColumnsReason.clear();
  } catch (const std::exception& e) {
    undeclared("expr-sources-threw:" + tokenSafeReason(e.what()));
  }
}

// `record.exprPaths` for `dispatch`: per path, RECORDED (the real admission on the recording table, memoized by the
// canonical path the token probe settled on) and DERIVED (programExprSources over the path's lane set, walked on a
// fresh recording table). Runs after the token check, so the lane sets and the decline claims are the ones it computed.
void recordExprPaths(const RowDispatch& dispatch, DtypeClosurePathProbe& tokenProbe, DtypeProgramRecord& record) {
  DtypeExprRecordProbe recorder(dispatch);
  for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation) {
    for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand) {
      for (int contractExpand = 0; contractExpand < 2; ++contractExpand) {
        const int index = closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0);
        const ProgramPathCheck& token = record.paths[index];
        ExprPathCheck& check = record.exprPaths[index];
        check.declinedByDispatch = token.declinedByDispatch;
        if (!record.conditionsFailure.empty()) {
          check.failure = "conditions-threw:" + record.conditionsFailure;
          continue;
        }
        bool reduceMode = reduceExpand != 0;
        bool contractMode = contractExpand != 0;
        tokenProbe.canonicalize(presentation, reduceMode, contractMode);
        const ExprRecordRun& run = recorder.run(presentation, reduceMode, contractMode);
        // H3: a declining run keeps its asks up to the decline (the recording table admits every op, so only a type or
        // device rule of the lane declines), comparable with a derived walk that stopped too.
        if (isClosureProbeBuildFailure(run.decline)) {
          // The recording table did not build: nothing was recorded.
          check.unobservedReason = "expr-baseline-declined:" + tokenSafeReason(run.decline);
        } else {
          check.observed = true;
          check.recorded = run.asked;
          check.recordedDecline = tokenSafeReason(run.decline);
        }
        const ProgramLanePresentation shape =
            presentation == 0 ? ProgramLanePresentation::WHOLE : ProgramLanePresentation::POSITION;
        const ExprDerivedRun derived =
            presentation == 0
                ? deriveExprAsks<RefWholeLane>("PRIMITIVE_CLOSURE_EXPR_DERIVE", dispatch, shape, token.laneSet,
                                               reduceExpand != 0, contractExpand != 0, recorder.coverage())
                : deriveExprAsks<RefStreamedLane>("PRIMITIVE_CLOSURE_EXPR_DERIVE_STREAMED", dispatch, shape,
                                                  token.laneSet, reduceExpand != 0, contractExpand != 0,
                                                  recorder.coverage());
        check.declared = derived.declared;
        check.deriveFailure = derived.failure;
        check.derivedDeclinedAt = derived.declinedAt;
        check.derivedDeclineReason = derived.declineReason;
        check.derived = derived.asked;
      }
    }
  }
}

// `label` names the record's census cell (nativeCoverageCellCall::token): the dtype's label, or a keyed
// row's "<DTYPE>><TARGET>" pair.
DtypeProgramRecord recordDtypeProgramPaths(DataType dtype, const std::string& label, const RowDispatch& dispatch,
                                           DtypeClosurePathProbe& probe, DerivationStageMs& stages) {
  DtypeProgramRecord record;
  record.label = label;
  record.kind = dispatch.kind;
  auto mark = std::chrono::steady_clock::now();
  try {
    record.conditions = programConditionsOf(dispatch);
  } catch (const std::exception& e) {
    record.conditionsFailure = tokenSafeReason(e.what());
  }
  if (record.conditionsFailure.empty()) {
    recordRowFacts(dispatch, record);
    stages.facts += elapsedMsSince(mark);
    recordExprColumns(dispatch, record);
    stages.exprColumns += elapsedMsSince(mark);
  }
  const bool declinedByDispatch = std::find(record.conditions.begin(), record.conditions.end(),
                                            ProgramCondition::DISPATCH_DECLINED) != record.conditions.end();
  for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation) {
    for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand) {
      for (int contractExpand = 0; contractExpand < 2; ++contractExpand) {
        ProgramPathCheck& check =
            record.paths[closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0)];
        check.declinedByDispatch = declinedByDispatch;

        // Observed: the same canonicalization and memo accumulateClosurePath used for the union.
        bool reduceMode = reduceExpand != 0;
        bool contractMode = contractExpand != 0;
        probe.canonicalize(presentation, reduceMode, contractMode);
        const std::string& decline = probe.baselineDecline(presentation, reduceMode, contractMode);
        if (!decline.empty()) {
          check.unobservedReason = "path-baseline-declined:" + tokenSafeReason(decline);
        } else {
          check.observed = true;
          for (int i = 0; i < kTensorOpCount; ++i) {
            const TensorOp op = static_cast<TensorOp>(i);
            const signed char state = probe.tokenState(presentation, reduceMode, contractMode, op);
            if (state == DtypeClosurePathProbe::kTokenRequired) {
              check.closure.insert(op);
            } else if (state == DtypeClosurePathProbe::kTokenUnknown) {
              check.observed = false;
              check.unobservedReason = std::string(kClosureProbeBuildFailure) + "while-ablating-" + tensorOpName(op);
              check.closure.clear();
              break;
            }
          }
        }

        // Expected: the declared table for the REQUESTED path (not the canonicalized one).
        if (!record.conditionsFailure.empty()) {
          check.expectedFailure = "conditions-threw:" + record.conditionsFailure;
          continue;
        }
        try {
          std::vector<ProgramCondition> laneConditions;
          if (reduceExpand != 0) laneConditions.push_back(ProgramCondition::REDUCE_EXPANDED);
          const ProgramLanePresentation shape =
              presentation == 0 ? ProgramLanePresentation::WHOLE : ProgramLanePresentation::POSITION;
          // What the path's lane type can do, read through the one function admission reads
          // (ProgramAdmission.h programLaneTypeFactsOf, ADR-0151 §7 STAGE 1): no token states these, and they
          // are the same on every path of a presentation.
          const auto appendLaneTypeConditions = [&laneConditions](auto* laneKind) {
            using Lane = std::remove_pointer_t<decltype(laneKind)>;
            for (ProgramCondition condition :
                 programLaneConditionsOfFacts(programLaneTypeFactsOf<Lane>(Lane::table().traits)))
              laneConditions.push_back(condition);
          };
          if (presentation == 0)
            appendLaneTypeConditions(static_cast<RefWholeLane*>(nullptr));
          else
            appendLaneTypeConditions(static_cast<RefStreamedLane*>(nullptr));
          // The EXPR check reads this very statement (recordExprPaths); OFFSET_EXPANDED is added there, from the
          // path's own tensor table, which this function does not build for every kind.
          check.laneSet = laneConditions;
          // CONTRACT_EXPANDED_FOR_CALL is a fact about THIS call on THIS path's lane, not a path axis: the
          // lane expands CONTRACT for a call exactly when the admission code says so (a SERIAL_FMA call, a
          // tuple the probe table does not cover, a lane whose CONTRACT is EXPAND, a geometry its EMIT
          // statement does not take). The provider asks those very functions on the path's own baseline
          // table, built exactly as admitClosurePathProbe builds it, for whichever dispatch it is handed
          // (the parent, or a staged part): a streamed table never declares POSITION_VECTORS geometry, so
          // a streamed MATMUL expands on every path, the CONTRACT=emit one included.
          const auto answerOnLane = [&](auto* laneKind, const char* laneName) {
            using Lane = std::remove_pointer_t<decltype(laneKind)>;
            const TensorLaneTable<Lane> tensors = buildClosurePathProbeTable<Lane>(
                laneName, reduceExpand != 0, contractExpand != 0, closureProbeCoverageOf(dispatch), false,
                TensorOp::WIDEN);
            const KernelLane<Lane> tables(Lane::table().exprs, tensors, Lane::table().traits);
            // True while the provider answers for the path's lane with CONTRACT ablated (see after the provider).
            bool contractAblated = false;
            const ProgramLaneConditionProvider expandsForCall = [&tables, &contractAblated](const RowDispatch& call) {
              std::vector<ProgramCondition> perCall;
              if (call.kind == RowProgramKind::COMPACTION) {
                // COMPACTION's per-call facts, on a whole-space lane (a per-position lane's entry reads none): the very
                // functions admitFamilyStage asks, on this path's own baseline table. The coordinate gather asks the
                // lane's own wholeSpaceCoordinatesReason; a selection-form call runs on whole operands exactly when
                // wholeOperandSelection says so and otherwise keeps the per-position form.
                if constexpr (LaneWholeSpace<Lane>::value) {
                  const CompactionProgram program = dispatchCompactionProgram(call);
                  if (!program.supported()) return perCall;
                  if constexpr (HasWholeSpaceCoordinates<Lane>::value) {
                    if (indexed_write::wholeSpaceCoordinateStage(program, CompactionPart::GATHER)) {
                      Lane lane{};
                      if (lane.wholeSpaceCoordinatesReason(program.c).empty())
                        perCall.push_back(ProgramCondition::LANE_WHOLE_SPACE_COORDINATES_FOR_CALL);
                    }
                  }
                  if (program.form == CompactionProgram::Form::SELECT)
                    perCall.push_back(indexed_write::wholeOperandSelection(tables, program, CompactionPart::SELECT)
                                          ? ProgramCondition::COMPACTION_SELECT_BY_OPERANDS_FOR_CALL
                                          : ProgramCondition::COMPACTION_SELECT_BY_POSITION_FOR_CALL);
                }
                return perCall;
              }
              if (call.kind == RowProgramKind::ATTENTION || call.kind == RowProgramKind::ATTENTION_BP) {
                // The staged attention programs (ATTENTION's projected program, ATTENTION_BP) expand CONTRACT for
                // THIS call when attention_bp_stage::contractExpands says so for one of the program's CONTRACT steps
                // (AttentionBpStageHooks.h:44-55, 107): the function admitStagedProgram asks, on this path's own
                // baseline table. A whole-space lane declines ATTENTION_BP before any step (AttentionBpStageHooks.h
                // :72-73), so it states no per-call condition for it; a whole-space ATTENTION row it composes expands
                // CONTRACT for THIS call when attention_whole::contractExpands says so (the dense tile product of the
                // composition's two contractions: the one predicate attention_whole::admit declines on).
                if constexpr (!LaneWholeSpace<Lane>::value) {
                  if (call.kind == RowProgramKind::ATTENTION && !attentionForwardRunsStagedProgram(call.attention))
                    return perCall;
                  const AttentionBpStages program = call.kind == RowProgramKind::ATTENTION
                                                        ? dispatchAttentionFwdStages(call, tables.traits)
                                                        : dispatchAttentionBpStages(call, tables.traits);
                  for (const AttentionBpStep& step : program.steps)
                    if (step.math.primitive == TensorOp::CONTRACT && attention_bp_stage::contractExpands(tables, call, step)) {
                      perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
                      break;
                    }
                } else if (call.kind == RowProgramKind::ATTENTION) {
                  if (attention_whole::planOf(call).ok() &&
                      attention_whole::contractExpands(tables, call, attention_whole::computeOf(call)))
                    perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
                }
                return perCall;
              }
              if (call.kind == RowProgramKind::MAP || call.kind == RowProgramKind::REDUCE ||
                  call.kind == RowProgramKind::NORM || call.kind == RowProgramKind::LOSS_REDUCTION) {
                // FOLD_ORDER_CHUNKED_FOR_CALL: the call's own native fold order, by the one function admission asks
                // (dispatchFoldOrderChunked, ProgramAdmission.h), on this path's traits. Only the per-position
                // entries name it (a whole-space presentation has no chunk guard).
                if constexpr (!LaneWholeSpace<Lane>::value)
                  if (dispatchFoldOrderChunked(call, tables.traits))
                    perCall.push_back(ProgramCondition::FOLD_ORDER_CHUNKED_FOR_CALL);
                return perCall;
              }
              if (call.kind != RowProgramKind::MATMUL && call.kind != RowProgramKind::EINSUM) return perCall;
              bool expands = false;
              // An einsum contraction stage asks the same dispatchExpandsContract over POSITION_VECTORS
              // (CarriedStageHooks.h:686-689), which for a kind other than MATMUL reads the geometry alone
              // (RowDispatchTemplates.h:2936).
              if (call.kind == RowProgramKind::EINSUM)
                expands = dispatchExpandsContract(tables, call, ContractGeometry::POSITION_VECTORS);
              else if constexpr (LaneWholeSpace<Lane>::value)
                expands = !call.matmulAddressing.rightInputs.empty() &&
                          !row_dispatch::wholeContractExpansionReason(tables, call, std::vector<uint8_t>(), 0).empty();
              else
                expands = matmulStreamedContractOrder(tables, call, matmulConformanceStage(tables, call)).expand;
              if (expands) perCall.push_back(ProgramCondition::CONTRACT_EXPANDED_FOR_CALL);
              // CONTRACT_STATEMENT_USED_FOR_CALL: a per-position MATMUL call asks legality(CONTRACT) unless the lane
              // expands it while its CONTRACT is EMIT (admitStreamedContract's admitContractProgramGraphs branch).
              // `expands` omits mode == EXPAND, where the EMIT clause is false anyway: the same predicate. On the
              // CONTRACT-ablated lane the mode is REJECT, never EMIT, so the call uses the statement.
              if constexpr (!LaneWholeSpace<Lane>::value) {
                if (call.kind == RowProgramKind::MATMUL &&
                    (contractAblated || !(expands && tables.tensors.mode(TensorOp::CONTRACT) == TensorTokenMode::EMIT)))
                  perCall.push_back(ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL);
              } else if (call.kind == RowProgramKind::MATMUL && call.matmulParts.empty() &&
                         call.matmulAddressing.supported()) {
                // A whole MATMUL call, by the two functions admitStage's whole branch asks: it uses the CONTRACT
                // statement unless every contraction region is API-mapped (wholeContractRegions), and it addresses its
                // views when one is neither direct nor resolved by a static presentation mapping
                // (wholeMatmulViewAddressing). Neither reads a token's mode, so the ablated lanes need no re-answer.
                if (!row_dispatch::wholeContractRegions(tables, call).allMapped)
                  perCall.push_back(ProgramCondition::CONTRACT_STATEMENT_USED_FOR_CALL);
                if (row_dispatch::wholeMatmulViewAddressing(tables, call).addressed())
                  perCall.push_back(ProgramCondition::MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL);
              }
              return perCall;
            };
            ProgramAnswer laneAnswer = programAnswer(dispatch, shape, laneConditions, expandsForCall);
            // The observed closure holds a token when ablating it (REJECT) makes the path decline. Every other per-call
            // fact here is independent of the ablated token's own mode, but CONTRACT_STATEMENT_USED_FOR_CALL reads
            // mode(CONTRACT): a call the lane expands while its CONTRACT is EMIT does not ask legality(CONTRACT), yet
            // admitStreamedContract's up-front mode check (KernelTemplates.h:4435-4437) declines once CONTRACT is
            // REJECTed, so the observation still holds CONTRACT. The table predicts that very outcome on the ablated
            // lane, where the call uses the statement and asks legality(CONTRACT). So CONTRACT is expected when the
            // answer on the CONTRACT-ablated lane holds it. Only CONTRACT is taken from that answer: ablating CONTRACT
            // says nothing about any other token.
            if constexpr (!LaneWholeSpace<Lane>::value) {
              if (laneAnswer.state == ProgramAnswerState::DECLARED && stagesAsMatmul(dispatch.kind) &&
                  std::find(laneAnswer.tokens.begin(), laneAnswer.tokens.end(), TensorOp::CONTRACT) ==
                      laneAnswer.tokens.end()) {
                contractAblated = true;
                const ProgramAnswer ablated = programAnswer(dispatch, shape, laneConditions, expandsForCall);
                contractAblated = false;
                if (ablated.state == ProgramAnswerState::DECLARED &&
                    std::find(ablated.tokens.begin(), ablated.tokens.end(), TensorOp::CONTRACT) != ablated.tokens.end())
                  laneAnswer.tokens.push_back(TensorOp::CONTRACT);
              }
            }
            return laneAnswer;
          };
          // Only a MATMUL or ROW_GRAPH dispatch (and the parts of a staged one, which are reached through it), an EINSUM
          // dispatch, the staged attention programs (ATTENTION, ATTENTION_BP), COMPACTION and the folding kinds
          // MAP, REDUCE, NORM (FOLD_ORDER_CHUNKED_FOR_CALL) consult the provider; every other kind keeps the plain
          // call and builds no probe table.
          ProgramAnswer answer;
          if (!stagesAsMatmul(dispatch.kind) && dispatch.kind != RowProgramKind::EINSUM &&
              dispatch.kind != RowProgramKind::ATTENTION && dispatch.kind != RowProgramKind::ATTENTION_BP &&
              dispatch.kind != RowProgramKind::COMPACTION && dispatch.kind != RowProgramKind::MAP &&
              dispatch.kind != RowProgramKind::REDUCE && dispatch.kind != RowProgramKind::NORM &&
              dispatch.kind != RowProgramKind::LOSS_REDUCTION)
            answer = programAnswer(dispatch, shape, laneConditions, ProgramLaneConditionProvider());
          else if (presentation == 0)
            answer = answerOnLane(static_cast<RefWholeLane*>(nullptr), "PRIMITIVE_CLOSURE_PROBE");
          else
            answer = answerOnLane(static_cast<RefStreamedLane*>(nullptr), "PRIMITIVE_CLOSURE_PROBE_STREAMED");
          check.declared = answer.state == ProgramAnswerState::DECLARED;
          // Every declined answer (the dispatch, a part of it, the presentation, a lane prerequisite) is the
          // same claim for this path's lane as the row's own DISPATCH_DECLINED, held to the same rule.
          if (programAnswerDeclined(answer.state)) check.declinedByDispatch = true;
          check.expected.insert(answer.tokens.begin(), answer.tokens.end());
        } catch (const std::exception& e) {
          check.expectedFailure = "programTokens-threw:" + tokenSafeReason(e.what());
        }
      }
    }
  }
  stages.checks += elapsedMsSince(mark);
  recordExprPaths(dispatch, probe, record);
  stages.exprPaths += elapsedMsSince(mark);
  return record;
}

// `row`'s per-path TensorOp closure over every admitted dtype, against the host-only "reference"
// DeviceProfile `device` (see Tier 6's writer). Probes EVERY row with a program, per-element
// categories included: a per-element row's MAP admission reaches requireTokens() for
// WIDEN/NARROW/READ/BROADCAST/CHUNK exactly like any other category. A row is "no-program" only
// when dispatchSlot says so.
RowPathClosure probeRowClosurePaths(const KernelSpec& row, const DeviceProfile& device,
                                    std::vector<DtypeProgramRecord>* perDtype = nullptr) {
  RowPathClosure result;
  const std::vector<DataType> dtypes = admittedKernelSpecDtypes(row);
  if (dtypes.empty()) {
    result.preProbeReason = "no-admitted-dtype";
    return result;
  }
  std::string firstPreProbeReason;
  // One call per census cell (nativeCoverageCellCalls): a row whose output type is a call argument
  // (cast, bitcast, ggml_dequantize) has one program per (dtype, target) pair, each recorded under the
  // census's key for that pair, so row facts and census cells join cell for cell.
  std::vector<NativeCoverageCellCall> calls;
  for (DataType dtype : dtypes)
    for (NativeCoverageCellCall& call : nativeCoverageCellCalls(row, dtype)) {
      if (call.target == DataType::UNKNOWN) call.token = dtypeLabel(dtype);
      calls.push_back(std::move(call));
    }
  for (const NativeCoverageCellCall& call : calls) {
    const DataType dtype = call.base;
    std::string preProbeReason;
    checkReportBudget("row-derivation", row.name, call.token);
    DerivationStageMs stages;
    const auto cellStart = std::chrono::steady_clock::now();
    auto mark = cellStart;
    try {
      // A free-dArg output cell's call requests its target through D_ARG(0) (NativeCoverageCellCall::outputDArg).
      OperandTypeOverride requested;
      requested.outputDArg = call.outputDArg;
      bool nativeAccepts = false;
      const SlotDescriptor sample =
          call.outputDArg == DataType::UNKNOWN
              ? describeRowSample(*call.row, dtype, device)
              : describeRowSampleWithOperandType(*call.row, dtype, device, requested, nativeAccepts);
      if (!sample.rejection.empty()) {
        preProbeReason = "sample-invalid:" + tokenSafeReason(sample.rejection);
      } else {
        const RowDispatch dispatch = dispatchSlot(sample);
        if (!dispatch.hasProgram()) {
          preProbeReason = dispatch.nativeReason.empty() ? "no-program"
                                                         : ("no-program:" + tokenSafeReason(dispatch.nativeReason));
        } else {
          stages.sample += elapsedMsSince(mark);
          result.probed = true;
          DtypeClosurePathProbe probe(dispatch);
          for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation)
            for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand)
              for (int contractExpand = 0; contractExpand < 2; ++contractExpand)
                accumulateClosurePath(probe, presentation, reduceExpand != 0, contractExpand != 0,
                                      result.paths[closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0)]);
          stages.tokens += elapsedMsSince(mark);
          // Stage 0 program-primitive check: this dtype's own record, from the SAME memoized probe.
          if (perDtype != nullptr)
            perDtype->push_back(recordDtypeProgramPaths(dtype, call.token, dispatch, probe, stages));
          reportCellStages(row.name, call.token, stages, cellStart);
          continue;
        }
      }
    } catch (const std::exception& e) {
      preProbeReason = "sample-invalid:threw:" + tokenSafeReason(e.what());
    }
    if (firstPreProbeReason.empty()) firstPreProbeReason = preProbeReason;
  }
  if (!result.probed) result.preProbeReason = firstPreProbeReason;
  return result;
}

// `ops` in TensorOp enum order, comma-separated; "-" when empty.
std::string tensorOpListText(const std::set<TensorOp>& ops) {
  std::ostringstream list;
  bool first = true;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (ops.count(op) == 0) continue;
    if (!first) list << ",";
    first = false;
    list << tensorOpName(op);
  }
  return first ? "-" : list.str();
}
// ── Stage 0 program-primitive table: report lines (ProgramPrimitives.h) ─────────────────────────────
//
//   PROGRAM_PRIMITIVES <kind> <WHOLE|POSITION> DECLARED BASE <tokens|-> EXPR <exprops|-|UNDECLARED> MONOIDS <monoids|-|UNDECLARED>
//   PROGRAM_PRIMITIVES <kind> <WHOLE|POSITION> UNDECLARED:<reason>
//   PROGRAM_PRIMITIVES_WHEN <kind> <WHOLE|POSITION> <condition[&condition]> <ROW|DTYPE|SHAPE|LANE[&...]>
//       TENSOR <tokens|-> EXPR <exprops|-|UNDECLARED> MONOIDS <monoids|-|UNDECLARED>
//   PROGRAM_PRIMITIVES_LANE <kind> <WHOLE|POSITION> DECLINES <YES|NO> LIFTED_BY <LANE conditions|-> REQUIRES <LANE conditions|->
//       UNDECLARED_FOR <LANE conditions|->
//       only for an entry that states one of them, after its PROGRAM_PRIMITIVES line and its WHEN lines
//   PROGRAM_PRIMITIVES_WHEN_LANE <kind> <WHOLE|POSITION> <condition[&condition]> <ROW|DTYPE|SHAPE|LANE[&...]>
//       DECLINES <YES|NO> LIFTED_BY <LANE conditions|-> REQUIRES <LANE conditions|->
//       only for a `when` block that states one, after the entry's PROGRAM_PRIMITIVES_LANE line (or where it
//       would be); a declared entry's block has its PROGRAM_PRIMITIVES_WHEN line too, an undeclared entry's
//       block has this line only
//   PROGRAM_PRIMITIVES_SLOT_RULE <condition[&condition]> <ROW|DTYPE|SHAPE|LANE[&...]> REQUIRES <LANE conditions>
//       one line per slot rule (programSlotRules), after the last table line: a statement about a dispatch
//       admitted as a slot of its own, whatever its kind and presentation (admitDispatch declines it before the kind)
//   PROGRAM_ROW <row> <dtype> <kind> <conditions|-|ERROR:<reason>>
//   PROGRAM_CHECK <row> <dtype> <whole|streamed> REDUCE=<emit|expand> CONTRACT=<emit|expand> <verdict>
//   PROGRAM_CHECK_TOTALS MATCH <n> MISSING <n> EXTRA <n> UNDECLARED <n> UNOBSERVED <n> DECLINED <n>
//
// A path whose lane the table says does not run the dispatch by translation (the row holds DISPATCH_DECLINED,
// a part of it is declined, the kind declines on that presentation, or the path's lane lacks a prerequisite)
// is DECLINED when the path declined it too: the claim is confirmed. When the path ADMITTED it, it is
// reported MISSING:<its observed tokens, '-' when it needs none> and counted in MISSING, whatever the kind's
// declaration: the decline claim is contradicted by an admission. UNDECLARED is left for "no statement".
//
// A `when` with more than one condition holds when ALL hold; its condition and source fields join the
// names with '&'. EXPR / MONOIDS print UNDECLARED while an entry's expression columns are not yet
// populated (stage 0 declares TensorOp tokens only), never "-" (which means a declared empty list).
// Lists use TensorOp / ExprOp ordinal order and ',' like every PRIMITIVE_CLOSURE line. MISSING counts
// every verdict that has a MISSING part and EXTRA every verdict that has an EXTRA part, so a
// MISSING;EXTRA verdict counts in both.
struct ProgramCheckTotals {
  int match = 0;
  int missing = 0;
  int extra = 0;
  int undeclared = 0;
  int unobserved = 0;
  int declined = 0;
};

std::string programConditionListText(const std::vector<ProgramCondition>& conditions) {
  std::string text;
  for (ProgramCondition condition : conditions) {
    if (!text.empty()) text += ",";
    text += programConditionName(condition);
  }
  return text.empty() ? std::string("-") : text;
}

std::string programWhenConditionText(const ProgramWhen& when) {
  std::string text;
  for (ProgramCondition condition : when.allOf) {
    if (!text.empty()) text += "&";
    text += programConditionName(condition);
  }
  return text;
}

std::string programWhenSourceText(const ProgramWhen& when) {
  std::string text;
  for (ProgramCondition condition : when.allOf) {
    if (!text.empty()) text += "&";
    text += programConditionSourceName(programConditionSource(condition));
  }
  return text;
}

std::string programExprListText(const std::vector<ExprOp>& ops, bool declared) {
  if (!declared) return "UNDECLARED";
  const std::set<ExprOp> sorted(ops.begin(), ops.end());
  std::string text;
  for (int i = 0; i < kExprOpCount; ++i) {
    const ExprOp op = static_cast<ExprOp>(i);
    if (sorted.count(op) == 0) continue;
    if (!text.empty()) text += ",";
    text += exprOpName(op);
  }
  return text.empty() ? std::string("-") : text;
}

std::string programMonoidListText(const std::vector<ReduceMonoid>& monoids, bool declared) {
  if (!declared) return "UNDECLARED";
  const std::set<ReduceMonoid> sorted(monoids.begin(), monoids.end());
  std::string text;
  for (ReduceMonoid monoid : sorted) {
    if (!text.empty()) text += ",";
    text += reduceMonoidName(monoid);
  }
  return text.empty() ? std::string("-") : text;
}

void writeProgramPrimitiveLane(std::ostringstream& out, const std::string& prefix, const ProgramPrimitiveEntry& entry) {
  if (!entry.declinesByPresentation && entry.requiresLane.empty() && entry.undeclaredForLane.empty()) return;
  out << "PROGRAM_PRIMITIVES_LANE " << prefix << " DECLINES " << (entry.declinesByPresentation ? "YES" : "NO")
      << " LIFTED_BY " << programConditionListText(entry.liftedByLane) << " REQUIRES "
      << programConditionListText(entry.requiresLane) << " UNDECLARED_FOR "
      << programConditionListText(entry.undeclaredForLane) << "\n";
}

// The same statement for the dispatches one `when` block matches, of a declared or an undeclared entry.
void writeProgramPrimitiveWhenLanes(std::ostringstream& out, const std::string& prefix,
                                    const ProgramPrimitiveEntry& entry) {
  for (const ProgramWhen& when : entry.when) {
    if (!when.declinesByPresentation && when.requiresLane.empty()) continue;
    out << "PROGRAM_PRIMITIVES_WHEN_LANE " << prefix << " " << programWhenConditionText(when) << " "
        << programWhenSourceText(when) << " DECLINES " << (when.declinesByPresentation ? "YES" : "NO")
        << " LIFTED_BY " << programConditionListText(when.liftedByLane) << " REQUIRES "
        << programConditionListText(when.requiresLane) << "\n";
  }
}

void writeProgramPrimitiveTable(std::ostringstream& out) {
  for (const ProgramPrimitiveEntry& entry : programPrimitiveTable()) {
    const std::string prefix =
        std::string(rowProgramKindName(entry.kind)) + " " + programLanePresentationName(entry.presentation);
    if (!entry.declared) {
      out << "PROGRAM_PRIMITIVES " << prefix << " UNDECLARED:" << tokenSafeReason(entry.undeclaredReason) << "\n";
      writeProgramPrimitiveLane(out, prefix, entry);
      writeProgramPrimitiveWhenLanes(out, prefix, entry);
      continue;
    }
    const std::set<TensorOp> base(entry.tensors.begin(), entry.tensors.end());
    out << "PROGRAM_PRIMITIVES " << prefix << " DECLARED BASE " << tensorOpListText(base) << " EXPR "
        << programExprListText(entry.exprOps, entry.expressionColumnsDeclared) << " MONOIDS "
        << programMonoidListText(entry.monoids, entry.expressionColumnsDeclared) << "\n";
    for (const ProgramWhen& when : entry.when) {
      const std::set<TensorOp> added(when.tensors.begin(), when.tensors.end());
      out << "PROGRAM_PRIMITIVES_WHEN " << prefix << " " << programWhenConditionText(when) << " "
          << programWhenSourceText(when) << " TENSOR " << tensorOpListText(added) << " EXPR "
          << programExprListText(when.exprOps, entry.expressionColumnsDeclared) << " MONOIDS "
          << programMonoidListText(when.monoids, entry.expressionColumnsDeclared) << "\n";
    }
    writeProgramPrimitiveLane(out, prefix, entry);
    writeProgramPrimitiveWhenLanes(out, prefix, entry);
  }
  // The slot rules: statements about a dispatch admitted as a slot of its own, whatever its kind and presentation.
  for (const ProgramWhen& rule : programSlotRules())
    out << "PROGRAM_PRIMITIVES_SLOT_RULE " << programWhenConditionText(rule) << " " << programWhenSourceText(rule)
        << " REQUIRES " << programConditionListText(rule.requiresLane) << "\n";
}

// One path's verdict (see the per-dtype record above for the meaning of observed). Order of
// precedence: a failure while computing the declaration fails closed; then an undeclared answer, which is
// MISSING when the table declined the dispatch (DISPATCH_DECLINED: no lane runs it) and this path observed
// it admitted, otherwise UNDECLARED; then a path with no observation; then the set comparison.
std::string programCheckVerdict(const ProgramPathCheck& check, ProgramCheckTotals& totals) {
  if (!check.expectedFailure.empty()) {
    ++totals.unobserved;
    return "UNOBSERVED:" + check.expectedFailure;
  }
  if (check.declinedByDispatch) {
    if (check.observed) {
      ++totals.missing;
      return "MISSING:" + tensorOpListText(check.closure);
    }
    ++totals.declined;
    return "DECLINED";
  }
  if (!check.declared) {
    ++totals.undeclared;
    return "UNDECLARED";
  }
  if (!check.observed) {
    ++totals.unobserved;
    return "UNOBSERVED:" + check.unobservedReason;
  }
  std::set<TensorOp> missing;
  std::set<TensorOp> extra;
  for (TensorOp op : check.closure)
    if (check.expected.count(op) == 0) missing.insert(op);
  for (TensorOp op : check.expected)
    if (check.closure.count(op) == 0) extra.insert(op);
  if (missing.empty() && extra.empty()) {
    ++totals.match;
    return "MATCH";
  }
  std::string verdict;
  if (!missing.empty()) {
    ++totals.missing;
    verdict += "MISSING:" + tensorOpListText(missing);
  }
  if (!extra.empty()) {
    ++totals.extra;
    if (!verdict.empty()) verdict += ";";
    verdict += "EXTRA:" + tensorOpListText(extra);
  }
  return verdict;
}

void writeProgramRowAndChecks(std::ostringstream& out, const std::string& rowName, const DtypeProgramRecord& record,
                              ProgramCheckTotals& totals) {
  out << "PROGRAM_ROW " << rowName << " " << record.label << " " << rowProgramKindName(record.kind) << " ";
  if (!record.conditionsFailure.empty())
    out << "ERROR:" << record.conditionsFailure;
  else
    out << programConditionListText(record.conditions);
  out << "\n";
  for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation) {
    for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand) {
      for (int contractExpand = 0; contractExpand < 2; ++contractExpand) {
        const ProgramPathCheck& check = record.paths[closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0)];
        out << "PROGRAM_CHECK " << rowName << " " << record.label << " " << closurePresentationName(presentation)
            << " REDUCE=" << (reduceExpand != 0 ? "expand" : "emit") << " CONTRACT=" << (contractExpand != 0 ? "expand" : "emit")
            << " " << programCheckVerdict(check, totals) << "\n";
      }
    }
  }
}

// ── EXPR check: the expression half of the program-primitive table against real admission ──────────
//   EXPR_CHECK <row> <dtype> <whole|streamed> REDUCE=<emit|expand> CONTRACT=<emit|expand> <verdict>
//   EXPR_CHECK_TOTALS MATCH <n> MISSING <n> EXTRA <n> UNDECLARED <n> UNOBSERVED <n> DECLINED <n>
// One line per PROGRAM_CHECK line (same grid). RECORDED is the set of ExprOps the real admission asked the
// recording expression table about; DERIVED is the set the same central walk asks over the graphs
// programExprSources states for the path. MISSING (recorded, not derived) means the table understates what
// admission asks; EXTRA (derived, not recorded) means it overstates. UNDECLARED: programExprSources does not state
// the kind (or the dispatch is staged); never "-", which is a declared empty set. Counting follows
// programCheckVerdict.
struct ExprCheckTotals {
  int match = 0;
  int missing = 0;
  int extra = 0;
  int undeclared = 0;
  int unobserved = 0;
  int declined = 0;
};

std::string exprOpSetText(const std::set<ExprOp>& ops) {
  std::string text;
  for (int i = 0; i < kExprOpCount; ++i) {
    const ExprOp op = static_cast<ExprOp>(i);
    if (ops.count(op) == 0) continue;
    if (!text.empty()) text += ",";
    text += exprOpName(op);
  }
  return text.empty() ? std::string("-") : text;
}

std::string exprCheckVerdict(const ExprPathCheck& check, ExprCheckTotals& totals) {
  if (!check.failure.empty()) {
    ++totals.unobserved;
    return "UNOBSERVED:" + check.failure;
  }
  if (check.declinedByDispatch) {
    // The table's decline claim is contradicted only by a run that ADMITTED the dispatch (a run that stopped at its own
    // decline confirms it).
    if (check.observed && check.recordedDecline.empty()) {
      ++totals.missing;
      return "MISSING:" + exprOpSetText(check.recorded);
    }
    ++totals.declined;
    return "DECLINED";
  }
  if (!check.declared) {
    ++totals.undeclared;
    return "UNDECLARED";
  }
  if (!check.observed) {
    ++totals.unobserved;
    return "UNOBSERVED:" + check.unobservedReason;
  }
  if (!check.deriveFailure.empty()) {
    ++totals.unobserved;
    return "UNOBSERVED:" + check.deriveFailure;
  }
  // H3: both walks stop at their first decline, so the two sets are comparable only when both stopped or both completed.
  const bool recordedStopped = !check.recordedDecline.empty();
  const bool derivedStopped = !check.derivedDeclinedAt.empty();
  if (recordedStopped != derivedStopped) {
    ++totals.unobserved;
    return recordedStopped ? "UNOBSERVED:expr-baseline-declined:" + check.recordedDecline
                           : "UNOBSERVED:derive-declined:" + check.derivedDeclinedAt + ":" + check.derivedDeclineReason;
  }
  std::set<ExprOp> missing;
  std::set<ExprOp> extra;
  for (ExprOp op : check.recorded)
    if (check.derived.count(op) == 0) missing.insert(op);
  for (ExprOp op : check.derived)
    if (check.recorded.count(op) == 0) extra.insert(op);
  if (missing.empty() && extra.empty()) {
    ++totals.match;
    return "MATCH";
  }
  std::string verdict;
  if (!missing.empty()) {
    ++totals.missing;
    verdict += "MISSING:" + exprOpSetText(missing);
  }
  if (!extra.empty()) {
    ++totals.extra;
    if (!verdict.empty()) verdict += ";";
    verdict += "EXTRA:" + exprOpSetText(extra);
  }
  return verdict;
}

void writeExprChecks(std::ostringstream& out, const std::string& rowName, const DtypeProgramRecord& record,
                     ExprCheckTotals& totals) {
  for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation) {
    for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand) {
      for (int contractExpand = 0; contractExpand < 2; ++contractExpand) {
        const ExprPathCheck& check =
            record.exprPaths[closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0)];
        out << "EXPR_CHECK " << rowName << " " << record.label << " " << closurePresentationName(presentation)
            << " REDUCE=" << (reduceExpand != 0 ? "expand" : "emit")
            << " CONTRACT=" << (contractExpand != 0 ? "expand" : "emit") << " "
            << exprCheckVerdict(check, totals) << "\n";
      }
    }
  }
}

// ── Row facts (libnd4j/KERNELSPEC_ROW_FACTS.<artifact>.txt, ROWFACTS_FORMAT 2) ───────────────────────
// What a row needs, stated per dtype group from the table alone, for a reader that joins it with lane and
// delegation declarations without loading an artifact. A row's dtypes that share the same kind, the same
// conditions and the same answers print as one group.
//
// FORMAT 2 (FORMAT 1 differs in exactly these points, all of them also listed in FORMAT.md of the
// change): ROWEXPR is no longer one 4-field line per ROWFACT group carrying a row-wide list; it is a 6-field line per
// (presentation, lane set) in its own dtype partition, like ROWMONOID, so a dtype whose program differs states its own
// list and no line mixes two lists. ROWEXPR_TEMPLATE is new, the same shape. Both are DERIVED from the program the
// dispatch builds (recordExprColumns), not read from the row's KernelSpec fields. ROWEXPR_UNDECLARED states why a dtype's
// expression columns are UNDECLARED. ROWUNDERIVED replaces every other line of a row whose central program is
// UNDERIVED (a row with no program, or one admission declines on every lane with every token emitted).
//
// A row with a central program prints:
//   ROWSTATIC <row> BODY=<yes|no> BODY_INPUTS=<n|-> OUTPUTS=<n>     (one per row that has a dtype record, not
//       per dtype group: the row's hasBody, its count of distinct INPUT indices and its op's declared output count,
//       the two numbers the ACL derived-helper filter decides on; rowStaticLineText)
//   ROWFACT <row> <dtypes> <kind> <conditions|->
//   ROWREGION <row> <dtypes> <semantic|NONE:<reason>>
//   ROWREGION_PART <row> <dtypes> <partIndex> <semantic|NONE:<reason>>   (a staged dispatch only: one per
//       part, 0-based, in d.matmulParts order; the mapped route resolves each part through its own mapping)
//   ROWTOKENS <row> <dtypes> <WHOLE|POSITION> <laneSet|-> <tokens|-|UNDECLARED:KIND|UNDECLARED:STAGED_PART|
//       DECLINED:DISPATCH|DECLINED:PRESENTATION|DECLINED:LANE_PREREQUISITE>
// and, after the row's last ROWTYPES / ROWTYPES_PART line, its own dtype partition by the REDUCE legality pairs
// admission asks (programFolds):
//   ROWMONOID <row> <dtypes> <WHOLE|POSITION> <laneSet|-> <MONOID@ACCUMULATOR,...|-|UNDECLARED|DECLINED:DISPATCH>
// <laneSet> ranges over the subsets of programFoldLaneConditionsNamed; `-` as the answer: the dispatch asks no
// monoid legality. UNDECLARED has one source: programFolds `*declared` false (a fused attention row on a lane that
// states neither fold order, ProgramPrimitives.h).
// and, in the same place, the expression half, each in its own dtype partition (the dtypes that answer alike on every
// (presentation, laneSet)), <laneSet> ranging over the subsets of programExprLaneConditionsNamed:
//   ROWEXPR          <row> <dtypes> <WHOLE|POSITION> <laneSet|-> <ExprOp,...|-|UNDECLARED>
//   ROWEXPR_TEMPLATE <row> <dtypes> <WHOLE|POSITION> <laneSet|-> <ExprOp,...|-|UNDECLARED>
//   ROWEXPR_UNDECLARED <row> <dtypes> <reason>
// ROWEXPR holds the ExprOps of the graphs the row's own program supplies; ROWEXPR_TEMPLATE the ExprOps of the graphs a
// central template builds from structure and that ROWEXPR does not already hold under the same lane set; the two
// together are the ops admission asks the lane's expression table. `-` states that no graph of that kind is asked.
// UNDECLARED on both lines, together with one ROWEXPR_UNDECLARED line naming the dtypes and the reason
// (dispatch-declined, expr-sources-undeclared:<KIND>, expr-sources-threw:<what>), states that the derivation could
// not be done for those dtypes; the facts are then unknown, not empty. A row whose program is UNDERIVED prints
//   ROWUNDERIVED <row> <reason>
// and no other line: no ROWSTATIC, ROWFACT, ROWREGION, ROWTOKENS, ROWEXPR, ROWMONOID or ROWTYPES line. <reason> is the
// PRIMITIVE_CLOSURE ROW line's UNDERIVED reason (no-program[:..], sample-invalid:.., no-admitted-dtype,
// missing-referenced-row:.., or admission-declined-with-every-token-emitted:.. when no (presentation, REDUCE,
// CONTRACT) path admits the row even with every TensorOp emitted, e.g. lrn's empty epilogue or linear_copy's byte
// copy); a reader must not take such a row as having a program.
// <dtypes> is a comma list of PROGRAM_ROW dtype labels. ROWREGION is the dispatch's own central region key
// (dispatchProgramMetadata), the key a delegation mapping's ProgramApiMapping::semantic must equal; NONE
// carries the projection's reason. <laneSet> is the '&'-joined list of LANE conditions
// held, one line per subset of those that can change the group's answer (programLaneConditionsNamed); a
// reader with lane facts F reads the line whose laneSet is F restricted to the LANE conditions the GROUP's
// lines name for that presentation. The answers
// hold the laneSet as a constant statement (it applies to a staged dispatch's parts alike); a condition a
// real lane decides per call (CONTRACT_EXPANDED_FOR_CALL) is the reader's named condition where it cannot
// decide it. A dtype whose facts could not be computed prints
//   ROWFACT_ERROR <row> <dtype> <reason>
// and belongs to no group; the consistency test fails on it.
//
// The facts are lane-independent but not build-independent: a dispatch's own program can follow the build's
// native math (the staged attention programs) and its native fold order. The report therefore names the
// build it was rendered in,
//   ROWFACTS_ARTIFACT <cuda|tpu|hexagon|vulkan|levelzero|cpu>
// followed by the lane vocabulary, one line per LANE-sourced condition in enum order,
//   ROWFACTS_LANE <condition> <TYPE|PER_CALL> <group|->
// (programLaneConditionScopeName, programLaneConditionGroupName), and the checked-in file is one per artifact. The name is the build's chip, decided by the same exclusive
// chain of compile definitions the build sets (libnd4j/CMakeLists.txt:456-488, cmake/CudaConfiguration.cmake
// :1508). Two builds of one chip that differ in a helper flag or a target architecture share a name.
const char* rowFactsArtifactName() {
#if defined(SD_CUDA)
  return "cuda";
#elif defined(SD_TPU)
  return "tpu";
#elif defined(SD_HEXAGON)
  return "hexagon";
#elif defined(SD_VULKAN)
  return "vulkan";
#elif defined(SD_LEVEL_ZERO)
  return "levelzero";
#else
  return "cpu";
#endif
}

std::string rowFactLaneSetText(const std::vector<ProgramCondition>& laneSet) {
  std::string text;
  for (ProgramCondition condition : laneSet) {
    if (!text.empty()) text += "&";
    text += programConditionName(condition);
  }
  return text.empty() ? std::string("-") : text;
}

// ROWSTATIC is printed first, once for the row, from facts of the row that do not depend on a dtype, a slot or a lane,
// so no group repeats them. It states exactly what the ACL derived-helper filter decides on
// (armDerivedEagerHelpers.cpp rowExcludedFromAclDerivedEager, AclEagerHelper::isUsable and registerDerivedAclHelpers'
// canonical-row check):
//   BODY         = `row.hasBody` (a bodyless row is left to the central admission, never excluded by the filter).
//   BODY_INPUTS  = the number of DISTINCT `node.index` over the INPUT nodes of `row.body.nodes()` (the top level, as the
//                  filter walks; a BOUNDED_LOOP's nested body is not walked), so BODY_INPUTS == 1 is exactly the
//                  filter's "single tensor" test (every INPUT node reads the same index, at least one exists) and 0
//                  is a body that reads no tensor. `-` iff BODY=no.
//   OUTPUTS      = the registered op descriptor's getNumberOfOutputs(), resolved the way the filter resolves it:
//                  kernelspec::eagerOpIdentity(row.descriptorHash) -> identity.op->getOpDescriptor(); the consumer
//                  declines every row whose count is not 1. Not the row's `outputs.size()`: that is the body's
//                  output count, not the op's. A canonical row whose op does not resolve (no hash, no registered op,
//                  no descriptor) prints 0: the consumer excludes that row exactly as it excludes a count != 1
//                  (registerDerivedAclHelpers: op == nullptr || descriptor == nullptr || count != 1). A LEGACY row
//                  (an (family, opNum) tuple, no registered op) prints 1: the legacy helper never reads a count
//                  because every hooked legacy family is structurally single-output (AclEagerLegacyHelper::isUsable).
//                  A NATIVE_FUSED row has no registered op and is never enumerated by the consumer: 0, the
//                  unresolved-op rendering.
// `-` as BODY_INPUTS: the row declares no body (a reduction, norm, matmul ... row states its program through its own
// expansion field).
// BODY_INPUTS: distinct INPUT indices of the body's top level, -1 without a body.
int rowBodyInputCount(const KernelSpec& row) {
  if (!row.hasBody) return -1;
  std::set<int32_t> tensorInputs;
  for (const ExprNode& node : row.body.nodes())
    if (node.op == ExprOp::INPUT) tensorInputs.insert(node.index);
  return static_cast<int>(tensorInputs.size());
}

// OUTPUTS, resolved as the comment above states.
int rowDeclaredOutputCount(const KernelSpec& row) {
  int outputs = 0;
  if (row.identity == KernelIdentityKind::LEGACY) {
    outputs = 1;
  } else if (row.identity == KernelIdentityKind::CANONICAL && row.descriptorHash != 0) {
    const EagerIdentity identity = eagerOpIdentity(row.descriptorHash);
    if (identity.op != nullptr && identity.op->getOpDescriptor() != nullptr) {
      // A descriptor that declares a variable output count (negative) prints 0: the consumer declines it as it
      // declines every count != 1, and the line states a non-negative number.
      const int declared = identity.op->getOpDescriptor()->getNumberOfOutputs();
      outputs = declared < 0 ? 0 : declared;
    }
  }
  return outputs;
}

std::string rowStaticLineText(const KernelSpec& row) {
  std::ostringstream line;
  line << "ROWSTATIC " << row.name << " BODY=" << (row.hasBody ? "yes" : "no") << " BODY_INPUTS=";
  if (row.hasBody)
    line << rowBodyInputCount(row);
  else
    line << "-";
  line << " OUTPUTS=" << rowDeclaredOutputCount(row);
  return line.str();
}

// `underivedReason`: the row's PRIMITIVE_CLOSURE ROW UNDERIVED reason, empty for a row with a central program. An
// UNDERIVED row prints ROWUNDERIVED and nothing else (see the format comment above): it is rendered exactly like a row
// with no program at all, which prints no ROWSTATIC / ROWFACT / ROWREGION / ROWTOKENS / ROWEXPR / ROWMONOID / ROWTYPES
// line, plus the one line that says why.
void writeRowFacts(std::ostringstream& out, const KernelSpec& row, const std::string& underivedReason,
                   const std::vector<DtypeProgramRecord>& records) {
  const std::string& rowName = row.name;
  if (!underivedReason.empty()) {
    out << "ROWUNDERIVED " << rowName << " " << underivedReason << "\n";
    return;
  }
  // A row with no dtype record has no group to state a static fact about.
  if (!records.empty()) out << rowStaticLineText(row) << "\n";
  // One group per distinct body, in the order of each group's first dtype. A body line is "<tag> <rest>";
  // the row name and the group's dtype list are inserted after the tag when printed.
  struct Group {
    std::vector<std::pair<std::string, std::string>> body;
    std::string dtypes;
  };
  std::vector<Group> groups;
  // ROWTYPES / ROWTYPES_PART: the row's dtypes partitioned by the dispatch's (compute, storage) pair, and by
  // each staged part's pair. `key` is "<compute> <storage>" (or "<partIndex> <compute> <storage>"); classes in
  // the order of their first dtype.
  struct TypeClass {
    std::string key;
    std::string dtypes;
  };
  std::vector<TypeClass> typeClasses;
  std::vector<std::vector<TypeClass>> partTypeClasses;
  // ROWMONOID: the row's own dtype partition by identical monoid answers on every (presentation, laneSet). `key` is
  // the joined "<WHOLE|POSITION> <laneSet> <answer>" lines of the record, classes in the order of their first dtype.
  std::vector<std::pair<std::vector<std::string>, std::string>> monoidClasses;
  // ROWEXPR and ROWEXPR_TEMPLATE: each its own dtype partition, by identical lines on every (presentation, laneSet), so
  // no line mixes two dtypes whose derived lists differ. ROWEXPR_UNDECLARED: the dtypes whose derivation could not be
  // done, by reason. Classes in the order of their first dtype.
  std::vector<std::pair<std::vector<std::string>, std::string>> exprClasses;
  std::vector<std::pair<std::vector<std::string>, std::string>> templateClasses;
  std::vector<TypeClass> undeclaredExprClasses;
  const auto addToLineClass = [](std::vector<std::pair<std::vector<std::string>, std::string>>& classes,
                                 const std::vector<std::string>& lines, const std::string& label) {
    for (auto& lineClass : classes) {
      if (lineClass.first == lines) {
        lineClass.second += "," + label;
        return;
      }
    }
    classes.emplace_back(lines, label);
  };
  const auto addToClass = [](std::vector<TypeClass>& classes, const std::string& key, const std::string& label) {
    for (TypeClass& typeClass : classes) {
      if (typeClass.key == key) {
        typeClass.dtypes += "," + label;
        return;
      }
    }
    classes.push_back(TypeClass{key, label});
  };
  for (const DtypeProgramRecord& record : records) {
    if (!record.conditionsFailure.empty() || !record.factsFailure.empty()) {
      out << "ROWFACT_ERROR " << rowName << " " << record.label << " "
          << (!record.conditionsFailure.empty() ? "conditions-threw:" + record.conditionsFailure
                                                 : "facts-threw:" + record.factsFailure)
          << "\n";
      continue;
    }
    std::vector<std::pair<std::string, std::string>> body;
    body.emplace_back("ROWFACT",
                      std::string(rowProgramKindName(record.kind)) + " " + programConditionListText(record.conditions));
    body.emplace_back("ROWREGION", record.region);
    for (size_t part = 0; part < record.partRegions.size(); ++part)
      body.emplace_back("ROWREGION_PART", std::to_string(part) + " " + record.partRegions[part]);
    addToClass(typeClasses, record.compute + " " + record.storage, record.label);
    if (partTypeClasses.size() < record.partTypes.size()) partTypeClasses.resize(record.partTypes.size());
    for (size_t part = 0; part < record.partTypes.size(); ++part)
      addToClass(partTypeClasses[part],
                 std::to_string(part) + " " + record.partTypes[part].first + " " + record.partTypes[part].second,
                 record.label);
    for (int p = 0; p < kProgramLanePresentationCount; ++p)
      for (const DtypeProgramRecord::FactAnswer& fact : record.facts[p])
        body.emplace_back(
            "ROWTOKENS",
            std::string(programLanePresentationName(static_cast<ProgramLanePresentation>(p))) + " " +
                rowFactLaneSetText(fact.laneSet) + " " +
                (fact.answer.state == ProgramAnswerState::DECLARED
                     ? tensorOpListText(std::set<TensorOp>(fact.answer.tokens.begin(), fact.answer.tokens.end()))
                     : std::string(programAnswerStateName(fact.answer.state))));
    std::vector<std::string> monoidBody;
    for (int p = 0; p < kProgramLanePresentationCount; ++p)
      for (const DtypeProgramRecord::MonoidAnswer& fact : record.monoids[p])
        monoidBody.push_back(std::string(programLanePresentationName(static_cast<ProgramLanePresentation>(p))) + " " +
                             rowFactLaneSetText(fact.laneSet) + " " + fact.text);
    bool monoidClassFound = false;
    for (auto& monoidClass : monoidClasses) {
      if (monoidClass.first == monoidBody) {
        monoidClass.second += "," + record.label;
        monoidClassFound = true;
        break;
      }
    }
    if (!monoidClassFound) monoidClasses.emplace_back(monoidBody, record.label);
    // The expression columns: derived lists where the derivation succeeded, UNDECLARED answers (one line per
    // presentation, the empty lane set: nothing is known, so no lane set can be enumerated) where it could not be done.
    std::vector<std::string> exprBody;
    std::vector<std::string> templateBody;
    for (int p = 0; p < kProgramLanePresentationCount; ++p) {
      const std::string presentation = programLanePresentationName(static_cast<ProgramLanePresentation>(p));
      if (!record.expressionColumnsDeclared) {
        exprBody.push_back(presentation + " - UNDECLARED");
        templateBody.push_back(presentation + " - UNDECLARED");
        continue;
      }
      for (const DtypeProgramRecord::ExprColumnAnswer& column : record.exprColumns[p]) {
        const std::string prefix = presentation + " " + rowFactLaneSetText(column.laneSet) + " ";
        exprBody.push_back(prefix + exprOpSetText(column.own));
        templateBody.push_back(prefix + exprOpSetText(column.templated));
      }
    }
    addToLineClass(exprClasses, exprBody, record.label);
    addToLineClass(templateClasses, templateBody, record.label);
    if (!record.expressionColumnsDeclared)
      addToClass(undeclaredExprClasses,
                 record.expressionColumnsReason.empty() ? std::string("unspecified") : record.expressionColumnsReason,
                 record.label);
    Group* found = nullptr;
    for (Group& group : groups)
      if (group.body == body) found = &group;
    if (found == nullptr) {
      groups.push_back(Group{body, record.label});
    } else {
      found->dtypes += "," + record.label;
    }
  }
  for (const Group& group : groups)
    for (const auto& line : group.body)
      out << line.first << " " << rowName << " " << group.dtypes << " " << line.second << "\n";
  for (const TypeClass& typeClass : typeClasses)
    out << "ROWTYPES " << rowName << " " << typeClass.key << " " << typeClass.dtypes << "\n";
  for (const std::vector<TypeClass>& classes : partTypeClasses)
    for (const TypeClass& typeClass : classes)
      out << "ROWTYPES_PART " << rowName << " " << typeClass.key << " " << typeClass.dtypes << "\n";
  for (const auto& monoidClass : monoidClasses)
    for (const std::string& line : monoidClass.first)
      out << "ROWMONOID " << rowName << " " << monoidClass.second << " " << line << "\n";
  for (const auto& exprClass : exprClasses)
    for (const std::string& line : exprClass.first)
      out << "ROWEXPR " << rowName << " " << exprClass.second << " " << line << "\n";
  for (const auto& templateClass : templateClasses)
    for (const std::string& line : templateClass.first)
      out << "ROWEXPR_TEMPLATE " << rowName << " " << templateClass.second << " " << line << "\n";
  for (const TypeClass& undeclared : undeclaredExprClasses)
    out << "ROWEXPR_UNDECLARED " << rowName << " " << undeclared.dtypes << " " << undeclared.key << "\n";
}

// Tier 4's per-primitive witness pick, for both ExprOp and TensorOp, built in
// ONE pass over every registered row (never a separate pass per primitive,
// which would multiply this file's own admission-probing cost by
// kExprOpCount+kTensorOpCount for no benefit): for each row, in registration
// order, both closures above are computed once, and every primitive that
// closure contains gets this row recorded as a candidate witness if it is
// smaller (rowProgramSize, then name order) than the current one. Computed
// once per process (function-local static) and read by
// smallestExprWitnessRow/smallestTensorWitnessRow below.
struct PrimitiveWitnessIndex {
  std::vector<const KernelSpec*> expr;    // indexed by ExprOp ordinal
  std::vector<const KernelSpec*> tensor;  // indexed by TensorOp ordinal
};

template <typename Op>
void recordPrimitiveWitness(std::vector<const KernelSpec*>& best, std::vector<int64_t>& bestSize, Op op,
                            const KernelSpec* row, int64_t size) {
  const size_t idx = static_cast<size_t>(op);
  if (best[idx] == nullptr || size < bestSize[idx] || (size == bestSize[idx] && row->name < best[idx]->name)) {
    best[idx] = row;
    bestSize[idx] = size;
  }
}

// Every ExprOp a composition of `op` reaches, transitively: the probe that ExprLaneTable::laneReachOf
// runs (a fresh ExprGraph fed by the composition at each probe width). `op` itself is not inserted
// unless its own composition reaches it.
void collectCompositionReach(ExprOp op, std::set<ExprOp>& reached) {
  const ExprComposition fn = exprComposition(op);
  if (fn == nullptr) return;
  for (const int width : {8, 16, 32, 64}) {
    ExprGraph probe;
    fn(probe, probe.input(0), probe.input(1), width);
    for (const auto& node : probe.nodes())
      if (reached.insert(node.op).second) collectCompositionReach(node.op, reached);
  }
}

const PrimitiveWitnessIndex& primitiveWitnessIndex() {
  static const PrimitiveWitnessIndex index = [] {
    PrimitiveWitnessIndex result;
    result.expr.assign(static_cast<size_t>(kExprOpCount), nullptr);
    result.tensor.assign(static_cast<size_t>(kTensorOpCount), nullptr);
    std::vector<int64_t> exprBestSize(static_cast<size_t>(kExprOpCount), 0);
    std::vector<int64_t> tensorBestSize(static_cast<size_t>(kTensorOpCount), 0);
    // Each row's own ExprOp closure, kept so the composition-reach pass below does not recompute it.
    struct ExprRowClosure {
      const KernelSpec* row;
      int64_t size;
      std::vector<ExprOp> expr;
    };
    std::vector<ExprRowClosure> exprRows;
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      if (row == nullptr) continue;
      const int64_t size = rowProgramSize(*row);
      std::set<std::string> visiting;
      const RowClosure exprClosure = computeRowClosure(*row, visiting);
      for (ExprOp op : exprClosure.expr) recordPrimitiveWitness(result.expr, exprBestSize, op, row, size);
      exprRows.push_back({row, size, std::vector<ExprOp>(exprClosure.expr.begin(), exprClosure.expr.end())});
      const RowTensorClosure tensorClosure = rowTensorWitnessClosure(*row);
      std::set<TensorOp> tensorOps = tensorClosure.emitted;
      tensorOps.insert(tensorClosure.expanded.begin(), tensorClosure.expanded.end());
      for (TensorOp op : tensorOps) recordPrimitiveWitness(result.tensor, tensorBestSize, op, row, size);
    }
    // A primitive no row authors (ExprOp::SQRT_SEED, built only by exprComposition(SQRT)) is witnessed by
    // the smallest row whose program holds an op whose shared composition reaches it -- the program a
    // composing lane actually runs; a primitive some row authors keeps that witness.
    std::vector<const KernelSpec*> composed(static_cast<size_t>(kExprOpCount), nullptr);
    std::vector<int64_t> composedSize(static_cast<size_t>(kExprOpCount), 0);
    std::vector<std::set<ExprOp>> reachOf(static_cast<size_t>(kExprOpCount));
    for (const ExprRowClosure& entry : exprRows) {
      for (ExprOp op : entry.expr) {
        std::set<ExprOp>& reach = reachOf[static_cast<size_t>(op)];
        if (reach.empty()) collectCompositionReach(op, reach);
        for (ExprOp reached : reach)
          if (result.expr[static_cast<size_t>(reached)] == nullptr)
            recordPrimitiveWitness(composed, composedSize, reached, entry.row, entry.size);
      }
    }
    for (size_t i = 0; i < composed.size(); ++i)
      if (result.expr[i] == nullptr) result.expr[i] = composed[i];
    return result;
  }();
  return index;
}

// The smallest registered row (rowProgramSize, then name order) whose own
// COMPLETE ExprOp program (computeRowClosure's transitive closure -- every
// ExprGraph field, through composite/compositeAlternatives ROW references,
// independent of hasBody) contains `target` -- or nullptr when no registered
// row's closure does. A primitive no row authors falls back to the smallest row
// whose program holds an op whose composition reaches it (primitiveWitnessIndex).
const KernelSpec* smallestExprWitnessRow(ExprOp target) {
  return primitiveWitnessIndex().expr[static_cast<size_t>(target)];
}

// The smallest registered row (rowProgramSize, then name order) whose
// admission-probed TensorOp closure (rowTensorWitnessClosure above --
// EMITted or EXPANDed) contains `target` -- or nullptr when no registered
// row's real dispatch reaches it. Replaces the old KernelCategory heuristic
// (pickTensorRowFor, kept only for Tier 3's PRIMITIVE_ROW line) with the same
// generic admission probe Tier 6 already derives TENSOR/TENSOR_EXPANDED from,
// never a second hand-written per-category table.
const KernelSpec* smallestTensorWitnessRow(TensorOp target) {
  return primitiveWitnessIndex().tensor[static_cast<size_t>(target)];
}

// The device the TensorOp closure's own sample/dispatch construction (describeRowSample/dispatchSlot in
// probeRowClosurePaths) runs against: host-only, no GPU, exactly the "reference" profile this file's own Tier 2
// (formatPrimitiveConformanceReport) already uses for the identical reason -- storage8 is claimed explicitly because
// naming the engine defeats DeviceProfile::unrestricted(), and the reference lanes hold any storage width.
DeviceProfile closureProbeDevice() {
  DeviceProfile device;
  device.engine = "reference";
  device.hostMemory = true;
  device.ordinal = -1;
  device.storage8 = true;
  return device;
}

// One row's central program, derived once: what formatPrimitiveDeclarationReport prints as the row's PRIMITIVE_CLOSURE
// and row-fact lines and what summarizeRowProgram summarizes, so the report and the row registry never derive a row
// differently.
struct RowProgramDerivation {
  RowClosure closure;
  RowPathClosure paths;
  std::vector<DtypeProgramRecord> perDtype;
  // Non-empty when the row has no central program (PRIMITIVE_CLOSURE ROW's UNDERIVED reason).
  std::string underivedReason;
  // EXPR and its EXPR_UNDERIVED trailer (see below).
  std::set<ExprOp> derivedExpr;
  std::string exprUnderived;
  // EXPR_CHECK_FIELD_UNASKED's ops (see below); empty when nothing is to be stated.
  std::set<ExprOp> fieldUnasked;
};

RowProgramDerivation deriveRowProgram(const KernelSpec& row, const DeviceProfile& device) {
  RowProgramDerivation d;
  std::set<std::string> visiting;
  d.closure = computeRowClosure(row, visiting);
  // A TensorOp requirement is imperative, category/expansion-keyed admission logic in
  // KernelTemplates.h (requireTokens call sites), reached only through a lane's own
  // admission walk of the row's real program -- so it is derived by probing that SAME
  // walk (probeRowClosurePaths), never by a hand-written per-category table. Every
  // category is probed, per-element ones included (their MAP admission reaches
  // WIDEN/NARROW/READ/BROADCAST/CHUNK too): "no-program" is only ever the dispatcher's
  // own answer (dispatchSlot(sample).hasProgram() false), never the category's.
  if (!d.closure.missingRows.empty()) {
    d.underivedReason = "missing-referenced-row:" + tokenSafeReason(d.closure.missingRows.front());
  } else {
    d.paths = probeRowClosurePaths(row, device, &d.perDtype);
    if (!d.paths.probed) {
      d.underivedReason = d.paths.preProbeReason;
    } else if (!d.paths.anyDerived()) {
      d.underivedReason = "admission-declined-with-every-token-emitted:" +
                          tokenSafeReason(d.paths.paths[closurePathIndex(0, false, false)].underivedReason());
    }
  }

  // EXPR (ROWFACTS_FORMAT 2): DERIVED from the program each admitted dtype's dispatch builds -- the union over the
  // row's dtypes of every ExprOp any graph of programExprSources holds, own and template-built alike, under every
  // lane set on both presentations (DtypeProgramRecord::derivedExprOps). It is not the field walk any more: a
  // program a contract builds (a loss element program, a norm program, a reduction's step and merge) is in it.
  //   - an UNDERIVED row states no program: `-`, and the UNDERIVED trailer says why;
  //   - a dtype whose dispatch the table declines on every lane contributes nothing (no lane runs it);
  //   - when no dtype could be derived, or one failed for a reason other than that decline (its kind's sources
  //     are not declared, or the derivation threw), EXPR is the union of what was derived and the trailer
  //     `EXPR_UNDERIVED:<reason>` says the list is not known to be complete (`-` with no derived dtype). A reader
  //     must not take such a list as the row's whole ask.
  // The field walk (collectRowOwnExprOps) stays as a cross-check, stated and never thrown: the ops of the row's own
  // fields (but the reduction init graphs, a start number never asked) that no graph of programExprSources holds,
  // wherever the derivation is complete (the kinds that ask no expression graph, CAST / FILL / SCALAR_FILL, are
  // exempt). Such an op is either one admission asks and the table omits (the row's EXPR_CHECK lines then record it
  // MISSING) or one admission never asks as an expression: the dispatch rewrote the body away from it in every
  // dtype (shifted-input, integral promotion), or it is the root of a fold step admission asks as the REDUCE token's
  // monoid. The recorded run is the arbiter, so the line names the ops and the EXPR_CHECK consumer
  // (KernelPrimitiveConformanceTest#programExpressionSourcesAgreeWithAdmission) fails when one of them is recorded
  // MISSING for the row, or when the row has no observed EXPR_CHECK path to decide it:
  //   EXPR_CHECK_FIELD_UNASKED <row> <ExprOp,...>
  if (d.underivedReason.empty()) {
    bool derivedAny = false;
    bool checkable = false;
    std::string incomplete;
    for (const DtypeProgramRecord& record : d.perDtype) {
      if (!record.conditionsFailure.empty()) {
        if (incomplete.empty()) incomplete = "conditions-threw:" + record.label;
        continue;
      }
      if (!record.expressionColumnsDeclared) {
        if (record.expressionColumnsReason != "dispatch-declined" && incomplete.empty())
          incomplete = record.expressionColumnsReason.empty() ? std::string("unspecified")
                                                              : record.expressionColumnsReason;
        continue;
      }
      derivedAny = true;
      d.derivedExpr.insert(record.derivedExprOps.begin(), record.derivedExprOps.end());
      if (record.kind != RowProgramKind::CAST && record.kind != RowProgramKind::FILL &&
          record.kind != RowProgramKind::SCALAR_FILL)
        checkable = true;
    }
    if (!incomplete.empty())
      d.exprUnderived = incomplete;
    else if (!derivedAny)
      d.exprUnderived = "dispatch-declined";
    if (derivedAny && checkable && incomplete.empty()) {
      std::set<ExprOp> fieldOps;
      collectRowOwnExprOps(row, fieldOps, false);
      for (ExprOp op : fieldOps)
        if (d.derivedExpr.count(op) == 0) d.fieldUnasked.insert(op);
    }
  }
  return d;
}

// `text` split on ',' with the report's empty spelling `-` read as no item.
std::vector<std::string> commaItems(const std::string& text) {
  std::vector<std::string> items;
  if (text == "-") return items;
  std::string item;
  for (char c : text) {
    if (c == ',') {
      if (!item.empty()) items.push_back(item);
      item.clear();
    } else {
      item += c;
    }
  }
  if (!item.empty()) items.push_back(item);
  return items;
}

// Appends `label` to the dtype list of `key` in `groups`, a new group in first-seen order.
void addDtypeGroup(std::vector<std::pair<std::string, std::string>>& groups, const std::string& key,
                   const std::string& label) {
  for (auto& group : groups) {
    if (group.first == key) {
      group.second += "," + label;
      return;
    }
  }
  groups.emplace_back(key, label);
}

// The row a composition probe's dispatchRowGraph describes under: one per probe name for the process, named
// `conformanceProbe|<name>` (ADR-0194 section 6d, R-1). Its restatements' intern keys name it (spellKey), so it must
// outlive them; a stack-local row left probes at one stack address sharing one key.
const KernelSpec& conformanceProbeRow(const std::string& probeName) {
  static std::mutex mutex;
  static std::map<std::string, KernelSpec>* const rows = new std::map<std::string, KernelSpec>();
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = rows->find(probeName);
  if (found != rows->end()) return found->second;
  KernelSpec spec;
  spec.name = probeName;
  const auto inserted = rows->emplace(probeName, std::move(spec)).first;
  try {
    registerProgramIdentity(&inserted->second, "conformanceProbe|" + probeName);
  } catch (...) {
    rows->erase(inserted);
    throw;
  }
  return inserted->second;
}

}  // namespace

const char* kernelSpecArtifactName() { return rowFactsArtifactName(); }

const std::vector<RowGraphCompositionProbe>& rowGraphCompositionProbes() {
  static const std::vector<RowGraphCompositionProbe> probes = [] {
    const auto shapesOf = [](const std::vector<std::vector<LongType>>& shapes) {
      std::vector<std::vector<int64_t>> out;
      out.reserve(shapes.size());
      for (const auto& shape : shapes) out.emplace_back(shape.begin(), shape.end());
      return out;
    };
    std::vector<RowGraphCompositionProbe> all;
    for (const CompositionProbe& source : kCompositionProbes) {
      RowGraphCompositionProbe probe;
      probe.probeName = source.probeName;
      probe.graph = source.graph;
      probe.inputShapes = shapesOf(source.inputShapes);
      probe.fixedDtypeInputs = source.fixedDtypeInputs;
      probe.fixedDtypeRange = source.fixedDtypeRange;
      probe.outputShapes = shapesOf(source.outputShapes);
      probe.outputTypes = source.fixedDtypeOutputs;
      probe.inputValues = source.inputValues;
      probe.iArgs.assign(source.graph->sampleIArgs.begin(), source.graph->sampleIArgs.end());
      all.push_back(std::move(probe));
    }
    return all;
  }();
  return probes;
}

RowProgramSummary summarizeRowProgram(const KernelSpec& row) {
  registerBuiltinKernelSpecs();
  RowProgramSummary summary;
  summary.hasBody = row.hasBody;
  summary.bodyInputs = rowBodyInputCount(row);
  summary.outputs = rowDeclaredOutputCount(row);

  const RowProgramDerivation d = deriveRowProgram(row, closureProbeDevice());
  summary.referencedRows = d.closure.directRows;
  if (!d.underivedReason.empty()) {
    summary.underivedReason = d.underivedReason;
    return summary;
  }
  for (const DtypeProgramRecord& record : d.perDtype) {
    addDtypeGroup(summary.kinds, rowProgramKindName(record.kind), record.label);
    if (!record.region.empty()) addDtypeGroup(summary.regions, record.region, record.label);
  }
  summary.exprOps = commaItems(exprOpSetText(d.derivedExpr));
  summary.exprIncomplete = d.exprUnderived;
  const ClosurePathResult& wholeEmit = d.paths.paths[closurePathIndex(0, false, false)];
  const ClosurePathResult& wholeExpand = d.paths.paths[closurePathIndex(0, true, true)];
  if (wholeEmit.usable()) summary.tensorOps = commaItems(tensorOpListText(wholeEmit.closure));
  if (wholeExpand.usable()) summary.tensorOpsExpanded = commaItems(tensorOpListText(wholeExpand.closure));
  return summary;
}

// ConversionEdgeValues.h: Tier 2c's own edge sets, for the per-lane conversion cells.
std::vector<int64_t> conversionCellIntegerEdges(DataType from) { return integerEdgeCandidates(from); }
std::vector<double> conversionCellFloatEdges(DataType from, DataType to) { return conversionFloatEdgeValues(from, to); }

const KernelSpec* isolatingPrimitiveRow(ExprOp op) {
  registerBuiltinKernelSpecs();
  return smallestIsolatingExprRow(op).row;
}

namespace {

// The declaration report's text into `cached`, under the active ReportBuildScope.
void buildPrimitiveDeclarationReport(std::string& cached) {
  {
    std::ostringstream out;
    std::map<std::string, int> totals;
    ReportSectionClock clock(out, "declaration");

    for (const RegisteredLaneTables& lane : registeredLaneTables()) {
      if (lane.exprPrimitive != nullptr) {
        out << "PRIMITIVE_DECL_UNIVERSE " << lane.engine << " EXPR " << kExprOpCount << "\n";
        for (int i = 0; i < kExprOpCount; ++i) {
          const ExprOp op = static_cast<ExprOp>(i);
          const std::string verdict = primitiveTranslationName(lane.exprPrimitive(lane.accessor, op));
          out << "PRIMITIVE_DECL " << lane.engine << " EXPR " << exprOpName(op) << " " << verdict << "\n";
          countVerdict(totals, verdict);
        }
      } else {
        out << "PRIMITIVE_DECL " << lane.engine << " EXPR NOT_RUN:no-exprPrimitive-hook\n";
        countVerdict(totals, "NOT_RUN");
      }

      if (lane.tensorPrimitive != nullptr) {
        out << "PRIMITIVE_DECL_UNIVERSE " << lane.engine << " TENSOR " << kTensorOpCount << "\n";
        for (int i = 0; i < kTensorOpCount; ++i) {
          const TensorOp op = static_cast<TensorOp>(i);
          const std::string verdict = primitiveTranslationName(lane.tensorPrimitive(lane.accessor, op));
          out << "PRIMITIVE_DECL " << lane.engine << " TENSOR " << tensorOpName(op) << " " << verdict << "\n";
          countVerdict(totals, verdict);
        }
      } else {
        out << "PRIMITIVE_DECL " << lane.engine << " TENSOR NOT_RUN:no-tensorPrimitive-hook\n";
        countVerdict(totals, "NOT_RUN");
      }

      if (lane.suppliesType != nullptr) {
        for (const auto& bit : kernelDTypeBitNames()) {
          const DataType dtype = kernelDTypeBitToDataType(bit.first);
          if (dtype == DataType::UNKNOWN) continue;
          const bool supplied = lane.suppliesType(lane.accessor, dtype);
          const std::string verdict = supplied ? "SUPPLIED" : "DECLINED";
          out << "PRIMITIVE_DECL " << lane.engine << " DTYPE " << bit.second << " " << verdict << "\n";
          countVerdict(totals, verdict);
        }
      } else {
        out << "PRIMITIVE_DECL " << lane.engine << " DTYPE NOT_RUN:no-suppliesType-hook\n";
        countVerdict(totals, "NOT_RUN");
      }

      // EXPR_DTYPE / TENSOR_DTYPE (primitive-dtype-domains.md step 1): one
      // line per (op, dtype) cell whose declared domain is not UNDECLARED.
      // Optional hooks (RowDispatch.h's RegisteredLaneTables doc comment):
      // a lane with no hook emits no lines at all here, never a NOT_RUN --
      // unlike exprPrimitive/tensorPrimitive/suppliesType above, which are
      // required fields every registered lane carries.
      if (lane.exprDtypeDomain != nullptr) {
        for (int i = 0; i < kExprOpCount; ++i) {
          const ExprOp op = static_cast<ExprOp>(i);
          for (const auto& bit : kernelDTypeBitNames()) {
            const DataType dtype = kernelDTypeBitToDataType(bit.first);
            if (dtype == DataType::UNKNOWN) continue;
            const DtypeDomainEntry domain = lane.exprDtypeDomain(lane.accessor, op, dtype);
            if (domain.mode == DtypeDomainMode::UNDECLARED) continue;
            std::string verdict = dtypeDomainModeName(domain.mode);
            if (domain.mode == DtypeDomainMode::PROMOTE) verdict += ":" + dtypeLabel(domain.promoteTo);
            out << "PRIMITIVE_DECL " << lane.engine << " EXPR_DTYPE " << exprOpName(op) << " " << bit.second << " "
                << verdict << "\n";
            countVerdict(totals, verdict);
          }
        }
      }
      if (lane.tensorDtypeDomain != nullptr) {
        for (int i = 0; i < kTensorOpCount; ++i) {
          const TensorOp op = static_cast<TensorOp>(i);
          for (const auto& bit : kernelDTypeBitNames()) {
            const DataType dtype = kernelDTypeBitToDataType(bit.first);
            if (dtype == DataType::UNKNOWN) continue;
            const DtypeDomainEntry domain = lane.tensorDtypeDomain(lane.accessor, op, dtype);
            if (domain.mode == DtypeDomainMode::UNDECLARED) continue;
            std::string verdict = dtypeDomainModeName(domain.mode);
            if (domain.mode == DtypeDomainMode::PROMOTE) verdict += ":" + dtypeLabel(domain.promoteTo);
            out << "PRIMITIVE_DECL " << lane.engine << " TENSOR_DTYPE " << tensorOpName(op) << " " << bit.second
                << " " << verdict << "\n";
            countVerdict(totals, verdict);
          }
        }
      }
    }
    clock.mark("lanes");

    // PRIMITIVE_ROW <EXPR|TENSOR> <primitive> <row>, or
    // PRIMITIVE_ROW <EXPR|TENSOR> <primitive> NONE:<reason> -- lane-independent
    // (one line per declared primitive, not per engine, unlike every PRIMITIVE_DECL
    // line above it), additive to this SAME report/JNI entry (kernelSpecPrimitiveDeclarationReport()),
    // never a new one: no existing Java parser matches a "PRIMITIVE_ROW " prefix
    // (KernelPrimitiveAllLaneConformanceTest's DECL_LINE requires "PRIMITIVE_DECL ",
    // KernelSpecLaneRowParityTest's own regexes are "COVERAGE "/"COVERAGE_BUILD "-
    // prefixed), so this cannot change any existing assertion. See the Tier 3
    // doc comment above (pickExprRowFor/pickTensorRowFor) for how each row is
    // picked.
    //
    // The `<reason>` half of a NONE line is REGISTRY-tier only: it explains why
    // no REGISTERED KernelSpec row isolates the primitive. When the transient
    // factory (TransientElementwiseRow.cpp) DOES isolate it, the reason's text
    // ends with the row's own name and the literal "(TRANSIENT_PROBE,
    // KernelPrimitiveLaneProbe.cpp)" marker, so a reader of this line alone can
    // attribute the primitive's real per-lane, value-checked probe -- see
    // pickExprRowFor/pickTensorRowFor above. The LINE GRAMMAR is unchanged
    // (still exactly 4 whitespace-separated fields, the fourth being either a
    // row name or NONE:<free text>); only the reason's content differs.
    registerBuiltinKernelSpecs();
    for (int i = 0; i < kExprOpCount; ++i) {
      const ExprOp op = static_cast<ExprOp>(i);
      const PrimitiveRowPick pick = pickExprRowFor(op);
      out << "PRIMITIVE_ROW EXPR " << exprOpName(op) << " "
          << (pick.rowName.empty() ? ("NONE:" + pick.noneReason) : pick.rowName) << "\n";
    }
    for (int i = 0; i < kTensorOpCount; ++i) {
      const TensorOp op = static_cast<TensorOp>(i);
      const PrimitiveRowPick pick = pickTensorRowFor(op);
      out << "PRIMITIVE_ROW TENSOR " << tensorOpName(op) << " "
          << (pick.rowName.empty() ? ("NONE:" + pick.noneReason) : pick.rowName) << "\n";
    }

    clock.mark("primitive_row");
    // PRIMITIVE_WITNESS <EXPR|TENSOR> <primitive> <dtypeLabel> <row>, or
    // PRIMITIVE_WITNESS <EXPR|TENSOR> <primitive> - NONE -- lane-independent,
    // additive to this SAME report, like PRIMITIVE_ROW above. See the Tier 4
    // doc comment above (smallestExprWitnessRow/witnessDtypeLabels) for how
    // each row and dtype label is picked.
    for (int i = 0; i < kExprOpCount; ++i) {
      const ExprOp op = static_cast<ExprOp>(i);
      const KernelSpec* row = smallestExprWitnessRow(op);
      if (row == nullptr) {
        out << "PRIMITIVE_WITNESS EXPR " << exprOpName(op) << " - NONE\n";
        continue;
      }
      for (const std::string& label : witnessDtypeLabels(*row)) {
        out << "PRIMITIVE_WITNESS EXPR " << exprOpName(op) << " " << label << " " << row->name << "\n";
      }
    }
    for (int i = 0; i < kTensorOpCount; ++i) {
      const TensorOp op = static_cast<TensorOp>(i);
      const KernelSpec* row = smallestTensorWitnessRow(op);
      if (row == nullptr) {
        out << "PRIMITIVE_WITNESS TENSOR " << tensorOpName(op) << " - NONE\n";
        continue;
      }
      for (const std::string& label : witnessDtypeLabels(*row)) {
        out << "PRIMITIVE_WITNESS TENSOR " << tensorOpName(op) << " " << label << " " << row->name << "\n";
      }
    }

    // Stage 0 program-primitive table (ProgramPrimitives.h): one block per (kind, presentation),
    // declared or not, before the per-row closure lines whose PROGRAM_ROW / PROGRAM_CHECK lines
    // refer to it.
    clock.mark("primitive_witness");
    writeProgramPrimitiveTable(out);

    // PRIMITIVE_CLOSURE_UNIVERSE ROWS <n>, then, per registered row (name order):
    //   PRIMITIVE_CLOSURE ROW <row> EXPR <list|-> TENSOR <list|-> ROWS <list|->
    //     [TENSOR_EXPANDED <list|->] [UNDERIVED:<reason>]
    // and, for every row whose TensorOp probe ran (it has a valid sample and a program at at
    // least one admitted dtype), immediately after its ROW line, eight path lines in fixed
    // order (whole before streamed; REDUCE emit before expand; CONTRACT emit before expand):
    //   PRIMITIVE_CLOSURE_PATH <row> <whole|streamed> REDUCE=<emit|expand> CONTRACT=<emit|expand>
    //     TENSOR <list|->                      the path's closure (union over admitted dtypes)
    //   PRIMITIVE_CLOSURE_PATH <row> <whole|streamed> REDUCE=<emit|expand> CONTRACT=<emit|expand>
    //     UNDERIVED:<reason>                   the path's baseline declined at every dtype, or
    //                                          (reason probe-table-build-failed:...) an ablated
    //                                          probe table could not be built, so the closure
    //                                          would be incomplete
    // Additive to this SAME report, like PRIMITIVE_ROW/PRIMITIVE_WITNESS above. See the Tier 6
    // doc comment above (computeRowClosure) for ROWS, and the per-path closure doc comment
    // above (probeRowClosurePaths) for how TENSOR/TENSOR_EXPANDED/PATH are derived. EXPR (ROWFACTS_FORMAT 2) is
    // derived from the graphs the dispatch asks (recordExprColumns), see the EXPR block below:
    //   EXPR             = the union, over the row's admitted dtypes, of every ExprOp any graph of
    //                      programExprSources holds under any lane set on either presentation; `-` for an UNDERIVED
    //                      row. Optional trailer `EXPR_UNDERIVED:<reason>` (before UNDERIVED): no dtype was derived
    //                      (dispatch-declined) or one failed for another reason (expr-sources-undeclared:<KIND>,
    //                      expr-sources-threw:..): the list is then not known to be complete.
    //   TENSOR           = the (whole, emit, emit) path's closure when that path is derived, else "-"
    //   TENSOR_EXPANDED  = the (whole, expand, expand) path's closure when derived, else omitted
    //   UNDERIVED:<r>    present only when NO path is derived (then <r> is
    //                    admission-declined-with-every-token-emitted:<the (whole, emit, emit)
    //                    path's own UNDERIVED reason>, a probe-table-build-failed: one
    //                    included -- the prefix names the class "the row was probed and no path
    //                    yielded a closure") or the row failed before probing
    //                    (missing-referenced-row:, no-admitted-dtype, sample-invalid:, no-program[:]);
    //                    a row that failed before probing emits no PATH lines.
    {
      ProgramCheckTotals programCheck;
      ExprCheckTotals exprCheck;
      std::vector<const KernelSpec*> closureRows;
      for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
        if (row != nullptr && reportIncludesRow(row->name)) closureRows.push_back(row);
      std::sort(closureRows.begin(), closureRows.end(),
                [](const KernelSpec* a, const KernelSpec* b) { return a->name < b->name; });

      out << "PRIMITIVE_CLOSURE_UNIVERSE ROWS " << closureRows.size() << "\n";

      const DeviceProfile closureDevice = closureProbeDevice();
      DerivationSectionTotals derivationTotals;
      const DerivationTotalsScope derivationScope(
          sd::Environment::getInstance().isVerbose() ? &derivationTotals : nullptr);


      for (const KernelSpec* row : closureRows) {
        if (row == nullptr) continue;
        const DerivationRowTimer rowTimer(row->name);
        // One derivation per row (deriveRowProgram): the same one summarizeRowProgram reads, so the report's lines and
        // the row registry never derive a row differently. Its comment states what each part holds.
        RowProgramDerivation derivation = deriveRowProgram(*row, closureDevice);
        const RowClosure& closure = derivation.closure;
        const RowPathClosure& paths = derivation.paths;
        const std::vector<DtypeProgramRecord>& perDtype = derivation.perDtype;
        const std::string& underivedReason = derivation.underivedReason;
        const std::set<ExprOp>& derivedExpr = derivation.derivedExpr;
        const std::string& exprUnderived = derivation.exprUnderived;

        std::ostringstream rowsList;
        for (size_t i = 0; i < closure.directRows.size(); ++i) {
          if (i > 0) rowsList << ",";
          rowsList << closure.directRows[i];
        }
        //   EXPR_CHECK_FIELD_UNASKED <row> <ExprOp,...>   (see deriveRowProgram)
        if (!derivation.fieldUnasked.empty())
          out << "EXPR_CHECK_FIELD_UNASKED " << row->name << " " << exprOpSetText(derivation.fieldUnasked) << "\n";

        const ClosurePathResult& wholeEmit = paths.paths[closurePathIndex(0, false, false)];
        const ClosurePathResult& wholeExpand = paths.paths[closurePathIndex(0, true, true)];
        out << "PRIMITIVE_CLOSURE ROW " << row->name << " EXPR " << exprOpSetText(derivedExpr) << " TENSOR "
            << (wholeEmit.usable() ? tensorOpListText(wholeEmit.closure) : std::string("-")) << " ROWS "
            << (closure.directRows.empty() ? "-" : rowsList.str());
        if (wholeExpand.usable()) out << " TENSOR_EXPANDED " << tensorOpListText(wholeExpand.closure);
        if (!exprUnderived.empty()) out << " EXPR_UNDERIVED:" << exprUnderived;
        if (!underivedReason.empty()) out << " UNDERIVED:" << underivedReason;
        out << "\n";

        if (!paths.probed) {
          // A row that failed before probing has no dtype record and no PATH line; its facts are the one ROWUNDERIVED line.
          writeRowFacts(out, *row, underivedReason, perDtype);
          continue;
        }
        for (int presentation = 0; presentation < kClosurePresentationCount; ++presentation) {
          for (int reduceExpand = 0; reduceExpand < 2; ++reduceExpand) {
            for (int contractExpand = 0; contractExpand < 2; ++contractExpand) {
              const ClosurePathResult& path =
                  paths.paths[closurePathIndex(presentation, reduceExpand != 0, contractExpand != 0)];
              out << "PRIMITIVE_CLOSURE_PATH " << row->name << " " << closurePresentationName(presentation)
                  << " REDUCE=" << (reduceExpand != 0 ? "expand" : "emit")
                  << " CONTRACT=" << (contractExpand != 0 ? "expand" : "emit") << " ";
              if (path.usable())
                out << "TENSOR " << tensorOpListText(path.closure);
              else
                out << "UNDERIVED:" << tokenSafeReason(path.underivedReason());
              out << "\n";
            }
          }
        }

        // Stage 0: the program-primitive table checked against each dtype's own closure.
        for (const DtypeProgramRecord& record : perDtype) {
          writeProgramRowAndChecks(out, row->name, record, programCheck);
          writeExprChecks(out, row->name, record, exprCheck);
        }
        // The same records as row facts, grouped over dtypes (ROWFACT / ROWTOKENS ...); an UNDERIVED row prints
        // ROWUNDERIVED instead.
        writeRowFacts(out, *row, underivedReason, perDtype);
      }
      out << "PROGRAM_CHECK_TOTALS MATCH " << programCheck.match << " MISSING " << programCheck.missing
          << " EXTRA " << programCheck.extra << " UNDECLARED " << programCheck.undeclared << " UNOBSERVED "
          << programCheck.unobserved << " DECLINED " << programCheck.declined << "\n";
      out << "EXPR_CHECK_TOTALS MATCH " << exprCheck.match << " MISSING " << exprCheck.missing << " EXTRA "
          << exprCheck.extra << " UNDECLARED " << exprCheck.undeclared << " UNOBSERVED " << exprCheck.unobserved
          << " DECLINED " << exprCheck.declined << "\n";
      out << "ROWFACTS_ARTIFACT " << rowFactsArtifactName() << "\n";
      // The vocabulary of the lane sets the ROWTOKENS and ROWMONOID lines name: one line per LANE-sourced
      // condition in enum order, with its scope and its exclusive group, so a reader enumerating lane sets can
      // tell a fact of the lane's type from one the lane decides per call, and skip the sets that are not lanes.
      for (int index = 0; index < kProgramConditionCount; ++index) {
        const ProgramCondition condition = static_cast<ProgramCondition>(index);
        if (programConditionSource(condition) != ProgramConditionSource::LANE) continue;
        out << "ROWFACTS_LANE " << programConditionName(condition) << " " << programLaneConditionScopeName(condition)
            << " " << programLaneConditionGroupName(condition) << "\n";
      }
      if (tlDerivationTotals != nullptr) reportDerivationTotals(derivationTotals);
    }

    for (const auto& kv : totals) out << "PRIMITIVE_DECL_TOTALS " << kv.first << " " << kv.second << "\n";
    clock.mark("program_table_closure_rowfacts");
    cached = out.str();
  }
}

// The registered row names `rows` (comma-separated, blanks trimmed) names; empty for an empty list. A name that is not a
// registered row throws: a filter that matches nothing would report an empty universe as if it were measured.
std::set<std::string> reportRowFilter(const std::string& rows) {
  std::set<std::string> names;
  std::string item;
  const auto take = [&names, &item] {
    const size_t first = item.find_first_not_of(" \t");
    if (first != std::string::npos) names.insert(item.substr(first, item.find_last_not_of(" \t") - first + 1));
    item.clear();
  };
  for (char c : rows) {
    if (c == ',')
      take();
    else
      item += c;
  }
  take();
  if (names.empty()) return names;
  registerBuiltinKernelSpecs();
  std::set<std::string> registered;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
    if (row != nullptr) registered.insert(row->name);
  for (const std::string& name : names)
    if (registered.count(name) == 0)
      THROW_EXCEPTION(("formatPrimitiveDeclarationReport: the row filter names '" + name +
                       "', which is not a registered row").c_str());
  return names;
}

// The conformance report's text into `cached`, under the active ReportBuildScope.
void buildPrimitiveConformanceReport(std::string& cached);

}  // namespace

std::string formatPrimitiveDeclarationReport() { return formatPrimitiveDeclarationReport(0, ""); }

std::string formatPrimitiveDeclarationReport(long long budgetMs, const std::string& rows) {
  std::set<std::string> filter = reportRowFilter(rows);
  if (!filter.empty()) {
    // A filtered report is a measurement of those rows, never the report: it says so first and is never cached.
    std::string joined;
    for (const std::string& name : filter) joined += (joined.empty() ? "" : ",") + name;
    const ReportBuildScope scope("declaration", budgetMs, std::move(filter));
    std::string text;
    buildPrimitiveDeclarationReport(text);
    return "REPORT_ROWS_FILTER declaration " + joined + " scope=PRIMITIVE_CLOSURE,ROWFACT cached=no\n" + text;
  }
  const ReportBuildScope scope("declaration", budgetMs, {});
  // Built once, under the lock, and marked built only after the build succeeded: a build that throws (its budget, a
  // failed probe) caches nothing and the next caller builds again. A mutex and a flag rather than std::call_once,
  // whose retry after a throwing call is not reliable on every toolchain this ships with (libstdc++ PR 66146 before
  // GCC 14).
  static std::mutex mutex;
  static bool built = false;
  static std::string cached;
  std::lock_guard<std::mutex> lock(mutex);
  if (!built) {
    std::string text;
    buildPrimitiveDeclarationReport(text);
    cached = std::move(text);
    built = true;
  }
  return cached;
}

std::string formatPrimitiveConformanceReport() { return formatPrimitiveConformanceReport(0); }

std::string formatPrimitiveConformanceReport(long long budgetMs) {
  const ReportBuildScope scope("conformance", budgetMs, {});
  // Built once under the lock, marked built only after success (see formatPrimitiveDeclarationReport).
  static std::mutex mutex;
  static bool built = false;
  static std::string cached;
  std::lock_guard<std::mutex> lock(mutex);
  if (!built) {
    std::string text;
    buildPrimitiveConformanceReport(text);
    cached = std::move(text);
    built = true;
  }
  return cached;
}

namespace {

void buildPrimitiveConformanceReport(std::string& cached) {
  {
    std::ostringstream out;
    std::map<std::string, int> totals;
    ReportSectionClock clock(out, "conformance");
    registerBuiltinKernelSpecs();
    clock.mark("registry");

    DeviceProfile device;
    device.engine = "reference";
    device.hostMemory = true;
    device.ordinal = -1;
    // See ReferenceLaneHarness.cpp's formatKernelReferenceLaneReport: naming
    // the engine defeats DeviceProfile::unrestricted(), so STORAGE8 must be
    // claimed explicitly or every I8/U8 probe declines with a false "lacks
    // STORAGE8" even though this lane can hold any storage width.
    device.storage8 = true;

    for (const PrimitiveProbe& probe : kProbes) {
      const std::string label = dtypeLabel(probe.dtype);
      const KernelSpec* row = findRowByName(probe.rowName);
      if (row == nullptr) {
        out << "PRIMITIVE_CELL " << probe.probeName << " " << label << " both DECLINED:no-such-row\n";
        countVerdict(totals, "DECLINED");
        continue;
      }

      RowSampleInstance instance;
      try {
        // probe.extents, not always referenceProbeExtents(): every probe
        // above still runs at referenceProbeExtents()'s own [4, 64] default
        // (PrimitiveProbe::extents' in-class initializer), except the
        // SHORT_REDUCE_LENGTH probes, which declare an exact reduced length.
        buildReferenceSampleInstance(*row, probe.dtype, device, probe.extents, instance);
      } catch (const std::exception& e) {
        out << "PRIMITIVE_CELL " << probe.probeName << " " << label << " both SAMPLE_INVALID " << e.what() << "\n";
        countVerdict(totals, "SAMPLE_INVALID");
        continue;
      }
      if (!instance.rejection.empty()) {
        out << "PRIMITIVE_CELL " << probe.probeName << " " << label << " both SAMPLE_INVALID "
            << instance.rejection << "\n";
        countVerdict(totals, "SAMPLE_INVALID");
        continue;
      }

      // EXP_SCALED's own refinement: overwrite this probe class's single
      // input with explicit values bracketing float32's sinh/cosh overflow
      // threshold (ln(2 * FLT_MAX) ~= 89.4, past which a plain exp(|x|)
      // alone would already be +-inf but the extraScale=-1 fused rescale
      // this token carries stays finite) instead of the generic [-2, 2)
      // sample fill (ReferenceSampleInstance.cpp's fillDeterministic),
      // which never reaches this magnitude at all. Scoped to this one probe
      // class so every other probe's behavior is byte-for-byte unchanged.
      if (probe.inputValues != nullptr && probe.inputValueCount > 0 && !instance.inputs.empty()) {
        NDArray* x = instance.inputs[0];
        const LongType n = x->lengthOf();
        for (LongType i = 0; i < n; ++i)
          writeDoubleElement(x, i, probe.inputValues[static_cast<size_t>(i) % probe.inputValueCount]);
      }
      // LEAF_DIV's divisor: the second input, paired with the first element by element.
      if (probe.input1Values != nullptr && probe.input1ValueCount > 0 && instance.inputs.size() > 1) {
        NDArray* y = instance.inputs[1];
        const LongType n = y->lengthOf();
        for (LongType i = 0; i < n; ++i)
          writeDoubleElement(y, i, probe.input1Values[static_cast<size_t>(i) % probe.input1ValueCount]);
      }

      // SCALAR_COMPARE's own refinement: overwrite the row's own declared
      // tArg defaults with explicit threshold values, cycling if the row
      // has more tArgs than this list. Both paths must see the identical
      // override: native (runReferenceNative -> runNativeWith ->
      // graph::setSlotArguments) reads instance.slot.args directly, while
      // the reference lane (evaluateOnReferenceLane, through
      // dispatchSlot(instance.descriptor)) reads the separate value snapshot
      // buildReferenceSampleInstance already copied into
      // instance.descriptor.tArgs -- so both are rewritten together.
      // Scoped to this one probe class so every other probe's behavior is
      // byte-for-byte unchanged.
      if (probe.tArgValues != nullptr && probe.tArgValueCount > 0 && instance.slot.args.tArgs != nullptr) {
        for (int i = 0; i < instance.slot.args.numTArgs; ++i) {
          const double value = probe.tArgValues[static_cast<size_t>(i) % probe.tArgValueCount];
          instance.slot.args.tArgs[i] = value;
          if (static_cast<size_t>(i) < instance.descriptor.tArgs.size())
            instance.descriptor.tArgs[static_cast<size_t>(i)] = value;
        }
      }

      // MULTI_OUTPUT_REGION's own refinement: prove every declared output
      // slot (instance.outputs is already sized to the row's own declared
      // arity by buildReferenceSampleInstance above, before either path
      // below runs) is bound exactly once by each path, instead of only
      // hoping a stale/unbound slot's leftover content would show up as a
      // bit mismatch. Scoped to this one probe class so every other probe's
      // behavior is byte-for-byte unchanged.
      const bool checkBinding = probe.checkOutputBinding;
      std::string bindingError;
      if (checkBinding) for (NDArray* o : instance.outputs) poisonArrayBits(o);

      std::string nativeError;
      const bool nativeOk = runReferenceNative(instance, nativeError);
      if (checkBinding && nativeOk) {
        for (size_t k = 0; k < instance.outputs.size() && bindingError.empty(); ++k)
          bindingError = stillPoisoned(instance.outputs[k], "native output " + std::to_string(k));
      }
      std::vector<std::vector<uint64_t>> nativeBits;
      if (nativeOk) {
        nativeBits.reserve(instance.outputs.size());
        for (NDArray* o : instance.outputs) nativeBits.push_back(encodeArrayBits(o));
      }

      if (checkBinding && bindingError.empty()) for (NDArray* o : instance.outputs) poisonArrayBits(o);

      RowDispatch dispatch = dispatchSlot(instance.descriptor);
      const std::string err = evaluateOnReferenceLane(dispatch, instance.inputs, instance.outputs);
      if (checkBinding && err.empty() && bindingError.empty()) {
        for (size_t k = 0; k < instance.outputs.size() && bindingError.empty(); ++k)
          bindingError = stillPoisoned(instance.outputs[k], "reference output " + std::to_string(k));
      }

      std::string verdict;
      if (!bindingError.empty()) {
        verdict = "MISMATCH:unbound-output:" + bindingError;
      } else if (!err.empty()) {
        verdict = err;
      } else if (!nativeOk) {
        verdict = "NATIVE_THREW:" + nativeError;
      } else if (nativeBits.size() != instance.outputs.size()) {
        verdict = "MISMATCH:output-count";
      } else {
        const CellComparator comparator = cellComparator(dispatch, cellOutputType(instance.outputs));
        out << "PRIMITIVE_CELL_COMPARATOR " << probe.probeName << " " << label << " " << comparator.text << "\n";
        if (!comparator.rawBits) {
          verdict = comparator.text;
        } else {
          const std::string mismatch = firstOutputMismatch(nativeBits, instance.outputs, instance.inputs);
          verdict = mismatch.empty() ? "MATCH" : "MISMATCH:" + mismatch;
        }
      }

      out << "PRIMITIVE_CELL " << probe.probeName << " " << label << " both " << verdict << "\n";
      countVerdict(totals, verdict);
    }
    clock.mark("probes");

    for (const CompositionProbe& probe : kCompositionProbes) {
      for (const DataType dtype : probe.dtypes) {
        const std::string label = dtypeLabel(dtype);
        RowGraphProbeInstance instance;
        buildRowGraphProbeInstance(dtype, probe.inputShapes, probe.fixedDtypeInputs, probe.fixedDtypeRange,
                                   probe.outputShapes, probe.probeName, instance, probe.fixedDtypeOutputs,
                                   probe.inputValues);
        placeIntegerProbeValues(probe, dtype, instance.inputs);
        bindGraphSampleIArgs(*probe.graph, instance.descriptor);

        // Every composition probe uses LITERAL/SHAPE bindings only: the probe
        // call's descriptor carries no arguments for them to read, except the
        // graph's own sample iArgs its operandExtent rule reads.
        const SlotDescriptor& call = instance.descriptor;
        std::vector<NDArray*> nativeOutputs;
        const std::string nativeError = runRowGraphNatively(*probe.graph, call, instance.inputs, nativeOutputs);
        const bool nativeOk = nativeError.empty();
        std::vector<std::vector<uint64_t>> nativeBits;
        if (nativeOk) for (NDArray* o : nativeOutputs) nativeBits.push_back(encodeArrayBits(o));
        // CompositionProbe::nativeOp: the graph's native replay against the op itself, bit for bit ("native" in the
        // mismatch text is the op, "reference" the graph's replay). A disagreement is the cell's verdict whatever the
        // lane does: the graph is not the op's program.
        std::string nativeOpVerdict;
        if (nativeOk && probe.nativeOp != nullptr) {
          std::vector<std::vector<uint64_t>> opBits;
          const std::string opError = runProbeNativeOp(probe.nativeOp, instance, opBits);
          if (!opError.empty()) {
            nativeOpVerdict = "NATIVE_OP_THREW:" + opError;
          } else if (opBits.size() != nativeOutputs.size()) {
            nativeOpVerdict = "MISMATCH:native-op-output-count";
          } else {
            const std::string mismatch = firstOutputMismatch(opBits, nativeOutputs, instance.inputs);
            if (!mismatch.empty()) nativeOpVerdict = "MISMATCH:native-op:" + mismatch;
          }
        }

        RowDispatch dispatch =
            dispatchRowGraph(instance.descriptor, conformanceProbeRow(probe.probeName), *probe.graph);

        std::string verdict;
        if (dispatch.kind == RowProgramKind::NATIVE) {
          // dispatchRowGraph declined this composition outright (describeRowGraph's
          // own refusal, or no primitive program at all): named by its own
          // reason, never silently folded into the generic NO_PROGRAM token
          // evaluateOnReferenceLane would otherwise report, and never skipped.
          verdict = "DECLINED:" + dispatch.nativeReason;
          // A declined graph's native replay still has to run: a failure is the cell's verdict, as on the lowered
          // branch below, never hidden behind the lane's decline (P10's STORE_AT replay failed silently this way).
          if (!nativeOk) verdict = "NATIVE_THREW:" + nativeError;
          // U7 rowgraph-loop: a probe whose graph carries a building block
          // the carrier rule declines still proves its native replay when it
          // declares a hand-unrolled equivalent CALL graph -- both native
          // replays run through runRowGraphNatively (the same self-proving
          // path), and their bits must be identical. Never a substitute for
          // the lane landing; the MISMATCH it names is the replay's own.
          if (probe.equivalent != nullptr && nativeOk) {
            std::vector<NDArray*> equivalentOutputs;
            const std::string equivalentError =
                runRowGraphNatively(*probe.equivalent, call, instance.inputs, equivalentOutputs);
            if (!equivalentError.empty()) {
              verdict = "EQUIVALENT_REPLAY_FAILED:" + equivalentError;
            } else if (equivalentOutputs.size() != nativeOutputs.size()) {
              verdict = "MISMATCH:equivalent-output-count";
            } else {
              bool same = true;
              for (size_t o = 0; same && o < equivalentOutputs.size(); ++o)
                same = encodeArrayBits(equivalentOutputs[o]) == nativeBits[o];
              verdict = same ? "DECLINED_MATCHES_EQUIVALENT"
                             : "MISMATCH:declined-graph-native-replay-differs-from-equivalent";
            }
            for (NDArray* o : equivalentOutputs) delete o;
          }
        } else if (!nativeOk) {
          verdict = "NATIVE_THREW:" + nativeError;
        } else {
          const std::string err = evaluateOnReferenceLane(dispatch, instance.inputs, instance.outputs);
          if (!err.empty()) {
            verdict = err;
          } else if (nativeBits.size() != instance.outputs.size()) {
            verdict = "MISMATCH:output-count";
          } else {
            const CellComparator comparator = cellComparator(dispatch, dtype);
            out << "PRIMITIVE_CELL_COMPARATOR " << probe.probeName << " " << label << " " << comparator.text << "\n";
            if (!comparator.rawBits) {
              verdict = comparator.text;
            } else {
              const std::string mismatch = firstOutputMismatch(nativeBits, instance.outputs, instance.inputs);
              verdict = mismatch.empty() ? "MATCH" : "MISMATCH:" + mismatch;
            }
          }
        }
        if (!nativeOpVerdict.empty()) verdict = nativeOpVerdict;
        out << "PRIMITIVE_CELL " << probe.probeName << " " << label << " both " << verdict << "\n";
        countVerdict(totals, verdict);
        for (NDArray* o : nativeOutputs) delete o;
      }
    }

    for (const auto& kv : totals) out << "PRIMITIVE_CELL_TOTALS " << kv.first << " " << kv.second << "\n";
    clock.mark("composition");

    // TYPE_MAXIMUM_CELL: Q2 ruling C's rule against native fused_norm_quantize (reportTypeMaximumCells).
    reportTypeMaximumCells(out);
    clock.mark("type_maximum");

    // PRIMITIVE_PROBE_TARGET <probeName> <EXPR|TENSOR|STRUCTURAL> <name> -- one line per DISTINCT
    // probe this table declares (dtype variants of the same probeName share one line), naming the
    // single declared ExprOp/TensorOp primitive primitiveProbeTarget resolves for it, or
    // STRUCTURAL when none applies. Additive to this SAME report/JNI entry, never a new one: the
    // "PRIMITIVE_PROBE_TARGET " prefix is one no existing Java parser recognizes (both
    // KernelPrimitiveConformanceTest's PRIMITIVE_CELL/GEOMETRY_CELL loops and
    // KernelSpecLaneRowParityTest's namedLaneProbeCases only match their own line prefixes and skip
    // everything else), so this cannot change any existing assertion. Lets the Java side
    // cross-reference kernelSpecPrimitiveDeclarationReport()'s per-lane declared primitives
    // against this suite's actual probe coverage and name, never silently drop, every (lane,
    // primitive) pair with no isolating probe row.
    std::set<std::string> emittedTargets;
    for (const PrimitiveProbe& probe : kProbes) {
      if (!emittedTargets.insert(probe.probeName).second) continue;
      const std::string probeStr(probe.probeName);
      const size_t colon = probeStr.find(':');
      const std::string probeClass = colon == std::string::npos ? probeStr : probeStr.substr(0, colon);
      const std::pair<std::string, std::string> target = primitiveProbeTarget(probeClass, probe.rowName);
      out << "PRIMITIVE_PROBE_TARGET " << probe.probeName << " " << target.first << " " << target.second << "\n";
      // PRIMITIVE_PROBE_ROW <probeName> <rowName>: the canonical KernelSpec row the probe runs. A label's suffix is not
      // always the row (a "#lenN" length variant, a "thresholdedrelu_bp/theta_equal" argument variant), and a probe
      // table entry may name an alias (e.g. "cos" -> "transform_strict/Cosine") that kernelSpecRowSweepReport rejects
      // unless canonicalized; a composition probe (kCompositionProbes) runs a graph, not a row, so it has no such line.
      const KernelSpec* resolvedRow = findRowByName(probe.rowName);
      out << "PRIMITIVE_PROBE_ROW " << probe.probeName << " "
          << (resolvedRow != nullptr ? resolvedRow->name : std::string(probe.rowName)) << "\n";
    }
    clock.mark("probe_targets");

    // HARNESS_TRUTH_SELFCHECK <case> <text>: the reference harness's fp64-truth verdict
    // (ReferenceTruthVerdict.h) on CONSTRUCTED inputs, through the same functions nativeBaselineDetail
    // calls. It witnesses the verdict independently of any op's current accuracy. A new prefix, so no
    // existing parser sees it (as for PRIMITIVE_PROBE_TARGET above).
    {
      // 1-3: the predicate. FLOAT32's narrowing threshold is 2^(23/2) = 2048 ULPs.
      out << "HARNESS_TRUTH_SELFCHECK native_and_lane_narrowed "
          << truthVerdict(2636, 2636, DataType::FLOAT32, false) << "\n";
      out << "HARNESS_TRUTH_SELFCHECK native_narrowed_lane_exact "
          << truthVerdict(2636, 3, DataType::FLOAT32, false) << "\n";
      out << "HARNESS_TRUTH_SELFCHECK native_baseline " << truthVerdict(3, 2, DataType::FLOAT32, false) << "\n";
      // 4: per-output dtype. A FLOAT32 output of an INT32-input row is measured in FLOAT32. The old
      // row-dtype gate answered "none wider than INT32". Native sits 3 ULPs above the truth at one
      // element; the lane holds the truth's own bits.
      std::vector<LongType> shape = {3};
      float off = 2.5f;
      for (int step = 0; step < 3; ++step) off = std::nextafter(off, std::numeric_limits<float>::infinity());
      std::vector<double> nativeValues = {1.0, static_cast<double>(off), -3.0};
      std::vector<double> truthValues = {1.0, 2.5, -3.0};
      NDArray nativeOutput('c', shape, nativeValues, DataType::FLOAT32, LaunchContext::defaultContext());
      NDArray truthOutput('c', shape, truthValues, DataType::DOUBLE, LaunchContext::defaultContext());
      std::vector<uint64_t> laneBits;
      for (const float value : {1.0f, 2.5f, -3.0f}) {
        uint32_t bits32;
        std::memcpy(&bits32, &value, sizeof(bits32));
        laneBits.push_back(bits32);
      }
      const TruthUlps mixed = truthUlpsForOutput(&nativeOutput, &truthOutput, &laneBits);
      out << "HARNESS_TRUTH_SELFCHECK mixed_output_dtype compared=" << (mixed.compared ? 1 : 0)
          << " native=" << mixed.nativeUlps << " lane=" << mixed.laneUlps << "\n";
    }
    {
      // ADR-0205 Step 2 self-check: 2-round slice STORE_AT into a [3, 2] output pre-filled with 7.5f writes
      // slices 0 and 1 and preserves sentinel slice 2 on both reference lanes (whole-space + streamed).
      RowGraphProbeInstance instance;
      buildRowGraphProbeInstance(DataType::FLOAT32, {{1, 2}, {1, 2}}, {}, 0, {{3, 2}},
                                 "ROW_GRAPH_SLICE_STORE_SELFCHECK", instance, {}, {{1.5, -2.0}, {0.25, 0.5}});
      std::vector<double> sentinel(6, 7.5);
      delete instance.outputs[0];
      std::vector<LongType> sentinelShape = {3, 2};
      instance.outputs[0] =
          new NDArray('c', sentinelShape, sentinel, DataType::FLOAT32, LaunchContext::defaultContext());
      const RowDispatch dispatch =
          dispatchRowGraph(instance.descriptor, conformanceProbeRow("ROW_GRAPH_SLICE_STORE_SELFCHECK"),
                           kP16LoopSliceStoreGraph);
      bool hasSlicePart = false;
      for (const RowDispatch& p : dispatch.matmulParts)
        if (p.matmulAddressing.outputSliceAxis >= 0) hasSlicePart = true;
      const bool lowered = dispatch.kind != RowProgramKind::NATIVE && hasSlicePart;
      const std::string evalErr = lowered ? evaluateOnReferenceLane(dispatch, instance.inputs, instance.outputs)
                                          : std::string("NOT_LOWERED:") + dispatch.nativeReason;
      const auto f32Bits = [](float v) {
        uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return static_cast<uint64_t>(b);
      };
      const std::vector<uint64_t> bits = encodeArrayBits(instance.outputs[0]);
      const bool okBits = evalErr.empty() && bits.size() == 6;
      const bool slice0Ok = okBits && bits[0] == f32Bits(1.75f) && bits[1] == f32Bits(-1.5f);
      const bool slice1Ok = okBits && bits[2] == f32Bits(2.0f) && bits[3] == f32Bits(-1.0f);
      const bool slice2Preserved = okBits && bits[4] == f32Bits(7.5f) && bits[5] == f32Bits(7.5f);
      out << "ROW_GRAPH_SLICE_STORE_SELFCHECK rank_preserving lowered=" << (lowered ? 1 : 0)
          << " slice_part=" << (hasSlicePart ? 1 : 0)
          << " eval=" << (evalErr.empty() ? "OK" : evalErr)
          << " slice0=" << (slice0Ok ? 1 : 0)
          << " slice1=" << (slice1Ok ? 1 : 0)
          << " slice2_preserved=" << (slice2Preserved ? 1 : 0) << "\n";
    }
    clock.mark("truth_selfcheck");

    // GEOMETRY_CELL <family>:<row> <dtype> <verdict>, followed by
    // GEOMETRY_CELL_TOTALS <verdict> <count> lines -- its own totals map,
    // never folded into PRIMITIVE_CELL_TOTALS above, so a geometry MATCH/
    // MISMATCH is never silently counted as a primitive one or vice versa.
    // Exposed through this SAME kernelSpecPrimitiveConformanceReport()
    // report/JNI entry rather than a new one, the same reuse this report's
    // own MULTI_OUTPUT_REGION poison check above already established.
    std::map<std::string, int> geometryTotals;
    for (const GeometryProbe& probe : kGeometryProbes) {
      const std::string label = dtypeLabel(probe.dtype);
      const KernelSpec* row = findRowByName(probe.rowName);
      if (row == nullptr) {
        out << "GEOMETRY_CELL " << probe.family << ":" << probe.rowName << " " << label << " DECLINED:no-such-row\n";
        countVerdict(geometryTotals, "DECLINED");
        continue;
      }

      RowSampleInstance instance;
      std::string verdict;
      try {
        buildReferenceSampleInstance(*row, probe.dtype, device, referenceProbeExtents(), instance);
      } catch (const std::exception& e) {
        verdict = std::string("SAMPLE_INVALID ") + e.what();
      }
      if (verdict.empty() && !instance.rejection.empty()) verdict = "SAMPLE_INVALID " + instance.rejection;

      if (verdict.empty()) {
        const RowDispatch dispatch = dispatchSlot(instance.descriptor);
        const std::string family(probe.family);
        const std::string reason = family == "TRIANGULAR_SOLVE" ? checkTriangularSolveGeometry(dispatch)
                                                                 : checkDenseRecurrenceGeometry(dispatch);
        verdict = reason.empty() ? "MATCH" : ("MISMATCH:geometry:" + family + ":" + probe.rowName + ":" + reason);
      }

      out << "GEOMETRY_CELL " << probe.family << ":" << probe.rowName << " " << label << " " << verdict << "\n";
      countVerdict(geometryTotals, verdict);
    }
    for (const auto& kv : geometryTotals) out << "GEOMETRY_CELL_TOTALS " << kv.first << " " << kv.second << "\n";
    clock.mark("geometry");

    // CONVERSION_CELL <from> <to> <mode> <verdict> -- ADR-0165 Decision 4's
    // lane-free conversion conformance block, one line per (from, to) pair
    // conversionRuleOf declares over kConversionDtypes, followed by
    // CONVERSION_CELL_TOTALS <verdict> <count> lines (its own totals map,
    // never folded into PRIMITIVE_CELL_TOTALS/GEOMETRY_CELL_TOTALS above).
    // `mode` is always "both" -- same convention as PRIMITIVE_CELL above:
    // evaluateOnReferenceLane already requires RefWholeLane and
    // RefStreamedLane to bit-agree with each other before returning, so one
    // verdict already speaks for both. Every cell drives the SAME "cast" row
    // every other primitive probe in this file resolves through
    // findRowByName -- never a second conversion op or a hand-rolled
    // dispatch -- with one difference: the row's own declared target-dtype
    // iArg default (5, FLOAT32) is overridden per cell on a LOCAL COPY of the
    // row, before buildReferenceSampleInstance ever reads it, so the row's
    // real native shape function allocates this cell's output at `to`
    // itself (never patched in after the fact, which would desync the
    // output array's already-allocated dtype from the iArg the op reads at
    // execution time).
    std::map<std::string, int> conversionTotals;
    const KernelSpec* castRow = findRowByName("cast");
    for (const DataType from : kConversionDtypes) {
      for (const DataType to : kConversionDtypes) {
        const std::string fromLabel = dtypeLabel(from);
        const std::string toLabel = dtypeLabel(to);
        const ConversionRule rule = conversionRuleOf(from, to);
        if (rule == ConversionRule::UNDEFINED) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:undefined-rule\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }
        if (castRow == nullptr) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:no-such-row\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }

        const bool integralSource = refIsIntegralType(from);
        const std::vector<int64_t> intValues = integralSource ? integerEdgeCandidates(from) : std::vector<int64_t>{};
        const std::vector<double> floatValues =
            integralSource ? std::vector<double>{} : conversionFloatEdgeValues(from, to);
        const size_t count = integralSource ? intValues.size() : floatValues.size();
        if (count == 0) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:no-edge-values\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }

        // A local copy: iArgDefaults mutated below must never leak into the
        // registry's own "cast" row, which every OTHER probe/test in this
        // build still resolves by name.
        KernelSpec probeRow = *castRow;
        for (IArgParamSpec& arg : probeRow.iArgDefaults)
          if (arg.name == "dtype") arg.defaultValue = static_cast<int64_t>(to);

        RowSampleInstance instance;
        const ProbeExtents extents{1, static_cast<LongType>(count), 8, 16, 6, 64, 64, "conversion"};
        try {
          buildReferenceSampleInstance(probeRow, from, device, extents, instance);
        } catch (const std::exception& e) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:sample-invalid:" << e.what()
              << "\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }
        if (!instance.rejection.empty()) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:sample-invalid:"
              << instance.rejection << "\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }
        if (instance.inputs.empty() || instance.outputs.empty()) {
          out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both DECLINED:unexpected-arity\n";
          countVerdict(conversionTotals, "DECLINED");
          continue;
        }

        // Overwrite the sample's deterministic fill with the curated edge
        // values -- the same override idiom EXP_SCALED/SCALAR_COMPARE use
        // above, scoped to this one block so every other probe is unchanged.
        NDArray* x = instance.inputs[0];
        std::vector<uint64_t> inputBits(count);
        for (size_t i = 0; i < count; ++i) {
          if (integralSource) {
            x->p<int64_t>(static_cast<LongType>(i), intValues[i]);
            inputBits[i] = refEncodeInt(intValues[i], from);
          } else {
            writeDoubleElement(x, static_cast<LongType>(i), floatValues[i]);
            inputBits[i] = refEncodeFloat(floatValues[i], from);
          }
        }

        std::string nativeError;
        const bool nativeOk = runReferenceNative(instance, nativeError);
        std::vector<uint64_t> nativeBits;
        if (nativeOk) nativeBits = encodeArrayBits(instance.outputs[0]);

        const RowDispatch dispatch = dispatchSlot(instance.descriptor);
        const std::string laneErr = evaluateOnReferenceLane(dispatch, instance.inputs, instance.outputs);

        std::string verdict;
        if (!nativeOk) {
          verdict = "NATIVE_THREW:" + nativeError;
        } else if (!laneErr.empty()) {
          verdict = laneErr;
        } else {
          const std::vector<uint64_t> laneBits = encodeArrayBits(instance.outputs[0]);
          if (nativeBits.size() != count || laneBits.size() != count) {
            verdict = "MISMATCH:output-count";
          } else {
            // The independently computed EXPECTED value: conversionRuleOf's
            // own rule dispatch, through refConvertElement
            // (ReferenceArithmetic.h) -- which calls sd::sd_cast directly
            // for the one rule it governs (SATURATING_FLOAT_TO_INT) -- never
            // read from either path under test.
            bool mismatch = false;
            size_t mismatchIndex = 0;
            std::string side;
            uint64_t gotBits = 0;
            uint64_t expectedBits = 0;
            for (size_t i = 0; i < count && !mismatch; ++i) {
              const uint64_t expected = refConvertElement(inputBits[i], from, to);
              const bool nativeMatches = nativeBits[i] == expected;
              const bool laneMatches = laneBits[i] == expected;
              if (!nativeMatches || !laneMatches) {
                mismatch = true;
                mismatchIndex = i;
                side = (!nativeMatches && !laneMatches) ? "both" : (!nativeMatches ? "native" : "lane");
                gotBits = !nativeMatches ? nativeBits[i] : laneBits[i];
                expectedBits = expected;
              }
            }
            if (!mismatch) {
              verdict = "MATCH";
            } else {
              verdict = "MISMATCH:" + side + ":" + std::to_string(mismatchIndex) + ":" +
                        formatConversionValue(inputBits[mismatchIndex], from) + ":" +
                        formatConversionValue(gotBits, to) + ":" + formatConversionValue(expectedBits, to);
            }
          }
        }

        out << "CONVERSION_CELL " << fromLabel << " " << toLabel << " both " << verdict << "\n";
        countVerdict(conversionTotals, verdict);
      }
    }
    for (const auto& kv : conversionTotals) out << "CONVERSION_CELL_TOTALS " << kv.first << " " << kv.second << "\n";
    clock.mark("conversion");

    // REINTERPRET_CELL <from> <to> <mode> <verdict> -- the "bitcast" row at
    // every (from, to) pair of kReinterpretDtypes whose target element is no
    // wider than the source's, followed by REINTERPRET_CELL_TOTALS <verdict>
    // <count> lines. An equal width keeps the shape and a narrower target
    // appends a trailing axis of width(from) / width(to) (bitcast.cpp's shape
    // function); a wider target regroups the input's trailing axis, which is a
    // different input shape per pair and is not driven here.
    //
    // The row's own sample states one target (its iArg default, INT8), so the
    // row-level oracle sees one pair per source type, and an equal-width pair
    // takes a program no such sample reaches (RowDispatchSelect.cpp's
    // describeBitcastElementwise). Same machinery as CONVERSION_CELL above: a
    // local copy of the row with its target iArg overridden, then native and
    // the reference lane on that one instance.
    //
    // Every equal-width pair dispatches as an identity MAP over STORAGE VIEW
    // operands (ADR-0141, "A storage-view operand"): a float (any width) or
    // BOOL operand is typed as the signed integer of its storage width
    // (SlotOperand::type) while the bound array keeps its real dtype
    // (SlotOperand::liveType), so the program moves bits and never converts a
    // value. The reference lane reads the source array's raw storage bits as
    // that integer type and writes the output array's raw storage bits back
    // (ReferenceLaneHarness refValueFromArray / refValueIntoArray), so a pair
    // such as HALF -> INT16 or BFLOAT16 <-> HALF runs on the lane exactly as
    // an integer pair does; none is declined for its float side.
    //
    // <mode> names what was compared. "both": the pair has an elementwise
    // program (every equal-width pair), and native and the reference lane's
    // two modes each give the expected elements. "native": the pair is the row's byte transport
    // (LayoutStorageAction::BUFFER_BYTES), which a plan performs itself and no
    // kernel lane, the reference lane included, has a program for; native's
    // output is compared against the expected elements. "none": the cell did
    // not run.
    //
    // The expected element is the source element's stored bytes in the host's
    // byte order, which is what DataBuffer::memcpy keeps. A NaN written through
    // p<double> has the payload the source type's own conversion gives it, so
    // the elements cut from a NaN source element are only required to be the
    // same on both sides. The reference lane reads that stored NaN's raw
    // storage bits (a storage view), not a decoded double, so for an equal-
    // width pair it hands native's own stored bytes back and the rule holds
    // bit for bit.
    std::map<std::string, int> reinterpretTotals;
    const KernelSpec* bitcastRow = findRowByName("bitcast");
    const uint16_t byteOrderProbe = 1;
    uint8_t firstByte = 0;
    std::memcpy(&firstByte, &byteOrderProbe, 1);
    const bool leastSignificantFirst = firstByte == 1;
    for (const DataType from : kReinterpretDtypes) {
      for (const DataType to : kReinterpretDtypes) {
        const size_t fromBytes = DataTypeUtils::sizeOf(from);
        const size_t toBytes = DataTypeUtils::sizeOf(to);
        if (toBytes > fromBytes) continue;
        const std::string cell = "REINTERPRET_CELL " + dtypeLabel(from) + " " + dtypeLabel(to) + " ";
        const auto emit = [&](const char* mode, const std::string& verdict) {
          out << cell << mode << " " << verdict << "\n";
          countVerdict(reinterpretTotals, verdict);
        };
        if (bitcastRow == nullptr) {
          emit("none", "DECLINED:no-such-row");
          continue;
        }
        const bool integralSource = refIsIntegralType(from);
        const std::vector<int64_t> intValues = integralSource ? integerEdgeCandidates(from) : std::vector<int64_t>{};
        const std::vector<double> floatValues = integralSource ? std::vector<double>{} : reinterpretFloatValues(from);
        const size_t count = integralSource ? intValues.size() : floatValues.size();
        const size_t pieces = fromBytes / toBytes;
        const uint64_t pieceMask = toBytes == 8 ? ~0ULL : ((1ULL << (8 * toBytes)) - 1ULL);

        // bitcast.cpp reads the target type from IArg 0.
        KernelSpec probeRow = *bitcastRow;
        for (IArgParamSpec& arg : probeRow.iArgDefaults)
          if (arg.iArgIndex == 0) arg.defaultValue = static_cast<int64_t>(to);

        RowSampleInstance instance;
        const ProbeExtents extents{1, static_cast<LongType>(count), 8, 16, 6, 64, 64, "reinterpret"};
        try {
          buildReferenceSampleInstance(probeRow, from, device, extents, instance);
        } catch (const std::exception& e) {
          emit("none", std::string("DECLINED:sample-invalid:") + e.what());
          continue;
        }
        if (!instance.rejection.empty()) {
          emit("none", "DECLINED:sample-invalid:" + instance.rejection);
          continue;
        }
        if (instance.inputs.empty() || instance.outputs.empty() ||
            static_cast<size_t>(instance.inputs[0]->lengthOf()) != count) {
          emit("none", "DECLINED:unexpected-arity");
          continue;
        }

        std::string verdict;
        const char* mode = "none";
        try {
          NDArray* x = instance.inputs[0];
          std::vector<uint64_t> inputBits(count);
          std::vector<char> nanSource(count, 0);
          for (size_t i = 0; i < count; ++i) {
            if (integralSource) {
              x->p<int64_t>(static_cast<LongType>(i), intValues[i]);
              inputBits[i] = refEncodeInt(intValues[i], from);
            } else {
              writeDoubleElement(x, static_cast<LongType>(i), floatValues[i]);
              inputBits[i] = refEncodeFloat(floatValues[i], from);
              nanSource[i] = std::isnan(floatValues[i]) ? 1 : 0;
            }
          }

          std::string nativeError;
          const bool nativeOk = runReferenceNative(instance, nativeError);
          std::vector<uint64_t> nativeBits;
          if (nativeOk) nativeBits = encodeArrayBits(instance.outputs[0]);

          const RowDispatch dispatch = dispatchSlot(instance.descriptor);
          const bool byteTransport = dispatch.kind == RowProgramKind::LAYOUT &&
                                     dispatch.layout.storageAction == LayoutStorageAction::BUFFER_BYTES;
          mode = byteTransport ? "native" : "both";
          const std::string laneErr =
              byteTransport ? std::string() : evaluateOnReferenceLane(dispatch, instance.inputs, instance.outputs);

          if (!nativeOk) {
            verdict = "NATIVE_THREW:" + nativeError;
          } else if (!laneErr.empty()) {
            verdict = laneErr;
          } else {
            const std::vector<uint64_t> laneBits = byteTransport ? nativeBits : encodeArrayBits(instance.outputs[0]);
            if (nativeBits.size() != count * pieces || laneBits.size() != count * pieces) {
              verdict = "MISMATCH:output-count:" + std::to_string(nativeBits.size()) + ":" +
                        std::to_string(laneBits.size()) + ":" + std::to_string(count * pieces);
            } else {
              verdict = "MATCH";
              for (size_t j = 0; j < count * pieces; ++j) {
                const size_t source = j / pieces;
                const size_t piece = leastSignificantFirst ? j % pieces : pieces - 1 - j % pieces;
                const uint64_t raw = (inputBits[source] >> (8 * toBytes * piece)) & pieceMask;
                const bool nativeMatches =
                    nanSource[source] != 0 || reinterpretedElementMatches(nativeBits[j], raw, to);
                const bool laneMatches = nanSource[source] != 0
                                             ? sameEncodedElement(laneBits[j], nativeBits[j], to)
                                             : reinterpretedElementMatches(laneBits[j], raw, to);
                if (nativeMatches && laneMatches) continue;
                const char* side = (!nativeMatches && !laneMatches) ? "both" : (!nativeMatches ? "native" : "lane");
                verdict = std::string("MISMATCH:") + side + ":" + std::to_string(j) + ":" +
                          (nanSource[source] != 0 ? std::string("nan") : formatElementBits(inputBits[source])) + ":" +
                          formatElementBits(!nativeMatches ? nativeBits[j] : laneBits[j]) + ":" +
                          (nanSource[source] != 0 ? formatElementBits(nativeBits[j]) : formatElementBits(raw));
                break;
              }
            }
          }
        } catch (const std::exception& e) {
          verdict = std::string("THREW:") + e.what();
        }
        emit(mode, verdict);
      }
    }
    for (const auto& kv : reinterpretTotals) out << "REINTERPRET_CELL_TOTALS " << kv.first << " " << kv.second << "\n";
    clock.mark("reinterpret");

    cached = out.str();
  }
}

}  // namespace

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
