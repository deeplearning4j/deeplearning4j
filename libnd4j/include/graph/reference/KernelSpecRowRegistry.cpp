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

#include <graph/reference/KernelSpecRowRegistry.h>

#include <graph/kernelspec/DecodeCriticalOps.h>
#include <graph/dispatch/DerivedDelegationHelper.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/reference/KernelPrimitiveConformance.h>

#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// Every lowering lane any build can register (KernelExprEmitter.h), in a fixed order: the ones this build does not
// register are named NOT_IN_ARTIFACT rather than left out, so a reader never takes an absent lane as covering nothing.
const char* const kEveryLane[] = {kEngineCpuMlir,   kEngineTriton,   kEngineNvrtc, kEnginePtx,       kEngineVulkan,
                                  kEngineHexagon,   kEngineLevelZero, kEngineStableHlo, kEngineMlx, kEngineOpenVino,
                                  kEngineAcl,       kEngineNnapi,    kEngineOneDnnGraph};

std::string joined(const std::vector<std::string>& items) {
  if (items.empty()) return "-";
  std::string text;
  for (const std::string& item : items) {
    if (!text.empty()) text += ",";
    text += item;
  }
  return text;
}

std::string groupsText(const std::vector<std::pair<std::string, std::string>>& groups) {
  if (groups.empty()) return "-";
  std::string text;
  for (const auto& group : groups) {
    if (!text.empty()) text += ";";
    text += group.first + "[" + group.second + "]";
  }
  return text;
}

// One line of text: newlines folded, so a reason can close a line.
std::string oneLine(std::string text) {
  std::replace(text.begin(), text.end(), '\n', ' ');
  std::replace(text.begin(), text.end(), '\r', ' ');
  return text;
}

// The cells of one row on one lane, grouped by (verdict, cause) in first-seen order.
struct LaneGroup {
  std::string verdict;
  std::string cause;
  std::vector<std::string> dtypes;
  std::string detail;
};

void addCell(std::vector<LaneGroup>& groups, const KernelLaneCoverageCell& cell) {
  const std::string verdict = laneCoverageVerdictName(cell.verdict);
  for (LaneGroup& group : groups) {
    if (group.verdict == verdict && group.cause == cell.cause) {
      group.dtypes.push_back(cell.dtypeShortName);
      return;
    }
  }
  groups.push_back({verdict, cell.cause, {cell.dtypeShortName}, cell.detail});
}

}  // namespace

std::string formatKernelSpecRowRegistry(const std::set<std::string>& requested) {
  registerBuiltinKernelSpecs();

  // A set token (DecodeCriticalOps.h) is replaced by the member rows that exist, so every selection below -- the lane
  // cells, the vendor census, the row loop -- reads the same row names. The set's summary block follows only a
  // selection that named the whole set: a block over part of a set would read as the set's coverage.
  const bool wholeSet = rowSelectionHasSetToken(requested);
  const std::set<std::string> rows = expandRowSelection(requested);

  // The lane cells first: collectKernelLaneCoverageCells refuses a name that is not a registered row's own name before
  // any probe runs, and registers every lane that registers lazily.
  const std::vector<KernelLaneCoverageCell> cells = collectKernelLaneCoverageCells(rows);
  std::map<std::string, std::map<std::string, std::vector<LaneGroup>>> lanesByRow;  // row -> lane -> groups
  for (const KernelLaneCoverageCell& cell : cells) addCell(lanesByRow[cell.row][cell.engine], cell);

  const std::vector<std::string> registered = registeredLaneEngineNames();
  std::vector<std::string> absent;
  for (const char* lane : kEveryLane)
    if (std::find(registered.begin(), registered.end(), lane) == registered.end()) absent.push_back(lane);

  // The vendor census of the same rows.
  const std::set<std::string>* selection = rows.empty() ? nullptr : &rows;
  std::map<std::string, std::vector<DelegationCensusEntry>> vendorsByRow;
  for (const DelegationCensusEntry& entry : derivedDelegationCensus())
    if (selection == nullptr || selection->count(entry.row) != 0) vendorsByRow[entry.row].push_back(entry);
  std::map<std::string, std::vector<std::string>> vendorDtypes;  // "<row> <device> <engine>" -> dtypes
  for (const DelegationCensusDtypeEntry& entry : derivedDelegationCensusDtypes(selection))
    vendorDtypes[entry.row + " " + entry.device + " " + std::to_string(entry.engine)].push_back(entry.dtype);
  std::map<std::string, std::vector<DelegationCensusDtypeDeclineEntry>> vendorDeclines;  // row -> declines
  for (const DelegationCensusDtypeDeclineEntry& entry : derivedDelegationCensusDtypeDeclines(selection))
    vendorDeclines[entry.row].push_back(entry);

  std::vector<const KernelSpec*> selected;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
    if (row != nullptr && (rows.empty() || rows.count(row->name) != 0)) selected.push_back(row);
  std::sort(selected.begin(), selected.end(),
            [](const KernelSpec* a, const KernelSpec* b) { return a->name < b->name; });

  std::ostringstream out;
  out << "KSREGISTRY artifact=" << kernelSpecArtifactName() << " rows=" << selected.size()
      << " lanes=" << joined(registered) << " absentLanes=" << joined(absent) << "\n";
  size_t bodies = 0, recipes = 0, none = 0;
  for (const KernelSpec* row : selected) {
    const std::string& name = row->name;
    const RowProgramSummary summary = summarizeRowProgram(*row);
    const char* form = !summary.underivedReason.empty() ? "NONE" : (summary.hasBody ? "BODY" : "RECIPE");
    if (!summary.underivedReason.empty())
      ++none;
    else if (summary.hasBody)
      ++bodies;
    else
      ++recipes;

    out << "KSROW " << name << " form=" << form << " kinds=" << groupsText(summary.kinds)
        << " region=" << groupsText(summary.regions) << " bodyInputs="
        << (summary.bodyInputs < 0 ? std::string("-") : std::to_string(summary.bodyInputs))
        << " outputs=" << summary.outputs << " rows=" << joined(summary.referencedRows) << "\n";
    if (!summary.underivedReason.empty()) {
      out << "KSROW_NONE " << name << " " << oneLine(summary.underivedReason) << "\n";
    } else {
      out << "KSROW_PRIMITIVES " << name << " expr=" << joined(summary.exprOps) << " tensor="
          << joined(summary.tensorOps) << " tensorExpanded=" << joined(summary.tensorOpsExpanded);
      if (!summary.exprIncomplete.empty()) out << " exprIncomplete=" << oneLine(summary.exprIncomplete);
      out << "\n";
    }
    if (const DecodeCriticalOp* member = findDecodeCriticalOp(name))
      out << "KSROW_DECODE_CRITICAL " << name << " " << oneLine(decodeCriticalMarkerFields(*member)) << "\n";

    const auto rowLanes = lanesByRow.find(name);
    for (const char* lane : kEveryLane) {
      if (std::find(registered.begin(), registered.end(), lane) == registered.end()) {
        out << "KSROW_LANE " << name << " " << lane << " NOT_IN_ARTIFACT\n";
        continue;
      }
      if (rowLanes == lanesByRow.end()) continue;
      const auto groups = rowLanes->second.find(lane);
      if (groups == rowLanes->second.end()) continue;
      for (const LaneGroup& group : groups->second) {
        out << "KSROW_LANE " << name << " " << lane << " " << group.verdict << " " << joined(group.dtypes);
        if (!group.cause.empty()) out << " cause=" << oneLine(group.cause);
        if (!group.detail.empty()) out << " detail=" << oneLine(group.detail);
        out << "\n";
      }
    }
    // A registered lane that is not in kEveryLane (a lane added without a KernelExprEmitter.h name) still prints.
    if (rowLanes != lanesByRow.end()) {
      for (const auto& lane : rowLanes->second) {
        if (std::find(std::begin(kEveryLane), std::end(kEveryLane), lane.first) != std::end(kEveryLane)) continue;
        for (const LaneGroup& group : lane.second) {
          out << "KSROW_LANE " << name << " " << lane.first << " " << group.verdict << " " << joined(group.dtypes);
          if (!group.cause.empty()) out << " cause=" << oneLine(group.cause);
          if (!group.detail.empty()) out << " detail=" << oneLine(group.detail);
          out << "\n";
        }
      }
    }

    const auto vendors = vendorsByRow.find(name);
    if (vendors == vendorsByRow.end()) {
      out << "KSROW_VENDOR " << name << " NONE\n";
    } else {
      for (const DelegationCensusEntry& entry : vendors->second) {
        const auto dtypes = vendorDtypes.find(name + " " + entry.device + " " + std::to_string(entry.engine));
        out << "KSROW_VENDOR " << name << " " << entry.device << " engine=" << entry.engine << " "
            << delegationCensusStateName(entry.state) << " call=" << entry.api << ":" << entry.entry
            << " dtypes=" << (dtypes == vendorDtypes.end() ? std::string("-") : joined(dtypes->second)) << "\n";
      }
      const auto declines = vendorDeclines.find(name);
      if (declines != vendorDeclines.end())
        for (const DelegationCensusDtypeDeclineEntry& entry : declines->second)
          out << "KSROW_VENDOR_DECLINE " << name << " " << entry.device << " " << entry.dtype << " "
              << oneLine(entry.reason) << "\n";
    }
  }
  if (wholeSet) out << formatDecodeCriticalSummary();
  out << "KSREGISTRY_END rows=" << selected.size() << " body=" << bodies << " recipe=" << recipes << " none=" << none
      << "\n";
  return out.str();
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
