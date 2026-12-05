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

#include <graph/kernelspec/DelegationVendorOpList.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/RowDispatch.h>
// The checkable-only delegation lanes' registrars (RowDispatch.h section 6b): the report calls them so those lanes are
// present whether or not their own file-scope initializer has run, as KernelLaneCoverage.cpp's census does.
#include <graph/kernelspec/AclLaneMetadata.h>
#include <graph/kernelspec/NnapiLaneMetadata.h>

#include <algorithm>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

const std::vector<DataType>& vendorOpListTypes() {
  static const std::vector<DataType> types = [] {
    std::vector<DataType> all;
    for (int kind = 1; kind < kElementKindCount; ++kind) all.push_back(dataTypeOf(static_cast<ElementKind>(kind)));
    all.push_back(DataType::QINT8);
    all.push_back(DataType::QINT16);
    return all;
  }();
  return types;
}

std::string vendorOpListTypeName(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (info.known()) return info.name;
  switch (type) {
    case DataType::QINT8: return "QINT8";
    case DataType::QINT16: return "QINT16";
    default: return "DATATYPE_" + std::to_string(static_cast<int>(type));
  }
}

namespace {

void vendorOpAddOnce(std::vector<DataType>& types, DataType type) {
  if (std::find(types.begin(), types.end(), type) == types.end()) types.push_back(type);
}

bool vendorOpIsSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// `text` as one report field: no whitespace, "-" when empty.
std::string vendorOpField(std::string text) {
  for (char& c : text)
    if (vendorOpIsSpace(c)) c = '_';
  return text.empty() ? std::string("-") : text;
}

// `text` on one line: every whitespace run one space, none at either end.
std::string vendorOpOneLine(const std::string& text) {
  std::string line;
  bool pendingSpace = false;
  for (char c : text) {
    if (vendorOpIsSpace(c)) {
      pendingSpace = !line.empty();
      continue;
    }
    if (pendingSpace) line += ' ';
    pendingSpace = false;
    line += c;
  }
  return line;
}

// `types` comma-separated; `none` when there are none.
std::string vendorOpTypeList(const std::vector<DataType>& types, const char* none) {
  if (types.empty()) return none;
  std::string text;
  for (DataType type : types) text += (text.empty() ? "" : ",") + vendorOpListTypeName(type);
  return text;
}

// The dtypes field of a table token: what its dtype domains and covers declare; "-" when they declare nothing.
std::string vendorOpTableDtypes(const LaneVendorOpEntry& entry) {
  if (entry.computeTypes.empty() && entry.storageTypes.empty()) return "-";
  return vendorOpTypeList(entry.computeTypes, "-") + "/" + vendorOpTypeList(entry.storageTypes, "-");
}

// The dtypes field of a mapping row: a side the row leaves empty constrains nothing.
std::string vendorOpMappingDtypes(const ProgramApiMapping& mapping) {
  return vendorOpTypeList(mapping.computeTypes, "*") + "/" + vendorOpTypeList(mapping.storageTypes, "*");
}

std::string vendorOpApiToken(const std::string& api, int revision) {
  return vendorOpField(api) + "@" + std::to_string(revision);
}

std::string vendorOpApisField(const std::set<std::string>& apis) {
  std::string text;
  for (const std::string& api : apis) text += (text.empty() ? "" : ",") + api;
  return text.empty() ? std::string("-") : text;
}

// One backend's lines and the counters its closing line states.
struct VendorOpBlock {
  static constexpr int kGraphLayer = 0;
  static constexpr int kEagerLayer = 1;

  int layer;
  std::string engine;
  std::string text;
  size_t vendorOps = 0;
  size_t unnamed = 0;
  size_t rejects = 0;
  size_t supplies = 0;

  VendorOpBlock(int blockLayer, const std::string& engineName, const char* kind, const std::string& apis)
      : layer(blockLayer), engine(vendorOpField(engineName)) {
    text = "DELEGATION_BACKEND " + engine + " layer=" + (layer == kGraphLayer ? "GRAPH" : "EAGER") +
           " kind=" + kind + " apis=" + apis + "\n";
  }

  std::string vendorOpLine(const std::string& vendorOp, const std::string& covers, const char* route,
                           const std::string& dtypes) const {
    return "DELEGATION_VENDOR_OP " + engine + ' ' + vendorOpField(vendorOp) + " covers=" + vendorOpField(covers) +
           " route=" + route + " dtypes=" + dtypes + "\n";
  }
  void addVendorOp(const std::string& vendorOp, const std::string& covers, const char* route,
                   const std::string& dtypes) {
    text += vendorOpLine(vendorOp, covers, route, dtypes);
    ++vendorOps;
  }
  void addUnnamed(const std::string& token) {
    text += "DELEGATION_VENDOR_OP_UNNAMED " + engine + ' ' + vendorOpField(token) + "\n";
    ++unnamed;
  }
  void addComposed(const std::string& token, const char* route) {
    text += "DELEGATION_COMPOSED " + engine + ' ' + vendorOpField(token) + " route=" + route + "\n";
  }
  void addReject(const std::string& token, const std::string& reason) {
    const std::string stated = vendorOpOneLine(reason);
    text += "DELEGATION_REJECT " + engine + ' ' + vendorOpField(token) + ' ' +
            (stated.empty() ? std::string("no reason stated") : stated) + "\n";
    ++rejects;
  }
  void addSupply(const std::string& token) {
    text += "DELEGATION_SUPPLY " + engine + ' ' + vendorOpField(token) + "\n";
    ++supplies;
  }

  // One vendor op line per distinct (vendor entry, region, route, dtypes) the rows name, sorted by text.
  void addMappings(const std::vector<ProgramApiMapping>& mappings) {
    std::set<std::string> lines;
    for (const ProgramApiMapping& mapping : mappings)
      lines.insert(vendorOpLine(mapping.api + "/" + mapping.entry + "@" + std::to_string(mapping.revision),
                                "REGION:" + mapping.semantic,
                                mapping.route == ProgramRoute::DELEGATE ? "DELEGATE" : "TRANSLATE",
                                vendorOpMappingDtypes(mapping)));
    for (const std::string& line : lines) {
      text += line;
      ++vendorOps;
    }
  }

  void close() {
    text += "DELEGATION_BACKEND_END " + engine + " vendorOps=" + std::to_string(vendorOps) +
            " unnamed=" + std::to_string(unnamed) + " rejects=" + std::to_string(rejects) +
            " supplies=" + std::to_string(supplies) + "\n";
  }
};

// The block of a registered graph lane of kind `kind`, from its sealed tables and its mapping rows.
VendorOpBlock vendorOpGraphLaneBlock(const RegisteredLaneTables& lane, LaneKind kind) {
  const LaneVendorOpList list = lane.vendorOpList(lane.accessor);
  std::set<std::string> apis;
  for (const ProgramApiMapping& mapping : list.mappings) apis.insert(vendorOpApiToken(mapping.api, mapping.revision));
  VendorOpBlock block(VendorOpBlock::kGraphLayer, lane.engine, laneKindName(kind), vendorOpApisField(apis));
  for (const LaneVendorOpEntry& entry : list.entries) {
    switch (entry.outcome) {
      case VendorOpOutcome::MAP:
      case VendorOpOutcome::EMIT:
        if (entry.vendorOp.empty())
          block.addUnnamed(entry.token);
        else
          block.addVendorOp(entry.vendorOp, entry.token, entry.outcome == VendorOpOutcome::MAP ? "MAP" : "EMIT",
                            vendorOpTableDtypes(entry));
        break;
      case VendorOpOutcome::COMPOSE: block.addComposed(entry.token, "COMPOSE"); break;
      case VendorOpOutcome::EXPAND: block.addComposed(entry.token, "EXPAND"); break;
      case VendorOpOutcome::PRESENTATION: block.addComposed(entry.token, "PRESENTATION"); break;
      case VendorOpOutcome::REJECT: block.addReject(entry.token, entry.reason); break;
      case VendorOpOutcome::SUPPLY: block.addSupply(entry.token); break;
    }
  }
  block.addMappings(list.mappings);
  block.close();
  return block;
}

// The block of an eager vendor, from the mapping rows it registered its helpers for.
VendorOpBlock vendorOpEagerBlock(const EagerVendorMappingTable& table) {
  std::set<std::string> apis;
  for (const DeviceApi& api : table.apis) apis.insert(vendorOpApiToken(api.name, api.revision));
  VendorOpBlock block(VendorOpBlock::kEagerLayer, table.engine, laneKindName(LaneKind::DELEGATION),
                      vendorOpApisField(apis));
  block.addMappings(table.mappings);
  block.close();
  return block;
}

// Appends the block of `lane` to `blocks` when its tables are of kind DELEGATION, and says whether they are. `what`
// names the lane's registry in the error of a lane that cannot be read.
bool appendDelegationLaneBlock(std::vector<VendorOpBlock>& blocks, const RegisteredLaneTables& lane,
                               const char* what) {
  if (lane.traits == nullptr) return false;
  LaneKind kind = LaneKind::UNDECLARED;
  try {
    // The first read builds and seals the lane's tables.
    kind = lane.traits(lane.accessor).kind;
  } catch (const std::exception& e) {
    const std::string message = std::string(what) + " " + lane.engine + " cannot build its tables: " + e.what();
    THROW_EXCEPTION(message.c_str());
  }
  if (kind != LaneKind::DELEGATION) return false;
  if (lane.vendorOpList == nullptr) {
    const std::string message = std::string(what) + " " + lane.engine + " registers no vendor op list reader";
    THROW_EXCEPTION(message.c_str());
  }
  blocks.push_back(vendorOpGraphLaneBlock(lane, kind));
  return true;
}

// The lines of `text`, without their line ends.
std::vector<std::string> vendorOpTextLines(const std::string& text) {
  std::vector<std::string> lines;
  size_t start = 0;
  while (start < text.size()) {
    const size_t stop = text.find('\n', start);
    if (stop == std::string::npos) {
      lines.push_back(text.substr(start));
      break;
    }
    lines.push_back(text.substr(start, stop - start));
    start = stop + 1;
  }
  return lines;
}

// How the blocks one engine's registered lane and its checkable projection print differ: the first line they print
// differently, or their line counts; empty when they print the same list.
std::string vendorOpBlockDifference(const VendorOpBlock& registered, const VendorOpBlock& projection) {
  const std::vector<std::string> real = vendorOpTextLines(registered.text);
  const std::vector<std::string> checkable = vendorOpTextLines(projection.text);
  const size_t common = std::min(real.size(), checkable.size());
  for (size_t line = 0; line < common; ++line)
    if (real[line] != checkable[line])
      return "line " + std::to_string(line + 1) + " of the block: the registered lane prints \"" + real[line] +
             "\" and its checkable projection prints \"" + checkable[line] + "\"";
  if (real.size() == checkable.size()) return std::string();
  return "the registered lane prints " + std::to_string(real.size()) + " lines and its checkable projection " +
         std::to_string(checkable.size());
}

}  // namespace

void noteVendorOpDomainTypes(LaneVendorOpEntry& entry, DataType type, const DtypeDomainEntry& domain) {
  switch (domain.mode) {
    case DtypeDomainMode::NATIVE:
      vendorOpAddOnce(entry.computeTypes, type);
      vendorOpAddOnce(entry.storageTypes, type);
      break;
    case DtypeDomainMode::PROMOTE:
      vendorOpAddOnce(entry.computeTypes, domain.promoteTo);
      vendorOpAddOnce(entry.storageTypes, type);
      break;
    case DtypeDomainMode::STORAGE_ONLY: vendorOpAddOnce(entry.storageTypes, type); break;
    case DtypeDomainMode::UNDECLARED:
    case DtypeDomainMode::REJECT: break;
  }
}

std::string formatDelegationVendorOpListReport() {
  // The checkable-only projections are registered before the walk below reads them.
  sd::graph::ensureAclLaneMetadata();
  sd::graph::ensureNnapiLaneMetadata();
  std::vector<VendorOpBlock> blocks;
  std::set<std::string> registeredEngines;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    registeredEngines.insert(lane.engine);
    appendDelegationLaneBlock(blocks, lane, "delegation lane");
  }
  // A delegation backend this build does not compile (ACL and NNAPI on a host with no SDK) is still a backend: its
  // checkable projection (RowDispatch.h section 6b) expands the one list the real lane's tables expand, so it states
  // the same vendor op list, and that list is printed here under the same grammar. An engine the build registers too
  // is printed once, from the registered lane, and its projection is held to it: the two blocks must print the same
  // lines, so a projection that drifts from the real tables fails the report on the one host that has both.
  const size_t registeredBlocks = blocks.size();
  for (const RegisteredLaneTables& lane : checkableLaneTables()) {
    std::vector<VendorOpBlock> projection;
    const bool delegation = appendDelegationLaneBlock(projection, lane, "checkable delegation lane");
    if (registeredEngines.count(lane.engine) == 0) {
      if (delegation) blocks.push_back(projection.front());
      continue;
    }
    const VendorOpBlock* registered = nullptr;
    for (size_t index = 0; index < registeredBlocks; ++index)
      if (blocks[index].engine == vendorOpField(lane.engine)) registered = &blocks[index];
    if (registered == nullptr && !delegation) continue;
    std::string difference;
    if (registered == nullptr)
      difference = "only its checkable projection is a delegation lane";
    else if (!delegation)
      difference = "only the registered lane is a delegation lane";
    else
      difference = vendorOpBlockDifference(*registered, projection.front());
    if (!difference.empty()) {
      const std::string message = "delegation lane " + lane.engine +
                                  ": its checkable projection states another vendor op list than the registered tables: " +
                                  difference;
      THROW_EXCEPTION(message.c_str());
    }
  }
  // A vendor may register several mapping tables under one engine name; the engine is the backend.
  std::map<std::string, EagerVendorMappingTable> vendors;
  for (const EagerVendorMappingTable& table : eagerDelegationMappingTables()) {
    EagerVendorMappingTable& vendor = vendors[table.engine];
    vendor.engine = table.engine;
    vendor.mappings.insert(vendor.mappings.end(), table.mappings.begin(), table.mappings.end());
    vendor.apis.insert(vendor.apis.end(), table.apis.begin(), table.apis.end());
  }
  for (const auto& vendor : vendors) blocks.push_back(vendorOpEagerBlock(vendor.second));
  std::stable_sort(blocks.begin(), blocks.end(), [](const VendorOpBlock& a, const VendorOpBlock& b) {
    return a.layer != b.layer ? a.layer < b.layer : a.engine < b.engine;
  });
  std::string report;
  for (const VendorOpBlock& block : blocks) report += block.text;
  report += "DELEGATION_OPLIST_END backends=" + std::to_string(blocks.size()) + "\n";
  return report;
}

}  // namespace kernelspec
}  // namespace sd
