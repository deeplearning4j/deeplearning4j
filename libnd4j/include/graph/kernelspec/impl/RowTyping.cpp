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
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/CensusProbeScope.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/IntegralPromotedComputeType.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowTyping.h>

#include <atomic>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace sd {
namespace kernelspec {

namespace {

// Exact original body of KernelExprEmitter.cpp's nativeFloatCompute(storage).
DataType nativeFloatCompute(DataType storage) { return doubleOrFloat32Accumulator(storage); }

// Exact original body of KernelExprEmitter.cpp's promotedCompute(inputTypes, outputType).
DataType promotedCompute(const std::vector<DataType>& inputTypes, DataType outputType) {
  DataType compute = doubleOrFloat32Accumulator(outputType);
  for (DataType input : inputTypes) {
    if (doubleOrFloat32Accumulator(input) == DataType::DOUBLE) compute = DataType::DOUBLE;
  }
  return compute;
}

bool isFloatingNarrowing(DataType candidate, DataType reference) {
  if (!DataTypeUtils::isR(candidate) || !DataTypeUtils::isR(reference)) return false;
  if (candidate == reference) return false;
  return DataTypeUtils::resultType(candidate, reference) != candidate;
}

bool isIntegralNarrowing(DataType candidate, DataType reference) {
  if (candidate == reference) return false;
  const bool candInt = DataTypeUtils::isZ(candidate) || candidate == DataType::BOOL;
  const bool refInt = DataTypeUtils::isZ(reference) || reference == DataType::BOOL;
  if (!candInt || !refInt) return false;
  return elementTypeInfo(candidate).valueBits < elementTypeInfo(reference).valueBits;
}

struct RuntimeFindingLedger {
  // Production dispatches audited: a dispatch made under KernelSpecCensusProbeScope (the catalog report's own
  // probing) is audited but not counted, so the report's ROW_TYPING_SUMMARY does not count its own work and two
  // reports with no production dispatch between them render the same text.
  std::atomic<size_t> dispatchesChecked{0};
  std::mutex mutex;
  std::unordered_set<std::string> seenKeys;
  std::vector<RowTypingFinding> findings;
};

RuntimeFindingLedger& runtimeLedger() {
  static RuntimeFindingLedger ledger;
  return ledger;
}

// Stack-linked path for recursive matmulParts so clean dispatches allocate zero strings
// and take zero locks; materialized only when a finding is actually recorded.
struct DispatchPath {
  const DispatchPath* parent = nullptr;
  const RowDispatch* node = nullptr;
  int partIndex = -1;
};

std::string formatDispatchPath(const DispatchPath& path) {
  std::string out;
  if (path.parent != nullptr) {
    out = formatDispatchPath(*path.parent);
    out += ".part[";
    out += std::to_string(path.partIndex);
    out += "]/";
  }
  const RowDispatch& d = *path.node;
  if (d.row != nullptr && !d.row->name.empty()) {
    out += d.row->name;
  } else if (!d.slot.opName.empty()) {
    out += d.slot.opName;
  } else {
    out += "<unnamed>";
  }
  return out;
}

void recordRuntimeFinding(const DispatchPath& path, const char* field, const char* kind, const std::string& detail) {
  const std::string rowName = formatDispatchPath(path);
  auto& ledger = runtimeLedger();
  std::string key;
  key.reserve(rowName.size() + detail.size() + 32);
  key += rowName;
  key += '|';
  key += field;
  key += '|';
  key += kind;
  key += '|';
  key += detail;
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lock(ledger.mutex);
    if (ledger.seenKeys.insert(std::move(key)).second) {
      ledger.findings.push_back({rowName, field, kind, detail});
      inserted = true;
    }
  }
  if (inserted) {
    DSP_DIAG(COMPILE, "ROW_TYPING_REPORT [%s] row=%s field=%s: %s", kind, rowName.c_str(), field, detail.c_str());
  }
}

// Pure report-mode audit: NEVER mutates `dispatch`, takes NO mutex and builds NO strings on a clean dispatch.
void auditDispatchTree(const RowDispatch& dispatch, const DispatchPath* parent, int partIndex) {
  if (dispatch.kind == RowProgramKind::NATIVE || !dispatch.nativeReason.empty()) return;

  // The same rule recordCentralLaneEvidence and recordDelegationDecline follow (CensusProbeScope.h): the report's own
  // probing is never counted as production work. The findings below are still recorded, keyed and deduplicated.
  if (!kernelSpecCensusProbeActive()) runtimeLedger().dispatchesChecked.fetch_add(1, std::memory_order_relaxed);
  const DispatchPath here{parent, &dispatch, partIndex};

  // 1. Check dispatch.storage (must never stay UNKNOWN on a non-NATIVE dispatch).
  if (dispatch.storage == DataType::UNKNOWN) {
    recordRuntimeFinding(here, "dispatch.storage", "UNKNOWN",
                         std::string("kind=") + rowProgramKindName(dispatch.kind) + " left dispatch.storage=UNKNOWN");
  }

  // 2. Check dispatch.compute (must never stay UNKNOWN on a non-NATIVE dispatch).
  if (dispatch.compute == DataType::UNKNOWN) {
    recordRuntimeFinding(here, "dispatch.compute", "UNKNOWN",
                         std::string("kind=") + rowProgramKindName(dispatch.kind) + " left dispatch.compute=UNKNOWN");
  }

  // 3. MAP rows bypass bindTypes via planMap: verify map.invocation.compute/storage and widen-only.
  if (dispatch.kind == RowProgramKind::MAP && dispatch.map.admitted()) {
    const auto& inv = dispatch.map.invocation;
    if (inv.compute == DataType::UNKNOWN) {
      recordRuntimeFinding(here, "map.invocation.compute", "UNKNOWN", "MAP invocation compute is UNKNOWN");
    }
    if (inv.storage == DataType::UNKNOWN) {
      recordRuntimeFinding(here, "map.invocation.storage", "UNKNOWN", "MAP invocation storage is UNKNOWN");
    }
    const bool isStorageRule = inv.signature != nullptr && inv.signature->compute == KernelComputeType::STORAGE;
    if (!isStorageRule && inv.compute != DataType::UNKNOWN && inv.valueStorage != DataType::UNKNOWN) {
      if (isFloatingNarrowing(inv.compute, inv.valueStorage)) {
        recordRuntimeFinding(here, "map.invocation.compute", "NARROWING",
                             "compute=" + DataTypeUtils::asString(inv.compute) +
                                 " narrows valueStorage=" + DataTypeUtils::asString(inv.valueStorage));
      }
      if (inv.signature != nullptr &&
          (inv.signature->compute == KernelComputeType::INTEGRAL ||
           inv.signature->compute == KernelComputeType::INTEGRAL_AGGREGATE) &&
          isIntegralNarrowing(inv.compute, integralPromotedComputeType(inv.valueStorage))) {
        recordRuntimeFinding(
            here, "map.invocation.compute", "NARROWING",
            "compute=" + DataTypeUtils::asString(inv.compute) + " narrows promoted integral type " +
                DataTypeUtils::asString(integralPromotedComputeType(inv.valueStorage)));
      }
    }
  }

  // 4. General widen-only check on dispatch.compute vs dispatch.storage (excluding explicit STORAGE rows).
  const bool explicitStorageCompute =
      dispatch.kind == RowProgramKind::MAP && dispatch.map.admitted() &&
      dispatch.map.invocation.signature != nullptr &&
      dispatch.map.invocation.signature->compute == KernelComputeType::STORAGE;
  if (!explicitStorageCompute && dispatch.compute != DataType::UNKNOWN && dispatch.storage != DataType::UNKNOWN) {
    if (isFloatingNarrowing(dispatch.compute, dispatch.storage)) {
      recordRuntimeFinding(here, "dispatch.compute", "NARROWING",
                           "compute=" + DataTypeUtils::asString(dispatch.compute) +
                               " narrows storage=" + DataTypeUtils::asString(dispatch.storage));
    }
  }

  // 5. Family-specific contract fields (including `->compute =` / `.work =` forms noted in WU-0.1).
  if (dispatch.kind == RowProgramKind::NORM && dispatch.norm.supported()) {
    if (dispatch.norm.accumulatorType == DataType::UNKNOWN) {
      recordRuntimeFinding(here, "norm.accumulatorType", "UNKNOWN", "supported NormContract has UNKNOWN accumulatorType");
    } else if (dispatch.norm.outputType != DataType::UNKNOWN &&
               isFloatingNarrowing(dispatch.norm.accumulatorType, dispatch.norm.outputType)) {
      recordRuntimeFinding(here, "norm.accumulatorType", "NARROWING",
                           "norm.accumulatorType=" + DataTypeUtils::asString(dispatch.norm.accumulatorType) +
                               " narrows norm.outputType=" + DataTypeUtils::asString(dispatch.norm.outputType));
    }
  }

  if (dispatch.kind == RowProgramKind::LINALG && dispatch.linalg.supported()) {
    if (dispatch.linalg.storage == DataType::UNKNOWN) {
      recordRuntimeFinding(here, "linalg.storage", "UNKNOWN", "supported LinalgContract has UNKNOWN storage");
    }
    if (dispatch.linalg.work == DataType::UNKNOWN) {
      recordRuntimeFinding(here, "linalg.work", "UNKNOWN", "supported LinalgContract has UNKNOWN work type");
    } else if (dispatch.linalg.storage != DataType::UNKNOWN &&
               isFloatingNarrowing(dispatch.linalg.work, dispatch.linalg.storage)) {
      recordRuntimeFinding(here, "linalg.work", "NARROWING",
                           "linalg.work=" + DataTypeUtils::asString(dispatch.linalg.work) +
                               " narrows linalg.storage=" + DataTypeUtils::asString(dispatch.linalg.storage));
    }
  }

  // 6. Recurse into staged composite parts (matmulParts / RowGraph parts).
  for (size_t p = 0; p < dispatch.matmulParts.size(); ++p) {
    auditDispatchTree(dispatch.matmulParts[p], &here, static_cast<int>(p));
  }
}

}  // namespace

DataType integralAccumulateComputeType(const std::vector<DataType>& inputTypes, DataType valueStorage) {
  DataType acc = DataType::UNKNOWN;
  for (DataType input : inputTypes) {
    if (!DataTypeUtils::isZ(input) && input != DataType::BOOL) continue;
    const DataType promoted = integralPromotedComputeType(input);
    acc = acc == DataType::UNKNOWN ? promoted : DataTypeUtils::resultType(acc, promoted);
  }
  if (acc == DataType::UNKNOWN) {
    acc = (DataTypeUtils::isZ(valueStorage) || valueStorage == DataType::BOOL)
              ? integralPromotedComputeType(valueStorage)
              : DataType::INT32;
  }
  return acc;
}

DataType resolveKernelComputeType(KernelComputeType rule, const std::vector<DataType>& inputTypes,
                                  DataType outputType, DataType valueStorage) {
  switch (rule) {
    case KernelComputeType::NATIVE_FLOAT:
      return nativeFloatCompute(valueStorage);
    case KernelComputeType::DOUBLE:
      return DataType::DOUBLE;
    case KernelComputeType::OUTPUT:
      return DataTypeUtils::isR(outputType) ? nativeFloatCompute(outputType)
                                            : integralPromotedComputeType(outputType);
    case KernelComputeType::INTEGRAL:
      return integralPromotedComputeType(valueStorage);
    case KernelComputeType::PROMOTED:
      return promotedCompute(inputTypes, outputType);
    case KernelComputeType::OUTPUT_AGGREGATE:
      return doubleOrFloat32Accumulator(outputType);
    case KernelComputeType::INTEGRAL_ACCUMULATE:
      return integralAccumulateComputeType(inputTypes, valueStorage);
    case KernelComputeType::STORAGE:
      return valueStorage;
    case KernelComputeType::INTEGRAL_AGGREGATE:
      return integralPromotedComputeType(valueStorage);
  }
  return valueStorage;
}

DataType resolvePositionIndexType(LongType maxElements, bool allowInt32) {
  if (allowInt32 && maxElements >= 0 &&
      maxElements <= static_cast<LongType>(std::numeric_limits<int32_t>::max())) {
    return DataType::INT32;
  }
  return DataType::INT64;
}

void applyRowTyping(const RowDispatch& dispatch) { auditDispatchTree(dispatch, nullptr, -1); }

RowTypingReport runCatalogRowTypingReport() {
  RowTypingReport report;
  const auto& registry = KernelSpecRegistry::getInstance();
  const auto specs = registry.all();
  report.rowsChecked = specs.size();

  // Static audit of every registered row's declared dtype signatures via resolveKernelComputeType.
  for (const KernelSpec* spec : specs) {
    if (spec == nullptr) continue;
    for (size_t sIdx = 0; sIdx < spec->signatures.size(); ++sIdx) {
      const KernelTypeSignature& sig = spec->signatures[sIdx];
      ++report.signaturesChecked;
      for (const auto& bitEntry : kernelDTypeBitNames()) {
        const uint32_t bit = bitEntry.first;
        const DataType dt = kernelDTypeBitToDataType(bit);
        if (dt == DataType::UNKNOWN) continue;
        std::vector<DataType> inputs;
        bool applicable = true;
        if (sig.inputs.empty()) {
          if ((sig.output & bit) == 0) applicable = false;
        } else {
          if ((sig.inputs[0] & bit) == 0) applicable = false;
          for (uint32_t mask : sig.inputs) {
            if ((mask & bit) != 0) {
              inputs.push_back(dt);
            } else {
              DataType fallback = DataType::UNKNOWN;
              for (const auto& candidate : kernelDTypeBitNames()) {
                if ((mask & candidate.first) != 0) {
                  fallback = kernelDTypeBitToDataType(candidate.first);
                  break;
                }
              }
              inputs.push_back(fallback);
            }
          }
        }
        if (!applicable) continue;
        DataType outType = dt;
        if (sig.outputRule != KernelOutputRule::SAME_AS_INPUT0 && (sig.output & bit) == 0) {
          outType = DataType::UNKNOWN;
          for (const auto& candidate : kernelDTypeBitNames()) {
            if ((sig.output & candidate.first) != 0) {
              outType = kernelDTypeBitToDataType(candidate.first);
              break;
            }
          }
        }
        const DataType valueStorage = inputs.empty() ? outType : inputs[0];
        const DataType resolved = resolveKernelComputeType(sig.compute, inputs, outType, valueStorage);
        if (resolved == DataType::UNKNOWN) {
          ++report.unknownCount;
          report.findings.push_back(
              {spec->name, "signature[" + std::to_string(sIdx) + "].compute", "UNKNOWN",
               "resolveKernelComputeType returned UNKNOWN for dtype=" + DataTypeUtils::asString(dt)});
        } else if (sig.compute != KernelComputeType::STORAGE && isFloatingNarrowing(resolved, valueStorage)) {
          ++report.narrowingCount;
          report.findings.push_back(
              {spec->name, "signature[" + std::to_string(sIdx) + "].compute", "NARROWING",
               "resolved compute=" + DataTypeUtils::asString(resolved) +
                   " narrows valueStorage=" + DataTypeUtils::asString(valueStorage)});
        } else if (sig.compute == KernelComputeType::INTEGRAL_ACCUMULATE && isIntegralNarrowing(resolved, valueStorage)) {
          ++report.narrowingCount;
          report.findings.push_back(
              {spec->name, "signature[" + std::to_string(sIdx) + "].compute", "NARROWING",
               "INTEGRAL_ACCUMULATE resolved=" + DataTypeUtils::asString(resolved) +
                   " narrows valueStorage=" + DataTypeUtils::asString(valueStorage)});
        }
      }
    }
  }

  // Merge runtime findings observed during dispatchSlot / dispatchRowGraph.
  {
    auto& ledger = runtimeLedger();
    report.dispatchesChecked = ledger.dispatchesChecked.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(ledger.mutex);
    for (const RowTypingFinding& finding : ledger.findings) {
      if (finding.kind == "UNKNOWN") ++report.unknownCount;
      if (finding.kind == "NARROWING") ++report.narrowingCount;
      report.findings.push_back(finding);
    }
  }
  return report;
}

std::string formatCatalogRowTypingReport(const RowTypingReport& report) {
  std::ostringstream out;
  out << "ROW_TYPING_SUMMARY rows=" << report.rowsChecked << " signatures=" << report.signaturesChecked
      << " dispatches=" << report.dispatchesChecked << " unknown=" << report.unknownCount
      << " narrowing=" << report.narrowingCount << "\n";
  for (const RowTypingFinding& finding : report.findings) {
    out << "ROW_TYPING_FINDING kind=" << finding.kind << " row=" << finding.rowName << " field=" << finding.field
        << " detail=\"" << finding.detail << "\"\n";
  }
  return out.str();
}

}  // namespace kernelspec
}  // namespace sd
