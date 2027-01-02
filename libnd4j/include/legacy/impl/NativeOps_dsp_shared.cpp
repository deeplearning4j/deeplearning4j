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

//
// Platform-agnostic NativeOps DSP entry points.
//
// These functions are trivial accessors on NativeDynamicShapePlan that have
// identical implementations on CPU and CUDA builds. Keeping them in
// legacy/impl/ means there is exactly one definition shared between both
// backends (BuildCPU.cmake and MainBuildFlow.cmake both glob
// ./include/legacy/impl/*.cpp into the source list).
//

#include <config.h>
#include <dsp/NativeOpsDsp.h>
#include <execution/ExpertStreamStore.h>
#include <array/DataTypeUtils.h>
#include <execution/LaunchContext.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <legacy/NativeOps.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendNames.h>
#include <graph/SdnbReader.h>
#include <graph/SdzReader.h>
#include <graph/kernelspec/DecodeCriticalOps.h>
#include <graph/kernelspec/DelegationVendorOpList.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/DeviceTypeLegalization.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/NativeIdentityMaskReport.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecConsistency.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/LibrarySemanticsProbe.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/dispatch/OpCoverageLedger.h>
#include <graph/dispatch/CoverageSweepFingerprint.h>
#include <graph/kernelspec/OperandTypeSample.h>
#include <graph/kernelspec/ProgramApiMappingCheck.h>
#include <graph/kernelspec/ProgramPrimitives.h>
#include <graph/kernelspec/ReduceContract.h>
#if defined(HAVE_VULKAN) && HAVE_VULKAN
#include <system/config/VulkanConfig.h>
#endif
#include <graph/kernelspec/WrittenInputPublishOrder.h>
#include <graph/levelzero/LevelZeroDeviceProfile.h>
#include <graph/levelzero/LevelZeroLaneAdmission.h>
#include <graph/levelzero/LevelZeroReplayHandle.h>
#include <graph/reference/DelegationValueSweep.h>
#include <graph/reference/KernelPrimitiveConformance.h>
#include <graph/reference/KernelPrimitiveLaneProbe.h>
#include <graph/reference/KernelSpecRowRegistry.h>
#include <graph/reference/LeafEnvelope.h>
#include <graph/reference/ReferenceArithmetic.h>
#include <graph/reference/ReferenceKernelLane.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <graph/reference/ReferenceValue.h>
#include <ops/declarable/OpRegistrator.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/dispatch/CoverageCellRoutePolicy.h>
#include <system/Environment.h>
#ifdef SD_TPU
#include <graph/tpu/StableHloKernelExprEmitter.h>
#endif

#if HAVE_OPENVINO
#include <graph/cpu/OpenVinoGraphBackend.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using sd::graph::NativeDynamicShapePlan;

namespace {

struct LoadedModelHandle {
  sd::graph::SdnbReader::LoadedModel model;
  sd::graph::SdnbReader* sdnbReader = nullptr;
  sd::graph::SdzReader* sdzReader = nullptr;

  ~LoadedModelHandle() {
    delete sdnbReader;
    delete sdzReader;
  }
};

void setDspNativeError(int code, const std::string& message) {
  auto* error = sd::LaunchContext::defaultContext()->errorReference();
  error->setErrorCode(code);
  error->setErrorMessage(message.c_str());
}

// Same convention as OpCoverageLedger.cpp's jsonEscape: one escaper for
// every JSON string this file emits, so kernelSpecContractReport and the
// coverage ledger never drift on what counts as a safe JSON string.
std::string jsonEscape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 2);
  out += '"';
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
  return out;
}

// A JSON number for a ScalarParamSpec default: finite values render as the
// plain literal; NaN/Infinity (not valid JSON tokens) render as the quoted
// string a reader must special-case, instead of emitting invalid JSON.
std::string jsonScalarDefault(double value) {
  if (std::isnan(value)) return jsonEscape("NaN");
  if (std::isinf(value)) return jsonEscape(value < 0 ? "-Infinity" : "Infinity");
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

// One DataType as {"code":<DataTypeUtils::asInt ordinal>,"name":<asString>}.
std::string jsonDataType(sd::DataType dt) {
  std::ostringstream out;
  out << "{\"code\":" << sd::DataTypeUtils::asInt(dt) << ",\"name\":" << jsonEscape(sd::DataTypeUtils::asString(dt))
      << '}';
  return out.str();
}

// Every DataType KernelDTypeMask `mask` admits, as a JSON array of
// jsonDataType() entries -- decoded through kernelDTypeBitNames()/
// kernelDTypeBitToDataType() (KernelLaneCoverage.h), the one bit<->DataType
// table the census itself uses, never a second one kept here.
std::string jsonDtypeSet(uint32_t mask) {
  std::ostringstream out;
  out << '[';
  bool first = true;
  for (const auto& bit : sd::kernelspec::kernelDTypeBitNames()) {
    if ((mask & bit.first) == 0) continue;
    const sd::DataType dt = sd::kernelspec::kernelDTypeBitToDataType(bit.first);
    if (dt == sd::DataType::UNKNOWN) continue;
    if (!first) out << ',';
    first = false;
    out << jsonDataType(dt);
  }
  out << ']';
  return out.str();
}

// The 0-based positions set in a KernelTypeSignature predicateInputs/
// indexInputs bit mask, as a JSON array of ints.
std::string jsonPositionSet(uint32_t mask) {
  std::ostringstream out;
  out << '[';
  bool first = true;
  for (int i = 0; i < 32; ++i) {
    if ((mask & (1u << i)) == 0) continue;
    if (!first) out << ',';
    first = false;
    out << i;
  }
  out << ']';
  return out.str();
}

std::string jsonStringArray(const std::vector<std::string>& values) {
  std::ostringstream out;
  out << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonEscape(values[i]);
  }
  out << ']';
  return out.str();
}

std::string jsonInt64Array(const std::vector<sd::LongType>& values) {
  std::ostringstream out;
  out << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out << ',';
    out << values[i];
  }
  out << ']';
  return out.str();
}

// One KernelTypeSignature variant: KernelSpec.h's own field-by-field
// contract (see KernelSpec.cpp's "spec name=..." report for the same
// fields rendered as the older diagnostic text format this mirrors).
std::string jsonSignature(const sd::kernelspec::KernelTypeSignature& sig) {
  std::ostringstream out;
  out << "{\"inputs\":[";
  for (size_t j = 0; j < sig.inputs.size(); ++j) {
    if (j != 0) out << ',';
    out << jsonDtypeSet(sig.inputs[j]);
  }
  out << "],\"sameInputTypes\":" << (sig.sameInputTypes ? "true" : "false")
      << ",\"output\":" << jsonDtypeSet(sig.output)
      << ",\"outputRule\":" << jsonEscape(sd::kernelspec::kernelOutputRuleName(sig.outputRule))
      << ",\"compute\":" << jsonEscape(sd::kernelspec::kernelComputeTypeName(sig.compute))
      << ",\"independentOutputType\":" << (sig.independentOutputType ? "true" : "false")
      << ",\"bodyDescribes\":" << (sig.bodyDescribes ? "true" : "false")
      << ",\"predicateInputs\":" << jsonPositionSet(sig.predicateInputs)
      << ",\"indexInputs\":" << jsonPositionSet(sig.indexInputs) << ",\"note\":" << jsonEscape(sig.note) << '}';
  return out.str();
}

std::string jsonScalarParam(const sd::kernelspec::ScalarParamSpec& scalar) {
  std::ostringstream out;
  out << "{\"name\":" << jsonEscape(scalar.name) << ",\"tArgIndex\":" << scalar.tArgIndex
      << ",\"defaultValue\":" << jsonScalarDefault(scalar.defaultValue)
      << ",\"required\":" << (scalar.required ? "true" : "false")
      << ",\"exactCompare\":" << (scalar.exactCompare ? "true" : "false")
      << ",\"lengthRatioNumeratorInput\":" << scalar.lengthRatioNumeratorInput
      << ",\"lengthRatioDenominatorInput\":" << scalar.lengthRatioDenominatorInput
      << ",\"boundGroupSize\":" << scalar.boundGroupSize << '}';
  return out.str();
}

std::string jsonIArgParam(const sd::kernelspec::IArgParamSpec& iarg) {
  std::ostringstream out;
  out << "{\"name\":" << jsonEscape(iarg.name) << ",\"iArgIndex\":" << iarg.iArgIndex
      << ",\"defaultValue\":" << iarg.defaultValue << ",\"isLayoutArg\":" << (iarg.isLayoutArg ? "true" : "false")
      << '}';
  return out.str();
}

std::string jsonLiteralIntInput(const sd::kernelspec::LiteralIntInputSpec& lit) {
  std::ostringstream out;
  out << "{\"operandIndex\":" << lit.operandIndex << ",\"values\":" << jsonInt64Array(lit.values)
      << ",\"dtype\":" << jsonDataType(lit.dtype) << ",\"shape\":" << jsonInt64Array(lit.shape)
      << ",\"atProbeDType\":" << (lit.atProbeDType ? "true" : "false") << '}';
  return out.str();
}

// The output count a row's operation declares: the registered op descriptor's
// own count for a CANONICAL row (-1 when the count is decided per call -- see
// outputCountIsRuntime in jsonKernelSpec), else the row's own multi-output
// body / member-row list, else one. The descriptor is the same authority
// DerivedDelegationHelper's declared output count reads, so an eager vendor's
// arity check and this export never state two counts.
int contractDeclaredOutputCount(const sd::kernelspec::KernelSpec* spec) {
  if (spec->identity == sd::kernelspec::KernelIdentityKind::CANONICAL) {
    auto* op = sd::ops::OpRegistrator::getInstance().getOperation(spec->name.c_str());
    if (op != nullptr && op->getOpDescriptor() != nullptr) return op->getOpDescriptor()->getNumberOfOutputs();
  }
  if (!spec->reduceOutputRows.empty()) return static_cast<int>(spec->reduceOutputRows.size());
  if (!spec->outputs.empty()) return static_cast<int>(spec->outputs.size());
  return 1;
}

// One multi-output body output: which input supplies output k's shape/storage
// type and whether its per-element values are summed over the broadcast axes
// (a parameter gradient). An empty `outputs` array means one output over the
// index space.
std::string jsonOutputSpec(const sd::kernelspec::KernelOutputSpec& output) {
  std::ostringstream out;
  out << "{\"likeInput\":" << output.likeInput
      << ",\"sumsBroadcastAxes\":" << (output.sumsBroadcastAxes ? "true" : "false") << '}';
  return out.str();
}

// A REDUCTION row's argument convention (ReduceArgSpec) and member rows, or
// null for every other category.
std::string jsonReduceArgs(const sd::kernelspec::KernelSpec* spec) {
  if (spec->category != sd::kernelspec::KernelCategory::REDUCTION) return "null";
  std::ostringstream out;
  out << "{\"axes\":" << jsonEscape(sd::kernelspec::reduceAxesArgName(spec->reduceArgs.axes))
      << ",\"keepDims\":" << jsonEscape(sd::kernelspec::reduceKeepDimsArgName(spec->reduceArgs.keepDims))
      << ",\"emptyAxesIsIdentity\":" << (spec->reduceArgs.emptyAxesIsIdentity ? "true" : "false")
      << ",\"biasCorrectedArg\":" << (spec->reduceArgs.biasCorrectedArg ? "true" : "false")
      << ",\"expansion\":" << jsonEscape(sd::kernelspec::reduceExpansionName(spec->reduceArgs.expansion))
      << ",\"outputRows\":" << jsonStringArray(spec->reduceOutputRows) << '}';
  return out.str();
}

// A variadic fold row's types. The row's `signatures` is empty by validation
// (KernelSpec.cpp: a variadic fold describes its types per arity), so this is
// the only place its dtypes live. Each declared signature family is a function
// of the arity; it is rendered at the row's minimum arity and one past it, so a
// reader sees both the fixed leading positions and how the family extends.
std::string jsonVariadic(const sd::kernelspec::KernelSpec* spec) {
  if (!spec->variadicFold) return "null";
  std::ostringstream out;
  out << "{\"minInputs\":" << spec->minVariadicInputs << ",\"signatures\":[";
  bool first = true;
  for (size_t f = 0; f < spec->variadicSignatures.size(); ++f) {
    for (int32_t arity = spec->minVariadicInputs; arity <= spec->minVariadicInputs + 1; ++arity) {
      if (!first) out << ',';
      first = false;
      out << "{\"family\":" << f << ",\"arity\":" << arity
          << ",\"signature\":" << jsonSignature(spec->variadicSignatures[f](arity)) << '}';
    }
  }
  out << "]}";
  return out.str();
}

// The row's output-type argument (nativeCoverageOutputTypeArgument), or null: the integer argument whose value native's
// shape function returns as output 0's type. `iArgIndex` is its position in the call's IArgs; `codes` its own type
// codec (IArgParamSpec::codeOfType) over every census dtype it encodes, as {code, type} pairs, or null when its value
// is a DataType code (DataTypeUtils::asInt -- the code jsonDataType reports).
std::string jsonOutputTypeArgument(const sd::kernelspec::KernelSpec* spec) {
  const int position = sd::kernelspec::nativeCoverageOutputTypeArgument(spec);
  if (position < 0 || static_cast<size_t>(position) >= spec->iArgDefaults.size()) return "null";
  const sd::kernelspec::IArgParamSpec& argument = spec->iArgDefaults[static_cast<size_t>(position)];
  std::ostringstream out;
  out << "{\"name\":" << jsonEscape(argument.name) << ",\"iArgIndex\":" << argument.iArgIndex << ",\"codes\":";
  if (!argument.hasTypeCodec()) {
    out << "null";
  } else {
    out << '[';
    bool first = true;
    for (const auto& bit : sd::kernelspec::kernelDTypeBitNames()) {
      const sd::DataType type = sd::kernelspec::kernelDTypeBitToDataType(bit.first);
      if (type == sd::DataType::UNKNOWN) continue;
      const sd::LongType code = argument.codeOfType(type);
      if (code < 0) continue;
      if (!first) out << ',';
      first = false;
      out << "{\"code\":" << code << ",\"type\":" << jsonDataType(type) << '}';
    }
    out << ']';
  }
  out << '}';
  return out.str();
}

// One KernelSpec row: name/aliases/identity/category plus every signature
// variant and scalar/iArg/literal-int parameter, built from one walk of
// KernelSpecRegistry::all() -- the single source kernelSpecContractReport
// below reads, never a second hand-maintained catalog.
//
// Beyond the signatures, the row states what a translation backend needs for a
// row that has none (a variadic fold, a body-less CANONICAL row):
//   dtypes               effectiveKernelSpecDtypes(spec): the one dtype universe
//                        every coverage sweep and admission uses;
//   numOutputs           the op's declared output count (-1: decided per call),
//                        outputCountIsRuntime, outputs (per-output shape rule);
//   alignments           how each input lines up with the index space (empty:
//                        every input TRAILING), indexSpaceInput;
//   reduceArgs           the REDUCTION argument convention, else null;
//   variadic             the fold's minimum arity and its per-arity signatures;
//   outputTypeArgument   the integer argument that names output 0's type, else null.
std::string jsonKernelSpec(const sd::kernelspec::KernelSpec* spec) {
  std::ostringstream out;
  out << "{\"name\":" << jsonEscape(spec->name) << ",\"aliases\":" << jsonStringArray(spec->aliases)
      << ",\"identity\":" << jsonEscape(sd::kernelspec::kernelIdentityKindName(spec->identity))
      << ",\"category\":" << jsonEscape(sd::kernelspec::kernelCategoryName(spec->category))
      << ",\"descriptorHash\":" << spec->descriptorHash << ",\"legacyFamily\":" << spec->legacyFamily
      << ",\"legacyOpNum\":" << spec->legacyOpNum << ",\"numInputs\":" << spec->numInputs
      << ",\"hasBody\":" << (spec->hasBody ? "true" : "false") << ",\"signatures\":[";
  for (size_t i = 0; i < spec->signatures.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonSignature(spec->signatures[i]);
  }
  // The FP8 tuples native's legalization carries onto the row's own signatures, by the one derivation admission
  // reads (Fp8LegalizedCall.h). Appended, so a tuple an own signature covers resolves as before.
  for (const sd::kernelspec::KernelTypeSignature& legalized : sd::kernelspec::nativeLegalizedContractSignatures(spec))
    out << ',' << jsonSignature(legalized);
  out << "],\"scalars\":[";
  for (size_t i = 0; i < spec->scalars.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonScalarParam(spec->scalars[i]);
  }
  out << "],\"iArgs\":[";
  for (size_t i = 0; i < spec->iArgDefaults.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonIArgParam(spec->iArgDefaults[i]);
  }
  out << "],\"literalIntInputs\":[";
  for (size_t i = 0; i < spec->literalIntInputs.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonLiteralIntInput(spec->literalIntInputs[i]);
  }
  const int numOutputs = contractDeclaredOutputCount(spec);
  const bool outputCountIsRuntime =
      numOutputs < 0 || spec->variadicArityRule != sd::kernelspec::VariadicArityRule::NONE;
  out << "],\"dtypes\":" << jsonDtypeSet(sd::kernelspec::effectiveKernelSpecDtypes(spec))
      << ",\"numOutputs\":" << numOutputs << ",\"outputCountIsRuntime\":" << (outputCountIsRuntime ? "true" : "false")
      << ",\"outputs\":[";
  for (size_t i = 0; i < spec->outputs.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonOutputSpec(spec->outputs[i]);
  }
  out << "],\"alignments\":[";
  for (size_t i = 0; i < spec->alignments.size(); ++i) {
    if (i != 0) out << ',';
    out << jsonEscape(sd::kernelspec::kernelOperandAlignmentName(spec->alignments[i]));
  }
  // ADR-0194 6e: the row's census samples -- its own operand shapes and each alternative set's (a set may state a
  // longer call) -- and how many RowGraphs it declares, so a caller resolves the census cell of the call it makes
  // (KernelSpecContract#censusCellOfCall) instead of naming one by hand.
  const auto shapeList = [](const auto& shapes) {
    std::ostringstream list;
    list << '[';
    for (size_t s = 0; s < shapes.size(); ++s) {
      if (s != 0) list << ',';
      list << '[';
      for (size_t d = 0; d < shapes[s].size(); ++d) {
        if (d != 0) list << ',';
        list << shapes[s][d];
      }
      list << ']';
    }
    list << ']';
    return list.str();
  };
  int rowGraphs = spec->composite != nullptr ? 1 : 0;
  for (const auto* graph : spec->compositeAlternatives)
    if (graph != nullptr) ++rowGraphs;
  out << "],\"indexSpaceInput\":" << spec->indexSpaceInput << ",\"reduceArgs\":" << jsonReduceArgs(spec)
      << ",\"variadic\":" << jsonVariadic(spec) << ",\"sampleInputShapes\":" << shapeList(spec->sampleInputShapes)
      << ",\"alternativeSampleInputShapes\":[";
  for (size_t a = 0; a < spec->alternativeSampleInputShapes.size(); ++a) {
    if (a != 0) out << ',';
    out << shapeList(spec->alternativeSampleInputShapes[a]);
  }
  out << "],\"rowGraphs\":" << rowGraphs << ",\"outputTypeArgument\":" << jsonOutputTypeArgument(spec) << '}';
  return out.str();
}

std::string buildKernelSpecContractJson() {
  sd::kernelspec::registerBuiltinKernelSpecs();
  std::ostringstream out;
  out << "{\"ops\":[";
  bool first = true;
  for (const sd::kernelspec::KernelSpec* spec : sd::kernelspec::KernelSpecRegistry::getInstance().all()) {
    if (!first) out << ',';
    first = false;
    out << jsonKernelSpec(spec);
  }
  out << "]}";
  return out.str();
}

}  // namespace

void dspDiagFlushJson() {
  sd::graph::DspDiagnostics::getInstance().flushJsonReport();
}

namespace {

// ADR-0202 Decision 4: wall time per catalog section (steady_clock only, no device synchronization), logged through
// DSP_DIAG(COMPILE) and, when verbose, stderr -- never appended to the returned text, so kernelSpecCatalogReport() stays
// byte-identical across repeat calls (KernelSpecCatalogConsistencyTest#registryIndexes) and DeviceTypeLegalizationTest's
// exact suffix match holds. (3062e2e2's d8512843c6 clock, unchanged; it marks the section table below.)
class CatalogSectionClock {
 public:
  explicit CatalogSectionClock(const char* report) : report_(report), start_(std::chrono::steady_clock::now()) {}

  void mark(const char* section) {
    const auto now = std::chrono::steady_clock::now();
    const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count();
    start_ = now;
    DSP_DIAG(COMPILE, "REPORT_SECTION_MS %s %s %lld", report_, section, ms);
    if (sd::Environment::getInstance().isVerbose()) {
      std::fprintf(stderr, "REPORT_SECTION_MS %s %s %lld\n", report_, section, ms);
      std::fflush(stderr);
    }
  }

 private:
  const char* report_;
  std::chrono::steady_clock::time_point start_;
};

// One section of the catalog report after its consistency text, in report order (ADR-0202 Decision 2): the one table
// runKernelSpecCatalogCheck renders and kernelSpecCatalogSectionReport selects from. `name` selects the section and
// labels its REPORT_SECTION_MS mark. Every section is a diagnostic report, never a catalog consistency issue: a throw
// from `render` is one "<errorPrefix><what>" line in its place (appendCatalogSection), so it never corrupts the text
// already assembled and never feeds issues.size(). `readsPrecedingSections`: the section renders process state the
// sections before it accumulate, so rendering it alone first runs the cross-check and those sections.
struct CatalogSection {
  const char* name;
  std::string (*render)(const std::string& exportPath);
  const char* errorPrefix;
  bool readsPrecedingSections;
};

const std::vector<CatalogSection>& catalogSections() {
  static const std::vector<CatalogSection> sections = {
      // ADR-0141 op-coverage COVERAGE section (KernelLaneCoverage.h): a per-lane EMIT/SUPPLY/DECLINE worklist.
      // `exportPath`, when given, receives the complete native-identity coverage matrix as JSON.
      {"coverage",
       [](const std::string& exportPath) -> std::string {
         return sd::kernelspec::formatKernelLaneCoverageReport(exportPath);
       },
       "COVERAGE_ERROR ", false},
      // ADR-0141 Phase 1 reference lane (graph/reference/): a REFERENCE_CELL / REFERENCE_TOTALS worklist comparing
      // RefWholeLane / RefStreamedLane and the row's own native op.
      {"reference",
       [](const std::string&) -> std::string { return sd::kernelspec::reference::formatKernelReferenceLaneReport(); },
       "REFERENCE_ERROR ", false},
      // ADR-0159 G16 (LibrarySemanticsProbe.h): each delegation library's declared tie/NaN facts next to what its own
      // reduction measurably does. The probes run once per process (cached).
      {"library_semantics",
       [](const std::string&) -> std::string { return sd::kernelspec::formatLibrarySemanticsProbeReport(); },
       "LIBRARY_SEMANTICS_ERROR core ", false},
      // ACL/NNAPI checkable-lane behavioral companion (KernelSpecConsistency.h's
      // formatCheckableLaneExprOutcomeReport): CHECKABLE_LANE_EXPR / CHECKABLE_LANE_ADMIT lines.
      {"checkable_expr",
       [](const std::string&) -> std::string { return sd::kernelspec::formatCheckableLaneExprOutcomeReport(); },
       "CHECKABLE_LANE_EXPR_ERROR core ", false},
      // ADR-0159 central delegation-projection gaps (KernelSpecConsistency.h's formatDelegationProjectionGapsReport):
      // DELEGATION_PROJECTION_PROBE lines for REDUCE's full-program projection, ORDER/1 and ATTENTION/1's
      // attention_projection_roles.
      {"delegation_projection",
       [](const std::string&) -> std::string { return sd::kernelspec::formatDelegationProjectionGapsReport(); },
       "DELEGATION_PROJECTION_PROBE_ERROR core ", false},
      // Rows declaring more than one of selectProgram's program selectors (formatProgramSelectorOverlapReport).
      {"selector_overlap",
       [](const std::string&) -> std::string { return sd::kernelspec::formatProgramSelectorOverlapReport(); },
       "PROGRAM_SELECTOR_OVERLAP_ERROR core ", false},
      // Operand dtypes native admits that the one-dimensional dtype sweep never binds (formatDtypeSweepGapReport).
      {"dtype_sweep_gap",
       [](const std::string&) -> std::string { return sd::kernelspec::formatDtypeSweepGapReport(); },
       "DTYPE_SWEEP_GAP_ERROR core ", false},
      // The region attribute vocabulary the registration samples and the sweeps above projected, and every vendor
      // mapping naming a region key or attribute outside it (formatDelegationMappingVocabularyReport): it reads that
      // process-accumulated vocabulary.
      {"delegation_vocab",
       [](const std::string&) -> std::string { return sd::kernelspec::formatDelegationMappingVocabularyReport(); },
       "DELEGATION_MAPPING_VOCABULARY_ERROR core ", true},
      // ADR-0168 migration check (KernelSpecConsistency.h's formatRouteVerdictTextFallbackReport): the admission
      // answers whose native supply the sweeps above still recovered from text. After them, so the coverage sweep has
      // already put every row through every lane.
      {"route_verdict_fallback",
       [](const std::string&) -> std::string { return sd::kernelspec::formatRouteVerdictTextFallbackReport(); },
       "ROUTE_VERDICT_TEXT_FALLBACK_ERROR core ", true},
      // ADR-0141 "Written inputs land before outputs" (WrittenInputPublishOrder.h): one PUBLISH_ORDER line per
      // registered whole-space lane and commit flag, the order kernelspec::wholeSpacePublishOrder lands an aliased
      // gated_delta_rule stateIn / stateOut pair in and the value it leaves, then one PUBLISH_ORDER_CROSS_SLOT line per
      // order for a view of an input followed by a later in-place write of it, so the ordering is witnessed without the
      // lane's hardware. Before device_type_legalization, which stays the report's last section.
      {"publish_order",
       [](const std::string&) -> std::string { return sd::kernelspec::formatWrittenInputPublishOrderReport(); },
       "PUBLISH_ORDER_ERROR core ", false},
      // The program-condition vocabulary (ProgramPrimitives.h ProgramCondition): one
      // "PROGRAM_CONDITION <ordinal> <name> <source>" line per condition in ordinal order, with the source
      // programConditionSource decides it from, then "PROGRAM_CONDITION_TOTAL <count>". Every source, not only the
      // LANE half the row facts print (ROWFACTS_LANE), so a reader's own table of the conditions is compared with the
      // artifact whole on every catalog pass (KernelSpecCatalogConsistencyTest.programConditionVocabularyMatchesNative).
      {"program_conditions",
       [](const std::string&) -> std::string {
         std::string text;
         for (int ordinal = 0; ordinal < sd::kernelspec::kProgramConditionCount; ++ordinal) {
           const auto condition = static_cast<sd::kernelspec::ProgramCondition>(ordinal);
           text += "PROGRAM_CONDITION " + std::to_string(ordinal) + " " +
                   sd::kernelspec::programConditionName(condition) + " " +
                   sd::kernelspec::programConditionSourceName(sd::kernelspec::programConditionSource(condition)) +
                   "\n";
         }
         text += "PROGRAM_CONDITION_TOTAL " + std::to_string(sd::kernelspec::kProgramConditionCount) + "\n";
         return text;
       },
       "PROGRAM_CONDITION_ERROR core ", false},
      // ADR-0184 device-type legalization (DeviceTypeLegalization.h's formatDeviceTypeLegalizationReport): one
      // DEVICE_TYPE_LEGALIZATION row per (engine, coverage profile) whose engine's lowering legalizes a type the device
      // lacks natively. The policy's own defects are catalog issues (crossCheckDeviceTypeLegalization); this is the
      // diagnostic half.
      {"device_type_legalization",
       [](const std::string&) -> std::string { return sd::kernelspec::formatDeviceTypeLegalizationReport(); },
       "DEVICE_TYPE_LEGALIZATION_ERROR core ", false},
  };
  return sections;
}

// Appends `section`'s text, or its error line, to `report`. The guard keeps a caught throw's error context off the
// thread: the catch swallows it into the report and keeps going.
void appendCatalogSection(std::string& report, const CatalogSection& section, const std::string& exportPath) {
  try {
    sd::ErrorContextProbeGuard sectionErrorContextGuard;
    report += section.render(exportPath);
  } catch (const std::exception& e) {
    report += std::string(section.errorPrefix) + e.what() + "\n";
  }
}

// What runKernelSpecCatalogCheck has done before any section renders, for a section rendered alone: the builtin rows
// registered; the registration half of the cross-check (crossCheckKernelSpecCatalogRegistration), which registers the
// checkable lanes' metadata (ensureCheckableLaneMetadataRegistered) and seals their tables; and, as the coverage
// section prepares first, the lazily registered export lanes, every cataloged backend's device profiles (a backend
// registers its live device profile only when constructed) and, on a TPU build, the StableHLO lane tables. The
// cross-check's emission sweep only asks lane cells, which a section asks through the same cell cache.
void prepareCatalogSection() {
  sd::kernelspec::registerBuiltinKernelSpecs();
  (void)sd::kernelspec::crossCheckKernelSpecCatalogRegistration();
  (void)sd::kernelspec::ensureArtifactExportLanesRegistered();
  sd::kernelspec::ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
}

// kernelSpecCatalogSectionReport's text: the named section of runKernelSpecCatalogCheck's report, from the same table
// and appender. "consistency" is the cross-check's own text, after exactly what the whole report does before it
// (the builtin rows only). Every other section first gets prepareCatalogSection. A section that reads what the
// sections before it accumulate (CatalogSection::readsPrecedingSections) has the cross-check and those sections run
// first, their text dropped, as the whole report has run them by then. A name that is no section THROWs.
std::string renderKernelSpecCatalogSection(const std::string& name) {
  if (name == "consistency") {
    sd::kernelspec::registerBuiltinKernelSpecs();
    return sd::kernelspec::formatKernelSpecCatalogReport(sd::kernelspec::crossCheckKernelSpecCatalog());
  }
  prepareCatalogSection();
  const std::vector<CatalogSection>& sections = catalogSections();
  for (size_t index = 0; index < sections.size(); ++index) {
    if (name != sections[index].name) continue;
    if (sections[index].readsPrecedingSections) {
      std::string preceding = sd::kernelspec::formatKernelSpecCatalogReport(sd::kernelspec::crossCheckKernelSpecCatalog());
      for (size_t k = 0; k < index; ++k) appendCatalogSection(preceding, sections[k], "");
    }
    std::string text;
    appendCatalogSection(text, sections[index], "");
    return text;
  }
  std::string names = "consistency";
  for (const CatalogSection& section : sections) names += std::string(",") + section.name;
  const std::string message = "kernelSpecCatalogSectionReport: '" + name + "' is not a catalog section (" + names + ")";
  THROW_EXCEPTION(message.c_str());
  return std::string();
}

// Runs the cross-check; a throw from builtin registration or the check is a
// failed gate (-1) whose message becomes the report.
//
// The ADR-0141 op-coverage COVERAGE section (KernelLaneCoverage.h) is
// appended after the catalog report text, but deliberately outside the
// `issues.size()` the caller returns: it is a per-lane EMIT/SUPPLY/DECLINE
// worklist, not a catalog consistency issue, and KernelSpecCatalogConsistencyTest's
// existing 5 tests gate on the issue count staying what the cross-check
// alone produces. A coverage computation throwing would otherwise corrupt
// the catalog report already assembled above, so it is guarded the same way
// the cross-check itself is.
//
// `withCoverage` false (kernelSpecCatalogIssueCount) stops after the
// cross-check: the count is issues.size() alone and the caller discards the
// report, so rendering the COVERAGE and REFERENCE sections would only repeat
// their sweeps for nothing.
int runKernelSpecCatalogCheck(std::string& report, const std::string& exportPath = "", bool withCoverage = true) {
  try {
    // Held for this entire call, both branches: crossCheckKernelSpecCatalog
    // alone (crossCheckEmissionDefects' row sweep) and every section below it
    // dry-run real lane emission and real op execution as part of building
    // this report (KernelLaneCoverage.h's KernelSpecCensusProbeScope doc
    // comment). Without this, those probes' side effects land in the same
    // process-wide stores a LATER call to this function reads back as
    // production evidence.
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    // Both catches below swallow a caught exception into a report string
    // and keep going -- neither rethrows, and neither calls THROW_EXCEPTION
    // itself. Without this guard, THROW_EXCEPTION's safeSetErrorContext side
    // effect (set by whatever registerBuiltinKernelSpecs/crossCheckKernelSpec
    // Catalog/formatKernelLaneCoverageReport threw internally, e.g. during a
    // typed admission probe) survives the catch and leaks into the next,
    // unrelated native call on this thread.
    sd::ErrorContextProbeGuard errorContextGuard;
    CatalogSectionClock clock("catalog");
    sd::kernelspec::registerBuiltinKernelSpecs();
    auto issues = sd::kernelspec::crossCheckKernelSpecCatalog();
    report = sd::kernelspec::formatKernelSpecCatalogReport(issues);
    clock.mark("consistency");
    if (!withCoverage) return static_cast<int>(issues.size());
    // Every section after the consistency text, in report order (catalogSections, the table
    // kernelSpecCatalogSectionReport selects from), each appended the same guarded way (appendCatalogSection) and
    // timed outside the text.
    for (const CatalogSection& section : catalogSections()) {
      appendCatalogSection(report, section, exportPath);
      clock.mark(section.name);
    }
    return static_cast<int>(issues.size());
  } catch (const std::exception& e) {
    report = std::string("KernelSpec catalog cross-check failed: ") + e.what();
    return -1;
  }
}

// ADR-0141 Phase 2 (EmissionProbe.h): deliberately its own guarded helper,
// not folded into runKernelSpecCatalogCheck above -- see
// KernelSpecConsistency.h's doc comment on crossCheckProbeCoverage() for why
// this must stay a separate gate rather than feed issues.size() there.
int runKernelSpecProbeCoverageCheck(std::string& report) {
  try {
    sd::ErrorContextProbeGuard errorContextGuard;
    auto issues = sd::kernelspec::crossCheckProbeCoverage();
    report = sd::kernelspec::formatKernelSpecProbeCoverageReport(issues);
    return static_cast<int>(issues.size());
  } catch (const std::exception& e) {
    report = std::string("KernelSpec probe coverage check failed: ") + e.what();
    return -1;
  }
}

// The registration half of the catalog cross-check (KernelSpecConsistency.h's
// crossCheckKernelSpecCatalogRegistration) under runKernelSpecCatalogCheck's
// own two scopes: it dispatches row samples and probes vendor capability, so
// their side effects must not be read back as production evidence, and a
// caught throw must not leave its error context on this thread. No coverage
// section and no emission sweep.
int runKernelSpecCatalogRegistrationCheck(std::string& report) {
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    sd::kernelspec::registerBuiltinKernelSpecs();
    auto issues = sd::kernelspec::crossCheckKernelSpecCatalogRegistration();
    report = sd::kernelspec::formatKernelSpecCatalogReport(issues);
    return static_cast<int>(issues.size());
  } catch (const std::exception& e) {
    report = std::string("KernelSpec catalog registration check failed: ") + e.what();
    return -1;
  }
}

// The catalog inventory (KernelSpecConsistency.h's
// formatKernelSpecCatalogInventory) with the registry it reads prepared the way
// the catalog check prepares it: the builtin rows, and every lane that
// registers lazily (registeredLaneEngineNames runs their registrars), so the
// per-lane lines name the same lanes the full report names. The lane-table
// lines of the coverage report follow (formatKernelLaneTableReport: which lanes
// are registered and what their tables declare), since they too are read off
// tables and are what a caller asks next.
std::string renderKernelSpecCatalogInventory() {
  sd::kernelspec::registerBuiltinKernelSpecs();
  (void)sd::kernelspec::registeredLaneEngineNames();
  return sd::kernelspec::formatKernelSpecCatalogInventory() + sd::kernelspec::formatKernelLaneTableReport();
}

// The row names of a row-selecting entry's `rows` argument: comma-separated,
// whitespace ignored, empty items dropped. Whether each is a registered row is
// decided where the cells are collected (collectKernelLaneCoverageCells).
std::set<std::string> commaSeparatedRowNames(const char* rows) {
  std::set<std::string> selected;
  std::string name;
  for (const char* at = rows == nullptr ? "" : rows;; ++at) {
    if (*at != ',' && *at != '\0') {
      if (!std::isspace(static_cast<unsigned char>(*at))) name += *at;
      continue;
    }
    if (!name.empty()) selected.insert(name);
    name.clear();
    if (*at == '\0') break;
  }
  return selected;
}

// The coverage census document (NativeOpsDsp.h, kernelSpecCoverageCensusReport)
// for a list of cells: one rendering for every row and for a row selection. A cell of a
// row of the decode-critical op set (DecodeCriticalOps.h) carries decodeCritical=true.
// `alternatives`, when given, renders each swept alternative's cell (row token "<row>@<selector>") in the same form in
// an "alternatives" array after "coverage" (kernelSpecRowCoverageCensusReport).
void appendCoverageCensusCells(std::ostringstream& out, const std::vector<sd::kernelspec::KernelLaneCoverageCell>& cells);

std::string coverageCensusJson(const std::vector<sd::kernelspec::KernelLaneCoverageCell>& cells,
                               const std::vector<sd::kernelspec::KernelLaneCoverageCell>* alternatives = nullptr) {
  std::ostringstream out;
  out << "{\"coverage\":[";
  appendCoverageCensusCells(out, cells);
  out << "]";
  if (alternatives != nullptr) {
    out << ",\"alternatives\":[";
    appendCoverageCensusCells(out, *alternatives);
    out << "]";
  }
  out << "}";
  return out.str();
}

void appendCoverageCensusCells(std::ostringstream& out, const std::vector<sd::kernelspec::KernelLaneCoverageCell>& cells) {
  bool first = true;
  for (const auto& cell : cells) {
    if (!first) out << ",";
    first = false;
    // `dtype` is the swept cell dtype; `targetDtype` the type output 0 is written at for a row whose output
    // type is a call argument (cast, bitcast, ggml_dequantize), null for every other row; `key` the
    // cell's token ("F32", "F32>I64"), the one the COVERAGE lines and the execution ledger name it by.
    const std::string identityKey = sd::kernelspec::coverageRowPrimaryIdentity(cell.row);
    const std::string routePolicy = sd::kernelspec::resolveCoverageCellRoutePolicy(
        identityKey, cell.row, cell.dtype, cell.targetDtype, cell.dtypeShortName, cell.engine);
    out << "{\"engine\":" << jsonEscape(cell.engine) << ",\"row\":" << jsonEscape(cell.row)
        << ",\"identity\":" << jsonEscape(identityKey)
        << ",\"dtype\":" << jsonDataType(cell.dtype)
        << ",\"targetDtype\":"
        << (cell.targetDtype == sd::DataType::UNKNOWN ? std::string("null") : jsonDataType(cell.targetDtype))
        << ",\"key\":" << jsonEscape(cell.dtypeShortName)
        // KernelLaneCoverageCell::untargetedCall: a keyed cell whose call passes no output-type argument (a free-dArg
        // row's default call) also answers for its dtype alone.
        << ",\"untargetedCall\":" << (cell.untargetedCall ? "true" : "false")
        << ",\"verdict\":" << jsonEscape(sd::kernelspec::laneCoverageVerdictName(cell.verdict))
        << ",\"routePolicy\":" << jsonEscape(routePolicy)
        << ",\"cause\":" << jsonEscape(cell.cause) << ",\"detail\":" << jsonEscape(cell.detail)
        << ",\"decodeCritical\":" << (sd::kernelspec::findDecodeCriticalOp(cell.row) != nullptr ? "true" : "false")
        << "}";
  }
}

// The operand-dtype census (OperandTypeSample.h) under the same two scopes:
// every lane cell is a dry-run emission, exactly like a row-sweep cell.
void runKernelSpecOperandDtypeCensus(std::string& report) {
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    {
      sd::kernelspec::OperandCensusPhaseScope operandCensusPhase;
      report = sd::kernelspec::formatOperandDtypeCensusReport();
    }
    // The primitive bindings every probe so far reached, the census's own
    // marked apart (KernelExpr.h): which (lane, primitive, compute type) only
    // a call with one operand retyped exercises.
    report += sd::kernelspec::formatPrimitiveBindingReport();
  } catch (const std::exception& e) {
    report = std::string("OPERAND_DTYPE_CENSUS_ERROR core ") + e.what() + "\n";
  }
}

}  // namespace

int kernelSpecCatalogIssueCount() {
  std::string report;
  return runKernelSpecCatalogCheck(report, "", /*withCoverage=*/false);
}

int kernelSpecCatalogRegistrationIssueCount() {
  std::string report;
  return runKernelSpecCatalogRegistrationCheck(report);
}

const char* kernelSpecCatalogRegistrationReport() {
  static thread_local std::string report;
  runKernelSpecCatalogRegistrationCheck(report);
  return report.c_str();
}

// The device-type legalization section of runKernelSpecCatalogCheck's report, rendered by the same function
// (formatDeviceTypeLegalizationReport, the last section that report appends) without the coverage and reference
// sweeps before it: the readers of this section alone (the legalization policy and self-check tests, the
// device-profile override tests) need no lane executed. It prepares the state that function reads the way the full
// report has it by then, so the two texts are equal (DeviceTypeLegalizationTest's byte-equality row):
//  - the census probe scope is held throughout, as runKernelSpecCatalogCheck holds it, so a backend constructed here
//    runs its self-check as a probe and never publishes production evidence;
//  - every cataloged graph backend is constructed before the profiles are walked, as formatKernelLaneCoverageReport
//    does first in the full report: Triton CPU, MLIR CPU JIT, the CUDA JIT lanes, Hexagon and NNAPI register their
//    live device profile only in their constructors, and coverageDeviceProfiles() returns those beside the canonical
//    samples.
// The rest it reads is the same in both by construction: the lazily registered lanes are registered by
// registeredLaneEngineNames() itself, the arithmetic self-check and its timing run once per process, and the
// device-profile override is read where it is applied (registeredDeviceProfiles, formatDeviceProfileOverrideReport).
const char* kernelSpecDeviceTypeLegalizationReport() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    sd::kernelspec::registerBuiltinKernelSpecs();
    sd::kernelspec::ensureCatalogBackendProfilesRegistered();
    report = sd::kernelspec::formatDeviceTypeLegalizationReport();
  } catch (const std::exception& e) {
    report = std::string("DEVICE_TYPE_LEGALIZATION_ERROR core ") + e.what() + "\n";
  }
  return report.c_str();
}

// NativeOpsDsp.h (ADR-0202 Decision 2). One section of kernelSpecCatalogReport, from the same section table, appender
// and preconditions (renderKernelSpecCatalogSection), under the two scopes runKernelSpecCatalogCheck holds.
const char* kernelSpecCatalogSectionReport(const char* section) {
  static thread_local std::string report;
  const std::string name = section == nullptr ? std::string() : std::string(section);
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    CatalogSectionClock clock("catalog_section");
    report = renderKernelSpecCatalogSection(name);
    clock.mark(name.c_str());
  } catch (const std::exception& e) {
    report = std::string("KERNELSPEC_CATALOG_SECTION_ERROR ") + (name.empty() ? std::string("-") : name) + " " +
             e.what() + "\n";
  }
  return report.c_str();
}

// The vendor-helper value sweep (DelegationValueSweep.h): every registered helper of the named
// rows run against native on the same inputs. Its own entry because it executes vendor primitives:
// the registration report above is read by every process before a test batch and runs no kernel.
// Under the registration check's two scopes: the cells execute ops, so their side effects must not
// be read back as production evidence, and a caught throw must not leave its error context here.
const char* kernelSpecDelegationValueSweepReport(const char* rows) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::reference::formatDelegationValueSweepReport(commaSeparatedRowNames(rows));
  } catch (const std::exception& e) {
    report = std::string("DELEGATION_VALUE_ERROR core ") + e.what() + "\n";
  }
  return report.c_str();
}

// The CONTRACT_EPILOGUE/1 producer (DelegationValueSweep.h's formatDelegationEpilogueProbeReport): it executes a
// vendor primitive, so it is its own entry, under the same two scopes as the value sweep above.
const char* kernelSpecDelegationEpilogueProbeReport(const char* device, const char* activationRow, int dtype) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::reference::formatDelegationEpilogueProbeReport(
        device == nullptr ? std::string() : std::string(device),
        activationRow == nullptr ? std::string() : std::string(activationRow), static_cast<sd::DataType>(dtype));
  } catch (const std::exception& e) {
    report = std::string("EPILOGUE_PROBE_ERROR core ") + e.what() + "\n";
  }
  return report.c_str();
}

const char* kernelSpecOperandDtypeCensusReport() {
  static thread_local std::string report;
  runKernelSpecOperandDtypeCensus(report);
  return report.c_str();
}

const char* kernelSpecCatalogInventoryReport() {
  static thread_local std::string report;
  try {
    // A throw caught below must not leave its error context on this thread.
    sd::ErrorContextProbeGuard errorContextGuard;
    // The native denominator and identity-mask lines go here, not in renderKernelSpecCatalogInventory: the row
    // sweep shares that function and already carries its named rows' COVERAGE_NATIVE lines
    // (formatKernelLaneCoverageRows).
    report = renderKernelSpecCatalogInventory() + sd::kernelspec::formatNativeIdentityMaskLines();
  } catch (const std::exception& e) {
    report = std::string("CATALOG_INVENTORY_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

const char* kernelSpecRowSweepReport(const char* rows) {
  static thread_local std::string report;
  try {
    // The cells are dry-run emissions, like the full sweep's: the same two
    // scopes runKernelSpecCatalogCheck holds.
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    const std::set<std::string> selected = commaSeparatedRowNames(rows);
    std::string text = renderKernelSpecCatalogInventory();
    text += sd::kernelspec::formatKernelLaneCoverageRows(selected);
    text += sd::kernelspec::formatKernelBuildCoverageReport();
    report = text;
  } catch (const std::exception& e) {
    report = std::string("ROW_SWEEP_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// The eager-delegation census alone (NativeOpsDsp.h). The registration census probes run as dry runs, under the
// same two scopes the full report holds around them.
const char* kernelSpecDelegationCensusReport() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::formatDelegationCensusReport();
  } catch (const std::exception& e) {
    report = std::string("DELEGATION_CENSUS_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// The reference-lane cells of the named rows (NativeOpsDsp.h). Its own entry because each cell executes the row's
// native op. Under the two scopes runKernelSpecCatalogCheck holds around the same cells in the full report, for the
// same reasons: their side effects must not be read back as production evidence, and a caught throw must not leave
// its error context on this thread.
const char* kernelSpecReferenceLaneRowsReport(const char* rows) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::reference::formatKernelReferenceLaneRows(commaSeparatedRowNames(rows));
  } catch (const std::exception& e) {
    report = std::string("REFERENCE_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}


const char* kernelSpecCatalogReport() {
  return kernelSpecCatalogReport(nullptr);
}

const char* kernelSpecCatalogReport(const char* exportPath) {
  static thread_local std::string report;
  runKernelSpecCatalogCheck(report, exportPath == nullptr ? "" : exportPath);
  return report.c_str();
}

const char* graphBackendAvailabilityReport() {
  static thread_local std::string report;
  report.clear();
  try {
    for (const sd::graph::GraphBackendCatalogEntry& entry : sd::graph::graphBackendCatalogEntries()) {
      sd::graph::GraphBackend* backend = entry.instance();
      report += "GRAPH_BACKEND\t";
      report += entry.name;
      report += backend != nullptr && backend->isAvailable() ? "\t1\n" : "\t0\n";
    }
  } catch (const std::exception& error) {
    report = std::string("GRAPH_BACKEND_REPORT_ERROR ") + error.what();
  }
  return report.c_str();
}

const char* levelZeroDeviceProfileReport() {
  static thread_local std::string report;
#ifdef HAVE_LEVELZERO
  // Real zeInit/zeDriverGet/zeDeviceGet enumeration (the one the replay lane
  // and its admission share, sd::graph::enumerateLevelZeroDevices) -- this
  // call site, not levelZeroDeviceProfile itself, owns finding a device: the
  // ADR-0160 producer declines with a real device's measured profile checked
  // against the canonical set, never a guessed one, and this report must say
  // "admitted" only when that real check actually ran against real
  // hardware. The leading "levelzero=compiled|absent" token lets a caller
  // (or test) branch on what this build compiled without parsing the rest.
  sd::graph::LevelZeroDeviceList listed;
  const std::string unlisted = sd::graph::enumerateLevelZeroDevices(&listed);
  if (!unlisted.empty()) {
    report = "levelzero=compiled device=absent reason=" + unlisted;
  } else {
    sd::kernelspec::DeviceProfile profile;
    const std::string why = sd::graph::levelZeroDeviceProfile(listed.devices[0], &profile);
    if (why.empty()) {
      report = "levelzero=compiled device=admitted deviceId=" + profile.deviceId +
                " acceleratorName=" + profile.acceleratorName +
                " fp16=" + (profile.fp16 ? "1" : "0") + " fp64=" + (profile.fp64 ? "1" : "0") +
                " subgroupSize=" + std::to_string(profile.subgroupSize) +
                " maxWorkgroupSize=" + std::to_string(profile.maxWorkgroupSize);
      // The DSP replay lane's verdict on this host (sd::graph::levelZeroLaneAdmission): replayLane=executable when
      // the device the calling thread addresses is admitted (what GraphReplayFactory::capabilities() reports as
      // levelZero.recorderAvailable) and unavailable otherwise, laneAdmitted=<admitted>/<listed> devices, and the
      // reason a device was declined as the last field. Asking registers every admitted device's profile in the
      // DeviceProfile registry, the same call the capability matrix makes.
      const sd::graph::LevelZeroLaneAdmission lane = sd::graph::levelZeroLaneAdmission();
      report += std::string(" replayLane=") + (sd::graph::levelZeroLaneAvailable() ? "executable" : "unavailable") +
                " laneAdmitted=" + std::to_string(lane.admittedOrdinals.size()) + "/" + std::to_string(lane.devices);
      // The SPIR-V target receipt a replay handle on this device binds when it initializes it, read back from a
      // real handle (LevelZeroReplayHandle::spirvTargetReceiptReport): receipt=bound|unbound first, then the
      // bound profile id, flavor and SPIR-V version beside the version the device itself reports, and whether
      // recordSlotProgram()'s receipt gate admits a slot described on this canonical profile.
#if defined(HAVE_MLIR) && HAVE_MLIR
      report += " " + sd::graph::LevelZeroReplayHandle::spirvTargetReceiptReport(0, profile.deviceId);
#else
      report += " receipt=absent receiptReason=HAVE_MLIR not compiled into this build";
#endif
      if (!lane.reason.empty()) report += " laneReason=" + lane.reason;
    } else {
      report = "levelzero=compiled device=declined reason=" + why;
    }
  }
#else
  report = "levelzero=absent reason=HAVE_LEVELZERO not compiled into this build";
#endif
  return report.c_str();
}

int kernelSpecProbeCoverageIssueCount() {
  std::string report;
  return runKernelSpecProbeCoverageCheck(report);
}

const char* kernelSpecProbeCoverageReport() {
  static thread_local std::string report;
  runKernelSpecProbeCoverageCheck(report);
  return report.c_str();
}

// See NativeOpsDsp.h's doc comment. The check is a function of the program code alone (no registry, no device), so it
// runs on each call and the text lives in a thread-local string, as kernelSpecProbeCoverageReport's does.
const char* kernelSpecProgramPlanSelfCheckReport() {
  static thread_local std::string report;
  try {
    report = sd::kernelspec::formatProgramPlanSelfCheckReport();
  } catch (const std::exception& e) {
    report = std::string("PROGRAM_PLAN_SELF_CHECK_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// See NativeOpsDsp.h's doc comment.
void forgetEmittedWitnesses() { sd::kernelspec::forgetEmittedPrimitiveSlots(); }

// See NativeOpsDsp.h's doc comment. The check admits catalog dispatches on the OpenVINO lane (a dry run, held under its
// own probe scopes by OpenVinoGraphBackend::islandPrecisionSelfCheckReport), so it runs on each call and the text lives
// in a thread-local string. A build without the OpenVINO backend has no island to check and says so in one line.
const char* openVinoIslandPrecisionSelfCheckReport() {
  static thread_local std::string report;
#if HAVE_OPENVINO
  try {
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::graph::OpenVinoGraphBackend::islandPrecisionSelfCheckReport();
  } catch (const std::exception& e) {
    report = std::string("ISLAND_PRECISION_SELF_CHECK_ERROR ") + e.what() + "\n";
  }
  // The backend's other self-check, after the island-precision lines: refusal text free of process-global node
  // counters (OpenVinoGraphBackend::refusalNamesSelfCheckReport).
  try {
    report += sd::graph::OpenVinoGraphBackend::refusalNamesSelfCheckReport();
  } catch (const std::exception& e) {
    report += std::string("OPENVINO_REFUSAL_NAMES_SELF_CHECK_ERROR ") + e.what() + "\n";
  }
#else
  report = "openvino=absent reason=HAVE_OPENVINO not compiled into this build";
#endif
  return report.c_str();
}

// W3 (ADR-0141): see NativeOpsDsp.h's doc comment. Both reports are cached
// (sd::kernelspec::reference::formatPrimitiveDeclarationReport /
// formatPrimitiveConformanceReport each use their own std::once_flag,
// KernelPrimitiveConformance.cpp), so returning a plain function-local
// static (never thread_local) is safe: the underlying std::string is never
// mutated again after the first call populates it.
// Appends formatPrimitiveTransientProbeReport()'s own PRIMITIVE_TRANSIENT_PROBE
// lines (KernelPrimitiveLaneProbe.h) after formatPrimitiveDeclarationReport()'s
// PRIMITIVE_DECL/PRIMITIVE_WITNESS lines, additive to the same report/JNI
// entry -- never a KernelPrimitiveConformance.cpp edit, mirroring how that
// file's own Tier 4 (PRIMITIVE_WITNESS) is already additive to Tier 1's text.
const char* kernelSpecPrimitiveDeclarationReport() {
  static const std::string report = sd::kernelspec::reference::formatPrimitiveDeclarationReport() +
                                     sd::kernelspec::reference::formatPrimitiveTransientProbeReport();
  return report.c_str();
}

const char* kernelSpecPrimitiveConformanceReport() {
  static const std::string report = sd::kernelspec::reference::formatPrimitiveConformanceReport();
  return report.c_str();
}

// The budgeted / filtered entries (NativeOpsDsp.h): an unfiltered call is the same cached text as the plain entry, built
// under the budget when this call builds it; a filtered declaration report is rebuilt on every call.
const char* kernelSpecPrimitiveDeclarationReport(sd::LongType budgetMs, const char* rows) {
  static thread_local std::string report;
  report = sd::kernelspec::reference::formatPrimitiveDeclarationReport(budgetMs, rows == nullptr ? "" : rows) +
           sd::kernelspec::reference::formatPrimitiveTransientProbeReport();
  return report.c_str();
}

const char* kernelSpecPrimitiveConformanceReport(sd::LongType budgetMs) {
  static thread_local std::string report;
  report = sd::kernelspec::reference::formatPrimitiveConformanceReport(budgetMs);
  return report.c_str();
}

const char* kernelSpecPrimitiveLaneProbe(const char* engine, const char* family, const char* primitive,
                                         const char* dtypeLabel) {
  static thread_local std::string result;
  result = sd::kernelspec::reference::primitiveTransientProbeCell(
      engine != nullptr ? engine : "", family != nullptr ? family : "", primitive != nullptr ? primitive : "",
      dtypeLabel != nullptr ? dtypeLabel : "");
  return result.c_str();
}

const char* kernelSpecPrimitiveProbeEngines() {
  static const std::string engines = sd::kernelspec::reference::primitiveTransientProbeEngines();
  return engines.c_str();
}

// Catalog-dtype-derivation Phase 1: see NativeOpsDsp.h's doc comment for the
// full line grammar. Same caching convention as
// kernelSpecPrimitiveDeclarationReport() above (a plain function-local
// static, safe because formatCatalogDtypePolicyReport()'s own underlying
// std::string is never mutated again after this first call populates it).
const char* kernelSpecDtypePolicyReport() {
  static const std::string report = sd::kernelspec::formatCatalogDtypePolicyReport();
  return report.c_str();
}

// See NativeOpsDsp.h's doc comment for the full JSON contract. Built fresh
// on every call (the registry itself is append-only once builtin
// registration has run, so this is cheap and always current) from one walk
// of KernelSpecRegistry::all() -- buildKernelSpecContractJson above.
const char* kernelSpecContractReport() {
  static thread_local std::string report;
  try {
    report = buildKernelSpecContractJson();
  } catch (const std::exception& e) {
    report = std::string("{\"ops\":[],\"error\":") + jsonEscape(e.what()) + "}";
  }
  return report.c_str();
}

// Resolves via the one implementation of this logic, KernelLaneCoverage.cpp's
// kernelCoverageProbeOutputType(row, dt)'s vector overload -- see that function's declaration in
// KernelLaneCoverage.h for the full contract. This file used to carry a static mirror of that
// logic (kernelSpecResolveOutputTypeFromInputs) because KernelLaneCoverage.cpp/.h were under
// another in-flight task's edit_coordinator lock when this JNI entry point was first added; the
// lock has since cleared and the mirror was collapsed into the real overload.
int kernelSpecResolveOutputTypeCode(const char* opNameOrAlias, const int* inputDtypeCodes, int numInputs) {
  if (opNameOrAlias == nullptr || inputDtypeCodes == nullptr || numInputs <= 0) return -1;
  sd::kernelspec::registerBuiltinKernelSpecs();
  const sd::kernelspec::KernelSpec* spec = sd::kernelspec::KernelSpecRegistry::getInstance().find(opNameOrAlias);
  if (spec == nullptr) return -1;
  try {
    std::vector<sd::DataType> inputs(static_cast<size_t>(numInputs));
    for (int i = 0; i < numInputs; ++i)
      inputs[static_cast<size_t>(i)] = sd::DataTypeUtils::fromInt(inputDtypeCodes[i]);
    const sd::DataType resolved = sd::kernelspec::kernelCoverageProbeOutputType(spec, inputs);
    return sd::DataTypeUtils::asInt(resolved);
  } catch (const std::exception&) {
    return -1;
  }
}

// Structured JSON sibling of kernelSpecCatalogReport()'s own COVERAGE lines -- see
// NativeOpsDsp.h's doc comment for the full JSON contract. Renders from
// KernelLaneCoverage.cpp's collectKernelLaneCoverageCells(), the SAME structured cell list
// formatKernelLaneCoverageReport's COVERAGE section renders as text -- one admission predicate,
// two renderings; never a second predicate, never a text re-parse. The underlying cells are
// memoized process-wide (cachedEngineLaneCoverage's own cache), so repeat calls to either report
// after the first are cheap regardless of call order. KernelSpecCensusProbeScope/
// ErrorContextProbeGuard match runKernelSpecCatalogCheck's own guarding of this exact kind of
// typed-admission probing (see their doc comments): this call no longer goes through that
// function, so it guards its own probing instead of relying on a caller to.
const char* kernelSpecCoverageCensusReport() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = coverageCensusJson(sd::kernelspec::collectKernelLaneCoverageCells());
  } catch (const std::exception& e) {
    report = std::string("{\"coverage\":[],\"error\":") + jsonEscape(e.what()) + "}";
  }
  return report.c_str();
}

// The same document for the named rows only (NativeOpsDsp.h). A caller that
// asks about one cell pays for that row's cells, not for the sweep.
const char* kernelSpecRowCoverageCensusReport(const char* rows) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    const std::set<std::string> selected = commaSeparatedRowNames(rows);
    if (selected.empty()) THROW_EXCEPTION("kernelSpecRowCoverageCensusReport: no row is named");
    const std::vector<sd::kernelspec::KernelLaneCoverageCell> cells = sd::kernelspec::collectKernelLaneCoverageCells(selected);
    const std::vector<sd::kernelspec::KernelLaneCoverageCell> alternatives =
        sd::kernelspec::collectKernelLaneAlternativeCoverageCells(selected);
    report = coverageCensusJson(cells, &alternatives);
  } catch (const std::exception& e) {
    report = std::string("{\"coverage\":[],\"error\":") + jsonEscape(e.what()) + "}";
  }
  return report.c_str();
}

// NativeOpsDsp.h (ADR-0202 Decision 2). The census document for the named lanes and rows: the same cells
// (collectKernelLaneCoverageCells(engines, rows)) and JSON as kernelSpecCoverageCensusReport. A row selection also
// carries its swept alternatives' cells, as kernelSpecRowCoverageCensusReport's document does.
const char* kernelSpecLaneCoverageCensusReport(const char* engines, const char* rows) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    const std::set<std::string> selectedEngines = commaSeparatedRowNames(engines);
    const std::set<std::string> selectedRows = commaSeparatedRowNames(rows);
    const std::vector<sd::kernelspec::KernelLaneCoverageCell> cells =
        sd::kernelspec::collectKernelLaneCoverageCells(selectedEngines, selectedRows);
    if (selectedRows.empty()) {
      report = coverageCensusJson(cells);
    } else {
      const std::vector<sd::kernelspec::KernelLaneCoverageCell> alternatives =
          sd::kernelspec::collectKernelLaneAlternativeCoverageCells(selectedEngines, selectedRows);
      report = coverageCensusJson(cells, &alternatives);
    }
  } catch (const std::exception& e) {
    report = std::string("{\"coverage\":[],\"error\":") + jsonEscape(e.what()) + "}";
  }
  return report.c_str();
}

// NativeOpsDsp.h (ADR-0202 Decision 6). kernelLaneCoverageSweepFingerprint under the census's two probe scopes: the
// fingerprint a coverage section or census rendered now keys its cells on. It runs every registration the coverage
// section's preparation (prepareCatalogSection) runs -- builtin rows, export lanes, catalog backend profiles, StableHLO
// tables -- itself; the preparation's catalog cross-check registers nothing the fingerprint reads (row count, lane
// engines, device profile keys, dispatch epoch) and is not run here, because KernelSpecContract reads this on every
// cache lookup.
const char* kernelSpecCoverageFingerprint() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::kernelLaneCoverageSweepFingerprint();
  } catch (const std::exception& e) {
    report = std::string("KERNELSPEC_COVERAGE_FINGERPRINT_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// NativeOpsDsp.h (ADR-0202 Decision 2). The runtime agreement lines of the named lanes
// (formatKernelLaneRuntimeAgreementReport), under the census's two probe scopes.
const char* kernelSpecRuntimeAgreementReport(const char* engines) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::formatKernelLaneRuntimeAgreementReport(commaSeparatedRowNames(engines));
  } catch (const std::exception& e) {
    report = std::string("COVERAGE_RUNTIME_AGREEMENT_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// NativeOpsDsp.h (ADR-0202). The COVERAGE_OBSERVED lines alone (formatKernelLaneObservedCoverageReport). Keying an
// evidence record's cell can ask native's shape function about its row, so the two probe scopes are held here too.
const char* kernelSpecObservedCoverageReport() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::formatKernelLaneObservedCoverageReport();
  } catch (const std::exception& e) {
    report = std::string("COVERAGE_OBSERVED_ERROR ") + e.what() + "\n";
  }
  return report.c_str();
}

// The registered row `opNameOrAlias` names, for the call entries below; `entry` names the export in a refusal.
static const sd::kernelspec::KernelSpec& registeredRowOfCall(const char* entry, const char* opNameOrAlias) {
  if (opNameOrAlias == nullptr) {
    const std::string message = std::string(entry) + ": no row is named";
    THROW_EXCEPTION(message.c_str());
  }
  sd::kernelspec::registerBuiltinKernelSpecs();
  const sd::kernelspec::KernelSpec* spec = sd::kernelspec::KernelSpecRegistry::getInstance().find(opNameOrAlias);
  if (spec == nullptr) {
    const std::string message = std::string(entry) + ": '" + opNameOrAlias + "' is not a registered row or alias";
    THROW_EXCEPTION(message.c_str());
  }
  return *spec;
}

// One call of a row from the flat arrays NativeOpsDsp.h's call entries take (kernelSpecSelectedRowGraph's doc comment
// states them); `entry` names the export in a refusal.
static sd::kernelspec::RowGraphCall rowGraphCallOfArrays(const char* entry, const int* inputTypeCodes,
                                                         const sd::LongType* inputShapes, const int* inputRanks,
                                                         const sd::LongType* inputValues, const int* inputValueCounts,
                                                         int numInputs, const double* tArgs, int numTArgs,
                                                         const sd::LongType* iArgs, int numIArgs,
                                                         const int* outputTypeCodes, int numOutputs) {
  const auto refuse = [entry](const char* what) {
    const std::string message = std::string(entry) + ": " + what;
    THROW_EXCEPTION(message.c_str());
  };
  if (numInputs < 0 || numTArgs < 0 || numIArgs < 0 || numOutputs < 0) refuse("a negative count");
  if (numInputs > 0 && (inputTypeCodes == nullptr || inputRanks == nullptr || inputValueCounts == nullptr))
    refuse("inputs without their types, ranks or value counts");
  if ((numTArgs > 0 && tArgs == nullptr) || (numIArgs > 0 && iArgs == nullptr) ||
      (numOutputs > 0 && outputTypeCodes == nullptr))
    refuse("a counted argument array is null");
  sd::kernelspec::RowGraphCall call;
  size_t shapeAt = 0;
  size_t valueAt = 0;
  for (int i = 0; i < numInputs; ++i) {
    sd::kernelspec::RowGraphCallInput input;
    input.type = inputTypeCodes[i] < 0 ? sd::DataType::UNKNOWN : sd::DataTypeUtils::fromInt(inputTypeCodes[i]);
    if (inputRanks[i] < 0) refuse("a negative input rank");
    if (inputRanks[i] > 0) {
      if (inputShapes == nullptr) refuse("ranked inputs without shapes");
      input.shape.assign(inputShapes + shapeAt, inputShapes + shapeAt + inputRanks[i]);
      shapeAt += static_cast<size_t>(inputRanks[i]);
    }
    if (inputValueCounts[i] >= 0) {
      input.valuesKnown = true;
      if (inputValueCounts[i] > 0) {
        if (inputValues == nullptr) refuse("counted input values are null");
        input.values.assign(inputValues + valueAt, inputValues + valueAt + inputValueCounts[i]);
        valueAt += static_cast<size_t>(inputValueCounts[i]);
      }
    }
    call.inputs.push_back(std::move(input));
  }
  if (numTArgs > 0) call.tArgs.assign(tArgs, tArgs + numTArgs);
  if (numIArgs > 0) call.iArgs.assign(iArgs, iArgs + numIArgs);
  for (int k = 0; k < numOutputs; ++k)
    call.outputTypes.push_back(outputTypeCodes[k] < 0 ? sd::DataType::UNKNOWN
                                                      : sd::DataTypeUtils::fromInt(outputTypeCodes[k]));
  return call;
}

// NativeOpsDsp.h. One call of a row as flat arrays, answered by selectedRowGraphOfCall (KernelLaneCoverage.h) under
// the census's two probe scopes: it describes and dispatches a sample, so its side effects must not read back as
// production evidence, and a caught throw must not leave its error context on this thread.
const char* kernelSpecSelectedRowGraph(const char* opNameOrAlias, const int* inputTypeCodes,
                                       const sd::LongType* inputShapes, const int* inputRanks,
                                       const sd::LongType* inputValues, const int* inputValueCounts, int numInputs,
                                       const double* tArgs, int numTArgs, const sd::LongType* iArgs, int numIArgs,
                                       const int* outputTypeCodes, int numOutputs) {
  static thread_local std::string result;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    const sd::kernelspec::KernelSpec& spec = registeredRowOfCall("kernelSpecSelectedRowGraph", opNameOrAlias);
    const sd::kernelspec::RowGraphCall call =
        rowGraphCallOfArrays("kernelSpecSelectedRowGraph", inputTypeCodes, inputShapes, inputRanks, inputValues,
                             inputValueCounts, numInputs, tArgs, numTArgs, iArgs, numIArgs, outputTypeCodes, numOutputs);
    std::string nativeReason;
    const std::string token = sd::kernelspec::selectedRowGraphOfCall(spec, call, nativeReason);
    result = token.empty() ? "NATIVE " + nativeReason : "GRAPH " + token;
  } catch (const std::exception& e) {
    result = std::string("-1 ") + e.what();
  }
  return result.c_str();
}

// NativeOpsDsp.h (coordinator ruling 6c2725a5). The census's own cell for one call (laneCoverageOfCall), under the
// same two probe scopes as kernelSpecSelectedRowGraph: it describes and admits a sample.
const char* kernelSpecLaneCallCoverage(const char* engine, const char* opNameOrAlias, const int* inputTypeCodes,
                                       const sd::LongType* inputShapes, const int* inputRanks,
                                       const sd::LongType* inputValues, const int* inputValueCounts, int numInputs,
                                       const double* tArgs, int numTArgs, const sd::LongType* iArgs, int numIArgs,
                                       const int* outputTypeCodes, int numOutputs) {
  static thread_local std::string result;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    if (engine == nullptr || *engine == '\0') THROW_EXCEPTION("kernelSpecLaneCallCoverage: no lane is named");
    const sd::kernelspec::KernelSpec& spec = registeredRowOfCall("kernelSpecLaneCallCoverage", opNameOrAlias);
    const sd::kernelspec::RowGraphCall call =
        rowGraphCallOfArrays("kernelSpecLaneCallCoverage", inputTypeCodes, inputShapes, inputRanks, inputValues,
                             inputValueCounts, numInputs, tArgs, numTArgs, iArgs, numIArgs, outputTypeCodes, numOutputs);
    std::string nativeReason;
    const sd::kernelspec::LaneCoverageRow cell = sd::kernelspec::laneCoverageOfCall(engine, spec, call, nativeReason);
    result = !nativeReason.empty()
                 ? "NATIVE " + nativeReason
                 : std::string("CELL ") + sd::kernelspec::laneCoverageVerdictName(cell.verdict) + " " +
                       (cell.cause.empty() ? std::string("-") : cell.cause) + " " + cell.reason;
  } catch (const std::exception& e) {
    result = std::string("-1 ") + e.what();
  }
  return result.c_str();
}

// ADR-0184 row registry (NativeOpsDsp.h, KernelSpecRowRegistry.h). The lane cells and the vendor census are
// dry-run admissions, so they run under the same two scopes as the row sweep.
const char* kernelSpecRowRegistryReport(const char* rows) {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::reference::formatKernelSpecRowRegistry(commaSeparatedRowNames(rows));
  } catch (const std::exception& e) {
    std::string what = e.what();
    std::replace(what.begin(), what.end(), '\n', ' ');
    report = "KSREGISTRY_ERROR " + what + "\n";
  }
  return report.c_str();
}

// ADR-0184 delegation vendor op list (NativeOpsDsp.h, DelegationVendorOpList.h). It reads registration data and
// admits nothing, as a census read like the row registry above. The first read of a lane builds and seals its tables;
// a seal that throws is answered as an error line, so the throw's error context is restored.
const char* delegationVendorOpListReport() {
  static thread_local std::string report;
  try {
    sd::kernelspec::KernelSpecCensusProbeScope censusProbeScope;
    sd::ErrorContextProbeGuard errorContextGuard;
    report = sd::kernelspec::formatDelegationVendorOpListReport();
  } catch (const std::exception& e) {
    std::string what = e.what();
    std::replace(what.begin(), what.end(), '\n', ' ');
    report = "DELEGATION_OPLIST_ERROR " + what + "\n";
  }
  return report.c_str();
}

// ADR-0141 Phase 2: see NativeOpsDsp.h's doc comment for the full return
// contract. `context` is used exactly as execCustomOp2 uses its own
// OpaqueContext* (OpaqueContext IS sd::graph::Context, legacy/NativeOps.h;
// no cast) -- the caller builds it with the op's real inputs, iArgs/tArgs/
// bArgs/dArgs and already-shaped output NDArrays bound, precisely as it
// would to execute the op for real. This never duplicates EagerDispatch.h's
// own identity/dispatch decode: eagerOpIdentity + EagerInvocation +
// dispatchEager (inside evaluateEagerCallOnReferenceLane) are the SAME
// central entry every eager platform helper (CPU-MLIR, Vulkan, ACL) answers
// to.
const char* evaluateOpOnReferenceLane(sd::Pointer * /*extraPointers*/, sd::LongType hash, OpaqueContext *context) {
  static thread_local std::string result;
  try {
    sd::ErrorContextProbeGuard referenceErrorContextGuard;
    if (context == nullptr) {
      result = "REJECTED:null context";
      return result.c_str();
    }
    sd::kernelspec::registerBuiltinKernelSpecs();
    const sd::kernelspec::EagerIdentity identity = sd::kernelspec::eagerOpIdentity(hash);
    if (!identity.rejection.empty()) {
      result = std::string("REJECTED:") + identity.rejection;
      return result.c_str();
    }
    sd::kernelspec::EagerInvocation call(identity, *context, context->fastpath_out(), sd::graph::SOURCE_CONSTANT,
                                         &context->randomGenerator());
    result = sd::kernelspec::reference::evaluateEagerCallOnReferenceLane(call);
  } catch (const std::exception& e) {
    result = std::string("REFERENCE_ERROR:") + e.what();
  } catch (...) {
    result = "REFERENCE_ERROR: a non-std::exception";
  }
  return result.c_str();
}

// The leaf envelope of one output (NativeOpsDsp.h has the return contract). The
// identity and invocation are built exactly as evaluateOpOnReferenceLane builds
// them; LeafEnvelope.h does the replays.
const char* evaluateOpLeafEnvelopeOnReferenceLane(sd::Pointer * /*extraPointers*/, sd::LongType hash,
                                                  OpaqueContext *context, const char *laneEngine, int outputIndex,
                                                  double *envelope, sd::LongType length) {
  static thread_local std::string result;
  try {
    sd::ErrorContextProbeGuard referenceErrorContextGuard;
    if (context == nullptr) {
      result = "REJECTED:null context";
      return result.c_str();
    }
    sd::kernelspec::registerBuiltinKernelSpecs();
    const sd::kernelspec::EagerIdentity identity = sd::kernelspec::eagerOpIdentity(hash);
    if (!identity.rejection.empty()) {
      result = std::string("REJECTED:") + identity.rejection;
      return result.c_str();
    }
    sd::kernelspec::EagerInvocation call(identity, *context, context->fastpath_out(), sd::graph::SOURCE_CONSTANT,
                                         &context->randomGenerator());
    result = sd::kernelspec::reference::evaluateLeafEnvelopeOnReferenceLane(call, laneEngine, outputIndex, envelope,
                                                                            length);
  } catch (const std::exception& e) {
    result = std::string("REFERENCE_ERROR:") + e.what();
  } catch (...) {
    result = "REFERENCE_ERROR: a non-std::exception";
  }
  return result.c_str();
}

// The ladder precision envelope of one output (NativeOpsDsp.h has the return
// contract). The identity and invocation are built exactly as
// evaluateOpLeafEnvelopeOnReferenceLane builds them; ReferenceLaneHarness.h's
// precisionEnvelopeOfEagerCall does the walk.
const char* evaluateOpPrecisionEnvelopeOnReferenceLane(sd::Pointer * /*extraPointers*/, sd::LongType hash,
                                                       OpaqueContext *context, int outputIndex, double *centre,
                                                       double *radius, int *centreIsNativeWalk,
                                                       sd::LongType length) {
  static thread_local std::string result;
  try {
    sd::ErrorContextProbeGuard referenceErrorContextGuard;
    if (context == nullptr) {
      result = "REJECTED:null context";
      return result.c_str();
    }
    sd::kernelspec::registerBuiltinKernelSpecs();
    const sd::kernelspec::EagerIdentity identity = sd::kernelspec::eagerOpIdentity(hash);
    if (!identity.rejection.empty()) {
      result = std::string("REJECTED:") + identity.rejection;
      return result.c_str();
    }
    sd::kernelspec::EagerInvocation call(identity, *context, context->fastpath_out(), sd::graph::SOURCE_CONSTANT,
                                         &context->randomGenerator());
    result = sd::kernelspec::reference::precisionEnvelopeOfEagerCall(call, outputIndex, centre, radius,
                                                                     centreIsNativeWalk, length);
  } catch (const std::exception& e) {
    result = std::string("REFERENCE_ERROR:") + e.what();
  } catch (...) {
    result = "REFERENCE_ERROR: a non-std::exception";
  }
  return result.c_str();
}

void opCoverageLedgerSetEnabled(bool enabled) { sd::coverage::setLedgerEnabled(enabled); }

bool opCoverageLedgerIsEnabled() { return sd::coverage::ledgerEnabled(); }

const char* opCoverageLedgerDrainJson() { return sd::coverage::drainLedgerJson(); }

void opCoverageLedgerRecordLegacy(int familyCode, int opNum, int dtypeValue, bool failed,
                                   const char* failureMessage) {
  sd::coverage::recordLegacyOpExecution(familyCode, opNum, dtypeValue, failed, failureMessage);
}

const char* opCoverageLedgerLaneAudit() {
  static thread_local std::string failures;
  failures = sd::kernelspec::nativeCoverageLaneNameForBackendAuditFailures();
  return failures.c_str();
}

const char* loadCustomKernelSpecsFromJson(const char* json, const char* sourceHint) {
  static thread_local std::string result;
  try {
    if (json == nullptr) {
      result = "ERROR:json is null";
      return result.c_str();
    }
    const std::string hint = sourceHint != nullptr ? std::string(sourceHint) : std::string();
    const auto res = sd::kernelspec::loadSideLoadedKernelSpecsFromJson(json, hint);
    result = res.ok ? std::string() : (std::string("ERROR:") + res.error);
  } catch (const std::exception& e) {
    result = std::string("ERROR:") + e.what();
  } catch (...) {
    result = "ERROR:unknown non-std exception";
  }
  return result.c_str();
}

const char* loadCustomKernelSpecsFromFile(const char* path) {
  static thread_local std::string result;
  try {
    if (path == nullptr || path[0] == '\0') {
      result = "ERROR:path is null or empty";
      return result.c_str();
    }
    const auto res = sd::kernelspec::loadSideLoadedKernelSpecsFromFile(path);
    result = res.ok ? std::string() : (std::string("ERROR:") + res.error);
  } catch (const std::exception& e) {
    result = std::string("ERROR:") + e.what();
  } catch (...) {
    result = "ERROR:unknown non-std exception";
  }
  return result.c_str();
}

const char* unloadCustomKernelSpecBundle(const char* bundleId) {
  static thread_local std::string result;
  try {
    if (bundleId == nullptr || bundleId[0] == '\0') {
      result = "ERROR:bundleId is null or empty";
      return result.c_str();
    }
    std::string err;
    const bool ok = sd::kernelspec::unloadSideLoadedKernelSpecBundle(bundleId, &err);
    result = ok ? std::string() : (std::string("ERROR:") + err);
  } catch (const std::exception& e) {
    result = std::string("ERROR:") + e.what();
  } catch (...) {
    result = "ERROR:unknown non-std exception";
  }
  return result.c_str();
}

void resetCustomKernelSpecs() {
  sd::kernelspec::resetSideLoadedKernelSpecs();
}

const char* describeSideLoadedKernelSpecs() {
  static thread_local std::string summary;
  summary = sd::kernelspec::describeSideLoadedKernelSpecs();
  return summary.c_str();
}

void setPlanRandomGenerator(sd::Pointer planHandle, OpaqueRandomGenerator* rng) {
  if (planHandle == nullptr) return;
  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)->bindRandomGenerator(rng);
}

int getPlanSlotOutputDisposition(sd::Pointer planHandle, int slotIdx) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  if (slotIdx < 0 || slotIdx >= plan->getTotalOutputSlots()) return -1;
  // Compares pointers only: a withheld value may wrap storage the caller freed.
  if (plan->getSlotOutputArray(slotIdx) == nullptr) return 0;
  return plan->getIntrospectableSlotArray(slotIdx) != nullptr ? 1 : 2;
}

int isPlanCompilationSealed(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return plan->isCompilationSealed() ? 1 : 0;
}

long long getPlanMidExecutionCompileCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return -1;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  return static_cast<long long>(plan->getMidExecutionCompileCount());
}

void resetPlanMidExecutionCompileCount(sd::Pointer planHandle) {
  if (planHandle == nullptr) return;
  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  plan->resetMidExecutionCompileCount();
}

const char* getPlanLifecycleSnapshot(sd::Pointer planHandle) {
  static thread_local std::string result;
  if (planHandle == nullptr) {
    result = "valid=false";
    return result.c_str();
  }

  auto* plan = reinterpret_cast<NativeDynamicShapePlan*>(planHandle);
  const auto& lifecycle = plan->planLifecycle();
  const auto& segments = plan->getSegments();
  int buildingSegments = 0;
  int sealedSegments = 0;
  int failedSegments = 0;
  for (const auto& segment : segments) {
    switch (segment.exec.graphNodePhase()) {
      case sd::graph::GraphNodePhase::BUILDING:
        ++buildingSegments;
        break;
      case sd::graph::GraphNodePhase::SEALED:
        ++sealedSegments;
        break;
      case sd::graph::GraphNodePhase::FAILED:
        ++failedSegments;
        break;
    }
  }

  result = "valid=true;planPhase=" + std::to_string(lifecycle.toLegacyCode()) +
           ";graphNodePhase=" + std::to_string(static_cast<int>(lifecycle.phase)) +
           ";buildStage=" + std::to_string(static_cast<int>(lifecycle.buildStage)) +
           ";executionCount=" + std::to_string(plan->getExecuteCount()) +
           ";postFreezeExecutionCount=" + std::to_string(lifecycle.postFreezeExecCount) +
           ";pointersStableCount=" + std::to_string(lifecycle.pointersStableCount) +
           ";compilationDone=" + (lifecycle.compilationDone ? "true" : "false") +
           ";segmentCount=" + std::to_string(static_cast<int>(segments.size())) +
           ";buildingSegments=" + std::to_string(buildingSegments) +
           ";sealedSegments=" + std::to_string(sealedSegments) +
           ";failedSegments=" + std::to_string(failedSegments);
  return result.c_str();
}

sd::Pointer loadModelFromFile(const char* filePath) {
  return loadModelFromFileWithOptions(filePath, false);
}

sd::Pointer loadModelFromFileWithOptions(const char* filePath,
                                         bool requireFileBacked) {
  LoadedModelHandle* handle = nullptr;
  try {
    if (filePath == nullptr) {
      DSP_DIAG(COMPILE, "loadModelFromFile: null file path");
      setDspNativeError(1, "loadModelFromFile: null file path");
      return nullptr;
    }

    handle = new LoadedModelHandle();
    std::string path(filePath);
    std::string pathLower = path;
    std::transform(pathLower.begin(), pathLower.end(), pathLower.begin(),
                   [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    const bool isSdz = pathLower.size() > 4 &&
                       pathLower.substr(pathLower.size() - 4) == ".sdz";
    const bool isSdnb = pathLower.size() > 5 &&
                        pathLower.substr(pathLower.size() - 5) == ".sdnb";

    if (isSdz) {
      handle->sdzReader = sd::graph::SdzReader::openFile(filePath);
      if (handle->sdzReader == nullptr) {
        DSP_DIAG(COMPILE, "loadModelFromFile: failed to open SDZ file: %s", filePath);
        delete handle;
        return nullptr;
      }
      handle->model = handle->sdzReader->load(true, requireFileBacked);
    } else if (isSdnb) {
      handle->sdnbReader = sd::graph::SdnbReader::openFile(filePath);
      if (handle->sdnbReader == nullptr) {
        DSP_DIAG(COMPILE, "loadModelFromFile: failed to open SDNB file: %s", filePath);
        delete handle;
        return nullptr;
      }
      handle->model =
          handle->sdnbReader->loadAllOwned(true, requireFileBacked);
    } else {
      handle->sdzReader = sd::graph::SdzReader::openFile(filePath);
      if (handle->sdzReader != nullptr) {
        handle->model = handle->sdzReader->load(true, requireFileBacked);
      } else {
        handle->sdnbReader = sd::graph::SdnbReader::openFile(filePath);
        if (handle->sdnbReader == nullptr) {
          DSP_DIAG(COMPILE,
                   "loadModelFromFile: cannot open file as SDZ or SDNB: %s",
                   filePath);
          delete handle;
          return nullptr;
        }
        handle->model =
            handle->sdnbReader->loadAllOwned(true, requireFileBacked);
      }
    }

    if (!handle->model.graph) {
      DSP_DIAG(COMPILE,
               "loadModelFromFile: file did not yield a valid FlatGraph: %s",
               filePath);
      setDspNativeError(
          2, std::string("loadModelFromFile: file did not yield a valid "
                         "file-backed FlatGraph: ") + filePath);
      delete handle;
      return nullptr;
    }

    DSP_DIAG(COMPILE, "loaded model: %d vars, %d placeholders from %s",
             static_cast<int>(handle->model.variables.size()),
             static_cast<int>(handle->model.placeholderNames.size()), filePath);
    setDspNativeError(0, "");
    return reinterpret_cast<sd::Pointer>(handle);
  } catch (const std::exception& e) {
    DSP_DIAG(COMPILE, "loadModelFromFile: exception: %s", e.what());
    setDspNativeError(3, e.what());
    delete handle;
    return nullptr;
  }
}

OpaqueNDArray getLoadedModelVariable(sd::Pointer modelHandle,
                                     const char* variableName) {
  if (modelHandle == nullptr || variableName == nullptr) return nullptr;
  auto* handle = reinterpret_cast<LoadedModelHandle*>(modelHandle);
  auto it = handle->model.variables.find(variableName);
  return it == handle->model.variables.end() ? nullptr : it->second;
}

int getLoadedModelVariableShape(sd::Pointer modelHandle,
                                const char* variableName,
                                sd::LongType* dimensions,
                                int maxRank) {
  if (modelHandle == nullptr || variableName == nullptr || maxRank < 0) return -1;
  auto* handle = reinterpret_cast<LoadedModelHandle*>(modelHandle);
  const auto* graph = handle->model.graph;
  const auto* variables = graph == nullptr ? nullptr : graph->variables();
  if (variables == nullptr) return -1;

  for (unsigned int index = 0; index < variables->size(); ++index) {
    const auto* variable = variables->Get(index);
    if (variable == nullptr || variable->name() == nullptr ||
        variable->name()->str() != variableName) {
      continue;
    }
    const auto* shape = variable->shape();
    if (shape == nullptr || shape->size() == 0) return -1;
    const int rank = static_cast<int>(shape->size());
    if (dimensions != nullptr) {
      if (maxRank < rank) return -1;
      for (int axis = 0; axis < rank; ++axis) {
        dimensions[axis] = static_cast<sd::LongType>(shape->Get(axis));
      }
    }
    return rank;
  }
  return -1;
}

sd::Pointer compileModelPlan(sd::Pointer modelHandle,
                             sd::Pointer requestedOutputNames,
                             int numOutputs) {
  return compileModelPlanWithRuntimeOptions(
      modelHandle, requestedOutputNames, numOutputs,
      static_cast<int>(sd::graph::GraphExecutionMode::GEM_AUTO), true, "", "",
      "");
}

sd::Pointer compileModelPlanWithRuntimeOptions(
    sd::Pointer modelHandle, sd::Pointer requestedOutputNames, int numOutputs,
    int graphExecutionMode, bool runtimeCompilationAllowed,
    const char* runtimeArtifactDirectory,
    const char* deviceCompilationCacheDirectory,
    const char* deviceCompilationCacheModelKey) {
  try {
    if (modelHandle == nullptr) {
      DSP_DIAG(COMPILE, "compileModelPlan: null model handle");
      setDspNativeError(1, "compileModelPlan: null model handle");
      return nullptr;
    }

    auto* handle = reinterpret_cast<LoadedModelHandle*>(modelHandle);
    if (!handle->model.graph) {
      DSP_DIAG(COMPILE, "compileModelPlan: model has no graph");
      setDspNativeError(2, "compileModelPlan: model has no graph");
      return nullptr;
    }
    if (numOutputs < 0 ||
        (numOutputs > 0 && requestedOutputNames == nullptr)) {
      setDspNativeError(3, "compileModelPlan: invalid requested outputs");
      return nullptr;
    }

    auto** outputNames = reinterpret_cast<const char**>(requestedOutputNames);
    std::vector<std::string> outputs;
    for (int i = 0; i < numOutputs; ++i) {
      if (outputNames[i] != nullptr) outputs.emplace_back(outputNames[i]);
    }

    auto mode = static_cast<sd::graph::GraphExecutionMode>(graphExecutionMode);
    if (mode < sd::graph::GraphExecutionMode::GEM_AUTO ||
        mode > sd::graph::GraphExecutionMode::GEM_ONEDNN) {
      mode = sd::graph::GraphExecutionMode::GEM_AUTO;
    }

    sd::graph::NativePlanCompileOptions compileOptions;
    compileOptions.runtimeCompilationAllowed = runtimeCompilationAllowed;
    compileOptions.runtimeArtifactDirectory =
        runtimeArtifactDirectory == nullptr ? "" : runtimeArtifactDirectory;
    compileOptions.deviceCompilationCacheDirectory =
        deviceCompilationCacheDirectory == nullptr
            ? ""
            : deviceCompilationCacheDirectory;
    compileOptions.deviceCompilationCacheModelKey =
        deviceCompilationCacheModelKey == nullptr
            ? ""
            : deviceCompilationCacheModelKey;

#if defined(HAVE_VULKAN) && HAVE_VULKAN
    // On Android (and other sandboxed runtimes), $HOME is unset or read-only.
    // Route Vulkan's Tier-1 SPIR-V and Tier-2 VkPipelineCache disk caches into
    // the app-supplied writable deviceCompilationCacheDirectory so on-device
    // MLIR->SPIR-V compilation persists across sessions.
    if (!compileOptions.deviceCompilationCacheDirectory.empty()) {
      auto& vkCfg = sd::config::VulkanConfig::getInstance();
      if (vkCfg.spirvCacheDir().empty()) {
        vkCfg.setSpirvCacheDir(
            compileOptions.deviceCompilationCacheDirectory + "/vulkan/spirv_cache");
      }
      if (vkCfg.pipelineCacheDir().empty()) {
        vkCfg.setPipelineCacheDir(
            compileOptions.deviceCompilationCacheDirectory + "/vulkan/pipeline_cache");
      }
    }
#endif

    std::string compileError;
    auto* plan = NativeDynamicShapePlan::fromFlatGraph(
        handle->model.graph, handle->model.variables, outputs, mode,
        &compileError, compileOptions);
    if (plan == nullptr) {
      DSP_DIAG(COMPILE, "compileModelPlan: failed to compile plan");
      setDspNativeError(
          4, compileError.empty() ? "compileModelPlan: failed to compile plan"
                                  : compileError);
      return nullptr;
    }

    DSP_DIAG(COMPILE, "compiled model plan: %d slots, %d outputs",
             plan->getNumSlots(), plan->getNumRequestedOutputs());
    setDspNativeError(0, "");
    return reinterpret_cast<sd::Pointer>(plan);
  } catch (const std::exception& e) {
    DSP_DIAG(COMPILE, "compileModelPlan: exception: %s", e.what());
    setDspNativeError(5, e.what());
    return nullptr;
  }
}

void freeLoadedModel(sd::Pointer modelHandle) {
  delete reinterpret_cast<LoadedModelHandle*>(modelHandle);
}

void setPlanGraphExecutionMode(sd::Pointer planHandle, int mode) {
  if (planHandle == nullptr) return;

  const auto requested = static_cast<sd::graph::GraphExecutionMode>(mode);
  auto applied = requested;
  if (applied < sd::graph::GraphExecutionMode::GEM_AUTO ||
      applied > sd::graph::GraphExecutionMode::GEM_ONEDNN) {
    applied = sd::graph::GraphExecutionMode::GEM_AUTO;
  }

  reinterpret_cast<NativeDynamicShapePlan*>(planHandle)
      ->setGraphExecutionMode(applied);
  DSP_DIAG(BACKEND,
           "setPlanGraphExecutionMode: requested=%d(%s) applied=%d(%s)",
           mode,
           sd::graph::ModeContract::modeName(static_cast<int>(requested)),
           static_cast<int>(applied),
           sd::graph::ModeContract::modeName(static_cast<int>(applied)));
}

// =============================================================================
// SSD / Tiered Mixture-of-Experts Streaming Store C ABI Bridge
// =============================================================================

sd::LongType createExpertStreamStore(
    int tierMode,
    sd::LongType deviceCacheBytes,
    sd::LongType hostCacheBytes,
    sd::LongType memoryFloorBytes,
    bool useIoUring,
    bool useODirect,
    bool apstKeepAlive,
    const char* mirrorDir,
    int mirrorHeadPpm,
    int mirrorMinExperts,
    const char* histogramPath,
    bool autoHistogram,
    sd::LongType autoHistogramFlushTokens,
    bool carEnabled,
    float carTau0,
    float carTau,
    int carMaxTokens,
    int deviceId) {
  try {
    sd::execution::ExpertStreamConfig cfg;
    cfg.tierMode = static_cast<sd::execution::ExpertTierMode>(tierMode);
    cfg.deviceCacheBytes = static_cast<int64_t>(deviceCacheBytes);
    cfg.hostCacheBytes = static_cast<int64_t>(hostCacheBytes);
    cfg.memoryFloorBytes = static_cast<int64_t>(memoryFloorBytes);
    cfg.useIoUring = useIoUring;
    cfg.useODirect = useODirect;
    cfg.apstKeepAlive = apstKeepAlive;
    if (mirrorDir != nullptr) cfg.mirrorDir = mirrorDir;
    cfg.mirrorHeadPpm = mirrorHeadPpm;
    cfg.mirrorMinExperts = mirrorMinExperts;
    if (histogramPath != nullptr) cfg.histogramPath = histogramPath;
    cfg.autoHistogram = autoHistogram;
    cfg.autoHistogramFlushTokens = static_cast<int64_t>(autoHistogramFlushTokens);
    cfg.carEnabled = carEnabled;
    cfg.carTau0 = carTau0;
    cfg.carTau = carTau;
    cfg.carMaxTokens = carMaxTokens;
    cfg.deviceId = deviceId;
    auto store = std::make_shared<sd::execution::ExpertStreamStore>(cfg);
    return static_cast<sd::LongType>(sd::execution::ExpertStreamStore::registerStore(std::move(store)));
  } catch (const std::exception& e) {
    sd_printf("createExpertStreamStore failed: %s\n", e.what());
    return 0;
  }
}

int registerExpertStreamLayer(
    sd::LongType storeId,
    int layerIdx,
    int numExperts,
    int topK,
    sd::LongType dIn,
    sd::LongType hExp,
    bool fusedGateUp,
    const char* gateShardPath,
    sd::LongType gateBaseOffset,
    sd::LongType gateExpertStride,
    sd::LongType gatePieceBytes,
    sd::LongType gateRows,
    sd::LongType gateRowBytes,
    int gateQuantType,
    int gateDataType,
    const char* upShardPath,
    sd::LongType upBaseOffset,
    sd::LongType upExpertStride,
    sd::LongType upPieceBytes,
    sd::LongType upRows,
    sd::LongType upRowBytes,
    int upQuantType,
    int upDataType,
    const char* downShardPath,
    sd::LongType downBaseOffset,
    sd::LongType downExpertStride,
    sd::LongType downPieceBytes,
    sd::LongType downRows,
    sd::LongType downRowBytes,
    int downQuantType,
    int downDataType) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store) return -1;
  sd::execution::ExpertLayerDescriptor desc;
  desc.layerIdx = layerIdx;
  desc.numExperts = numExperts;
  desc.topK = topK;
  desc.dIn = static_cast<int64_t>(dIn);
  desc.hExp = static_cast<int64_t>(hExp);
  desc.fusedGateUp = fusedGateUp;

  if (!fusedGateUp) {
    if (gateShardPath != nullptr) desc.gate.shardPath = gateShardPath;
    desc.gate.baseOffsetBytes = static_cast<int64_t>(gateBaseOffset);
    desc.gate.expertStrideBytes = static_cast<int64_t>(gateExpertStride);
    desc.gate.pieceBytes = static_cast<int64_t>(gatePieceBytes);
    desc.gate.rows = static_cast<int64_t>(gateRows);
    desc.gate.rowBytes = static_cast<int64_t>(gateRowBytes);
    desc.gate.quantType = gateQuantType;
    desc.gate.dataType = static_cast<sd::DataType>(gateDataType);
  }

  if (upShardPath != nullptr) desc.up.shardPath = upShardPath;
  desc.up.baseOffsetBytes = static_cast<int64_t>(upBaseOffset);
  desc.up.expertStrideBytes = static_cast<int64_t>(upExpertStride);
  desc.up.pieceBytes = static_cast<int64_t>(upPieceBytes);
  desc.up.rows = static_cast<int64_t>(upRows);
  desc.up.rowBytes = static_cast<int64_t>(upRowBytes);
  desc.up.quantType = upQuantType;
  desc.up.dataType = static_cast<sd::DataType>(upDataType);

  if (downShardPath != nullptr) desc.down.shardPath = downShardPath;
  desc.down.baseOffsetBytes = static_cast<int64_t>(downBaseOffset);
  desc.down.expertStrideBytes = static_cast<int64_t>(downExpertStride);
  desc.down.pieceBytes = static_cast<int64_t>(downPieceBytes);
  desc.down.rows = static_cast<int64_t>(downRows);
  desc.down.rowBytes = static_cast<int64_t>(downRowBytes);
  desc.down.quantType = downQuantType;
  desc.down.dataType = static_cast<sd::DataType>(downDataType);

  return store->registerLayer(desc) ? 0 : -2;
}

int finalizeExpertStreamStore(sd::LongType storeId) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store) return -1;
  return store->finalizeLayout() ? 0 : -2;
}

int prefetchExpertStreamLayer(
    sd::LongType storeId, int layerIdx, const int* expertIds, int count, int maxLoads) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store) return 0;
  return store->prefetchLayerAsync(layerIdx, expertIds, count, maxLoads);
}

int seedExpertStreamHistogram(sd::LongType storeId, const char* histogramPath) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store || histogramPath == nullptr) return 0;
  return store->seedFromHistogram(histogramPath);
}

int saveExpertStreamHistogram(sd::LongType storeId, const char* histogramPath) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store || histogramPath == nullptr) return -1;
  return store->saveHistogram(histogramPath) ? 0 : -2;
}

sd::LongType releaseExpertStreamBytes(sd::LongType storeId, sd::LongType bytesToRelease) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store) return 0;
  return static_cast<sd::LongType>(store->releaseBytes(static_cast<int64_t>(bytesToRelease)));
}

void restoreExpertStreamCapacity(sd::LongType storeId) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (store) store->restoreCapacity();
}

void setExpertStreamCarConfig(
    sd::LongType storeId, bool enabled, float tau0, float tau, int maxTokens) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (store) store->setCarConfig(enabled, tau0, tau, maxTokens);
}

void setExpertStreamActiveTokenLimit(sd::LongType storeId, int maxTokens) {
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (store) store->setActiveTokenLimit(maxTokens);
}

const char* getExpertStreamStoreStatsJson(sd::LongType storeId) {
  static thread_local std::string json;
  auto store = sd::execution::ExpertStreamStore::lookupStore(static_cast<int64_t>(storeId));
  if (!store) {
    json = "{}";
    return json.c_str();
  }
  const auto st = store->getStats();
  std::ostringstream oss;
  oss << "{"
      << "\"effectiveTierMode\":" << st.effectiveTierMode
      << ",\"ioBackendCode\":" << st.ioBackendCode
      << ",\"totalDeviceSlots\":" << st.totalDeviceSlots
      << ",\"activeDeviceSlots\":" << st.activeDeviceSlots
      << ",\"totalHostSlots\":" << st.totalHostSlots
      << ",\"activeHostSlots\":" << st.activeHostSlots
      << ",\"devicePoolBytes\":" << st.devicePoolBytes
      << ",\"hostPoolBytes\":" << st.hostPoolBytes
      << ",\"releasedDeviceBytes\":" << st.releasedDeviceBytes
      << ",\"tier0Hits\":" << st.tier0Hits
      << ",\"tier1HostHits\":" << st.tier1HostHits
      << ",\"tier2SsdMisses\":" << st.tier2SsdMisses
      << ",\"ssdBytesRead\":" << st.ssdBytesRead
      << ",\"hostH2dBytes\":" << st.hostH2dBytes
      << ",\"ssdReadMicros\":" << st.ssdReadMicros
      << ",\"h2dTransferMicros\":" << st.h2dTransferMicros
      << ",\"prefetchLoads\":" << st.prefetchLoads
      << ",\"prefetchHits\":" << st.prefetchHits
      << ",\"carSubstitutions\":" << st.carSubstitutions
      << ",\"overlapWaves\":" << st.overlapWaves
      << ",\"multiWaveSplits\":" << st.multiWaveSplits
      << ",\"mirrorRingReads\":" << st.mirrorRingReads
      << "}";
  json = oss.str();
  return json.c_str();
}

void destroyExpertStreamStore(sd::LongType storeId) {
  sd::execution::ExpertStreamStore::unregisterStore(static_cast<int64_t>(storeId));
}


