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

#include <config.h>
#include <algorithm>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <helpers/ShapeBuilders.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnostics.h>
#include <graph/cpu/OneDnnGraphKernelExprLane.h>
#include <graph/kernelspec/AclLaneMetadata.h>
#include <graph/kernelspec/ApproximateLeaves.h>
#include <graph/kernelspec/ContractionUlpBounds.h>
#include <graph/dispatch/CoverageExemptions.h>
#include <graph/kernelspec/FoldFamilyOfRow.h>
#include <graph/kernelspec/FoldUlpBounds.h>
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/dispatch/DerivedDelegationHelper.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/DeviceTypeLegalization.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <execution/EngineNames.h>
#include <system/Environment.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/RowTyping.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/NnapiLaneMetadata.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/ExprNodeCopy.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecConsistency.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/LaneFusionEdges.h>
#include <graph/kernelspec/LayoutIndexTemplates.h>
#include <graph/kernelspec/MatmulGemmFlags.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/NodePolicyTemplates.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RowGraphDispatch.h>
#include <graph/kernelspec/RowProgramSelector.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <graph/kernelspec/RuntimeOracles.h>
// SpatialTransformStageHooks.h (deformablePositionsEmulated) names FamilyTag, which FamilyStageDispatch.h defines and
// only RowDispatchTemplates.h may include; that chain (FamilyStageDispatch.h -> FamilyStageHooks.h) includes the
// spatial-transform hooks itself, in the order they compile in.
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/SimtTokens.h>
#include <graph/kernelspec/TokenSamplerContract.h>
#if HAVE_ONEDNN
#include <ops/declarable/platform/mkldnn/onednnLayoutCopyFacts.h>
#endif
#include <types/float16.h>
#include <types/bfloat16.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <system/op_boilerplate.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

const char* contractKind(KernelIdentityKind k) {
  switch (k) {
    case KernelIdentityKind::CANONICAL: return "CANONICAL_CONTRACT_MISMATCH";
    case KernelIdentityKind::LEGACY: return "LEGACY_CONTRACT_MISMATCH";
    case KernelIdentityKind::NATIVE_FUSED: return "NATIVE_FUSED_CONTRACT_MISMATCH";
  }
  return "CONTRACT_MISMATCH";
}

void addIssue(std::vector<KernelSpecCatalogIssue>& issues, const std::string& specName, const char* kind,
              const std::string& detail) {
  KernelSpecCatalogIssue issue;
  issue.specName = specName;
  issue.lookupName = specName;
  issue.kind = kind;
  issue.detail = detail;
  issues.push_back(issue);
}

// ADR-0141 "Registered traits reach admission": the override the self-check
// below registers -- the lane's OWN traits (found by its table accessor among
// the planner-registered entries) with fmaPolicy VENDOR_DECIDES.
LaneTableTraits vendorDecidesTraitsOverride(ErasedLaneAccessor accessor) {
  LaneTableTraits traits;
  bool found = false;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    if (lane.accessor != accessor || lane.ownTraits == nullptr) continue;
    traits = lane.ownTraits(accessor);
    found = true;
    break;
  }
  if (!found) THROW_EXCEPTION("vendorDecidesTraitsOverride: no registered lane owns this table accessor");
  traits.fmaPolicy = NativeFmaPolicy::VENDOR_DECIDES;
  return traits;
}

// A registration's traits, not its borrowed tables' own, decide erased
// admission (RegisteredLaneTables::admit, what admitOnRegisteredLane calls).
// Two witnesses, because the bounded-numerics pass (ADR-0141)
// made admitFmaSum admit every VENDOR_DECIDES product-fed-sum shape
// unconditionally, removing the one outcome difference the first witness
// used to rely on:
//   1. Real-lane end-to-end plumbing. Witness row: axpy FLOAT32 (z = a*y +
//      x, exactly one product-fed sum). For every lane registered with its
//      own SEPARATE or CONTRACT_ONE_PRODUCT policy that admits it, a copy
//      of that registration whose traits are the lane's own with fmaPolicy
//      VENDOR_DECIDES is required to ALSO admit it (both policies admit a
//      single-product sum unconditionally now) -- this only proves the
//      override reaches admitFmaSum at all through the real lane/dispatch
//      path, not that the fmaPolicy VALUE drives the branch. A lane whose
//      overridden copy declines is LANE_TRAITS_OVERRIDE_IGNORED (gating:
//      either the override never reached admission or the witness search
//      is broken). No lane admitting the row at all is reported, not gated
//      (DSP_DIAG VERIFY LANE_TRAITS_OVERRIDE_UNWITNESSED).
//   2. Direct policy-value proof. A synthetic two-product sum (a*b + c*d,
//      no registered row composes this shape -- see the comment at the
//      synthetic probe below) must decline under CONTRACT_ONE_PRODUCT and
//      admit under VENDOR_DECIDES on the SAME ExprGraph node, proving
//      admitFmaSum's branch selection is still driven by the policy's own
//      fmaPolicy field. A mismatch is also LANE_TRAITS_OVERRIDE_IGNORED.
// Neither witness's copy is ever registered, so no synthetic engine
// registered, so no synthetic engine reaches coverage or the planner.
void checkRegisteredTraitsReachAdmission(std::vector<KernelSpecCatalogIssue>& issues) {
  const KernelSpec* row = KernelSpecRegistry::getInstance().find("axpy");
  if (row == nullptr) {
    DSP_DIAG(VERIFY, "LANE_TRAITS_OVERRIDE_UNWITNESSED: the axpy row is not compiled into this build");
    return;
  }
  int witnesses = 0;
  std::string unwitnessed;
  std::set<ErasedLaneAccessor> checked;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    // Each lane's own registration once; a re-registration of the same
    // tables (Hexagon, Level Zero, Metal) runs the same erased wrapper.
    if (lane.ownTraits == nullptr || lane.traits != lane.ownTraits || !checked.insert(lane.accessor).second) continue;
    LaneTableTraits own;
    try {
      own = lane.traits(lane.accessor);
    } catch (const std::exception&) {
      continue;  // LANE_TRAITS_UNREADABLE, reported by the policy check
    }
    const char* ownPolicy = own.fmaPolicy == NativeFmaPolicy::SEPARATE               ? "SEPARATE"
                            : own.fmaPolicy == NativeFmaPolicy::CONTRACT_ONE_PRODUCT ? "CONTRACT_ONE_PRODUCT"
                                                                                     : nullptr;
    if (ownPolicy == nullptr) continue;
    const std::vector<DeviceProfile> profiles = coverageDeviceProfiles(lane.engine);
    if (profiles.empty()) {
      unwitnessed += " " + lane.engine + "(no coverage device profile)";
      continue;
    }
    const DeviceProfile& device = profiles.front();
    SlotDescriptor sample = describeRowSample(*row, DataType::FLOAT32, device);
    sample.device = device;
    if (!sample.rejection.empty()) {
      unwitnessed += " " + lane.engine + "(sample: " + sample.rejection + ")";
      continue;
    }
    const RowDispatch dispatch = dispatchSlot(sample);
    if (!dispatch.hasProgram() || lane.suppliesType(lane.accessor, dispatch.compute)) {
      unwitnessed += " " + lane.engine + "(no central program to admit)";
      continue;
    }
    RegisteredLaneTables overridden = lane;
    overridden.traits = &vendorDecidesTraitsOverride;
    std::string ownAnswer;
    std::string overriddenAnswer;
    try {
      AdmissionDeviceScope deviceScope(device);
      ownAnswer = lane.admit(lane, dispatch).text();
      if (ownAnswer.empty()) overriddenAnswer = overridden.admit(overridden, dispatch).text();
    } catch (const std::exception& e) {
      addIssue(issues, row->name, "LANE_TRAITS_OVERRIDE_IGNORED",
               "lane '" + lane.engine + "' threw during the registered-traits admission self-check: " + e.what());
      continue;
    }
    if (!ownAnswer.empty()) {
      unwitnessed += " " + lane.engine + "(declines axpy: " + ownAnswer + ")";
      continue;
    }
    // axpy's z = a*y + x is a single-product-fed sum. NumericsPermission.h's
    // bounded-deviation admission policy (ADR-0141) now has
    // admitFmaSum's VENDOR_DECIDES branch admit that exact shape
    // unconditionally (one fma, bounded by construction well inside the
    // declared FLOAT32/DOUBLE threshold) -- `permitted` no longer
    // discriminates this witness, so the only invariant left to prove here
    // is that the override reaches admission AT ALL: a decline would mean
    // either the trait override never reached admitFmaSum, or the bounded-
    // admission change itself regressed. Proving the still-gated
    // TWO-product branch (which keeps requiring the permission) needs a
    // second witness row whose body sums two independent products; no
    // generic, widely-registered catalog row composes that shape today.
    if (overriddenAnswer.empty()) {
      ++witnesses;
      continue;
    }
    addIssue(issues, row->name, "LANE_TRAITS_OVERRIDE_IGNORED",
             "lane '" + lane.engine + "' admits axpy FLOAT32 (one product-fed sum) under its own " + ownPolicy +
                 " policy, but registered with fmaPolicy=VENDOR_DECIDES the same erased admission declined it (\"" +
                 overriddenAnswer + "\") even though a single-product-fed sum is bounded by default" +
                 ": a registration's traits do not reach admission");
  }
  if (witnesses == 0)
    DSP_DIAG(VERIFY, "LANE_TRAITS_OVERRIDE_UNWITNESSED: no lane with a declared non-vendor FMA policy admits axpy "
             "FLOAT32 in this build:%s", unwitnessed.c_str());
  // The axpy witness above no longer discriminates ANY fmaPolicy value for a single-product sum
  // (every policy admits that shape unconditionally since the bounded-numerics pass),
  // so by itself it can no longer prove the override's fmaPolicy is what admitFmaSum actually
  // reads -- only that the erased admission call succeeds, which it now would even if the
  // override were silently ignored. The two-product shape (a*b + c*d) still DOES discriminate
  // (CONTRACT_ONE_PRODUCT declines it outright; VENDOR_DECIDES admits it unconditionally,
  // FmaSumContraction.cpp admitFmaSum), but no generic, widely-registered catalog row composes
  // that shape today: both authored two-product sites (the "cross" row, KernelSpecOpTable.cpp;
  // rmsNormBpProgram's dx epilogue, NormContract.cpp) already state their own materializedSum
  // boundary, so noContraction short-circuits admitFmaSum before any policy is even read -- they
  // cannot witness this either. Synthesize the shape directly instead of searching for a
  // registered row that does not exist: build one ADD node over two independent products and
  // call admitFmaSum with the two policy values directly, proving admitFmaSum's branch selection
  // is driven by the policy's own fmaPolicy field, independent of any lane's registration,
  // dispatch, or device profile.
  {
    ExprGraph probe;
    const Expr sum = probe.c(2.0) * probe.c(3.0) + probe.c(5.0) * probe.c(7.0);
    probe.setRoot(sum);
    const ExprNode& sumNode = probe.nodes().at(static_cast<size_t>(sum.index()));
    FmaSumWalkPolicy shapePolicy;
    shapePolicy.inScope = [](int32_t, const ExprNode&) { return true; };
    shapePolicy.storageRoundTransparent = [] { return true; };
    shapePolicy.nativeArithmetic = NativeFmaPolicy::CONTRACT_ONE_PRODUCT;
    const std::string contractAnswer = admitFmaSum(probe, sumNode, shapePolicy);
    shapePolicy.nativeArithmetic = NativeFmaPolicy::VENDOR_DECIDES;
    const std::string vendorAnswer = admitFmaSum(probe, sumNode, shapePolicy);
    if (contractAnswer.empty() || !vendorAnswer.empty()) {
      addIssue(issues, "synthetic_two_product_fma_probe", "LANE_TRAITS_OVERRIDE_IGNORED",
               "a synthetic a*b + c*d ADD node must decline under CONTRACT_ONE_PRODUCT (got \"" + contractAnswer +
                   "\") and admit unconditionally under VENDOR_DECIDES (got \"" + vendorAnswer +
                   "\"): admitFmaSum no longer reads the policy's own fmaPolicy field for the two-product shape "
                   "the 2026-11-10 bounded-numerics pass admitted -- a registration's traits would not reach "
                   "admission for this shape either");
    }
  }
}

// Called from both crossCheckKernelSpecCatalog() and crossCheckProbeCoverage()
// before either one reads RowDispatch.h's checkableLaneTables(), so the
// checkable registry is populated no matter which of the two a test (or
// kernelspec_gate.sh) happens to call first -- neither relies solely on
// AclLaneMetadata.cpp's/NnapiLaneMetadata.cpp's own file-scope static
// initializer running (and, in a static-library link, being pulled in at
// all) before this point. Each ensure*() call is itself a function-local
// static bool, so calling both from two different call sites is idempotent.
void ensureCheckableLaneMetadataRegistered() {
  sd::graph::ensureAclLaneMetadata();
  sd::graph::ensureNnapiLaneMetadata();
}

// Query-only, instrumented scalar lane for the existing catalog introspection
// regression surface. This checks the shared walker/lift, not a device backend.
struct PolicyProbeValue {
  double number = 0.0;
  DataType type = DataType::FLOAT32;
};
struct PolicyProbeLane {
  using Value = PolicyProbeValue;
  std::vector<Value> inputs;
  std::vector<double> scalars;
  DataType storage = DataType::FLOAT32;
  DataType computeType = DataType::FLOAT32;
  std::array<int, kExprOpCount> emitted{};
  std::array<int, kExprOpCount> policies{};
  mutable std::array<int, kExprOpCount> admitted{};
  int idioms = 0;
  const ExprGraph* boundGraph = nullptr;
  bool sawIndexedValues = false;
  // The shared node policy's scope (TypedPlanProbeScope): whether a scoped statement runs in its node's precision,
  // and how many operand and result conversions the policy has asked of the lane.
  bool rescopes = true;
  int operandConversions = 0;
  int resultConversions = 0;
  int inputCount() const { return static_cast<int>(inputs.size()); }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  int integerWidth() const { return 0; }
  // The walk's lane contract (KernelExprEmitter.h): this probe is always
  // non-integral (integerWidth() above is a fixed 0), so boundCompute() is
  // its own float compute type (probeStatement's static_cast<float>
  // truncation for FLOAT32).
  DataType boundCompute() const { return computeType; }
  // The lane concept the emitter's post-emission cross-check reads (KernelExprEmitter.h's LaneHeldValueTypes): a
  // probe value carries its own exact type.
  DataType exprValueType(const Value& value) const { return value.type; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  void bind(std::vector<Value> values) { inputs = std::move(values); }
  void bind(const ExprGraph& graph, std::vector<Value> values) {
    boundGraph = &graph;
    bind(std::move(values));
  }
};

PolicyProbeValue probeStatement(PolicyProbeLane& lane, const ExprStatementArgs<PolicyProbeValue>& a) {
  ++lane.emitted[static_cast<size_t>(a.node.op)];
  if (lane.boundGraph && a.values && a.node.op == ExprOp::ADD &&
      a.values[a.node.a].number == a.a->number && a.values[a.node.b].number == a.b->number)
    lane.sawIndexedValues = true;
  double value = 0.0;
  switch (a.node.op) {
    case ExprOp::INPUT: value = lane.inputs.at(static_cast<size_t>(a.node.index)).number; break;
    case ExprOp::SCALAR_PARAM: value = lane.scalars.at(static_cast<size_t>(a.node.index)); break;
    case ExprOp::CONST_F: value = a.node.f; break;
    case ExprOp::ADD: value = a.a->number + a.b->number; break;
    case ExprOp::DIV: value = a.a->number / a.b->number; break;
    case ExprOp::FLOOR: value = std::floor(a.a->number); break;
    case ExprOp::STORAGE_ROUND: value = roundToStorage(a.a->number, lane.storage); break;
    case ExprOp::CMP_GT: value = a.a->number > a.b->number; break;
    case ExprOp::CMP_LT: value = a.a->number < a.b->number; break;
    case ExprOp::SELECT: value = a.a->number != 0.0 ? a.b->number : a.c->number; break;
    default: THROW_EXCEPTION("unexpected token in policy introspection probe");
  }
  if (!a.booleanResult && lane.computeType == DataType::FLOAT32) value = static_cast<float>(value);
  // A statement runs under the compute type its node policy scoped it to and holds it; a truth value holds BOOL.
  return {value, a.booleanResult ? DataType::BOOL : lane.computeType};
}
kernelspec::RouteVerdict probeAdmission(const PolicyProbeLane& lane, const ExprNode& node) {
  ++lane.admitted[static_cast<size_t>(node.op)];
  return {};
}
PolicyProbeValue probeNodeStatement(PolicyProbeLane& lane, const ExprStatementArgs<PolicyProbeValue>& args,
                                   ExprLaneTable<PolicyProbeLane>::Statement original) {
  ++lane.policies[static_cast<size_t>(args.node.op)];
  const DataType saved = lane.computeType;
  lane.computeType = args.node.computeType != DataType::UNKNOWN ? args.node.computeType : DataType::FLOAT32;
  auto result = original(lane, args);
  lane.computeType = saved;
  return result;
}
kernelspec::RouteVerdict probeNodeAdmission(const PolicyProbeLane& lane, const ExprNode& node,
                                            ExprLaneTable<PolicyProbeLane>::Admission original) {
  return original ? original(lane, node) : kernelspec::RouteVerdict();
}
PolicyProbeValue probeIdiom(PolicyProbeLane& lane, const PolicyProbeValue& x, const PolicyProbeValue& y) {
  ++lane.idioms;
  return x.number > y.number ? x : y;
}
// The compute scope the shared node policy (NodePolicyTemplates.h) is given where a probe asks for it
// (policyProbeTable's SharedPolicy): it rescopes the probe lane to the node's precision unless the lane says it
// does not (PolicyProbeLane::rescopes), and counts what the policy asks of it -- one operand conversion, one result
// conversion each -- so a probe states exactly where the policy converts. A conversion retypes the value only: the
// probe's numbers are exact in every type it holds.
struct TypedPlanProbeScope : DefaultComputeScope<PolicyProbeLane> {
  static void scope(PolicyProbeLane& scoped, const PolicyProbeLane& outer, const ExprNode& node) {
    if (outer.rescopes && node.computeType != DataType::UNKNOWN) scoped.computeType = node.computeType;
  }
  static PolicyProbeValue operand(PolicyProbeLane& scoped, const PolicyProbeLane&, const Args& args, int32_t child,
                                  const PolicyProbeValue& value) {
    ++scoped.operandConversions;
    return {value.number, args.operandTypeOf(child == args.node.a ? 0 : child == args.node.b ? 1 : 2)};
  }
  static PolicyProbeValue result(PolicyProbeLane& scoped, const PolicyProbeLane&, const Args& args,
                                 PolicyProbeValue value) {
    ++scoped.resultConversions;
    return {value.number, args.held};
  }
  static void commit(PolicyProbeLane& outer, PolicyProbeLane& scoped) {
    outer.operandConversions = scoped.operandConversions;
    outer.resultConversions = scoped.resultConversions;
  }
};
// `Policy` registers the probe's own node policy; `SharedPolicy` registers the shared ScopedComputeNodePolicy
// (NodePolicyTemplates.h) over TypedPlanProbeScope instead.
template <bool Policy, bool EveryNode, bool SharedPolicy = false>
const ExprLaneTable<PolicyProbeLane>& policyProbeTable() {
  static const auto table = [] {
    ExprLaneTable<PolicyProbeLane> t;
    for (int i = 0; i < kExprOpCount; ++i) {
      const auto op = static_cast<ExprOp>(i);
      switch (op) {
        case ExprOp::INPUT: case ExprOp::SCALAR_PARAM: case ExprOp::CONST_F:
        case ExprOp::ADD: case ExprOp::DIV: case ExprOp::FLOOR: case ExprOp::STORAGE_ROUND:
        case ExprOp::CMP_GT: case ExprOp::CMP_LT: case ExprOp::SELECT:
          t.map(op, &probeStatement, &probeAdmission); break;
        default:
          // Composite ops are left to seal(), which derives each one's
          // outcome from the primitives above (ADR-0141).
          if (exprComposition(op) == nullptr) t.ablate(op, "outside the instrumented policy probe");
          break;
      }
    }
    if (SharedPolicy) scopedComputeNodePolicy<PolicyProbeLane, TypedPlanProbeScope>(t, EveryNode);
    else if (Policy) t.nodePolicy(&probeNodeStatement, &probeNodeAdmission, EveryNode);
    t.mapIdiom(SelectCompareIdiom::MAX, &probeIdiom);
    t.seal("catalog-policy-probe");
    return t;
  }();
  return table;
}

struct RepeatIndexProbe {
  LongType constant(LongType value) { return value; }
  LongType divide(LongType a, LongType b) { return a / b; }
  bool less(LongType a, LongType b) { return a < b; }
  bool greaterEqual(LongType a, LongType b) { return a >= b; }
  bool logicalAnd(bool a, bool b) { return a && b; }
  LongType select(bool predicate, LongType a, LongType b) { return predicate ? a : b; }
};
void crossCheckRepeatCoordinates(std::vector<KernelSpecCatalogIssue>& issues) {
  RepeatIndexProbe lane;
  LayoutContract contract;
  contract.expansion = LayoutExpansion::REPEAT;
  contract.repeats = {0, 2, 0, 1};
  bool exact = repeatPrefixEnds(contract.repeats) == std::vector<LongType>({0, 2, 2, 3});
  const LongType expected[] = {1, 1, 3};
  for (LongType i = 0; i < 3; ++i)
    exact = exact && repeatSourceCoordinate(contract, i, lane) == expected[i];
  contract.repeats = {2};
  for (LongType i = 0; i < 8; ++i)
    exact = exact && repeatSourceCoordinate(contract, i, lane) == i / 2;
  contract.repeats = {0};
  exact = exact && repeatSourceCoordinate(contract, LongType(0), lane) == 0;
  if (!exact) addIssue(issues, "Layout/REPEAT", "LAYOUT_COORDINATE_REGRESSION",
                       "shared uniform/nonuniform/zero-count prefix coordinates differ from native REPEAT");
}

// Executable, backend-independent probes for the exact helper called by the
// GPU GRID lanes. These validate the DSL contract, not GPU execution.
struct GridBroadcastProbe {
  using Idx = LongType;
  using Reg = LongType;
  LongType invocation = 0, shared = -1;
  int stores = 0, loads = 0, barriers = 0;
  Idx laneId() const { return invocation; }
  Idx constantIdx(LongType n) const { return n; }
  bool below(Idx a, LongType b) const { return a < b; }
  LongType* scratchFor(LongType, Reg) { return &shared; }
  void scratchStoreGuarded(LongType* scratch, Idx at, Reg value, bool guard) {
    if (guard) { if (at != 0) THROW_EXCEPTION("broadcast probe selected a nonleader"); *scratch = value; ++stores; }
  }
  Reg scratchLoadSelect(LongType* scratch, Idx at, bool guard, Reg otherwise) {
    if (!guard) return otherwise;
    if (at != 0) THROW_EXCEPTION("broadcast probe addressed a noncanonical slot");
    ++loads;
    return *scratch;
  }
  void barrier() { ++barriers; }
};

void crossCheckGridFinish(std::vector<KernelSpecCatalogIssue>& issues) {
  using Value = std::vector<std::string>;
  using State = kernel_templates::FoldState<Value>;
  bool exact = true;
  for (LongType blocks : {2, 3, 33, 257, 512}) {
    for (LongType lanes : {1, 2, 32, 256}) {
      for (int width : {1, 3}) {
        std::vector<LongType> loaded;
        int finalizations = 0;
        kernel_templates::GridPartialLoad<Value> load = [&](LongType base) {
          loaded.push_back(base);
          State state(static_cast<size_t>(width), Value(static_cast<size_t>(lanes), "_"));
          for (int slot = 0; slot < width; ++slot)
            for (LongType lane = 0; lane < lanes && base + lane < blocks; ++lane)
              state[slot][lane] = std::to_string((base + lane) * width + slot);
          return state;
        };
        auto merge = [&](const State& a, const State& b) {
          State result = a;
          for (int slot = 0; slot < width; ++slot)
            for (LongType lane = 0; lane < lanes; ++lane)
              if (b[slot][lane] != "_") result[slot][lane] = "(" + a[slot][lane] + "+" + b[slot][lane] + ")";
          return result;
        };
        const auto finished = kernel_templates::finishGridPartials<Value>(blocks, lanes, width, load, merge,
            [&](const State& state) {
              ++finalizations;
              for (int slot = 0; slot < width; ++slot) {
                for (LongType lane = 0; lane < lanes; ++lane) {
                  std::string expected = lane < blocks ? std::to_string(lane * width + slot) : "_";
                  for (LongType block = lane + lanes; block < blocks; block += lanes)
                    expected = "(" + expected + "+" + std::to_string(block * width + slot) + ")";
                  exact = exact && state[slot][lane] == expected;
                }
              }
              return Value{"finished"};
            });
        exact = exact && finalizations == 1 && finished == Value{"finished"};
        const auto loads = (blocks + lanes - 1) / lanes;
        exact = exact && loaded.size() == static_cast<size_t>(loads);
        for (size_t i = 0; i < loaded.size(); ++i) exact = exact && loaded[i] == static_cast<LongType>(i) * lanes;
      }
    }
  }
  GridBroadcastProbe broadcast;
  for (LongType invocation = 0; invocation < 32; ++invocation) {
    broadcast.invocation = invocation;
    const auto value = simtBroadcast(broadcast, SimtValue<LongType>{invocation == 0 ? 37 : -invocation, 1, 1, 1},
                                     {32}, 32);
    exact = exact && value.reg == 37 && value.width == 32;
  }
  exact = exact && broadcast.stores == 1 && broadcast.loads == 32 && broadcast.barriers == 64;
  if (!exact) addIssue(issues, "KernelTemplates/GRID", "GRID_FINISH_REGRESSION",
                       "tuple offsets, ordered stripes, identity padding, state members or scalar broadcast drifted");
  // foldTrees' first merged level of a 32-lane tree, broadcast by
  // Emitter::map onto [1, 16]: it keeps its phase, so the next level pairs
  // lane l with l + 8, not l + 16.
  const auto midFold = simtBroadcast(broadcast, SimtValue<LongType>{5, 16, 32, 1}, {1, 16}, 32);
  if (midFold.width != 16 || midFold.phaseWidth != 32 || midFold.unit != 1)
    addIssue(issues, "KernelExpr/SimtTokens", "SIMT_FOLD_PHASE_REGRESSION",
             "a halving tree's merged level re-derived its fold phase from the level's shape");
}

void crossCheckPrimitivePolicies(std::vector<KernelSpecCatalogIssue>& issues) {
  auto require = [&](bool pass, const char* detail) {
    if (!pass) addIssue(issues, "KernelExpr/SimtTokens", "PRIMITIVE_POLICY_REGRESSION", detail);
  };
  ExprGraph graph;
  auto x = graph.input(0);
  auto child = x + graph.input(1);
  auto root = child + graph.c(0.0);
  graph.setNodePolicy(x, DataType::DOUBLE, false);
  graph.setNodePolicy(child, DataType::DOUBLE, true);
  graph.setRoot(root);  // deliberately unannotated: native compute type resumes
  PolicyProbeLane scalar;
  scalar.inputs = {{1.0, DataType::FLOAT32}, {2.0, DataType::FLOAT32}};
  auto result = emitExpr(scalar, policyProbeTable<true, true>(), graph);
  require(result.success && result.value.type == DataType::FLOAT32 && result.value.number == 3.0 &&
              scalar.policies[static_cast<size_t>(ExprOp::INPUT)] == 2 &&
              scalar.policies[static_cast<size_t>(ExprOp::ADD)] == 2,
          "scalar everyNode policy did not scope annotated INPUT/ADD and unannotated parent exactly once");
  using Lifted = SimtLane<PolicyProbeLane>;
  Lifted lifted(PolicyProbeLane{});
  lifted.bind(graph, {{{1.0, DataType::FLOAT32}, 8, 16, 2}, {{2.0, DataType::FLOAT32}, 1, 1, 1}});
  const auto& liftedTable = liftExprLaneTable<Lifted, PolicyProbeLane, &policyProbeTable<true, true>>(
      "catalog-policy-simt-probe");
  auto simt = emitExpr(lifted, liftedTable, graph);
  const auto& inner = lifted.simtInner();
  require(simt.success && simt.value.reg.type == DataType::FLOAT32 && simt.value.reg.number == 3.0 &&
              simt.value.width == 8 && simt.value.phaseWidth == 16 && simt.value.unit == 2 &&
              inner.policies[static_cast<size_t>(ExprOp::INPUT)] == 2 &&
              inner.policies[static_cast<size_t>(ExprOp::ADD)] == 2,
          "SIMT lift lost per-node policy/everyNode or width/phase/unit, or applied the adapter twice");
  require(inner.boundGraph == &graph && inner.sawIndexedValues,
          "SIMT lift lost the bound graph or indexed child/grandchild register array");
  PolicyProbeLane missing;
  missing.inputs = scalar.inputs;
  auto denied = emitExpr(missing, policyProbeTable<false, false>(), graph);
  require(!denied.success && missing.emitted[static_cast<size_t>(ExprOp::INPUT)] == 0,
          "missing scalar policy adapter emitted annotated nodes instead of rejecting before emission");
  Lifted missingLifted(PolicyProbeLane{});
  missingLifted.bind(graph, {{{1.0, DataType::FLOAT32}, 8, 16, 2}, {{2.0, DataType::FLOAT32}, 1, 1, 1}});
  auto deniedSimt = emitExpr(missingLifted,
      liftExprLaneTable<Lifted, PolicyProbeLane, &policyProbeTable<false, false>>("catalog-missing-policy-simt"), graph);
  require(!deniedSimt.success && missingLifted.simtInner().emitted[static_cast<size_t>(ExprOp::INPUT)] == 0,
          "SIMT lift hid the inner lane's missing policy adapter");
  // The same table without everyNode scopes only the annotated INPUT/ADD.
  PolicyProbeLane annotatedOnly;
  annotatedOnly.inputs = scalar.inputs;
  auto scoped = emitExpr(annotatedOnly, policyProbeTable<true, false>(), graph);
  require(scoped.success && annotatedOnly.policies[static_cast<size_t>(ExprOp::INPUT)] == 1 &&
              annotatedOnly.policies[static_cast<size_t>(ExprOp::ADD)] == 1,
          "annotation-only policy unexpectedly adapted unannotated nodes");
  {
    ExprGraph edgeGraph;
    auto a = edgeGraph.input(0), b = edgeGraph.input(1);
    edgeGraph.setNodePolicy(a, DataType::DOUBLE, false);
    edgeGraph.setRoot(select(a > b, a, b));
    PolicyProbeLane edgeLane;
    edgeLane.inputs = {{3.0, DataType::FLOAT32}, {2.0, DataType::FLOAT32}};
    auto edge = emitExpr(edgeLane, policyProbeTable<true, true>(), edgeGraph);
    require(edge.success && edge.value.type == DataType::FLOAT32 && edgeLane.idioms == 0 &&
                edgeLane.policies[static_cast<size_t>(ExprOp::SELECT)] == 1,
            "SELECT idiom bypassed everyNode edge coercion from an annotated numeric child");
  }
  for (bool precision : {false, true}) {
    ExprGraph selectGraph;
    auto a = selectGraph.input(0), b = selectGraph.input(1);
    auto compare = a > b;
    selectGraph.setRoot(select(compare, a, b));
    PolicyProbeLane foldable;
    foldable.inputs = scalar.inputs;
    auto folded = emitExpr(foldable, policyProbeTable<false, false>(), selectGraph);
    require(folded.success && foldable.idioms == 1 &&
                foldable.emitted[static_cast<size_t>(ExprOp::CMP_GT)] == 0,
            "unannotated SELECT/CMP optimization was disabled instead of preserving scoped comparisons");
    selectGraph.setNodePolicy(compare, precision ? DataType::DOUBLE : DataType::UNKNOWN, !precision);
    PolicyProbeLane lane;
    lane.inputs = scalar.inputs;
    auto selected = emitExpr(lane, policyProbeTable<true, false>(), selectGraph);
    require(selected.success && lane.idioms == 0 && lane.emitted[static_cast<size_t>(ExprOp::CMP_GT)] == 1,
            "annotated compare child was removed by SELECT idiom folding");
    require(!checkExprLane(lane, policyProbeTable<false, false>(), selectGraph).empty(),
            "idiom folding concealed an unsupported compare-child policy");
  }
}

// ADR-0161: the typed plan, the one cross-check of a lane against it, and the shared node policy that realizes it.
//  1. A type the caller declares for an input (ExprInputTypes) is decided in the plan; an undeclared input's is not.
//  2. In a float walk a SELECT's arms and a comparison's operands that the plan decides in two types are a defect
//     the central verifier reports once (CENTRAL_COMPUTE_TYPE), unless an explicit CONVERT or a computeType scope
//     reconciles them.
//  3. A lane whose statement returns a value that does not hold the type the plan holds the node in is reported by
//     emitExpr at that node, naming the node, the op and both types; the walk never repairs it.
//  4. The shared node policy converts an operand only where its child holds another type than the plan reads it in,
//     and a result only where the lane's own value does not hold the plan's type.
//  5. exprValueHoldsType is exact for floats and tolerant only of a register that cannot tell two types apart.
//  6. The two declarations a caller makes (ExprRawInputs, ExprInputTypes) are different types, because swapping them
//     changes the verdict: the same per-input types are judged by the float-walk rule as held inputs and are not as
//     raw predicates. One emission takes both, each in its own position.
//  7. An unscoped STORAGE_ROUND of a float walk reads its operand in the type the operand holds and holds the walk's
//     compute type (KernelExpr.h: round to the op's storage dtype, then return to compute dtype); a scoped one holds
//     its scope, and the unscoped one of an INTEGRAL walk, the identity the walk resolves, holds its operand's type.
void crossCheckTypedPlan(std::vector<KernelSpecCatalogIssue>& issues) {
  auto require = [&](bool pass, const char* detail) {
    if (!pass) addIssue(issues, "KernelExpr/TypedPlan", "TYPED_PLAN_REGRESSION", detail);
  };
  // The node of `graph` that reads INPUT `ordinal`, -1 when none does.
  const auto inputNode = [](const ExprGraph& graph, int32_t ordinal) -> int32_t {
    const auto& nodes = graph.nodes();
    for (size_t i = 0; i < nodes.size(); ++i)
      if (nodes[i].op == ExprOp::INPUT && nodes[i].index == ordinal) return static_cast<int32_t>(i);
    return -1;
  };
  // The typed plan of `graph` for a FLOAT32 float walk whose caller holds INPUT k in declared[k].
  const auto planOf = [](const ExprGraph& graph, const ExprInputTypes& declared) {
    ExprWalkPlan plan = planExprWalk(graph);
    ExprTypeBinding binding;
    binding.compute = DataType::FLOAT32;
    binding.inputHeld = declared;
    typeExprWalk(graph, plan, binding);
    return plan;
  };
  // The central verifier's verdict for the same declaration, through `table`.
  const auto verdictOf = [](const ExprLaneTable<PolicyProbeLane>& table, const ExprGraph& graph,
                            const ExprInputTypes& declared) {
    PolicyProbeLane lane;
    lane.inputs.assign(declared.size(), PolicyProbeValue{});
    return checkExprLane(lane, table, graph, planExprWalk(graph), nullptr, nullptr, nullptr, &declared);
  };
  const ExprInputTypes mixed{DataType::FLOAT32, DataType::FLOAT32, DataType::DOUBLE};
  const ExprInputTypes uniform{DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32};

  {
    ExprGraph graph;
    graph.setRoot(graph.input(0) + graph.input(1));
    const ExprWalkPlan plan = planOf(graph, {DataType::DOUBLE});
    const int32_t first = inputNode(graph, 0);
    const int32_t second = inputNode(graph, 1);
    require(plan.ok() && plan.heldIsDecided(first) && plan.heldTypeOf(first) == DataType::DOUBLE &&
                !plan.heldIsDecided(second) && plan.heldTypeOf(second) == DataType::FLOAT32,
            "declared-input-decided: a type the caller declares for an input is not decided in the typed plan, or an "
            "undeclared input's is");
  }
  {
    ExprGraph graph;
    graph.setRoot(graph.input(0) > graph.input(1));
    const ExprWalkPlan unequal = planOf(graph, {DataType::FLOAT32, DataType::DOUBLE});
    require(!unequal.ok() && unequal.errorNode >= 0 &&
                graph.nodes()[static_cast<size_t>(unequal.errorNode)].op == ExprOp::CMP_GT &&
                planOf(graph, {DataType::DOUBLE, DataType::DOUBLE}).ok() && planOf(graph, {DataType::FLOAT32}).ok(),
            "float-walk-compare: a comparison's operands the caller declares in two types were not rejected in a float "
            "walk, or operands declared alike or left undeclared were");
  }
  {
    ExprGraph unequal;
    unequal.setRoot(select(unequal.input(0) > unequal.c(0.0), unequal.input(1), unequal.input(2)));
    ExprGraph converted;
    converted.setRoot(select(converted.input(0) > converted.c(0.0), converted.input(1),
                             converted.convert(converted.input(2), DataType::FLOAT32)));
    ExprGraph scoped;
    const Expr widened = scoped.input(2) + scoped.c(0.0);
    scoped.setNodePolicy(widened, DataType::DOUBLE);
    scoped.setRoot(select(scoped.input(0) > scoped.c(0.0), scoped.input(1), widened));
    const ExprWalkPlan rejected = planOf(unequal, mixed);
    require(!rejected.ok() && rejected.errorNode >= 0 &&
                unequal.nodes()[static_cast<size_t>(rejected.errorNode)].op == ExprOp::SELECT &&
                planOf(unequal, uniform).ok() && planOf(converted, mixed).ok() && planOf(scoped, mixed).ok(),
            "float-walk-select: a SELECT's arms the caller declares in two types were not rejected in a float walk, or "
            "arms declared alike, reconciled by an explicit CONVERT, or one produced by a computeType scope were");
    const RouteVerdict declined = verdictOf(policyProbeTable<false, false>(), unequal, mixed);
    require(declined.declined() && declined.cause() == RouteCause::CENTRAL_COMPUTE_TYPE &&
                declined.text().rfind(kCentralComputeTypePrefix, 0) == 0 &&
                verdictOf(policyProbeTable<false, false>(), unequal, uniform).empty(),
            "float-walk-verifier: the central verifier did not decline unequal declared SELECT arms under "
            "CENTRAL_COMPUTE_TYPE, or declined equal ones");
  }
  // The cross-check of the plan against a lane's own values (emitExpr): the probe lane returns its compute type for
  // an INPUT, so a caller that declares the input held in another type is reported at that input -- by node, op and
  // both types -- and the walk converts nothing to hide it.
  {
    ExprGraph graph;
    graph.setRoot(graph.input(0) + graph.c(1.0));
    const ExprInputTypes agreeing{DataType::FLOAT32};
    const ExprInputTypes disagreeing{DataType::DOUBLE};
    PolicyProbeLane lane;
    lane.inputs = {{1.0, DataType::FLOAT32}};
    const auto agreed = emitExpr(lane, policyProbeTable<false, false>(), graph, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, &agreeing);
    require(agreed.success && agreed.value.type == DataType::FLOAT32 && agreed.value.number == 2.0,
            "cross-check-agrees: a declared input type the lane's value holds did not emit");
    bool threw = false;
    std::string message;
    try {
      const ErrorContextProbeGuard errorContextGuard;
      PolicyProbeLane mismatched;
      mismatched.inputs = lane.inputs;
      (void)emitExpr(mismatched, policyProbeTable<false, false>(), graph, nullptr, nullptr, nullptr, nullptr, nullptr,
                     &disagreeing);
    } catch (const std::exception& e) {
      threw = true;
      message = e.what();
    }
    const std::string node = "node " + std::to_string(inputNode(graph, 0)) + " (" + exprOpName(ExprOp::INPUT) + ")";
    require(threw && message.find(node) != std::string::npos &&
                message.find(DataTypeUtils::asString(DataType::FLOAT32)) != std::string::npos &&
                message.find(DataTypeUtils::asString(DataType::DOUBLE)) != std::string::npos,
            "cross-check-throws: emitExpr did not throw, naming the node, the op and both types, for a lane value "
            "that does not hold the type the plan holds the node in");
  }
  // The shared node policy realizing the plan: `y` and `sum` run scoped to DOUBLE while `x` is held in FLOAT32. The
  // policy converts the one operand the sum reads in another type than its child holds (x; y already holds
  // DOUBLE), and converts a result only where the lane's own value does not hold the plan's type: none when the
  // lane rescopes, both scoped results when it does not.
  {
    ExprGraph graph;
    const Expr x = graph.input(0);
    const Expr y = graph.input(1);
    graph.setNodePolicy(y, DataType::DOUBLE);
    const Expr sum = x + y;
    graph.setNodePolicy(sum, DataType::DOUBLE);
    graph.setRoot(sum);
    const ExprInputTypes declared{DataType::FLOAT32, DataType::FLOAT32};
    for (const bool rescopes : {true, false}) {
      PolicyProbeLane lane;
      lane.inputs = {{1.5, DataType::FLOAT32}, {2.25, DataType::FLOAT32}};
      lane.rescopes = rescopes;
      const auto emitted = emitExpr(lane, policyProbeTable<true, false, true>(), graph, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, &declared);
      require(emitted.success && emitted.value.type == DataType::DOUBLE && emitted.value.number == 3.75 &&
                  lane.operandConversions == 1 && lane.resultConversions == (rescopes ? 0 : 2),
              rescopes ? "policy-holds: the shared node policy converted a value already held in the type the plan "
                         "reads or returns"
                       : "policy-converts: the shared node policy left a result the lane holds in another type than "
                         "the plan's");
    }
  }
  // STORAGE_ROUND (KernelExpr.h: round to the op's storage dtype, then return to compute dtype). An unscoped barrier
  // of a float walk reads its operand in the type the operand holds and holds the walk's compute type, whatever the
  // operand holds: here a DOUBLE-scoped value leaving through the barrier, the shape of affine_grid's coordinate
  // (SpatialTransformStageHooks.h, affineGridNormalizeExpr), which the common-operand rule would hold in DOUBLE. A
  // scoped barrier holds its own scope, and the unscoped barrier of an INTEGRAL walk, the identity the walk resolves,
  // holds its operand's type. The probe lane's STORAGE_ROUND returns its compute type, so the cross-check lets the
  // barrier through only under that rule.
  {
    ExprGraph graph;
    const Expr wide = graph.input(0) + graph.c(1.0);
    graph.setNodePolicy(wide, DataType::DOUBLE);
    const Expr rounded = storageRound(wide);
    const Expr next = rounded + graph.c(0.5);
    graph.setRoot(next);
    const ExprInputTypes declared{DataType::FLOAT32};
    const ExprWalkPlan plan = planOf(graph, declared);
    require(plan.ok() && plan.heldTypeOf(wide.index()) == DataType::DOUBLE &&
                plan.heldTypeOf(rounded.index()) == DataType::FLOAT32 && plan.heldIsDecided(rounded.index()) &&
                plan.operandTypeOf(rounded.index(), 0) == DataType::DOUBLE &&
                plan.heldTypeOf(next.index()) == DataType::FLOAT32,
            "storage-round-held: an unscoped STORAGE_ROUND of a float walk does not read its operand in the type the "
            "operand holds and hold the walk's compute type");

    ExprGraph scopedGraph;
    const Expr inner = scopedGraph.input(0) + scopedGraph.c(1.0);
    scopedGraph.setNodePolicy(inner, DataType::DOUBLE);
    const Expr scopedRound = storageRound(inner);
    scopedGraph.setNodePolicy(scopedRound, DataType::DOUBLE);
    scopedGraph.setRoot(scopedRound);
    const ExprWalkPlan scopedPlan = planOf(scopedGraph, declared);
    require(scopedPlan.ok() && scopedPlan.heldTypeOf(scopedRound.index()) == DataType::DOUBLE &&
                scopedPlan.operandTypeOf(scopedRound.index(), 0) == DataType::DOUBLE,
            "storage-round-scoped: a STORAGE_ROUND scoped to a precision does not hold that precision");

    ExprGraph integral;
    const Expr barrier = storageRound(integral.input(0));
    integral.setRoot(barrier);
    ExprWalkPlan integralPlan = planExprWalk(integral);
    ExprTypeBinding integerBinding;
    integerBinding.compute = DataType::INT32;
    integerBinding.integerWidth = 32;
    integerBinding.inputHeld = ExprInputTypes{DataType::INT32};
    typeExprWalk(integral, integralPlan, integerBinding);
    require(integralPlan.ok() && integralPlan.heldTypeOf(barrier.index()) == DataType::INT32 &&
                integralPlan.heldIsDecided(barrier.index()),
            "storage-round-integral: the unscoped STORAGE_ROUND of an INTEGRAL walk, the identity the walk "
            "resolves, does not hold its operand's type");

    bool emitted = false;
    PolicyProbeValue produced;
    try {
      const ErrorContextProbeGuard errorContextGuard;
      PolicyProbeLane lane;
      lane.storage = DataType::HALF;
      lane.inputs = {{0.1, DataType::FLOAT32}};
      const auto emission = emitExpr(lane, policyProbeTable<true, false, true>(), graph, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, &declared);
      emitted = emission.success;
      produced = emission.value;
    } catch (const std::exception&) {
      emitted = false;
    }
    require(emitted && produced.type == DataType::FLOAT32 &&
                produced.number == roundToStorage(static_cast<double>(static_cast<float>(0.1)) + 1.0, DataType::HALF) + 0.5,
            "storage-round-emits: a lane whose STORAGE_ROUND returns its compute type did not emit the barrier over a "
            "DOUBLE-scoped operand, or the value the barrier rounded to the storage type is wrong");
  }
  // The comparison the cross-check and the policy's result gate share: exact for floats, tolerant only of a
  // register that cannot tell two types apart (a signless integer register of the plan's width, a byte that is a
  // truth value or an FP8 code), and silent for a value the lane cannot type.
  require(exprValueHoldsType(DataType::FLOAT32, DataType::FLOAT32) &&
              exprValueHoldsType(DataType::UNKNOWN, DataType::DOUBLE) &&
              exprValueHoldsType(DataType::INT32, DataType::UINT32) &&
              exprValueHoldsType(DataType::INT8, DataType::BOOL) &&
              exprValueHoldsType(DataType::INT8, DataType::FLOAT8) &&
              !exprValueHoldsType(DataType::FLOAT32, DataType::DOUBLE) &&
              !exprValueHoldsType(DataType::HALF, DataType::BFLOAT16) &&
              !exprValueHoldsType(DataType::INT32, DataType::INT64) &&
              !exprValueHoldsType(DataType::INT32, DataType::FLOAT32),
          "held-type-comparator: exprValueHoldsType is not exact for floats, or not tolerant of exactly the registers "
          "that cannot tell two types apart");
  // The two declarations a caller makes of the values it binds to the walk are two types (ExprRawInputs and
  // ExprInputTypes, KernelExprEmitter.h), because a swap changes the verdict: a SELECT's two arms declared as held
  // inputs in FLOAT32 and DOUBLE (`mixed`) are declined by the float-walk rule, and the same two arms declared as raw
  // predicates are not judged (a raw predicate keeps the type it is declared in). One emission takes both
  // declarations, each in its own position.
  {
    ExprGraph unequal;
    unequal.setRoot(select(unequal.input(0) > unequal.c(0.0), unequal.input(1), unequal.input(2)));
    const ExprRawInputs rawArms{DataType::UNKNOWN, DataType::FLOAT32, DataType::DOUBLE};
    PolicyProbeLane rawLane;
    rawLane.inputs.assign(rawArms.size(), PolicyProbeValue{});
    const RouteVerdict asRaw = checkExprLane(rawLane, policyProbeTable<false, false>(), unequal, planExprWalk(unequal),
                                             nullptr, nullptr, &rawArms, nullptr);
    const RouteVerdict asHeld = verdictOf(policyProbeTable<false, false>(), unequal, mixed);

    ExprGraph sum;
    sum.setRoot(sum.input(0) + sum.input(1));
    const ExprInputTypes held{DataType::FLOAT32};
    const ExprRawInputs raw{DataType::UNKNOWN, DataType::FLOAT32};
    PolicyProbeLane lane;
    lane.inputs = {{1.5, DataType::FLOAT32}, {2.25, DataType::FLOAT32}};
    const auto emitted =
        emitExpr(lane, policyProbeTable<false, false>(), sum, nullptr, &raw, nullptr, nullptr, nullptr, &held);
    require(asRaw.empty() && asHeld.declined() && emitted.success && emitted.value.type == DataType::FLOAT32 &&
                emitted.value.number == 3.75,
            "declaration-types-distinct: SELECT arms declared as raw predicates (ExprRawInputs) were judged by the "
            "float-walk rule, or the same arms declared as held inputs (ExprInputTypes) were not, or one emission did "
            "not take both declarations");
  }
}

// ADR-0165 Decision 1 (step 2): under an INTEGRAL walk, a computeType-scoped
// node's own value may leave its floating scope ONLY through an explicit
// ExprOp::CONVERT node -- the one node composeIntegralFloatReturn
// (KernelExprMath.cpp) now builds at both legs of the function-boundary
// family (POW/EXP/LOG/...), replacing the hand-built clamp/select
// composeIntegralSaturatingNarrowTo used to build. An untagged, non-CONVERT
// node reading a computeType-scoped child directly -- or a computeType-
// scoped output with no CONVERT wrapping it -- is exactly the walk bug the
// deleted lane-local `args.scopeExit` truncation branches used to paper over
// per lane instead of fixing once, in the graph.
bool exprGraphHasUnconvertedScopeBoundary(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if (node.computeType != DataType::UNKNOWN || node.op == ExprOp::CONVERT) continue;
    for (const int32_t child : {node.a, node.b, node.c})
      if (child >= 0 && nodes[static_cast<size_t>(child)].computeType != DataType::UNKNOWN) return true;
  }
  for (int32_t k = 0; k < graph.outputCount(); ++k) {
    const auto index = static_cast<size_t>(graph.outputIndex(k));
    if (nodes[index].computeType != DataType::UNKNOWN) return true;
  }
  return false;
}

void crossCheckConvertScopeBoundaries(std::vector<KernelSpecCatalogIssue>& issues) {
  // The GOOD shape: composeIntegralFloatReturn's own construction (a
  // FLOAT32-scoped unary node, CONVERT(storage), then CONVERT(compute) as
  // the root) -- zero false positives on the real production shape.
  {
    ExprGraph graph;
    const Expr x = graph.input(0);
    Expr scoped = graph.unary(ExprOp::EXP, x);
    graph.setNodePolicy(scoped, DataType::FLOAT32);
    const Expr toStorage = graph.convert(scoped, DataType::INT32);
    const Expr toCompute = graph.convert(toStorage, DataType::INT32);
    graph.setRoot(toCompute);
    if (exprGraphHasUnconvertedScopeBoundary(graph))
      addIssue(issues, "KernelExpr/ConvertScopeBoundary", "CONVERT_SCOPE_BOUNDARY_FALSE_POSITIVE",
               "the detector flagged composeIntegralFloatReturn's own CONVERT-wrapped shape");
  }
  // The BAD shape: the exact pre-ADR-0165 pattern (an untagged node reading
  // the computeType-scoped result directly, with no CONVERT) -- confirms the
  // detector still catches a regression back to it.
  {
    ExprGraph graph;
    const Expr x = graph.input(0);
    Expr scoped = graph.unary(ExprOp::EXP, x);
    graph.setNodePolicy(scoped, DataType::FLOAT32);
    const Expr root = scoped + graph.c(0.0);  // untagged ADD reads the scoped EXP directly
    graph.setRoot(root);
    if (!exprGraphHasUnconvertedScopeBoundary(graph))
      addIssue(issues, "KernelExpr/ConvertScopeBoundary", "CONVERT_SCOPE_BOUNDARY_MISSING",
               "a computeType-scoped node reached an untagged non-CONVERT parent with no detector hit -- the "
               "ADR-0165 CONVERT-boundary walk check regressed");
  }
}

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
void crossCheckFusedScalarStorage(std::vector<KernelSpecCatalogIssue>& issues) {
  const auto* row = KernelSpecRegistry::getInstance().find("fused_elementwise_chain");
  const double constants[] = {1.0003, 1.003, 0.10001, 0.6, 65520.1, -0.0,
      std::nextafter(1.00048828125, std::numeric_limits<double>::infinity()),
      std::nextafter(1.00390625, std::numeric_limits<double>::infinity()),
      std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType storage = dataTypeOf(static_cast<ElementKind>(kind));
    if (!isNativeFloatStorage(storage) || !ops::helpers::isFusedChainStorageType(storage)) continue;
    for (LongType code : {LongType(ops::helpers::FUSED_ADD), LongType(ops::helpers::FUSED_FLOORDIV)}) {
      for (double constant : constants) {
        const bool secondaryConstant[] = {true};
        auto program = describeFusedElementwiseChain(row, &code, 1, nullptr, 0, 1, storage,
                                                    secondaryConstant, &constant);
        PolicyProbeLane lane;
        const double input = code == ops::helpers::FUSED_ADD ? -1.0 : 3.0;
        lane.inputs = {{input, DataType::FLOAT32}};
        lane.scalars = program.scalars;
        lane.storage = storage;
        const auto evaluated = emitExpr(lane, policyProbeTable<true, true>(), program.spec.body);
        const double secondary = roundToStorage(constant, storage);
        const double expected = roundToStorage(code == ops::helpers::FUSED_ADD ? input + secondary :
                                                std::floor(input / secondary), storage);
        const double actual = evaluated.value.number;
        if (!program.supported() || !evaluated.success ||
            !(std::isnan(expected) ? std::isnan(actual) :
                actual == expected && (actual != 0.0 || std::signbit(actual) == std::signbit(expected))))
          addIssue(issues, "fused_elementwise_chain", "FUSED_SCALAR_STORAGE_REGRESSION",
                   "constant secondary differs from native T(scalar), including DOUBLE FloorDiv scope");
      }
    }
    // Clip bounds and fixed scalars obey the same native T binding, rather
    // than being repaired by whichever backend happens to emit the member.
    for (LongType code : {LongType(ops::helpers::FUSED_CLIP), LongType(ops::helpers::FUSED_ELU)}) {
      const double bounds[] = {-0.10001, 0.10001};
      const auto program = describeFusedElementwiseChain(row, &code, 1, bounds, 2, 1, storage);
      bool rounded = program.supported() && !program.scalars.empty();
      for (size_t i = 0; i < program.spec.body.nodes().size(); ++i) {
        const auto& node = program.spec.body.nodes()[i];
        if (node.op != ExprOp::SCALAR_PARAM) continue;
        bool boundary = false;
        for (const auto& parent : program.spec.body.nodes())
          boundary = boundary || (parent.op == ExprOp::STORAGE_ROUND && parent.a == static_cast<int32_t>(i) &&
                                  // NATIVE_FLOAT held-as type (ElementTypeTable.h), matching
                                  // KernelSpecFusedMembers.cpp's storageComputeType.
                                  parent.computeType == elementTypeInfo(storage).heldAs);
        rounded = rounded && boundary;
      }
      if (!rounded) addIssue(issues, "fused_elementwise_chain", "FUSED_SCALAR_STORAGE_REGRESSION",
                             "clip/fixed scalar lacks its native storage boundary");
    }
  }
}
#else
void crossCheckFusedScalarStorage(std::vector<KernelSpecCatalogIssue>&) {}
#endif

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
// KDT bits of the storage types this build compiles the fused kernels for.
uint32_t fusedChainStorageMask() {
  static const std::pair<uint32_t, DataType> kTypes[] = {
      {KDT_F16, DataType::HALF},    {KDT_BF16, DataType::BFLOAT16}, {KDT_F32, DataType::FLOAT32},
      {KDT_F64, DataType::DOUBLE},  {KDT_BOOL, DataType::BOOL},     {KDT_I8, DataType::INT8},
      {KDT_I16, DataType::INT16},   {KDT_I32, DataType::INT32},     {KDT_I64, DataType::INT64},
      {KDT_U8, DataType::UINT8},    {KDT_U16, DataType::UINT16},    {KDT_U32, DataType::UINT32},
      {KDT_U64, DataType::UINT64}};
  uint32_t mask = 0;
  for (const auto& entry : kTypes)
    if (ops::helpers::isFusedChainStorageType(entry.second)) mask |= entry.first;
  return mask;
}

bool bindsRole(const FusedBindingProfile& profile, FusedOperandRole role) {
  for (const auto& b : profile.inputs) if (b.role == role) return true;
  for (const auto& b : profile.scalars) if (b.role == role) return true;
  return false;
}

// Every code the native interpreter implements is bound, and every binding
// agrees with the native member's operand use and storage gate.
void crossCheckFusedBindings(std::vector<KernelSpecCatalogIssue>& issues) {
  using namespace ops::helpers;
  const auto& registry = KernelSpecRegistry::getInstance();
  const auto bindings = registry.fusedBindings();
  std::map<int, const FusedBindingProfile*> byCode;
  for (const auto& profile : bindings) byCode.emplace(profile.code, &profile);
  // FusedElemOp is a uint8_t enumeration: 0..255 is its whole code space.
  for (int code = 0; code <= 255; ++code)
    if (isImplementedFusedOp(code) && byCode.find(code) == byCode.end())
      addIssue(issues, "FUSED code " + std::to_string(code), "FUSED_CODE_UNBOUND",
               "fusedChainStep implements this code but no KernelSpec states its math");
  const uint32_t storage = fusedChainStorageMask();
  for (const auto& profile : bindings) {
    const std::string name = "FUSED code " + std::to_string(profile.code) + " (" + profile.member + ")";
    if (profile.code > 255 || !isImplementedFusedOp(profile.code)) {
      addIssue(issues, name, "FUSED_CODE_NOT_IMPLEMENTED", "fusedChainStep does not implement this code");
      continue;
    }
    const auto op = static_cast<FusedElemOp>(profile.code);
    if (bindsRole(profile, FusedOperandRole::SECONDARY) != isBinaryFusedOp(op))
      addIssue(issues, name, "FUSED_ROLE_MISMATCH",
               isBinaryFusedOp(op) ? "the native member reads a secondary input the binding does not take"
                                   : "the binding takes a secondary input the native member never reads");
    if (bindsRole(profile, FusedOperandRole::CLIP_MIN) != (op == FUSED_CLIP))
      addIssue(issues, name, "FUSED_ROLE_MISMATCH",
               op == FUSED_CLIP ? "FUSED_CLIP reads clipMin/clipMax the binding does not take"
                                : "the binding takes clip bounds the native member never reads");
    if (profile.storage != storage)
      addIssue(issues, name, "FUSED_STORAGE_MISMATCH",
               "binding storage " + kernelDTypeMaskName(profile.storage) + " but this build's fused kernels run " +
                   kernelDTypeMaskName(storage));
  }
  // A NATIVE_FUSED spec exists only to state one native member's step.
  for (const KernelSpec* spec : registry.all()) {
    if (spec->identity != KernelIdentityKind::NATIVE_FUSED) continue;
    int bound = 0;
    bool sameAuthority = true;
    for (const auto& profile : bindings) {
      if (profile.target != spec->name) continue;
      ++bound;
      if (profile.authority != spec->sourceAuthority) sameAuthority = false;
    }
    if (bound != 1)
      addIssue(issues, spec->name, "NATIVE_FUSED_CONTRACT_MISMATCH",
               "bound by " + std::to_string(bound) + " FUSED codes; a native-fused spec states exactly one member");
    else if (!sameAuthority)
      addIssue(issues, spec->name, "NATIVE_FUSED_CONTRACT_MISMATCH",
               "spec authority differs from its FUSED binding's authority");
  }
}
#else
// The fused interpreter is not compiled, so nothing may claim its codes.
void crossCheckFusedBindings(std::vector<KernelSpecCatalogIssue>& issues) {
  const auto& registry = KernelSpecRegistry::getInstance();
  for (const auto& profile : registry.fusedBindings())
    addIssue(issues, "FUSED code " + std::to_string(profile.code) + " (" + profile.member + ")",
             "FUSED_CODE_NOT_IMPLEMENTED", "fused_elementwise_chain is excluded from this build");
  for (const KernelSpec* spec : registry.all())
    if (spec->identity == KernelIdentityKind::NATIVE_FUSED)
      addIssue(issues, spec->name, "NATIVE_FUSED_CONTRACT_MISMATCH",
               "fused_elementwise_chain is excluded from this build");
}
#endif

// ADR-0156 composite-row-program, v3 (RowGraph.h): a row whose staged
// lowering is a declarative RowGraph of named ROW CALLS (KernelSpec::
// composite non-null) must satisfy two kinds of invariant. Static, on the
// graph DATA itself (crossCheckRowGraphData below): every node names a
// registered row, every PARENT_IARG/PARENT_TARG/PARENT_BARG binding index
// is non-negative and within a sane bound, and the operand/node reference
// graph is acyclic (every NODE-kind operand names a strictly earlier node).
// Dynamic, on what the row actually materializes into
// (crossCheckOneRowGraphDispatch/crossCheckRowGraphs below): every scratch
// ordinal read only after some earlier part/combine writes it, every real
// output index written exactly once, and (when matmulSequence is non-empty)
// a sequence that is a permutation covering every part and combine exactly
// once. Materializes EVERY RowGraph a row declares -- `composite` and each
// of `compositeAlternatives` (ADR-0156 Decision 1) -- each at ITS OWN
// sample (rowGraphCandidates/rowGraphSampleRow, RowGraph.h; an alternative
// is deliberately admitted at a different real-input rank/shape than the
// row's own sampleInputShapes), through dispatchRowGraph -- the SAME
// primitive a real admission's selectCompositeGraph uses for whichever
// candidate it picks -- instead of re-deriving the row's math. A drift in
// the generic materializer shows up here for every RowGraph row and every
// one of its graphs at once, rather than only in whichever row's own
// parity test happens to run.
// The structural invariants for ONE RowGraph (a row's `composite`, or one of
// its `compositeAlternatives`, ADR-0156 Decision 1): every node names a
// registered row, every PARENT_IARG/PARENT_TARG/PARENT_BARG binding index is
// non-negative and within a sane bound, and the operand/node reference graph
// is acyclic. Factored out of crossCheckRowGraphData so a row with
// alternatives gets the SAME checks on every one of its graphs, not only its
// primary.
void crossCheckOneRowGraph(std::vector<KernelSpecCatalogIssue>& issues, const KernelSpec* row, const RowGraph& graph,
                           bool inOrdinalLoopBody = false, int parentRealOutputs = -1) {
  const size_t n = graph.nodes.size();
  const auto bindingUsesRoundOrdinal = [](const ArgBinding& b) -> bool {
    std::vector<const ArgBinding*> stack{&b};
    while (!stack.empty()) {
      const ArgBinding* cur = stack.back();
      stack.pop_back();
      if (cur->kind == ArgBinding::Kind::ROUND_ORDINAL) return true;
      for (const ArgBinding& t : cur->arithTerms) stack.push_back(&t);
    }
    return false;
  };
  const auto checkBinding = [&](size_t i, const char* which, const ArgBinding& b) {
    if (b.kind == ArgBinding::Kind::ROUND_ORDINAL && (std::string(which) != "store coordinate" || !inOrdinalLoopBody))
      addIssue(issues, row->name, "ROW_GRAPH_ROUND_ORDINAL_INVALID",
               "node " + std::to_string(i) + "'s " + which +
                   " binding uses ROUND_ORDINAL outside a storeCoords binding inside a LOOP body with ordinalInput >= 0");
    if (b.allDims && b.kind != ArgBinding::Kind::SHAPE)
      addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
               "node " + std::to_string(i) + "'s " + which + " binding sets allDims without SHAPE kind");
    if (b.kind == ArgBinding::Kind::AXIS_SET) {
      // AXIS_SET (RowGraph.h) expands into iArgs only; its shape and value inputs are real inputs of this graph.
      if (std::string(which) != "iArg")
        addIssue(issues, row->name, "ROW_GRAPH_AXIS_SET_OUTSIDE_IARGS",
                 "node " + std::to_string(i) + "'s " + which +
                     " binding is an AXIS_SET, which expands into iArg slots only");
      if (b.axisShapeInput < 0 || b.axisShapeInput >= graph.realInputs)
        addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                 "node " + std::to_string(i) + "'s " + which + " AXIS_SET binding takes its shape from real input " +
                     std::to_string(b.axisShapeInput) + ", outside the graph's " + std::to_string(graph.realInputs));
      const AxisSetSource& source = b.axisSource;
      if (source.kind == AxisSetSource::Kind::IARGS && (source.firstArg < 0 || source.firstArg > 15))
        addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                 "node " + std::to_string(i) + "'s " + which + " AXIS_SET binding reads parent iArgs from " +
                     std::to_string(source.firstArg) + ", outside the sane [0,15] bound");
      if (source.kind == AxisSetSource::Kind::INPUT_VALUES &&
          (source.input < 0 || source.input >= graph.realInputs))
        addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                 "node " + std::to_string(i) + "'s " + which + " AXIS_SET binding reads the values of real input " +
                     std::to_string(source.input) + ", outside the graph's " + std::to_string(graph.realInputs));
      return;
    }
    if (b.kind == ArgBinding::Kind::ARITH) {
      // ARITH (RowGraph.h, ADR-0184 P3) resolves to one INT64 at walk time: iArg slots and store coordinates only;
      // every term a literal, a parent iArg / bArg, a single-extent SHAPE of a real input, a real output or a strictly
      // earlier node, or ARITH itself; each form well formed.
      const std::string slot(which);
      if (slot != "iArg" && slot != "store coordinate")
        addIssue(issues, row->name, "ROW_GRAPH_ARITH_OUTSIDE_IARGS",
                 "node " + std::to_string(i) + "'s " + which +
                     " binding is shape arithmetic, which resolves into iArg slots and store coordinates only");
      const std::string where = "node " + std::to_string(i) + "'s " + which + " shape-arithmetic binding";
      std::vector<const ArgBinding*> pending{&b};
      while (!pending.empty()) {
        const ArgBinding& term = *pending.back();
        pending.pop_back();
        switch (term.kind) {
          case ArgBinding::Kind::ARITH: {
            const bool binary = term.arithForm == ArgBinding::ArithForm::EXACT_QUOTIENT ||
                                term.arithForm == ArgBinding::ArithForm::CEIL_QUOTIENT ||
                                term.arithForm == ArgBinding::ArithForm::PRODUCT;
            const bool wellFormed = binary ? term.arithTerms.size() == 2 && term.arithCoefficients.empty()
                                           : !term.arithTerms.empty() &&
                                                 term.arithTerms.size() == term.arithCoefficients.size();
            if (!wellFormed)
              addIssue(issues, row->name, "ROW_GRAPH_ARITH_MALFORMED",
                       where + " states " + std::to_string(term.arithTerms.size()) + " terms and " +
                           std::to_string(term.arithCoefficients.size()) + " coefficients for its " +
                           (binary ? "binary arithmetic form" : "affine form"));
            for (const ArgBinding& inner : term.arithTerms) pending.push_back(&inner);
            break;
          }
          case ArgBinding::Kind::LITERAL:
            break;
          case ArgBinding::Kind::PARENT_IARG:
          case ArgBinding::Kind::PARENT_BARG:
            if (term.parentIndex < 0 || term.parentIndex > 15)
              addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                       where + " names parent arg index " + std::to_string(term.parentIndex) +
                           ", outside the sane [0,15] bound");
            break;
          case ArgBinding::Kind::SHAPE: {
            if (term.allDims)
              addIssue(issues, row->name, "ROW_GRAPH_ARITH_MALFORMED", where + " has a whole-shape term, not one extent");
            const bool input = term.shapeValueInput >= 0 && term.shapeValueInput < graph.realInputs;
            const bool earlier =
                term.shapeValueInput < 0 && term.shapeValueNode >= 0 && static_cast<size_t>(term.shapeValueNode) < i;
            const bool output = term.shapeValueOutput >= 0 && term.shapeValueOutput < graph.realOutputs;
            if (!input && !earlier && !output)
              addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                       where + " has a SHAPE term naming neither a real input, a real output, nor a strictly "
                               "earlier node");
            break;
          }
          case ArgBinding::Kind::ROUND_ORDINAL:
            if (slot != "store coordinate" || !inOrdinalLoopBody)
              addIssue(issues, row->name, "ROW_GRAPH_ROUND_ORDINAL_INVALID",
                       where + " uses ROUND_ORDINAL outside a storeCoords binding inside a LOOP body with ordinalInput >= 0");
            break;
          default:
            addIssue(issues, row->name, "ROW_GRAPH_ARITH_MALFORMED",
                     where + " has a term that is neither a literal, a parent iArg or bArg, an extent nor arithmetic");
            break;
        }
      }
      return;
    }
    if (b.kind == ArgBinding::Kind::SHAPE) {
      const bool input = b.shapeValueInput >= 0 && b.shapeValueInput < graph.realInputs;
      const bool earlier = b.shapeValueInput < 0 && b.shapeValueNode >= 0 && static_cast<size_t>(b.shapeValueNode) < i;
      const bool output = b.shapeValueOutput >= 0 && b.shapeValueOutput < graph.realOutputs;
      if (!input && !earlier && !output)
        addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                 "node " + std::to_string(i) + "'s " + which +
                     " SHAPE binding names neither a real input, a real output, nor a strictly earlier node");
      return;
    }
    if (b.kind != ArgBinding::Kind::PARENT_IARG && b.kind != ArgBinding::Kind::PARENT_TARG &&
        b.kind != ArgBinding::Kind::PARENT_BARG)
      return;
    if (b.parentIndex < 0 || b.parentIndex > 15)
      addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
               "node " + std::to_string(i) + "'s " + which + " binding names parent arg index " +
                   std::to_string(b.parentIndex) + ", outside the sane [0,15] bound");
  };
  // ADR-0204 (f), ROW_GRAPH_INPUT_SCALAR_TARG: a run-time input scalar (ArgBinding::inputScalar) binds only where
  // RowGraphWalk.h resolves one -- a LOOP node's trip count (iArg 0), a STORE_AT coordinate (storeCoords, not checked
  // here), and a single-result GEMM CALL node's alpha (tArg 0, lowered as MatmulAddressing::paramInputs). Anywhere
  // else the walk would resolve it to resolveInt's -1, or decline every call.
  for (size_t i = 0; i < n; ++i) {
    const RowGraphNode& node = graph.nodes[i];
    const std::string where = "node " + std::to_string(i) + " (" + node.rowName + ")";
    for (size_t k = 0; k < node.iArgs.size(); ++k)
      if (node.iArgs[k].kind == ArgBinding::Kind::INPUT_SCALAR &&
          !(node.nodeKind == RowGraphNode::Kind::LOOP && k == 0))
        addIssue(issues, row->name, "ROW_GRAPH_INPUT_SCALAR_TARG",
                 where + "'s iArg " + std::to_string(k) +
                     " is a run-time input scalar; only a LOOP node's trip count (iArg 0) reads one");
    for (const ArgBinding& b : node.bArgs)
      if (b.kind == ArgBinding::Kind::INPUT_SCALAR)
        addIssue(issues, row->name, "ROW_GRAPH_INPUT_SCALAR_TARG",
                 where + " binds a bArg to a run-time input scalar, which no walk resolves");
    for (size_t k = 0; k < node.tArgs.size(); ++k) {
      const ArgBinding& b = node.tArgs[k];
      if (b.kind != ArgBinding::Kind::INPUT_SCALAR) continue;
      const KernelSpec* callee =
          node.nodeKind == RowGraphNode::Kind::CALL ? KernelSpecRegistry::getInstance().find(node.rowName) : nullptr;
      MatmulGemmFlags gemm;
      const bool gemmNode = callee != nullptr && matmulGemmFlags(callee, nullptr, 0, nullptr, 0, gemm);
      if (k != 0 || !gemmNode || !node.moreResults.empty())
        addIssue(issues, row->name, "ROW_GRAPH_INPUT_SCALAR_TARG",
                 where + "'s tArg " + std::to_string(k) +
                     " is a run-time input scalar; only a single-result GEMM node's alpha (tArg 0) reads one");
      if (b.parentIndex < 0 || b.parentIndex >= graph.realInputs)
        addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                 where + "'s run-time tArg reads real input " + std::to_string(b.parentIndex) + ", outside the graph's " +
                     std::to_string(graph.realInputs));
    }
  }
  // RowGraph::rank (RowGraph.h): a fixed rank >= 0, or -1, rank-free. Rank-free is strict: no per-input ranks and no
  // liftRank/foldLeadingRank operand, each relative to a fixed rank (describeRowGraphNodes declines them at every call,
  // so a graph stating one would be a dead admission).
  if (graph.rank < -1)
    addIssue(issues, row->name, "ROW_GRAPH_RANK_INVALID",
             "the graph's rank is " + std::to_string(graph.rank) + "; a RowGraph's rank is >= 0, or -1 (rank-free)");
  if (graph.rank == -1) {
    if (!graph.inputRanks.empty())
      addIssue(issues, row->name, "ROW_GRAPH_RANK_FREE_FIXED_RANK",
               "a rank-free graph (rank -1) declares per-input ranks");
    for (const RowGraphNode& node : graph.nodes)
      for (const RowValue& v : node.operands)
        if (v.kind == RowValue::Kind::INPUT && (v.liftRank || v.foldLeadingRank))
          addIssue(issues, row->name, "ROW_GRAPH_RANK_FREE_FIXED_RANK",
                   "a rank-free graph (rank -1) lifts or folds real input " + std::to_string(v.index) +
                       ", which is relative to a fixed rank");
  }
  // RowGraph::anyRankInputs: rank-free only, never input 0, each once, and never read at a fixed rank -- an AXIS_SET
  // resolves its axes against its shape input's rank, and a [lo,hi) SHAPE range names fixed axes of it.
  if (!graph.anyRankInputs.empty()) {
    if (graph.rank != -1)
      addIssue(issues, row->name, "ROW_GRAPH_ANY_RANK_INPUT_INVALID",
               "the graph declares any-rank inputs at rank " + std::to_string(graph.rank) +
                   "; only a rank-free graph (rank -1) takes them");
    std::vector<int> seen;
    for (int input : graph.anyRankInputs) {
      if (input < 1 || input >= graph.realInputs)
        addIssue(issues, row->name, "ROW_GRAPH_ANY_RANK_INPUT_INVALID",
                 "any-rank input " + std::to_string(input) + " lies outside [1, " +
                     std::to_string(graph.realInputs) + "); real input 0 defines the call's rank");
      if (std::find(seen.begin(), seen.end(), input) != seen.end())
        addIssue(issues, row->name, "ROW_GRAPH_ANY_RANK_INPUT_INVALID",
                 "any-rank input " + std::to_string(input) + " is listed twice");
      seen.push_back(input);
    }
    const auto exempt = [&](int input) { return std::find(seen.begin(), seen.end(), input) != seen.end(); };
    const auto checkExemptRead = [&](size_t i, const ArgBinding& b) {
      if (b.kind == ArgBinding::Kind::AXIS_SET && exempt(b.axisShapeInput))
        addIssue(issues, row->name, "ROW_GRAPH_ANY_RANK_INPUT_INVALID",
                 "node " + std::to_string(i) + "'s AXIS_SET resolves its axes against any-rank input " +
                     std::to_string(b.axisShapeInput));
      if (b.kind == ArgBinding::Kind::SHAPE && b.shapeValueInput >= 0 && exempt(b.shapeValueInput) && !b.allDims &&
          !b.leadingProduct && !b.trailingDim)
        addIssue(issues, row->name, "ROW_GRAPH_ANY_RANK_INPUT_INVALID",
                 "node " + std::to_string(i) + "'s SHAPE binding reads a fixed axis range of any-rank input " +
                     std::to_string(b.shapeValueInput));
    };
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
      const RowGraphNode& node = graph.nodes[i];
      for (const ArgBinding& b : node.iArgs) checkExemptRead(i, b);
      for (const ArgBinding& b : node.tArgs) checkExemptRead(i, b);
      for (const ArgBinding& b : node.bArgs) checkExemptRead(i, b);
      for (const ArgBinding& b : node.storeCoords) checkExemptRead(i, b);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const RowGraphNode& node = graph.nodes[i];
    // ── ADR-0184 D2, the multi-result node: only a CALL node returns several results; each later result names a
    // real output or the node itself (RowValue::nodeResult(i, k)); a value reading result k names a strictly
    // earlier node that returns at least k + 1 results. ──
    if (!node.moreResults.empty() && node.nodeKind != RowGraphNode::Kind::CALL)
      addIssue(issues, row->name, "ROW_GRAPH_RESULT_SINK",
               "node " + std::to_string(i) + " is not a CALL node and names " +
                   std::to_string(node.moreResults.size()) + " more results; only a row call returns several");
    for (size_t k = 0; k < node.moreResults.size(); ++k) {
      const RowValue& extra = node.moreResults[k];
      const bool self = extra.kind == RowValue::Kind::NODE && extra.index == static_cast<int>(i) &&
                        extra.result == static_cast<int>(k) + 1;
      const bool output = extra.kind == RowValue::Kind::OUTPUT && extra.index >= 0 && extra.index < graph.realOutputs;
      if (!self && !output)
        addIssue(issues, row->name, "ROW_GRAPH_RESULT_SINK",
                 "node " + std::to_string(i) + "'s result " + std::to_string(k + 1) +
                     " names neither a declared real output nor its own nodeResult(" + std::to_string(i) + ", " +
                     std::to_string(k + 1) + ")");
    }
    for (const RowValue& v : node.operands) {
      if (v.result == 0) continue;
      const bool named = v.kind == RowValue::Kind::NODE && v.index >= 0 && static_cast<size_t>(v.index) < i &&
                         v.result > 0 &&
                         static_cast<size_t>(v.result) <= graph.nodes[static_cast<size_t>(v.index)].moreResults.size();
      if (!named)
        addIssue(issues, row->name, "ROW_GRAPH_RESULT_OUT_OF_RANGE",
                 "node " + std::to_string(i) + " reads result " + std::to_string(v.result) + " of value " +
                     std::to_string(v.index) + ", which is not an earlier node returning that many results");
    }
    // ── The three ADR-0184 building blocks (U7 rowgraph-loop): structural
    // DATA checks here; the walk (RowGraphWalk.h) re-checks at sample time
    // and the carrier gate below states whose machinery executes them. A
    // non-CALL node names no row, so the rowName-registered check is the
    // CALL path's own. ──
    if (node.nodeKind == RowGraphNode::Kind::LOOP) {
      if (!node.rowName.empty())
        addIssue(issues, row->name, "ROW_GRAPH_NODE_ROW_NOT_REGISTERED",
                 "node " + std::to_string(i) + " is a LOOP node and names a row ('" + node.rowName +
                     "'); a LOOP's body is its own nested RowGraph, never a row call");
      if (node.loopBodies.size() != 1) {
        addIssue(issues, row->name, "ROW_GRAPH_NODE_BODY_COUNT",
                 "node " + std::to_string(i) + " is a LOOP node holding " +
                     std::to_string(node.loopBodies.size()) + " bodies; exactly one is required");
      } else {
        const RowGraph& body = node.loopBodies.front();
        // The body's declared shape must cover what the loop contract reads:
        // the carried inputs and the round's ordinal are body real inputs,
        // and the next carried state is the body's real outputs
        // [0, carriedOutputs) (RowGraph.h's LOOP doc). A LOOP whose result
        // is a real OUTPUT stores it through the body's own write every
        // round, so the body must declare at least one real output even
        // when carriedOutputs is 0.
        const int neededInputs = node.ordinalInput >= 0 ? node.ordinalInput + 1 : node.carriedInputs;
        if (neededInputs > body.realInputs)
          addIssue(issues, row->name, "ROW_GRAPH_BODY_SHAPE",
                   "node " + std::to_string(i) + "'s loop body declares " + std::to_string(body.realInputs) +
                       " real inputs but the loop reads " + std::to_string(neededInputs) +
                       " (carried inputs through ordinal " + std::to_string(node.ordinalInput) + ")");
        const int neededOutputs =
            node.result.kind == RowValue::Kind::OUTPUT ? std::max(node.carriedOutputs, 1) : node.carriedOutputs;
        if (neededOutputs > body.realOutputs)
          addIssue(issues, row->name, "ROW_GRAPH_BODY_SHAPE",
                   "node " + std::to_string(i) + "'s loop body declares " + std::to_string(body.realOutputs) +
                       " real outputs but the loop carries/stores " + std::to_string(neededOutputs));
        // ADR-0168: a data-dependent trip count is bounded by a declared
        // extent -- iArgs[1], a SHAPE binding. A LITERAL/SHAPE/PARENT_IARG
        // trip count is its own bound (the walk re-resolves it at sample
        // time).
        if (node.iArgs.empty())
          addIssue(issues, row->name, "ROW_GRAPH_BINDING_INDEX_OUT_OF_RANGE",
                   "node " + std::to_string(i) + " is a LOOP node stating no trip count");
        else if (node.iArgs.front().kind == ArgBinding::Kind::INPUT_SCALAR &&
                 (node.iArgs.size() < 2 || node.iArgs[1].kind != ArgBinding::Kind::SHAPE))
          addIssue(issues, row->name, "ROW_GRAPH_UNBOUNDED_DATA_DEPENDENT_LOOP",
                   "node " + std::to_string(i) +
                       "'s trip count is a data-dependent INPUT_SCALAR with no declared max-trip SHAPE extent "
                       "(ADR-0168: bounded, never masked over a full-extent loop)");
        crossCheckOneRowGraph(issues, row, body, node.ordinalInput >= 0, graph.realOutputs);
      }
      for (const RowValue& v : node.operands)
        if (v.kind == RowValue::Kind::NODE && static_cast<size_t>(v.index) >= i)
          addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                   "node " + std::to_string(i) + " reads node " + std::to_string(v.index) +
                       ", which is not a strictly earlier node");
      for (const ArgBinding& b : node.iArgs) checkBinding(i, "iArg", b);
      for (const ArgBinding& b : node.tArgs) checkBinding(i, "tArg", b);
      for (const ArgBinding& b : node.bArgs) checkBinding(i, "bArg", b);
      continue;
    }
    if (node.nodeKind == RowGraphNode::Kind::STORE_AT) {
      if (!node.rowName.empty())
        addIssue(issues, row->name, "ROW_GRAPH_NODE_ROW_NOT_REGISTERED",
                 "node " + std::to_string(i) + " is a STORE_AT node and names a row ('" + node.rowName +
                     "'); a STORE_AT writes its own real output at computed coordinates");
      if (node.result.kind != RowValue::Kind::OUTPUT)
        addIssue(issues, row->name, "ROW_GRAPH_STORE_AT_TARGET",
                 "node " + std::to_string(i) + " is a STORE_AT node whose result is not a real OUTPUT");
      if (node.storeCoords.empty())
        addIssue(issues, row->name, "ROW_GRAPH_STORE_AT_COORDS",
                 "node " + std::to_string(i) + " is a STORE_AT node stating no coordinates");
      int ordinalAxes = 0;
      for (const ArgBinding& b : node.storeCoords)
        if (bindingUsesRoundOrdinal(b)) ++ordinalAxes;
      if (ordinalAxes > 1)
        addIssue(issues, row->name, "ROW_GRAPH_STORE_AT_COORDS",
                 "node " + std::to_string(i) + " is a STORE_AT node referencing ROUND_ORDINAL on more than one axis");
      if (ordinalAxes > 0 && parentRealOutputs >= 0 &&
          (node.result.index < 0 || node.result.index >= parentRealOutputs))
        addIssue(issues, row->name, "ROW_GRAPH_STORE_AT_TARGET",
                 "node " + std::to_string(i) + " is a slice STORE_AT node whose result index " +
                     std::to_string(node.result.index) + " lies outside the parent's " +
                     std::to_string(parentRealOutputs) + " declared outputs");
      for (const RowValue& v : node.operands)
        if (v.kind == RowValue::Kind::NODE && static_cast<size_t>(v.index) >= i)
          addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                   "node " + std::to_string(i) + " reads node " + std::to_string(v.index) +
                       ", which is not a strictly earlier node");
      for (const ArgBinding& b : node.storeCoords) checkBinding(i, "store coordinate", b);
      continue;
    }
    if (node.nodeKind == RowGraphNode::Kind::KEYED_FOLD) {
      if (!node.rowName.empty())
        addIssue(issues, row->name, "ROW_GRAPH_NODE_ROW_NOT_REGISTERED",
                 "node " + std::to_string(i) + " is a KEYED_FOLD node and names a row ('" + node.rowName +
                     "'); a KEYED_FOLD folds its own operands over key(s) == k");
      // operands = {values..., keys...} (the LAST operands are the key
      // streams) and iArgs = {keyCount, keyAxis0, ...} (RowGraph.h's doc);
      // both parts are required for the fold to state its domain.
      if (node.operands.size() < 2)
        addIssue(issues, row->name, "ROW_GRAPH_KEYED_FOLD_OPERANDS",
                 "node " + std::to_string(i) + " is a KEYED_FOLD node with " +
                     std::to_string(node.operands.size()) +
                     " operands; values and at least one key stream are required");
      if (node.iArgs.size() < 2)
        addIssue(issues, row->name, "ROW_GRAPH_KEYED_FOLD_DOMAIN",
                 "node " + std::to_string(i) + " is a KEYED_FOLD node stating " + std::to_string(node.iArgs.size()) +
                     " iArgs; the class count and the first key axis are required");
      for (const RowValue& v : node.operands)
        if (v.kind == RowValue::Kind::NODE && static_cast<size_t>(v.index) >= i)
          addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                   "node " + std::to_string(i) + " reads node " + std::to_string(v.index) +
                       ", which is not a strictly earlier node");
      for (const ArgBinding& b : node.iArgs) checkBinding(i, "iArg", b);
      for (const ArgBinding& b : node.tArgs) checkBinding(i, "tArg", b);
      for (const ArgBinding& b : node.bArgs) checkBinding(i, "bArg", b);
      continue;
    }
    if (KernelSpecRegistry::getInstance().find(node.rowName) == nullptr)
      addIssue(issues, row->name, "ROW_GRAPH_NODE_ROW_NOT_REGISTERED",
               "node " + std::to_string(i) + " names row '" + node.rowName + "', which is not registered");
    for (const RowValue& v : node.operands)
      if (v.kind == RowValue::Kind::NODE && static_cast<size_t>(v.index) >= i)
        addIssue(issues, row->name, "ROW_GRAPH_NOT_ACYCLIC",
                 "node " + std::to_string(i) + " reads node " + std::to_string(v.index) +
                     ", which is not a strictly earlier node");
    for (const ArgBinding& b : node.iArgs) checkBinding(i, "iArg", b);
    for (const ArgBinding& b : node.tArgs) checkBinding(i, "tArg", b);
    for (const ArgBinding& b : node.bArgs) checkBinding(i, "bArg", b);
  }
  // ADR-0184 D2, the ordinal pin: a multi-result node's later results take ordinals after every result-0 ordinal
  // (rowGraphMoreResultScratchOrdinals), so the result-0 numbering -- what describeRowGraph and the reference
  // harness's node bisect read, and what every graph declared before D2 numbers -- is identical with the extra
  // results stripped, and the extra ordinals run contiguously from the result-0 count.
  {
    RowGraph stripped = graph;
    for (RowGraphNode& strippedNode : stripped.nodes) strippedNode.moreResults.clear();
    int resultZeroCount = 0;
    int strippedCount = 0;
    const std::vector<int> ordinals = rowGraphScratchOrdinals(graph, resultZeroCount);
    const std::vector<int> strippedOrdinals = rowGraphScratchOrdinals(stripped, strippedCount);
    int totalCount = resultZeroCount;
    const std::vector<std::vector<int>> moreOrdinals = rowGraphMoreResultScratchOrdinals(graph, totalCount);
    int expected = resultZeroCount;
    bool contiguous = true;
    for (const std::vector<int>& nodeOrdinals : moreOrdinals)
      for (const int ordinal : nodeOrdinals)
        if (ordinal >= 0 && ordinal != expected++) contiguous = false;
    if (ordinals != strippedOrdinals || resultZeroCount != strippedCount || !contiguous || totalCount != expected)
      addIssue(issues, row->name, "ROW_GRAPH_ORDINAL_NUMBERING",
               "the graph's result-0 scratch ordinals depend on its multi-result nodes' later results, or those "
               "results are not numbered contiguously after them (rowGraphMoreResultScratchOrdinals)");
  }
  // The carrier gate (U7 rowgraph-loop / ADR-0205 / ADR-0204): LOOP, loop-body slice STORE_AT(ROUND_ORDINAL), and
  // rank-1 KEYED_FOLD lower directly through RowDispatchSelect / RowGraphMaterializer; only non-slice STORE_AT
  // requires an external carried program.
  const auto needsExternalCarrier = [&](const auto& self, const RowGraph& g, bool insideOrdinalLoop) -> bool {
    for (const RowGraphNode& node : g.nodes) {
      if (node.nodeKind == RowGraphNode::Kind::KEYED_FOLD) continue;
      if (node.nodeKind == RowGraphNode::Kind::STORE_AT) {
        const bool isSliceOrdinal =
            insideOrdinalLoop &&
            std::any_of(node.storeCoords.begin(), node.storeCoords.end(),
                        [&](const ArgBinding& b) { return bindingUsesRoundOrdinal(b); });
        if (!isSliceOrdinal) return true;
        continue;
      }
      if (node.nodeKind == RowGraphNode::Kind::LOOP) {
        const bool hasOrdinal = node.ordinalInput >= 0;
        for (const RowGraph& body : node.loopBodies)
          if (self(self, body, hasOrdinal)) return true;
      }
    }
    return false;
  };
  const bool carriesBuildingBlock = needsExternalCarrier(needsExternalCarrier, graph, inOrdinalLoopBody);
  if (carriesBuildingBlock && row->recurrentScanExpansion == RecurrentScanExpansion::NONE &&
      row->denseRecurrenceExpansion == DenseRecurrenceExpansion::NONE && row->linalgOp == LinalgOpKind::NONE &&
      row->ctcOp == CtcOpKind::NONE)
    addIssue(issues, row->name, "ROW_GRAPH_BUILDING_BLOCK_WITHOUT_CARRIER",
             "this graph states a non-slice STORE_AT node, but the row contracts with no carried program "
             "(recurrentScanExpansion / denseRecurrenceExpansion / linalgOp / ctcOp are all NONE); the kinds "
             "execute through that machinery, so a row without it may not carry them");
}

void crossCheckRowGraphData(std::vector<KernelSpecCatalogIssue>& issues) {
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row->composite == nullptr) continue;
    crossCheckOneRowGraph(issues, row, *row->composite);
    for (const RowGraph* alt : row->compositeAlternatives) crossCheckOneRowGraph(issues, row, *alt);
  }
}

// ADR-0156 Decision 1: crossCheckRowGraphs below runs this SAME set of
// per-graph dynamic invariants (scratch/output read-before-write, every
// real output written exactly once, matmulSequence a permutation) for
// row->composite AND for every one of row->compositeAlternatives, each
// already dispatched at ITS OWN sample (rowGraphCandidates/
// rowGraphSampleRow, RowGraph.h) -- never only the primary graph, now that
// each alternative carries its own sample geometry to be materialized at.
void crossCheckOneRowGraphDispatch(std::vector<KernelSpecCatalogIssue>& issues, const KernelSpec* row,
                                    const SlotDescriptor& sample, const RowDispatch& dispatch) {
    const size_t realInputs = sample.inputs.size();
    const size_t partCount = dispatch.matmulParts.size();
    const size_t combineCount = dispatch.matmulCombines.size();
    const size_t scratchCount = dispatch.matmulScratchElements.size();
    std::vector<bool> scratchWritten(scratchCount, false);
    std::vector<int> realOutputWrites(sample.outputs.size(), 0);
    const auto requireScratchAlreadyWritten = [&](int roleIndex, const char* label) {
      // ADR-0156 v3: a role >= realInputs + scratchCount is a real-output read
      // (RowDispatch.h's matmulOperandIsRealOutput), not a scratch ordinal --
      // matmulOperandIsScratch's own `index >= realCount` has no upper bound, so
      // it would otherwise also match here and matmulScratchOrdinal would compute
      // scratchCount + outputIndex, an ordinal that is always >= scratchCount and
      // so always misreported as out-of-range/never-written. Checked first, and
      // returns either way: "already written" for this role means realOutputWrites
      // has been incremented by an earlier-executed part/combine (the same
      // execution-order loop below that increments it for this row's OWN writes),
      // exactly mirroring scratchWritten's read-before-write check, reusing that
      // counter instead of a second parallel boolean array.
      if (matmulOperandIsRealOutput(roleIndex, realInputs, scratchCount)) {
        const int outIndex = matmulRealOutputIndex(roleIndex, realInputs, scratchCount);
        if (outIndex < 0 || static_cast<size_t>(outIndex) >= realOutputWrites.size() ||
            realOutputWrites[static_cast<size_t>(outIndex)] < 1)
          addIssue(issues, row->name, "ROW_GRAPH_OUTPUT_READ_BEFORE_WRITE",
                   std::string(label) + " reads real output " + std::to_string(outIndex) +
                       " before any earlier part/combine writes it");
        return;
      }
      if (!matmulOperandIsScratch(roleIndex, realInputs)) return;
      const int ordinal = matmulScratchOrdinal(roleIndex, realInputs);
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= scratchCount || !scratchWritten[static_cast<size_t>(ordinal)])
        addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_READ_BEFORE_WRITE",
                 std::string(label) + " reads scratch ordinal " + std::to_string(ordinal) +
                     " before any part/combine writes it");
    };
    const auto checkPart = [&](size_t i) {
      const RowDispatch& part = dispatch.matmulParts[i];
      const MatmulAddressing& addr = part.matmulAddressing;
      requireScratchAlreadyWritten(addr.leftInput, "a GEMM part's left operand");
      for (int r : addr.rightInputs) requireScratchAlreadyWritten(r, "a GEMM part's right operand");
      for (int p : addr.paramInputs) requireScratchAlreadyWritten(p, "a GEMM part's param operand");
      if (addr.outputSliceAxis >= 0) {
        if (addr.outputSliceOrdinal < 0 || static_cast<size_t>(addr.outputSliceOrdinal) >= scratchCount ||
            !scratchWritten[static_cast<size_t>(addr.outputSliceOrdinal)])
          addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_READ_BEFORE_WRITE",
                   "a slice-store part reads ordinal scratch " + std::to_string(addr.outputSliceOrdinal) +
                       " before any part writes it");
      }
      // ADR-0156 4a: a part of any row kind reads its extended operands from scratch -- except a row whose
      // body reads no operand leaf (zeros_as / ones_as, fillAsRow: the operand contributes only its shape),
      // which binds the operand and reads none of its values (a LOOP's round-ordinal seed, U7 rowgraph-loop).
      const bool readsOnlyShapes = part.row != nullptr && part.row->hasBody && !exprGraphReadsOperands(part.row->body);
      if (readsOnlyShapes) {
        // no value read to order
      } else if (part.partInputRoles.empty()) {
        for (size_t at = realInputs; at < part.slot.inputs.size(); ++at)
          if (part.slot.inputs[at].type != DataType::UNKNOWN)
            requireScratchAlreadyWritten(static_cast<int>(at), "a staged part's operand");
      } else {
        for (int role : part.partInputRoles) requireScratchAlreadyWritten(role, "a staged part's operand");
      }
      // A REDUCE-kind member part's real data sources/output live in
      // ReduceContract::dataSrcs/outputScratch (rebaseStagedReducePart,
      // RowDispatchSelect.cpp), never MatmulAddressing -- mirrors
      // RowDispatchStages.cpp's scratchOrdinalsOf/partTouchesScratch, which
      // read the SAME fields for the SAME reason.
      bool wroteScratch = false;
      for (const int written : {addr.outputScratch, part.partOutputScratch}) {
        if (written < 0) continue;
        wroteScratch = true;
        if (static_cast<size_t>(written) >= scratchCount)
          addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_ORDINAL_OUT_OF_RANGE",
                   "part " + std::to_string(i) + " writes scratch ordinal " + std::to_string(written) +
                       " >= scratch count " + std::to_string(scratchCount));
        else
          scratchWritten[static_cast<size_t>(written)] = true;
      }
      for (const ReduceContract& r : part.reduceOutputs) {
        for (int src : r.dataSrcs) requireScratchAlreadyWritten(src, "a staged REDUCE part's data source");
        if (r.outputScratch < 0) continue;
        wroteScratch = true;
        if (static_cast<size_t>(r.outputScratch) >= scratchCount)
          addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_ORDINAL_OUT_OF_RANGE",
                   "part " + std::to_string(i) + " writes scratch ordinal " + std::to_string(r.outputScratch) +
                       " >= scratch count " + std::to_string(scratchCount));
        else
          scratchWritten[static_cast<size_t>(r.outputScratch)] = true;
      }
      // ADR-0184 D2: a multi-result part's results 1..R-1 each write their own sink, whatever result 0 writes.
      for (size_t k = 0; k < part.partMoreResultSinks.size(); ++k) {
        const RowDispatch::PartResultSink& sink = part.partMoreResultSinks[k];
        const std::string which = "part " + std::to_string(i) + "'s result " + std::to_string(k + 1);
        if (sink.scratch >= 0) {
          if (static_cast<size_t>(sink.scratch) >= scratchCount)
            addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_ORDINAL_OUT_OF_RANGE",
                     which + " writes scratch ordinal " + std::to_string(sink.scratch) + " >= scratch count " +
                         std::to_string(scratchCount));
          else
            scratchWritten[static_cast<size_t>(sink.scratch)] = true;
        } else if (sink.realOutput >= 0 && static_cast<size_t>(sink.realOutput) < realOutputWrites.size()) {
          ++realOutputWrites[static_cast<size_t>(sink.realOutput)];
        } else {
          addIssue(issues, row->name, "ROW_GRAPH_OUTPUT_INDEX_OUT_OF_RANGE",
                   which + " names neither a scratch ordinal nor one of the row's " +
                       std::to_string(realOutputWrites.size()) + " declared outputs");
        }
      }
      if (wroteScratch) return;
      // A part writing a real output names it through MatmulAddressing::outputIndex
      // whatever its kind: describeRowGraph pass 2 sets it for GEMM, REDUCE and
      // row-call parts alike. A REDUCE part's ReduceContract::outSlot is in the
      // part's own plan-slot numbering (rebaseStagedReducePart), never a parent
      // output index.
      const int outIndex = addr.outputIndex >= 0 ? addr.outputIndex : static_cast<int>(i);
      if (outIndex < 0 || static_cast<size_t>(outIndex) >= realOutputWrites.size())
        addIssue(issues, row->name, "ROW_GRAPH_OUTPUT_INDEX_OUT_OF_RANGE",
                 "part " + std::to_string(i) + " writes real output index " + std::to_string(outIndex) +
                     ", outside the row's " + std::to_string(realOutputWrites.size()) + " declared outputs");
      else
        ++realOutputWrites[static_cast<size_t>(outIndex)];
    };
    const auto checkCombine = [&](size_t c) {
      const MatmulScratchCombine& combine = dispatch.matmulCombines[c];
      if (!combine.leftIsRealInput && (combine.left < 0 || static_cast<size_t>(combine.left) >= scratchCount ||
                                        !scratchWritten[static_cast<size_t>(combine.left)]))
        addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_READ_BEFORE_WRITE",
                 "combine " + std::to_string(c) + "'s left operand reads scratch ordinal " +
                     std::to_string(combine.left) + " before any part/combine writes it");
      if (matmulCombineWritesScratch(combine.output)) {
        const int ordinal = matmulCombineScratchOrdinal(combine.output);
        if (ordinal < 0 || static_cast<size_t>(ordinal) >= scratchCount)
          addIssue(issues, row->name, "ROW_GRAPH_SCRATCH_ORDINAL_OUT_OF_RANGE",
                   "combine " + std::to_string(c) + " writes scratch ordinal " + std::to_string(ordinal) +
                       " >= scratch count " + std::to_string(scratchCount));
        else
          scratchWritten[static_cast<size_t>(ordinal)] = true;
      } else if (combine.output >= 0 && static_cast<size_t>(combine.output) < realOutputWrites.size()) {
        ++realOutputWrites[static_cast<size_t>(combine.output)];
      } else {
        addIssue(issues, row->name, "ROW_GRAPH_OUTPUT_INDEX_OUT_OF_RANGE",
                 "combine " + std::to_string(c) + " writes output encoding " + std::to_string(combine.output) +
                     ", outside the row's " + std::to_string(realOutputWrites.size()) + " declared outputs");
      }
    };
    // Walks the SAME execution order the executor uses
    // (RowDispatchStages.cpp's dispatchStages, via the shared
    // matmulExecutionOrder): d.matmulSequence when non-empty, else every
    // part then every combine. Checking "every part, then every combine"
    // unconditionally (the prior bug here) flags a part that reads an
    // earlier-running combine's scratch -- dora_matmul's outputRaw =
    // input@finalWeight^T part reading finalWeight = direction*magnitude's
    // combine -- as reading before any write, even though matmulSequence
    // already runs that combine first.
    for (int entry : matmulExecutionOrder(dispatch)) {
      if (entry < 0) continue;
      const size_t index = static_cast<size_t>(entry);
      if (index < partCount) checkPart(index);
      else if (index - partCount < combineCount) checkCombine(index - partCount);
    }
    for (size_t i = 0; i < realOutputWrites.size(); ++i)
      if (realOutputWrites[i] != 1)
        addIssue(issues, row->name, "ROW_GRAPH_OUTPUT_NOT_WRITTEN_ONCE",
                 "real output " + std::to_string(i) + " is written " + std::to_string(realOutputWrites[i]) +
                     " time(s) by this program, not exactly once");
    if (!dispatch.matmulSequence.empty()) {
      std::vector<bool> covered(partCount + combineCount, false);
      bool sequenceValid = dispatch.matmulSequence.size() == partCount + combineCount;
      if (sequenceValid)
        for (int stage : dispatch.matmulSequence) {
          if (stage < 0 || static_cast<size_t>(stage) >= covered.size() || covered[static_cast<size_t>(stage)]) {
            sequenceValid = false;
            break;
          }
          covered[static_cast<size_t>(stage)] = true;
        }
      if (!sequenceValid)
        addIssue(issues, row->name, "ROW_GRAPH_SEQUENCE_NOT_A_PERMUTATION",
                 "matmulSequence (size " + std::to_string(dispatch.matmulSequence.size()) +
                     ") is not a permutation of every part+combine index (" +
                     std::to_string(partCount + combineCount) + " expected)");
    }
}

// ADR-0156 Decision 1 (predicate-selected composite): the dynamic
// counterpart of crossCheckRowGraphData's structural walk above. Every
// graph a row declares -- row->composite, then each of
// row->compositeAlternatives in order (rowGraphCandidates) -- is
// materialized at ITS OWN sample (rowGraphSampleRow: an alternative's own
// RowGraph::sampleInputShapes, required by KernelSpec::validate() once it
// is registered, since it is deliberately admitted at a DIFFERENT real-
// input rank/shape than the row's own sampleInputShapes that drive the
// primary graph). selectedRowGraphFor then reproduces
// RowDispatchSelect.cpp's selectCompositeGraph precedence (composite first,
// then each alternative in declared order, first non-declining wins) over
// the SAME dispatchRowGraph primitive selectCompositeGraph itself calls, to
// confirm the real dispatcher would actually reach this exact candidate at
// its own sample -- an earlier candidate also admitting here would mean
// this one is dead code: never reached through the real selection path,
// however correct its own math is on its own.
void crossCheckRowGraphs(std::vector<KernelSpecCatalogIssue>& issues) {
  const std::vector<DeviceProfile> cpuProfiles = coverageDeviceProfiles("cpu");
  if (cpuProfiles.empty()) return;
  const DeviceProfile& device = cpuProfiles.front();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row->composite == nullptr) continue;
    const std::vector<const RowGraph*> candidates = rowGraphCandidates(*row);
    for (size_t c = 0; c < candidates.size(); ++c) {
      const RowGraph& graph = *candidates[c];
      const std::string which =
          c == 0 ? std::string("the primary composite graph") : "compositeAlternatives[" + std::to_string(c - 1) + "]";
      const KernelSpec sampleRow = rowGraphSampleRow(*row, graph);
      const uint32_t admitted = kernelCoverageNativeDtypeMask(&sampleRow);
      DataType sampleDtype = DataType::FLOAT32;
      if (admitted != 0 && (admitted & kernelDTypeBit(DataType::FLOAT32)) == 0) {
        if ((admitted & kernelDTypeBit(DataType::INT32)) != 0) {
          sampleDtype = DataType::INT32;
        } else if ((admitted & kernelDTypeBit(DataType::INT64)) != 0) {
          sampleDtype = DataType::INT64;
        } else {
          for (const auto& bit : kernelDTypeBitNames()) {
            if ((admitted & bit.first) == 0) continue;
            const DataType candidate = kernelDTypeBitToDataType(bit.first);
            if (candidate != DataType::UNKNOWN) {
              sampleDtype = candidate;
              break;
            }
          }
        }
      }
      SlotDescriptor sample = describeRowSample(sampleRow, sampleDtype, device);
      if (c > 0 && sample.rejection.empty() &&
          (!rowGraphOperandRejection(graph, sample).empty() || selectedRowGraphFor(*row, sample) != &graph)) {
        // Dtype-gated compositeAlternatives (e.g. FP8-carrier or HALF/BF16-element variants) are only in domain
        // and selected at their own admitted dtypes rather than the default FLOAT32 sample.
        for (const auto& bit : kernelDTypeBitNames()) {
          if ((admitted & bit.first) == 0) continue;
          const DataType altDtype = kernelDTypeBitToDataType(bit.first);
          if (altDtype == DataType::UNKNOWN || altDtype == sampleDtype) continue;
          SlotDescriptor altSample = describeRowSample(sampleRow, altDtype, device);
          if (!altSample.rejection.empty()) continue;
          if (!rowGraphOperandRejection(graph, altSample).empty()) continue;
          if (selectedRowGraphFor(*row, altSample) == &graph) {
            sample = std::move(altSample);
            break;
          }
        }
      }
      if (!sample.rejection.empty()) {
        addIssue(issues, row->name, "ROW_GRAPH_SAMPLE_REJECTED", which + ": " + sample.rejection);
        continue;
      }
      // A graph's own sample is a call it is declared for. A domain rule (RowGraph::operandExtent,
      // rowGraphOperandRejection) that declines that sample contradicts the graph's own declaration. That is a defect
      // in the row, never an OUT_OF_DOMAIN cell, so it is an issue here rather than a relabel in the reference probe.
      const std::string domain = rowGraphOperandRejection(graph, sample);
      if (!domain.empty()) {
        addIssue(issues, row->name, "ROW_GRAPH_SAMPLE_OUT_OF_DOMAIN",
                 which + "'s own domain rule declines its own sample: " + domain);
        continue;
      }
      const RowGraph* selected = selectedRowGraphFor(*row, sample);
      if (selected != &graph) {
        addIssue(issues, row->name, "ROW_GRAPH_ALTERNATIVE_NOT_SELECTED",
                 which + "'s own sample shapes dispatch through selectCompositeGraph to " +
                     (selected == nullptr
                          ? std::string("no declared graph (every candidate declined -- NATIVE fallback)")
                          : std::string("a different declared graph (an earlier candidate also admits, so the "
                                        "real dispatcher never reaches this one)")));
        continue;
      }
      const RowDispatch dispatch = dispatchRowGraph(sample, *row, graph);
      if (!dispatch.hasProgram()) {
        addIssue(issues, row->name, "ROW_GRAPH_DECLINED",
                 which + "'s own RowGraph declined at its sample shapes: " + dispatch.nativeReason);
        continue;
      }
      crossCheckOneRowGraphDispatch(issues, row, sample, dispatch);
    }
  }
}

// ADR-0194: every alternative extent set a row declares (KernelSpec::alternativeSampleInputShapes) is a call native
// accepts. KernelSpec::validate() holds each set's arity and extents; its ranks are native's shape function's to
// accept, so each set is described here as the reference harness builds it (alternativeSampleRow), at every dtype
// native admits for the row, and a set native refuses is an issue naming it -- never only a SAMPLE_INVALID cell.
void crossCheckAlternativeSamples(std::vector<KernelSpecCatalogIssue>& issues) {
  const std::vector<DeviceProfile> cpuProfiles = coverageDeviceProfiles("cpu");
  if (cpuProfiles.empty()) return;
  const DeviceProfile& device = cpuProfiles.front();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || row->alternativeSampleInputShapes.empty()) continue;
    const uint32_t admitted = kernelCoverageNativeDtypeMask(row);
    for (size_t a = 0; a < row->alternativeSampleInputShapes.size(); ++a) {
      const KernelSpec sampleRow = alternativeSampleRow(*row, a);
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((admitted & bit.first) == 0) continue;
        const DataType dtype = kernelDTypeBitToDataType(bit.first);
        if (dtype == DataType::UNKNOWN) continue;
        const SlotDescriptor sample = describeRowSample(sampleRow, dtype, device);
        if (!sample.rejection.empty()) {
          addIssue(issues, row->name, "ALTERNATIVE_SAMPLE_REJECTED",
                   "alternativeSampleInputShapes[" + std::to_string(a) + "] at " + bit.second + ": " +
                       sample.rejection);
          break;
        }
      }
    }
  }
}

// Whether `row`'s own dispatch program ever reaches
// RowDispatchStages.cpp's dispatchFoldOrder in a branch that calls
// kernel_templates::nativeOrderOf(*row, ...) (KernelTemplates.h), the one
// place that declines with "<row> states no reduction block to fold in"
// when row.reduceBlock.tiers is empty:
//   - NORM: normStagesOf resolves nativeNormOrder for stage.part <= 0
//     UNCONDITIONALLY, before it ever looks at normProgramOf's passes --
//     this is the one every registered NORMALIZATION row hits, whether or
//     not its own program folds anything (batchnorm's SUPPLIED_MOMENTS
//     epilogue-only program still reaches it; lrn/lrn_bp's windowed
//     program folds its channel window through it, NormContract.cpp).
//   - NORM (row statistics): the one REDUCTION row whose program is a norm
//     program (NormExpansion::DISTILLATION_KL, distillation_kl_loss) takes
//     the same path -- its per-row class folds resolve through
//     nativeNormOrder from the row's reduceBlock.
//   - REDUCE: reduceStagesOf resolves nativeReduceOrder for every output
//     whose contract is not a noop_with_empty_axes identity -- at the row
//     level that is exactly a row whose own reduceProgramOf(row) resolves a
//     real, non-empty fold (a multi-output umbrella row's reduceProgramOf
//     reports its own "resolve the member row" error instead, program.ok()
//     false, and is correctly skipped here: each member row is itself a
//     registered REDUCTION row this same walk checks separately).
//   - MATMUL: dispatchFoldOrder's own MATMUL case reads
//     `if (d.matmulProgram.passes.empty() || host) return "";` -- only a
//     row whose matmulProgramOf(row) carries a real pass (rms_norm_linear's
//     and fused_rms_norm_swiglu's leftPrologue SUM, ContractTemplates.cpp)
//     ever reaches nativeOrderOf.
// LOSS_REDUCTION also calls nativeOrderOf unconditionally (nativeLossOrder),
// but every registered lossReductionAuthored row already carries a
// reduceBlock; this predicate stays scoped to the three kinds above, the
// ones a bare `.category()`/`.normExpansion()`/`.reduceArgs()`/
// `.matmulExpansion()` declaration can omit one for silently.
bool rowDispatchNeedsReduceBlockToFold(const KernelSpec& row) {
  // A row-statistics normalization (NormExpansion::DISTILLATION_KL, a REDUCTION row; DISTILLATION_KL_BP, a FUSED_LLM
  // one) is dispatched as the NORM family: normStagesOf resolves its class fold through nativeNormOrder from this
  // row's reduceBlock exactly as a NORMALIZATION row's, and the loss's rows fold through distillationLossBlock. Its
  // reduceProgramOf is empty (it has no reduction triple) and the gradient is no REDUCTION row at all, so the
  // category cases below would read either as folding nothing.
  if (normExpansionIsRowStatistics(row.normExpansion)) return true;
  switch (row.category) {
    case KernelCategory::NORMALIZATION:
      return row.normAuthored.present() || row.normExpansion != NormExpansion::NONE;
    case KernelCategory::REDUCTION: {
      const ReduceProgram program = reduceProgramOf(row);
      return program.ok() && !program.passes.empty();
    }
    case KernelCategory::MATMUL: {
      const MatmulProgram program = matmulProgramOf(row);
      return program.ok() && !program.passes.empty();
    }
    default:
      return false;
  }
}

// ADR-0141/ADR-0159: a row whose dispatch program unconditionally reaches
// kernel_templates::nativeOrderOf (see rowDispatchNeedsReduceBlockToFold's
// own doc comment) but declares no .reduceBlock(...) is unemittable on
// EVERY device lane (Triton/NVRTC/PTX) for EVERY dtype it advertises --
// not an ordinary per-lane coverage gap. classifyLaneCoverageCause
// (KernelLaneCoverage.cpp) has no structured marker for nativeOrderOf's
// decline text, so it falls into the generic "TEMPLATE:NORM:<expansion>" /
// "TEMPLATE:REDUCE:<monoid>" coverage bucket instead of
// crossCheckEmissionDefects()'s "EMISSION_DEFECT:<row>" bucket, and a
// total, permanent, every-lane/every-dtype decline silently read as an
// ordinary coverage gap is exactly how batchnorm, lrn, lrn_bp (and, before
// their own fix, rms_norm_linear/fused_rms_norm_swiglu) passed this gate
// with 0 issues while unemittable everywhere. This check is a pure
// function of the registered KernelSpec rows (row.category, row.reduceBlock,
// reduceProgramOf/matmulProgramOf) -- no lane sweep, no device, no probe --
// so it is cheap enough to run unconditionally, every call, like every
// other structural check above.
void crossCheckReduceBlockRows(std::vector<KernelSpecCatalogIssue>& issues) {
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (!row->reduceBlock.tiers.empty()) continue;
    if (!rowDispatchNeedsReduceBlockToFold(*row)) continue;
    addIssue(issues, row->name, "REDUCE_BLOCK_MISSING",
             row->name + " dispatches a fold order (dispatchFoldOrder's NORM/REDUCE/MATMUL-with-passes "
             "case) but declares no .reduceBlock(...); kernel_templates::nativeOrderOf "
             "(KernelTemplates.h) declines '" + row->name +
             " states no reduction block to fold in' on every device lane for every dtype");
  }
}

// ADR-0169: a coverage exemption (CoverageExemptions.h) says no row can
// honestly describe the op. A row for the same op contradicts that, and the
// census would then report the op twice under different statuses, so it is a
// catalog defect. An exemption naming an op this build does not register is
// fine (selective builds), so only the has-row direction is checked.
void crossCheckCoverageExemptions(std::vector<KernelSpecCatalogIssue>& issues) {
  const auto& registry = KernelSpecRegistry::getInstance();
  for (const CoverageExemption& exemption : coverageExemptions()) {
    if (registry.find(std::string(exemption.op)) == nullptr) continue;
    addIssue(issues, exemption.op, "COVERAGE_EXEMPTION_HAS_ROW",
             std::string(exemption.op) + " is exempt from the coverage contract (" +
                 coverageExemptionKindName(exemption.kind) + ": " + exemption.reason +
                 ") but also has a KernelSpec row; remove the row or the exemption");
  }
}

// ADR-0184: the device-type legalization is ONE shared policy (DeviceProfile::legalizes, hasOrLegalizes,
// DeviceTypeLegalization.h) every lane's admission and lowering read. Its self-check runs the policy over each
// registered engine's coverage profiles -- a legalized capability is admitted, an unlegalized one still declines,
// holdsStorage / computesIn / deviceTypeRejection / lacks agree -- and the reference arithmetic the lowerings
// implement (64-bit word pairs, packed 8- / 16-bit storage, DOUBLE through the exact soft binary64 (SoftFloat64.h)) against native arithmetic, on
// every host with no device. Each defect line is a blocking catalog issue.
void crossCheckDeviceTypeLegalization(std::vector<KernelSpecCatalogIssue>& issues) {
  for (const std::string& defect : deviceTypeLegalizationSelfCheck())
    addIssue(issues, "device-type-legalization", "DEVICE_TYPE_LEGALIZATION", defect);
}

// ADR-0196 Finding A: the pinned composeLogarithmDoubleFloat constants every log2 / log10 (native and every lane)
// reads, re-derived on this host (KernelExprMath.h logarithmTableSelfCheck). Each defect line is a blocking catalog
// issue.
void crossCheckLogarithmTables(std::vector<KernelSpecCatalogIssue>& issues) {
  for (const std::string& defect : logarithmTableSelfCheck())
    addIssue(issues, "kernel-math-constants", "KERNEL_MATH_CONSTANTS", defect);
}

#if NOT_EXCLUDED(OP_speculative_verify)
// speculative_verify's draft-ids admission (TokenSamplerContract.cpp) is the op's own rule
// (speculative_decoding.h treeSpeculativeSamplingCheck: exactly K ids, any rank, read flat in C order).
// Every shape the op admits must be admitted, ids at input 1 of the two-input form, and every shape it
// rejects must be rejected with the typed reason. A plan's first call runs the native op, whose own
// check throws before any lane admission runs, so only this probe sees the contract decide a shape the
// op rejects. Each mismatch names its shape.
void crossCheckSpeculativeVerifyIdsShapes(std::vector<KernelSpecCatalogIssue>& issues) {
  struct IdsCase {
    const char* name;
    LongType k;
    std::vector<LongType> ids;
    bool admitted;
  };
  const IdsCase cases[] = {{"[K]", 3, {3}, true},          {"[1,K]", 3, {1, 3}, true},
                           {"[K,1]", 3, {3, 1}, true},      {"[1,1,K]", 3, {1, 1, 3}, true},
                           {"scalar K=1", 1, {}, true},     {"[K,2]", 3, {3, 2}, false},
                           {"[K-1]", 3, {2}, false}};
  constexpr LongType kVocab = 7;
  const LongType iArgs[] = {1, 1};  // rootSeed > 0, rowBase >= 1
  const std::string rejection = "draftTokenIds must hold K ids";
  for (const IdsCase& c : cases) {
    TokenSamplerOperandShape shapes[2];
    shapes[0].rank = 3;
    shapes[0].dtype = DataType::FLOAT32;
    shapes[0].dims[0] = 1;
    shapes[0].dims[1] = c.k + 1;
    shapes[0].dims[2] = kVocab;
    shapes[1].rank = static_cast<int>(c.ids.size());
    shapes[1].dtype = DataType::INT64;
    for (size_t d = 0; d < c.ids.size(); ++d) shapes[1].dims[d] = c.ids[d];
    const TokenSamplerContract contract = describeTokenSamplerContractFromShapes(
        TokenSamplerExpansion::SPECULATIVE_VERIFY, shapes, 2, 0, nullptr, 2, iArgs);
    const std::string shape = std::string("draftTokenIds ") + c.name;
    if (c.admitted && !contract.ok()) {
      addIssue(issues, "speculative_verify", "TOKEN_SAMPLER_SHAPE_DRIFT",
               shape + " holds K ids, which the op admits, but the contract rejects it: " + contract.reason);
    } else if (c.admitted && contract.draftTokenIdsIdx != 1) {
      addIssue(issues, "speculative_verify", "TOKEN_SAMPLER_SHAPE_DRIFT",
               shape + ": the two-input form's ids must ride input 1, the contract names input " +
                   std::to_string(contract.draftTokenIdsIdx));
    } else if (!c.admitted && contract.ok()) {
      addIssue(issues, "speculative_verify", "TOKEN_SAMPLER_SHAPE_DRIFT",
               shape + " does not hold K ids, which the op rejects, but the contract admits it");
    } else if (!c.admitted && contract.reason.find(rejection) == std::string::npos) {
      addIssue(issues, "speculative_verify", "TOKEN_SAMPLER_SHAPE_DRIFT",
               shape + " is rejected for the wrong reason (expected '" + rejection + "'): " + contract.reason);
    }
  }
}
#else
void crossCheckSpeculativeVerifyIdsShapes(std::vector<KernelSpecCatalogIssue>&) {}
#endif

#if NOT_EXCLUDED(OP_deformable_conv2d) || NOT_EXCLUDED(OP_grid_sample)
// Every compute type a graph scopes, its BOUNDED_LOOP bodies included.
void collectScopedComputeTypes(const ExprGraph& graph, std::set<DataType>& out, int depth) {
  if (depth > 8) return;
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes.at(i);
    if (node.op == ExprOp::BOUNDED_LOOP)
      collectScopedComputeTypes(graph.loopBody(static_cast<int32_t>(i)).body, out, depth + 1);
    if (node.computeType != DataType::UNKNOWN) out.insert(node.computeType);
  }
}

std::string scopedComputeTypesText(const std::set<DataType>& types) {
  std::string text = "{";
  for (DataType type : types) text += (text.size() > 1 ? ", " : "") + DataTypeUtils::asString(type);
  return text + "}";
}
#endif

#if NOT_EXCLUDED(OP_grid_sample)
// Whether a graph, its BOUNDED_LOOP bodies included, holds a node of `op`.
bool graphHoldsOp(const ExprGraph& graph, ExprOp op, int depth) {
  if (depth > 8) return false;
  const std::vector<ExprNode>& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes.at(i);
    if (node.op == op) return true;
    if (node.op == ExprOp::BOUNDED_LOOP && graphHoldsOp(graph.loopBody(static_cast<int32_t>(i)).body, op, depth + 1))
      return true;
  }
  return false;
}

// grid_sample's tap-index domain is a function of the contract alone (SpatialTransformStageHooks.h's
// gridSampleAxisFitsFloat): the walk's float compute while every index value of an axis is an integer it holds
// (extent + 4 for zeros and border, 2 * extent + 2 for reflection, at most 2^24, or 2^53 for DOUBLE storage), INT64
// past that. Checked on contracts alone (the extents are never allocated): for each padding mode, the last extent of
// the float domain must scope no INT64 node and the next extent must scope exactly {INT64}; DOUBLE storage at the
// FLOAT32 boundary stays in the float domain. No grid_sample graph holds an FMOD node (the floor modulus is the
// Sterbenz ladder). A mismatch, an unsupported contract or an exception is an issue naming the row, the padding mode,
// the extent and the storage; nothing throws.
void crossCheckGridSampleIndexDomain(std::vector<KernelSpecCatalogIssue>& issues) {
  const char* row = "grid_sample";
  const char* kind = "GRID_SAMPLE_INDEX_DOMAIN_DRIFT";
  struct Side {
    int paddingMode;
    LongType extent;
    DataType storage;
    bool wide;
  };
  constexpr LongType two24 = LongType{1} << 24;
  const Side sides[] = {{0, two24 - 4, DataType::FLOAT32, false}, {0, two24 - 3, DataType::FLOAT32, true},
                        {1, two24 - 4, DataType::FLOAT32, false}, {1, two24 - 3, DataType::FLOAT32, true},
                        {2, two24 / 2 - 1, DataType::FLOAT32, false}, {2, two24 / 2, DataType::FLOAT32, true},
                        {2, two24 / 2, DataType::DOUBLE, false}};
  for (const Side& side : sides) {
    const std::string where = "padding " + std::to_string(side.paddingMode) + ", extent " +
                              std::to_string(side.extent) + " (" + DataTypeUtils::asString(side.storage) +
                              " storage)";
    try {
      const std::vector<std::vector<LongType>> inputShapes = {{1, 1, side.extent, 2}, {1, 1, 1, 2}};
      const std::vector<DataType> inputTypes = {side.storage, side.storage};
      const std::vector<LongType> outputShape = {1, 1, 1, 1};
      const std::vector<LongType> iArgs = {0, side.paddingMode, 0};
      const SpatialTransformerContract c = describeSpatialTransformerContract(
          SpatialTransformerKind::GRID_SAMPLE, inputShapes, inputTypes, outputShape, side.storage, iArgs);
      if (!c.supported()) {
        addIssue(issues, row, kind, where + ": the probe contract is unsupported: " + c.reason);
        continue;
      }
      const ExprGraph graph = spatial_transform_hooks::spatialTransformGraphOf(c);
      std::set<DataType> scoped;
      collectScopedComputeTypes(graph, scoped, 0);
      const std::set<DataType> expected =
          side.wide ? std::set<DataType>{DataType::INT64} : std::set<DataType>{};
      if (scoped != expected)
        addIssue(issues, row, kind,
                 where + ": expected the " + (side.wide ? "INT64" : "float") + " index domain, the graph scopes " +
                     scopedComputeTypesText(scoped) + ", expected " + scopedComputeTypesText(expected));
      if (graphHoldsOp(graph, ExprOp::FMOD, 0))
        addIssue(issues, row, kind, where + ": the graph holds an FMOD node");
    } catch (const std::exception& e) {
      addIssue(issues, row, kind, where + ": the probe threw: " + e.what());
    }
  }
}
#else
void crossCheckGridSampleIndexDomain(std::vector<KernelSpecCatalogIssue>&) {}
#endif

#if NOT_EXCLUDED(OP_deformable_conv2d)

// deformable_conv2d's position form is a function of the contract alone (SpatialTransformStageHooks.h's
// deformablePositionsEmulated): the exact FLOAT/INT64 emulation of native's double position for a FLOAT accumulator
// and every |I| below 2^41, the DOUBLE block otherwise. No allocatable call reaches |I| = 2^41: the contract keeps
// every iArg below 2^20 and every extent below 2^40, and the output-extent formula gives |I| <= inH + pH +
// |dH| (kH - 1) < 2^41. So the boundary is checked on contracts alone: the row's FLOAT sample contract (a 2 x 2
// kernel over [1, 2, 3, 3], oH = oW = 2) with padH set to 2^41 - 1 and to 2^41, where |I| = padH at o = k = 0 and
// every other corner is smaller. Each side must select its form, and its graph must scope exactly that form's compute
// types, the loop body included: {FLOAT, INT64} at 2^41 - 1, {DOUBLE, INT64} at 2^41. A mismatch, an unsupported
// sample contract or an exception is an issue naming the row, the |I| boundary side and the storage; nothing throws.
void crossCheckDeformablePositionForm(std::vector<KernelSpecCatalogIssue>& issues) {
  const char* row = "deformable_conv2d";
  const char* kind = "DEFORMABLE_POSITION_FORM_DRIFT";
  const DataType storage = DataType::FLOAT32;
  const std::string storageName = DataTypeUtils::asString(storage);
  try {
    const std::vector<std::vector<LongType>> inputShapes = {{1, 2, 3, 3}, {2, 2, 2, 2}, {1, 8, 2, 2}};
    const std::vector<DataType> inputTypes = {storage, storage, storage};
    const std::vector<LongType> outputShape = {1, 2, 2, 2};
    const std::vector<LongType> iArgs = {2, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1};
    const SpatialTransformerContract sample = describeSpatialTransformerContract(
        SpatialTransformerKind::DEFORMABLE_CONV2D, inputShapes, inputTypes, outputShape, storage, iArgs);
    if (!sample.supported()) {
      addIssue(issues, row, kind,
               "|I| boundary (" + storageName + " storage): the row's sample contract is unsupported: " +
                   sample.reason);
      return;
    }
    struct Side {
      const char* name;
      LongType padH;
      bool emulated;
      std::set<DataType> scoped;
    };
    const Side sides[] = {
        {"|I| = 2^41 - 1", (LongType{1} << 41) - 1, true, {DataType::FLOAT32, DataType::INT64}},
        {"|I| = 2^41", LongType{1} << 41, false, {DataType::DOUBLE, DataType::INT64}}};
    for (const Side& side : sides) {
      const std::string where = std::string("|I| boundary ") + side.name + " (" + storageName + " storage)";
      SpatialTransformerContract c = sample;
      c.padH = side.padH;
      const LongType magnitude = deformablePositionMagnitude(c.outputSpatial.at(0), c.kernelH, c.strideH, c.padH,
                                                             c.dilationH);
      if (magnitude != side.padH) {
        addIssue(issues, row, kind,
                 where + ": the probe geometry's largest |I| is " + std::to_string(magnitude) + ", not padH");
        continue;
      }
      const bool emulated = spatial_transform_hooks::deformablePositionsEmulated(c);
      if (emulated != side.emulated) {
        addIssue(issues, row, kind,
                 where + ": expected the " + (side.emulated ? "emulated FLOAT/INT64" : "DOUBLE") +
                     " position form, the contract selects the " + (emulated ? "emulated FLOAT/INT64" : "DOUBLE") +
                     " form");
        continue;
      }
      std::set<DataType> scoped;
      collectScopedComputeTypes(spatial_transform_hooks::spatialTransformGraphOf(c), scoped, 0);
      if (scoped != side.scoped)
        addIssue(issues, row, kind,
                 where + ": the graph scopes " + scopedComputeTypesText(scoped) + ", expected " +
                     scopedComputeTypesText(side.scoped));
    }
  } catch (const std::exception& e) {
    addIssue(issues, row, kind, "|I| boundary (" + storageName + " storage): the probe threw: " + e.what());
  }
}
#else
void crossCheckDeformablePositionForm(std::vector<KernelSpecCatalogIssue>&) {}
#endif

// Every declared vendor edge (VendorEdgeFacts.h) is a well-formed fact: a known kind and operand, a source, a band,
// and the figure its kind reads. A malformed fact is a catalog issue, so the gate fails instead of a comparator
// reading it.
std::vector<KernelSpecCatalogIssue> crossCheckVendorEdgeFacts() {
  std::vector<KernelSpecCatalogIssue> issues;
  for (const DelegationNumericsFactEntry& entry : derivedDelegationNumericsFacts()) {
    for (const VendorEdgeFact& fact : entry.vendorEdges) {
      const std::string defect = vendorEdgeFactDefect(fact);
      if (!defect.empty())
        addIssue(issues, entry.row, "VENDOR_EDGE_MALFORMED",
                 entry.device + " " + vendorEdgeKindName(fact.kind) + ": " + defect);
    }
  }
  // A lane fusion rule's facts (LaneFusionEdges.h) are held to the same rule, and a rule without its row predicate
  // could never be printed for a row.
  for (const LaneFusionEdges& rule : registeredLaneFusionEdges()) {
    const std::string ruleName = rule.engine + "/" + rule.rule;
    if (rule.reachesRow == nullptr)
      addIssue(issues, ruleName, "VENDOR_EDGE_MALFORMED", ruleName + ": a fusion rule without a row predicate");
    for (const VendorEdgeFact& fact : rule.facts) {
      const std::string defect = vendorEdgeFactDefect(fact);
      if (!defect.empty())
        addIssue(issues, ruleName, "VENDOR_EDGE_MALFORMED",
                 rule.engine + " " + vendorEdgeKindName(fact.kind) + ": " + defect);
    }
  }
  return issues;
}

// A double as Java's Double.parseDouble reads it: the infinities spelled out, every finite value round-trip exact.
std::string javaReadableDouble(double value) {
  if (std::isinf(value)) return value < 0.0 ? "-Infinity" : "Infinity";
  std::ostringstream text;
  text << std::setprecision(17) << value;
  return text.str();
}

// A band endpoint or figure as the line prints it: the call parameter's name (VendorEdgeParam) when the fact names
// one, else the value.
std::string vendorEdgeValueToken(VendorEdgeParam param, double value) {
  return param == VendorEdgeParam::VALUE ? javaReadableDouble(value) : std::string(vendorEdgeParamName(param));
}

// One COVERAGE_DELEGATION_EDGE line (VendorEdgeFacts.h; platform-tests' VendorEdgeContract reads it): a DELEGATE
// mapping's fact and a lane fusion rule's fact print the same way. A band endpoint or the figure that names a call
// parameter prints the parameter's name in its field.
void appendVendorEdgeLine(std::ostringstream& out, const std::string& device, const std::string& row,
                          const VendorEdgeFact& fact) {
  out << "COVERAGE_DELEGATION_EDGE " << device << " " << row << " " << vendorEdgeKindName(fact.kind) << " "
      << vendorEdgeValueToken(fact.bandLoParam, fact.bandLo) << " "
      << vendorEdgeValueToken(fact.bandHiParam, fact.bandHi) << " " << (fact.loInclusive ? 1 : 0) << " "
      << (fact.hiInclusive ? 1 : 0) << " " << (fact.gradient ? 1 : 0) << " " << vendorEdgeOperandName(fact.operand)
      << " " << (fact.storage == DataType::ANY ? std::string("ANY") : DataTypeUtils::asString(fact.storage)) << " "
      << vendorEdgeValueToken(fact.figureParam, fact.figure) << " " << fact.source << "\n";
}

// ADR-0166 "Input roles": KernelSpecRegistry::add refuses a canonical row whose operand positions disagree with the
// op's own role declaration, and positionProgramOf refuses a layout position program that reads a DATA input as an
// index control. The catalog registers only agreeing rows and samples no runtime position control, so registration
// alone reaches neither refusal. Each rule is witnessed here on a drifted copy of a real row or dispatch:
//  - the index operand is INDEX: gather with its index operand moved onto its data input 0;
//  - the data operands are DATA: gather with its data operand moved onto its index input 1;
//  - the shape operand is DATA or SHAPE: gather_bp, whose own shape operand (input 0) resolves SHAPE, with its shape
//    operand moved onto its index input 1;
//  - a runtime position control is non-DATA: a reverse sample with its axes as input 1, whose program reads them as
//    a control, then the same dispatch re-pointed at add, whose input 1 is DATA.
// The mirror refuses a drifted row before the registry's indexes are read or written, and it asks only the questions
// the row's own registration already put on the catalog tape (the tape keeps one record per question), so neither the
// registry nor the tape digest changes. A drifted copy that is admitted, or refused for another reason, leaves its
// rule unwitnessed, which is an issue.
void crossCheckInputRoleMirror(std::vector<KernelSpecCatalogIssue>& issues) {
  static const char* const kMirrorRefusal = "but the op declares it";
  KernelSpecRegistry& registry = KernelSpecRegistry::getInstance();
  auto witnessMirror = [&](const char* rowName, const char* rule, auto drift) {
    const KernelSpec* row = registry.find(std::string(rowName));
    if (row == nullptr) {
      DSP_DIAG(VERIFY, "INPUT_ROLE_MIRROR_UNWITNESSED rule=%s: the %s row is not compiled into this build", rule,
               rowName);
      return;
    }
    KernelSpec drifted = *row;
    drift(drifted.indexMovement);
    std::string error;
    if (registry.add(drifted, &error)) {
      addIssue(issues, row->name, "INPUT_ROLE_MIRROR_UNWITNESSED",
               std::string(rule) + ": a drifted copy of the row was registered");
      return;
    }
    if (error.find(kMirrorRefusal) == std::string::npos)
      addIssue(issues, row->name, "INPUT_ROLE_MIRROR_UNWITNESSED",
               std::string(rule) + ": the drifted copy was refused for another reason: " + error);
  };
  witnessMirror("gather", "index operand INDEX", [](IndexMovement& m) {
    m.indexOperand = m.dataOperand;
    m.dataOperand = -1;
  });
  witnessMirror("gather", "data operand DATA", [](IndexMovement& m) { m.dataOperand = m.indexOperand; });
  if (const KernelSpec* gatherBp = registry.find(std::string("gather_bp"))) {
    const ops::InputRole shapeRole =
        opInputRole(gatherBp->descriptorHash, gatherBp->indexMovement.shapeOperand, gatherBp->numInputs, 0, {});
    if (shapeRole != ops::InputRole::SHAPE)
      addIssue(issues, gatherBp->name, "INPUT_ROLE_MIRROR_UNWITNESSED",
               std::string("shape operand DATA or SHAPE: the row's shape operand (input ") +
                   std::to_string(gatherBp->indexMovement.shapeOperand) + ") resolves " +
                   ops::inputRoleName(shapeRole) + ", not SHAPE, so the SHAPE arm is not witnessed");
  }
  witnessMirror("gather_bp", "shape operand DATA or SHAPE",
                [](IndexMovement& m) { m.shapeOperand = m.indexOperand; });

  const KernelSpec* reverse = registry.find(std::string("reverse"));
  const OpDefinitionFacts dataControlOp = opDefinitionFacts("add");
  const std::vector<DeviceProfile> cpuProfiles = coverageDeviceProfiles("cpu");
  if (reverse == nullptr || !dataControlOp.found || cpuProfiles.empty()) {
    DSP_DIAG(VERIFY, "INPUT_ROLE_CONTROL_UNWITNESSED: reverse%s, add%s, cpu profile%s",
             reverse == nullptr ? " missing" : " present", dataControlOp.found ? " present" : " missing",
             cpuProfiles.empty() ? " missing" : " present");
    return;
  }
  const DeviceProfile& device = cpuProfiles.front();
  // reverse's tensor-axes call: x [2, 3] and axes [1] = {1}, no IArg axes.
  KernelSpec probe = *reverse;
  probe.numInputs = 2;
  probe.iArgDefaults.clear();
  probe.sampleInputShapes = {{2, 3}, {1}};
  LiteralIntInputSpec axes;
  axes.operandIndex = 1;
  axes.values = {1};
  axes.dtype = DataType::INT32;
  probe.literalIntInputs = {axes};
  SlotDescriptor sample = describeRowSample(probe, DataType::FLOAT32, device);
  sample.device = device;
  if (!sample.rejection.empty()) {
    addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_UNWITNESSED",
             "the tensor-axes sample was refused: " + sample.rejection);
    return;
  }
  const RowDispatch dispatch = dispatchSlot(sample);
  if (dispatch.kind != RowProgramKind::LAYOUT) {
    addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_UNWITNESSED",
             "the tensor-axes sample selected no layout program: " + dispatch.nativeReason);
    return;
  }
  PositionProgram declared;
  try {
    declared = positionProgramOf(dispatch, 0);
  } catch (const std::exception& e) {
    addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_DRIFT",
             std::string("the position program refused the op's own declared control: ") + e.what());
    return;
  }
  if (declared.controls.empty()) {
    addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_UNWITNESSED",
             "the tensor-axes position program reads no runtime control" +
                 (declared.reason.empty() ? std::string() : ": " + declared.reason));
    return;
  }
  RowDispatch drifted = dispatch;
  drifted.slot.opHash = dataControlOp.hash;
  try {
    (void)positionProgramOf(drifted, 0);
    addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_UNWITNESSED",
             "the position program read input 1 of add, a DATA input, as an index control without refusing it");
  } catch (const std::exception& e) {
    if (std::string(e.what()).find("but the op declares it DATA") == std::string::npos)
      addIssue(issues, reverse->name, "INPUT_ROLE_CONTROL_UNWITNESSED",
               std::string("the re-pointed position program was refused for another reason: ") + e.what());
  }
}

}  // namespace

namespace {
std::mutex& laneFusionEdgesMutex() {
  static std::mutex mutex;
  return mutex;
}
std::vector<LaneFusionEdges>& laneFusionEdgesRegistry() {
  static std::vector<LaneFusionEdges> registry;
  return registry;
}
}  // namespace

bool registerLaneFusionEdges(const LaneFusionEdges& entry) {
  std::lock_guard<std::mutex> lock(laneFusionEdgesMutex());
  for (LaneFusionEdges& existing : laneFusionEdgesRegistry()) {
    if (existing.engine == entry.engine && existing.rule == entry.rule) {
      existing = entry;
      return true;
    }
  }
  laneFusionEdgesRegistry().push_back(entry);
  return true;
}

std::vector<LaneFusionEdges> registeredLaneFusionEdges() {
  std::lock_guard<std::mutex> lock(laneFusionEdgesMutex());
  return laneFusionEdgesRegistry();
}

std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalog() {
  std::vector<KernelSpecCatalogIssue> issues = crossCheckKernelSpecCatalogRegistration();
  const std::vector<KernelSpecCatalogIssue> sweep = crossCheckKernelSpecCatalogEmissionSweep();
  issues.insert(issues.end(), sweep.begin(), sweep.end());
  return issues;
}

std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalogRegistration() {
  std::vector<KernelSpecCatalogIssue> issues;
  const auto& registry = KernelSpecRegistry::getInstance();

  // ADR-0184 decision 5: every registrant of this artifact declares its contraction residual at every dtype
  // (ContractionUlpBounds.h contractionResidualUlp), MEASURED or UNMEASURED. A registrant with no row, or a malformed
  // table, is a registration defect.
  for (const std::string& registrant : contractionRegistrants()) {
    for (const DataType type : contractionOutputTypes()) {
      try {
        (void)contractionResidualUlp(registrant, type);
      } catch (const std::exception& e) {
        addIssue(issues, registrant, "CONTRACTION_RESIDUAL_UNREGISTERED", e.what());
      }
    }
  }

  for (const KernelSpec* spec : registry.all()) {
    const auto error = spec->validate();
    if (!error.empty()) addIssue(issues, spec->name, contractKind(spec->identity), error);
    if (spec->identity != KernelIdentityKind::CANONICAL) continue;

    // A canonical row places a registered op in the table, so the op-local
    // descriptor it resolved at registration must still be the op it names and
    // must state the row's category itself (ADR-0141 §1).
    // ADR-0203 section 8: a canonical row's admission is its descriptor's, so a row registered without one admits
    // nothing.
    if (spec->descriptorHash == 0) {
      addIssue(issues, spec->name, "CANONICAL_NO_NATIVE_DESCRIPTOR", "CANONICAL row has no native descriptor");
      continue;
    }
    auto* op = ops::OpRegistrator::getInstance().getOperation(spec->name.c_str());
    if (op == nullptr || op->getOpDescriptor() == nullptr) {
      addIssue(issues, spec->name, "CANONICAL_OP_MISSING", "no registered operation carries this row's name");
      continue;
    }
    auto* descriptor = op->getOpDescriptor();
    if (descriptor->getHash() != spec->descriptorHash || registry.find(spec->descriptorHash) != spec)
      addIssue(issues, spec->name, "DESCRIPTOR_HASH_DRIFT",
               "the row's descriptor hash no longer resolves the op it names");
    const uint64_t descriptorTraits = descriptor->getTraits64();
    const uint64_t categoryBit = kernelCategoryTrait(spec->category);
    if (categoryBit != 0 && (descriptorTraits & categoryBit) == 0)
      addIssue(issues, spec->name, "CATEGORY_TRAIT_MISSING",
               std::string("row category ") + kernelCategoryName(spec->category) +
                   " is not stated by the op-local descriptor's traits");
    if ((descriptorTraits & spec->traits) != spec->traits)
      addIssue(issues, spec->name, "TRAIT_DRIFT", "row traits are not an op-local descriptor subset");
    // ADR-0203 section 8: admission is the descriptor's (effectiveKernelSpecDtypes is nativeDtypeMask for every
    // CANONICAL row), so nothing here compares the row's mask with native. What remains to check is that native
    // admits something, and that no signature claims FP8 storage the op itself does not name: FP8 reaches such an op
    // only through its legalization (Fp8LegalizedCall's carried derivation), never through a signature.
    if (nativeDtypeMask(*spec) == 0)
      addIssue(issues, spec->name, "NATIVE_REFUSES_EVERY_SAMPLE",
               "native refuses every sample call, so the row admits no dtype");
    if (!descriptor->namesFp8Type()) {
      for (size_t s = 0; s < spec->signatures.size(); ++s) {
        const KernelTypeSignature& sig = spec->signatures[s];
        uint32_t named = sig.output;
        for (const uint32_t input : sig.inputs) named |= input;
        named &= static_cast<uint32_t>(KDT_FP8_TYPES);
        if (named != 0)
          addIssue(issues, spec->name, "FP8_SIGNATURE_WITHOUT_NATIVE_FP8",
                   "signature " + std::to_string(s) + " names " + kernelDTypeMaskName(named) +
                       ", but the op's DECLARE_TYPES names no FP8 type");
      }
    }
    // A scalar is required exactly when validateArguments rejects a call
    // without its tArg: a positive count requires that many, -1 requires one.
    const int tArgCount = descriptor->getNumberOfTArgs();
    for (const auto& scalar : spec->scalars) {
      if (!scalarReadsTArg(scalar)) continue;
      const bool nativeRequires = tArgCount > 0 ? scalar.tArgIndex < tArgCount : tArgCount == -1 && scalar.tArgIndex == 0;
      if (scalar.required != nativeRequires)
        addIssue(issues, spec->name, "SCALAR_REQUIREDNESS_DRIFT",
                 "scalar " + scalar.name + " (tArg " + std::to_string(scalar.tArgIndex) + ") is " +
                     (scalar.required ? "required" : "optional") + ", but the op declares " +
                     std::to_string(tArgCount) + " tArg(s)");
    }
  }
  crossCheckFusedBindings(issues);
  crossCheckPrimitivePolicies(issues);
  crossCheckTypedPlan(issues);
  // The token-sampler contract's per-shape admission next to the typed-plan probes (speculative_verify ids).
  crossCheckSpeculativeVerifyIdsShapes(issues);
  // deformable_conv2d's position form at the |I| = 2^41 boundary, on contracts alone.
  crossCheckDeformablePositionForm(issues);
  // grid_sample's tap-index domain (float vs INT64) at its extent boundaries, on contracts alone.
  crossCheckGridSampleIndexDomain(issues);
  crossCheckConvertScopeBoundaries(issues);
  crossCheckGridFinish(issues);
  crossCheckFusedScalarStorage(issues);
  crossCheckRepeatCoordinates(issues);
  // ADR-0166 "Input roles": the registration mirror's and the position program's refusals, each witnessed on a
  // drifted copy of a real row or dispatch (see the function).
  crossCheckInputRoleMirror(issues);
  // ADR-0156 composite-row-program, v3: the RowGraph DATA invariants plus the
  // generic materializer's own structural invariants, checked once per
  // RowGraph row (see crossCheckRowGraphData/crossCheckRowGraphs' own doc
  // comments above).
  crossCheckRowGraphData(issues);
  crossCheckRowGraphs(issues);
  crossCheckAlternativeSamples(issues);
  // ADR-0141/ADR-0159: a registered row whose dispatch program
  // unconditionally needs a native fold order (NORM, a folding REDUCE, or a
  // MATMUL row with a real pass) but declares no .reduceBlock(...) is
  // unemittable on every device lane for every dtype -- see
  // crossCheckReduceBlockRows' own doc comment for why nothing else in this
  // function already caught that.
  crossCheckReduceBlockRows(issues);
  // ADR-0169: an exempt op must not also have a row.
  crossCheckCoverageExemptions(issues);
  // ADR-0184: the device-type legalization policy and its reference arithmetic agree (DeviceTypeLegalization.h).
  crossCheckDeviceTypeLegalization(issues);
  // ADR-0196: the pinned log tables the one log2 / log10 reads hold on this host (KernelMathConstants.h).
  crossCheckLogarithmTables(issues);
  // ADR-0200 Decision 7 / WU-0.2: RowTyping report-mode validation. Logs every UNKNOWN or narrowing row via
  // DSP_DIAG(COMPILE, ...) without adding blocking catalog issues yet; flips to fail-closed once count == 0.
  {
    const RowTypingReport typingReport = runCatalogRowTypingReport();
    if (typingReport.unknownCount > 0 || typingReport.narrowingCount > 0) {
      DSP_DIAG(COMPILE,
               "ROW_TYPING_CATALOG_REPORT rows=%zu signatures=%zu dispatches=%zu unknown=%zu narrowing=%zu",
               typingReport.rowsChecked, typingReport.signaturesChecked, typingReport.dispatchesChecked,
               typingReport.unknownCount, typingReport.narrowingCount);
    }
  }
  // ADR-0159 item E: a delegation row its own vendor device can never resolve, or a broken shared value-read gate,
  // is a catalog defect -- never a silent fall-back to native (DerivedDelegationHelper.h).
  for (const DelegationRegistrationDefect& defect : delegationRegistrationDefects())
    addIssue(issues, defect.subject, defect.kind.c_str(), defect.detail);

  // RowDispatch.h section 6b: checkable-only lanes (ACL/NNAPI's SDK-free
  // metadata projections, graph/cpu/AclLaneMetadata.h / NnapiLaneMetadata.h)
  // are never planner-visible -- they never appear in registeredLaneTables()
  // -- but their table SHAPE must still be exhaustive on every host, SDK
  // present or not. ensureCheckableLaneMetadataRegistered() first, so this
  // runs whether or not AclLaneMetadata.cpp's/NnapiLaneMetadata.cpp's own
  // file-scope static initializer already fired (or was even linked in).
  // Skip any engine already present in registeredLaneTables(): a host where
  // the real SDK IS present registers both, and the real, SDK-backed
  // registration already gates that engine at its own registerLaneTables()
  // call, so re-sealing the checkable projection on that host would be
  // redundant, not additional safety. For every remaining checkable-only
  // engine, force its lazy table accessor once -- the one call
  // (entry.traits(entry.accessor)) that actually builds and seal()s the
  // table -- inside a try/catch, so a sealing regression in the table's
  // SHAPE (an ExprOp/TensorOp left unassigned or unimplemented, or a
  // seal-time rejection of a hand-declared composite outcome) becomes one
  // "CHECKABLE_LANE_SEAL_FAILED" issue in THIS function's (gating) issue
  // count, never an uncaught exception reaching the caller and never merely
  // a coverage gap a batch can run past. This is the only place this
  // process ever exercises a checkable-only table's seal().
  ensureCheckableLaneMetadataRegistered();
  std::set<std::string> registeredEnginesForCheckableSeal;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) registeredEnginesForCheckableSeal.insert(lane.engine);
  // Every lane declares its native FMA/contraction policy
  // (LaneTableTraits::fmaPolicy, FmaSumContraction.h's NativeFmaPolicy) as
  // part of its registration. An undeclared policy is a registration defect
  // gated here, once per lane, instead of an ADD/SUB admission declining per
  // op at runtime ("lane has not declared its native arithmetic/contraction
  // policy") or a lane that never consults the policy silently claiming
  // bit-exact sums.
  const auto requireFmaPolicy = [&issues](const RegisteredLaneTables& lane, const LaneTableTraits& traits) {
    if (traits.fmaPolicy != NativeFmaPolicy::UNSPECIFIED) return;
    addIssue(issues, "(catalog)", "LANE_FMA_POLICY_UNDECLARED",
             "lane '" + lane.engine +
                 "' registers no NativeFmaPolicy (LaneTableTraits::withFmaPolicy): SEPARATE, CONTRACT_ONE_PRODUCT "
                 "or VENDOR_DECIDES, derived from its target's real contraction semantics");
  };
  // Every lane's declared index-region types (LaneTableTraits::indexRegionTypes: what coverage reads for the
  // position region of an expanded OFFSET / BELOW) equal what the lane's own bindTypes binds
  // (RowDispatchTemplates.h erasedIndexRegionMismatch), on the engine's first coverage device. A mismatch is a
  // coverage defect: a declaration that over-claims reports cells covered that admission declines, one that
  // under-claims hides cells admission takes.
  const auto requireIndexRegionDeclaration = [&issues](const RegisteredLaneTables& lane) {
    if (lane.indexRegionMismatch == nullptr) return;
    const std::vector<DeviceProfile> profiles = coverageDeviceProfiles(lane.engine);
    const std::string why = lane.indexRegionMismatch(lane, profiles.empty() ? DeviceProfile{} : profiles.front());
    if (!why.empty())
      addIssue(issues, "(catalog)", "LANE_INDEX_REGION_DECLARATION", "lane '" + lane.engine + "' " + why);
  };
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    try {
      requireFmaPolicy(lane, lane.traits(lane.accessor));
      requireIndexRegionDeclaration(lane);
    } catch (const std::exception& e) {
      addIssue(issues, "(catalog)", "LANE_TRAITS_UNREADABLE",
               "lane '" + lane.engine + "' failed to build its tables while reading its traits: " + e.what());
    }
  }
  for (const RegisteredLaneTables& lane : checkableLaneTables()) {
    if (registeredEnginesForCheckableSeal.count(lane.engine) != 0) continue;
    try {
      requireFmaPolicy(lane, lane.traits(lane.accessor));
      requireIndexRegionDeclaration(lane);
    } catch (const std::exception& e) {
      addIssue(issues, "(catalog)", "CHECKABLE_LANE_SEAL_FAILED",
               "checkable-only lane '" + lane.engine + "' failed to build/seal its metadata table: " + e.what());
    }
  }
  checkRegisteredTraitsReachAdmission(issues);
#if HAVE_ONEDNN
  // ADR-0159: the oneDNN Graph lane must build its ProgramApiMapping
  // rows by either resolving them from the eager oneDNN backend's own table
  // (kernelspec::delegationBackendMappings) or explicitly marking the row
  // kGraphPartitionRowDivergesBit -- never a silent third option (a private
  // row that matches neither). oneDnnGraphPartitionRowDivergenceIssues() (in
  // graph/cpu/OneDnnGraphKernelExprLane.cpp, declared in the matching .h)
  // walks the lane's actual registered mapping list and names any row that
  // slipped through without doing either.
  for (const std::string& detail : graph::oneDnnGraphPartitionRowDivergenceIssues())
    addIssue(issues, "(catalog)", "GRAPH_PARTITION_ROW_NOT_SHARED", detail);
  // Companion check: the lane's own TensorLaneTable CONTRACT declaration and
  // its ProgramApiMapping CONTRACT/1 rows must agree on which storages the
  // ISA gate admits (oneDnnContractCoverageConsistencyIssues(), same file).
  for (const std::string& detail : graph::oneDnnContractCoverageConsistencyIssues())
    addIssue(issues, "(catalog)", "CONTRACT_COVERAGE_MISMATCH", detail);
#endif
  return issues;
}

std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalogEmissionSweep() {
  std::vector<KernelSpecCatalogIssue> issues;
  // ADR-0141 gate visibility (EmissionProbe.h / KernelLaneCoverage.h's
  // crossCheckEmissionDefects): every (lane, row, dtype) cell the row sweep
  // tags "EMISSION_DEFECT:<row>" is an admission/emission disagreement -- a
  // lane bug the probe caught by actually running real emission into a
  // disposable context -- not an ordinary coverage gap, so it folds into
  // THIS function's issue count instead of staying invisible inside the
  // coverage report's own DECLINE bucket. Deliberately NOT gated behind a
  // flag: this is a correctness defect, exactly like every other issue this
  // function already reports.
  const std::vector<KernelSpecCatalogIssue> emissionDefects = crossCheckEmissionDefects();
  issues.insert(issues.end(), emissionDefects.begin(), emissionDefects.end());
  // The central compute-type rule (RowDispatchSelect.cpp's bindTypes): every
  // cell where a HALF/BFLOAT16 arithmetic binding still reached a lane, from the
  // same cached row sweep.
  const std::vector<KernelSpecCatalogIssue> computeTypeDefects = crossCheckCentralComputeTypes();
  issues.insert(issues.end(), computeTypeDefects.begin(), computeTypeDefects.end());
  // ADR-0141 gate visibility, same precedent as crossCheckEmissionDefects()
  // immediately above: a lane that declares no probeEmission (excluding the
  // two structurally permanent exemptions crossCheckProbeCoverage() itself
  // documents) is a closeable coverage gap, not a tolerated steady state, so
  // it folds into this function's own blocking issue count instead of only
  // ever surfacing through the separate, non-blocking
  // kernelSpecProbeCoverageIssueCount() accessor.
  const std::vector<KernelSpecCatalogIssue> probeCoverageGaps = crossCheckProbeCoverage();
  issues.insert(issues.end(), probeCoverageGaps.begin(), probeCoverageGaps.end());
  // The same kind of registration-time gap: a DEVICE-memory lane that cannot claim the kernel status record.
  const std::vector<KernelSpecCatalogIssue> kernelStatusGaps = crossCheckKernelStatusCoverage();
  issues.insert(issues.end(), kernelStatusGaps.begin(), kernelStatusGaps.end());
  // A declared vendor edge that is not a well-formed fact (VendorEdgeFacts.h's vendorEdgeFactDefect).
  const std::vector<KernelSpecCatalogIssue> vendorEdgeDefects = crossCheckVendorEdgeFacts();
  issues.insert(issues.end(), vendorEdgeDefects.begin(), vendorEdgeDefects.end());
  // ADR-0141 / this round's hardening: every PROBE_MISSING/
  // PROBE_INVALID row-sweep cell is a catalog-completeness defect (a row's
  // declared dtype has no DataType binding, no coverage device profile is
  // registered for a lane, or the row's own central dispatch sample cannot
  // be built) -- never a lane-specific coverage gap, so it is reported
  // regardless of whether the lane in question happens to implement
  // probeEmission. Reuses crossCheckEmissionDefects()'s own row-sweep cell
  // cache (KernelLaneCoverage.cpp's cachedEngineLaneCoverage /
  // syncCoverageCellCache); this call is a cache hit, not a second sweep,
  // whichever of the two runs first in a given process.
  const std::vector<KernelSpecCatalogIssue> probeMissingCells = crossCheckProbeMissingCells();
  issues.insert(issues.end(), probeMissingCells.begin(), probeMissingCells.end());
  return issues;
}

// ADR-0141 (EmissionProbe.h): a static, registration-order-independent
// walk of registeredLaneTables() (RowDispatch.h). Folded into
// crossCheckKernelSpecCatalog()'s own issue count below, the same way
// crossCheckEmissionDefects() already is. Every registered lane implements
// probeEmission, including ACL (graph/cpu/AclKernelExprLane.cpp's
// AclExprLane::probeEmission): its real emission issues the vendor
// arm_compute:: call directly, but appendFunction (AclKernelExprLane.cpp)
// only ever calls arm_compute::IFunction::configure into the context's sink,
// never run() -- the exact same "build a disposable library object, never
// execute it" shape OpenVINO's ov::Model and oneDNN Graph's dg::graph probes
// already use -- so a throwaway AclKernelExprContext.sink is a real
// disposable IR context, not a structural exception. This issue list is
// therefore expected to stay empty on every backend.
// checkableLaneTables() (RowDispatch.h section 6b, ACL/NNAPI's SDK-free
// metadata projections) is deliberately NOT walked here: on a build with the
// SDK the real ACL/NNAPI lane is registered in registeredLaneTables() and its
// probe is checked by this walk, and each checkable twin's probeEmission
// (declared only under its own `#if HAVE_*`) delegates to that same real
// probe, so walking the checkable registry would only repeat it. On a build
// without the SDK neither twin has the member, and the real lane is neither
// built nor registered.
//
// ADR-0202 CWU-4.1: a lane whose registered traits mark its emission probe retired
// (LaneTableTraits::emissionProbeRetired, set in the unit that deletes its probeEmission once its EMISSION_DEFECT
// count reached 0) has compositional admission, and its emission fails loudly. Omitting probeEmission is then
// its contract, not a gap. A lane that is marked retired and still implements probeEmission contradicts that
// contract, and is reported as PROBE_RETIREMENT_CONFLICT. The traits are read through the registered accessor,
// so a lane that re-registers another's tables under its own traits (Hexagon over CPU-MLIR) answers with its own.
std::vector<KernelSpecCatalogIssue> crossCheckProbeCoverage() {
  std::vector<KernelSpecCatalogIssue> issues;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    const bool retired = lane.traits != nullptr && lane.traits(lane.accessor).emissionProbeRetired;
    if (retired && lane.hasProbeEmission) {
      addIssue(issues, "(catalog)", "PROBE_RETIREMENT_CONFLICT",
               "lane '" + lane.engine +
                   "' marks its emission probe retired (LaneTableTraits::emissionProbeRetired) but still implements "
                   "probeEmission; retiring the probe deletes it in the same unit (ADR-0202 CWU-4.2)");
      continue;
    }
    if (lane.hasProbeEmission || retired) continue;
    addIssue(issues, "(catalog)", "PROBE_COVERAGE_GAP",
             "lane '" + lane.engine +
                 "' declares no probeEmission and is not marked retired (LaneTableTraits::emissionProbeRetired); "
                 "ADR-0141 admission cannot dry-run this lane's real emission, so a predicate-legal/emission-illegal "
                 "row on it stays admitted until the lane's own real build or test run hits it");
  }
  return issues;
}

// The kernel status record (execution/KernelStatusRecord.h): every registered
// lane of a DEVICE-memory engine claims it (LaneKernelStatus), and every
// engine has a memory domain (LaneKind.h engineMemoryDomain). A gap is a
// blocking catalog issue, never a runtime decline: a DEVICE lane that cannot
// claim the record must not register.
std::vector<KernelSpecCatalogIssue> crossCheckKernelStatusCoverage() {
  std::vector<KernelSpecCatalogIssue> issues;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    const std::string gap = laneKernelStatusAuditFailure(lane.engine, lane.recordsKernelStatus);
    if (!gap.empty()) addIssue(issues, "(catalog)", "KERNEL_STATUS_GAP", gap);
  }
  return issues;
}

bool foldFamilyOfRow(const KernelSpec& spec, FoldFamily* family) {
  const auto found = [family](FoldFamily value) {
    if (family != nullptr) *family = value;
    return true;
  };
  const auto nodeAt = [](const ExprGraph& graph, int32_t at) -> const ExprNode* {
    return at >= 0 && static_cast<size_t>(at) < graph.nodes().size() ? &graph.nodes()[static_cast<size_t>(at)]
                                                                       : nullptr;
  };
  const auto isInputNode = [&nodeAt](const ExprGraph& graph, int32_t at, int32_t ordinal) {
    const ExprNode* node = nodeAt(graph, at);
    return node != nullptr && node->op == ExprOp::INPUT && node->index == ordinal;
  };
  // `combine`'s root is `acc <op> term`, the accumulator (INPUT(0)) on either side: the term's node, else -1.
  const auto accumulatedTerm = [&nodeAt, &isInputNode](const ExprGraph& graph, ExprOp op) -> int32_t {
    const ExprNode* root = nodeAt(graph, graph.rootIndex());
    if (root == nullptr || root->op != op) return -1;
    if (isInputNode(graph, root->a, 0)) return root->b;
    if (isInputNode(graph, root->b, 0)) return root->a;
    return -1;
  };
  if (spec.denseRecurrenceExpansion != DenseRecurrenceExpansion::NONE) return found(FoldFamily::RECURRENCE);
  switch (spec.normExpansion) {
    case NormExpansion::SOFTMAX:
      return found(FoldFamily::SOFTMAX);
    case NormExpansion::LOG_SOFTMAX:
      return found(FoldFamily::LOG_SOFTMAX);
    case NormExpansion::LAYER_NORM:
    case NormExpansion::FUSED_LAYER_NORM:
      return found(FoldFamily::LAYER_NORM);
    case NormExpansion::RMS_NORM:
    case NormExpansion::SKIP_RMS_NORM:
      return found(FoldFamily::RMS_NORM);
    case NormExpansion::LRN:
    case NormExpansion::LRN_BP:
      return found(FoldFamily::LRN);
    case NormExpansion::L2_NORMALIZE:
      return found(FoldFamily::L2_NORMALIZE);
    case NormExpansion::FUSED_LAYER_NORM_BP:
      // The fused backward's input gradient, every intermediate in AccT (LayerNormTemplates.h's unstored forms).
      return found(FoldFamily::LAYER_NORM_BP);
    case NormExpansion::LAYER_NORM_BP:
      // layer_norm_bp composes stored NDArray steps, each rounding its result to the storage type, over a Welford
      // variance: its own family.
      return found(FoldFamily::LAYER_NORM_BP_STORED);
    default:
      break;
  }
  if (spec.normAuthored.build != nullptr) {
    if (spec.normAuthored.build == &softmaxBpProgram) return found(FoldFamily::SOFTMAX_BP);
    // Forward batchnorm: the moments are supplied (no fold) and no trailing gradient operand is wired.
    if (spec.normAuthored.suppliedMoments && spec.normAuthored.suppliedMomentsExtraParams == 0)
      return found(FoldFamily::BATCH_NORM);
    return false;
  }
  // The averaging pool and its gradient: the gradient sums each element's shares of the windows that cover it,
  // at most a window's tap count of them, divided as the forward divides.
  if (spec.convolutionExpansion == ConvolutionExpansion::AVG_POOL ||
      spec.convolutionExpansion == ConvolutionExpansion::AVG_POOL_BP)
    return found(FoldFamily::AVG_POOL);
  if (spec.reduceArgs.expansion == ReduceExpansion::LOG_SUM_EXP) return found(FoldFamily::LOGSUMEXP);
  const ReductionTripleSpec& triple = spec.reduction;
  if (spec.category != KernelCategory::REDUCTION || !triple.present || triple.dataStreams != 1 ||
      !triple.extras.empty() || spec.reduceArgs.expansion != ReduceExpansion::NONE || !spec.reduceOutputRows.empty())
    return false;
  const ExprNode* finalizeRoot = nodeAt(triple.finalize, triple.finalize.rootIndex());
  if (finalizeRoot == nullptr) return false;
  const bool passthrough = finalizeRoot->op == ExprOp::INPUT && finalizeRoot->index == 0;
  const bool dividesByCount = finalizeRoot->op == ExprOp::DIV && isInputNode(triple.finalize, finalizeRoot->a, 0) &&
                              isInputNode(triple.finalize, finalizeRoot->b, 1);
  const bool takesRoot = finalizeRoot->op == ExprOp::SQRT && isInputNode(triple.finalize, finalizeRoot->a, 0);
  const int32_t added = accumulatedTerm(triple.combine, ExprOp::ADD);
  if (added >= 0) {
    if (isInputNode(triple.combine, added, 1)) {
      if (passthrough) return found(FoldFamily::SUM);
      if (dividesByCount) return found(FoldFamily::MEAN);
      return false;
    }
    const ExprNode* term = nodeAt(triple.combine, added);
    if (term == nullptr) return false;
    if (term->op == ExprOp::ABS && isInputNode(triple.combine, term->a, 1) && passthrough)
      return found(FoldFamily::NORM1);
    // x * x of the folded element.
    const auto isSquare = [&](const ExprNode* node) {
      return node != nullptr && node->op == ExprOp::MUL && isInputNode(triple.combine, node->a, 1) &&
             isInputNode(triple.combine, node->b, 1);
    };
    if (isSquare(term) && takesRoot) return found(FoldFamily::NORM2);
    if (isSquare(term) && passthrough) return found(FoldFamily::SUM_SQUARES);
    if (term->op == ExprOp::STORAGE_ROUND && isSquare(nodeAt(triple.combine, term->a)) && dividesByCount)
      return found(FoldFamily::MEAN_SQUARES);
    return false;
  }
  const int32_t multiplied = accumulatedTerm(triple.combine, ExprOp::MUL);
  if (multiplied >= 0 && isInputNode(triple.combine, multiplied, 1) && passthrough) return found(FoldFamily::PROD);
  return false;
}

std::string formatKernelSpecProbeCoverageReport(const std::vector<KernelSpecCatalogIssue>& issues) {
  std::ostringstream out;
  out << "KernelSpec probe coverage: " << issues.size() << " lane(s) with no probeEmission\n";
  for (const auto& issue : issues) out << "  [" << issue.kind << "] " << issue.detail << "\n";
  // checkableLaneTables()'s SDK-free metadata projections (ACL/NNAPI) are
  // deliberately absent from `issues` (crossCheckProbeCoverage()'s own doc
  // comment) and are not restated here either: they are never a real,
  // selectable lane on this host, so there is nothing for this report to
  // track for them.
  return out.str();
}

namespace {
// Ops this round's shared KernelExprMath.cpp compositions made newly
// composable on every ExprGraph lane (CEIL/RINT/LOG1P/COS/TAN directly, the
// rest only because those five stopped being a hard SUPPLY wall).
constexpr ExprOp kCheckableComposedOps[] = {
    ExprOp::CEIL,  ExprOp::RINT,  ExprOp::LOG1P,      ExprOp::COS,   ExprOp::TAN,
    ExprOp::TRUNC, ExprOp::SINH,  ExprOp::COSH,       ExprOp::ASINH, ExprOp::ACOSH,
    ExprOp::ATANH, ExprOp::ROUND, ExprOp::EXP_SCALED, ExprOp::ERF,   ExprOp::ERFC,
};

template <typename Table>
void appendComposedLines(std::ostringstream& out, const char* engine, const Table& table) {
  for (const ExprOp op : kCheckableComposedOps)
    out << "CHECKABLE_LANE_EXPR " << engine << ' ' << exprOpName(op) << ' '
        << (table.composed(op) ? "COMPOSE" : "NOT_COMPOSE") << '\n';
}

template <typename Lane, typename Admit>
void appendAdmitLine(std::ostringstream& out, const char* engine, const Lane& lane, ExprOp op, Admit admit) {
  const RouteVerdict reason = admit(lane, ExprNode{op});
  out << "CHECKABLE_LANE_ADMIT " << engine << ' ' << exprOpName(op) << ' ' << (reason.empty() ? "ADMIT" : "DECLINE")
      << ' ' << (reason.empty() ? std::string("-") : reason.text()) << '\n';
}
}  // namespace

std::string formatCheckableLaneExprOutcomeReport() {
  ensureCheckableLaneMetadataRegistered();
  std::ostringstream out;

  const graph::AclMetadataLane aclLane;
  appendComposedLines(out, "acl", graph::aclMetadataExprTable());
  for (const ExprOp op : {ExprOp::EXP, ExprOp::LOG, ExprOp::SIN, ExprOp::POW, ExprOp::TANH})
    appendAdmitLine(out, "acl", aclLane, op, &graph::admitAclTranscendental<graph::AclMetadataLane>);

  const graph::NnapiMetadataLane nnapiLane;
  appendComposedLines(out, "nnapi", graph::nnapiMetadataExprTable());
  for (const ExprOp op : {ExprOp::EXP, ExprOp::LOG, ExprOp::SIN, ExprOp::POW, ExprOp::TANH})
    appendAdmitLine(out, "nnapi", nnapiLane, op, &graph::admitNnapiTranscendental<graph::NnapiMetadataLane>);

  return out.str();
}

namespace {
// Renders one named ProgramAttribute from an already-resolved
// DispatchProgramMetadata; "ABSENT" when the row's projection never set that
// name (a probed field this row's RowProgramKind does not produce, e.g.
// asking an ORDER row for "pass_count").
std::string renderProgramAttribute(const DispatchProgramMetadata& meta, const char* fieldName) {
  for (const auto& attr : meta.attributes) {
    if (attr.name != fieldName) continue;
    std::ostringstream value;
    switch (attr.kind) {
      case ProgramAttribute::Kind::INTEGERS:
        for (size_t i = 0; i < attr.integers.size(); ++i) {
          if (i) value << ',';
          value << attr.integers[i];
        }
        break;
      case ProgramAttribute::Kind::REALS:
        for (size_t i = 0; i < attr.reals.size(); ++i) {
          if (i) value << ',';
          value << attr.reals[i];
        }
        break;
      case ProgramAttribute::Kind::TEXT:
        value << attr.text;
        break;
    }
    return value.str();
  }
  return "ABSENT";
}

// Probes one row's own sample instance (describeRowSample -> dispatchSlot ->
// dispatchProgramMetadata), the identical chain KernelLaneCoverage.cpp's
// coverage probing already runs, and renders `fields` from whatever the row
// projects. `flipBiasCorrectedBArg` mutates the sample's own {keepDims,
// biasCorrected} bArgs pair (ReduceContract.cpp's own convention for a row
// whose spec.biasCorrectedArg is set, e.g. reduce_variance/reduce_stdev)
// after describeRowSample returns -- a SlotDescriptor is a plain struct, so
// this reads the SAME program a caller passing the opposite argument would,
// without constructing a second NativeSlot by hand.
std::string probeDelegationProjection(const char* opName, DataType dtype, const std::vector<const char*>& fields,
                                       bool flipBiasCorrectedBArg = false) {
  std::ostringstream out;
  const std::string label = flipBiasCorrectedBArg ? std::string(opName) + "[biasCorrected_flipped]" : std::string(opName);
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(opName);
  if (row == nullptr) {
    out << "DELEGATION_PROJECTION_PROBE " << label << " ROW_NOT_FOUND\n";
    return out.str();
  }
  const DeviceProfile device;
  SlotDescriptor sample = describeRowSample(*row, dtype, device);
  sample.device = device;
  if (!sample.rejection.empty()) {
    out << "DELEGATION_PROJECTION_PROBE " << label << " SAMPLE_REJECTED " << sample.rejection << "\n";
    return out.str();
  }
  if (flipBiasCorrectedBArg) {
    while (sample.bArgs.size() < 2) sample.bArgs.push_back(0);
    sample.bArgs[1] = sample.bArgs[1] ? 0 : 1;
  }
  const RowDispatch dispatch = dispatchSlot(sample);
  const DispatchProgramMetadata meta = dispatchProgramMetadata(dispatch);
  // No member function states admission; every dispatchProgramMetadata case either sets
  // `semantic` on success or leaves/clears it empty and sets `reason` on decline (RowDispatch.cpp).
  if (meta.semantic.empty()) {
    out << "DELEGATION_PROJECTION_PROBE " << label << " DECLINED " << meta.reason << "\n";
    return out.str();
  }
  out << "DELEGATION_PROJECTION_PROBE " << label << " semantic=" << meta.semantic;
  for (const char* fieldName : fields) out << ' ' << fieldName << '=' << renderProgramAttribute(meta, fieldName);
  out << '\n';
  return out.str();
}
}  // namespace

std::string formatRouteVerdictTextFallbackReport() {
  const std::vector<std::string> fallbacks = routeVerdictTextFallbacks();
  std::ostringstream out;
  for (const std::string& fallback : fallbacks) out << "ROUTE_VERDICT_TEXT_FALLBACK " << fallback << '\n';
  out << "ROUTE_VERDICT_TEXT_FALLBACK_TOTAL " << fallbacks.size() << '\n';
  return out.str();
}

std::string formatProgramSelectorOverlapReport() {
  std::ostringstream out;
  size_t overlapping = 0;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr) continue;
    // The table selectProgram itself walks (RowProgramSelector.h), in its precedence order: the
    // first name on a line is the selector that wins today.
    const std::vector<const RowProgramSelectorEntry*> selectors = declaredRowProgramSelectors(*row);
    if (selectors.size() < 2) continue;
    std::string declared;
    for (const RowProgramSelectorEntry* selector : selectors)
      declared += (declared.empty() ? "" : ",") + std::string(selector->name);
    out << "PROGRAM_SELECTOR_OVERLAP " << row->name << ' ' << declared << '\n';
    ++overlapping;
  }
  out << "PROGRAM_SELECTOR_OVERLAP_TOTAL " << overlapping << '\n';
  return out.str();
}

std::string formatDelegationProjectionGapsReport() {
  std::ostringstream out;
  static const std::vector<const char*> kReduceFields = {"pass_count", "stream_count", "bias_correction",
                                                          "pass_0_monoid", "pass_0_extra_count"};
  out << probeDelegationProjection("reduce_variance", DataType::FLOAT32, kReduceFields);
  out << probeDelegationProjection("reduce_variance", DataType::FLOAT32, kReduceFields,
                                    /*flipBiasCorrectedBArg=*/true);
  out << probeDelegationProjection("reduce_stdev", DataType::FLOAT32, kReduceFields);
  out << probeDelegationProjection("reduce_logsumexp", DataType::FLOAT32,
                                    {"pass_count", "pass_0_monoid", "pass_1_monoid", "pass_0_extra_count",
                                     "pass_1_extra_count"});
  out << probeDelegationProjection("reduce3/EuclideanDistance", DataType::FLOAT32,
                                    {"pass_count", "stream_count", "pass_0_monoid"});
  out << probeDelegationProjection("legacy_sort", DataType::FLOAT32, {"order_kind", "axes", "order"});
  out << probeDelegationProjection("top_k", DataType::FLOAT32, {"order_kind", "axes", "order"});
  out << probeDelegationProjection("multi_head_dot_product_attention", DataType::FLOAT32,
                                    {"attention_roles", "attention_projection_roles"});
  // Regression baseline: a simple (single-stream/single-pass/no-extras) REDUCE row and an
  // unprojected ATTENTION row must render the SAME fields ABSENT that a projected/non-simple
  // row renders populated -- the closed-world attribute set these two rows had before the
  // REDUCE full-program and attention_projection_roles projections existed is unchanged.
  out << probeDelegationProjection("reduce_sum", DataType::FLOAT32, kReduceFields);
  out << probeDelegationProjection("dot_product_attention", DataType::FLOAT32,
                                    {"attention_roles", "attention_projection_roles"});
  return out.str();
}

namespace {
// ADR-0141 "Bounded-numerics admission", generalized for a CHAINED composed
// transcendental (random-gamma-ulp-root.md Section 4): each composed ExprOp declares its own ULP
// tolerance at its own definition site -- exprCompositionEntry's approximateUlpBound field
// (KernelExprMath.cpp) for every op reached through that table, and
// exprCompositionApproximateUlpBound's own SIN case for the one composition not reached through
// it. The walk below
// (composedTranscendentalUlpBound) reads exprCompositionApproximateUlpBound(op) instead of a
// second, independently hardcoded list of which ExprOps are policy-approximate: a composed op
// that does not declare a nonzero bound at its own definition stays on the strict, raw-bit-exact
// path (the safe, under-counting default), so a newly added approximate composition can never be
// silently admitted by this file forgetting to add it to a local switch.
// LaneTableTraits::fmaPolicy's (FmaSumContraction.h's NativeFmaPolicy) stable report token --
// read by the ENGINE_FMA_POLICY loop below and, on the Java side,
// KernelCatalogComparison.isVendorDecidesFmaLane (a native-fact read, never a second
// hand-maintained per-lane {MLX, TPU, ANDROID_NNAPI} table: ADR-0141 "Bounded-numerics
// admission").
const char* fmaPolicyName(NativeFmaPolicy policy) {
  switch (policy) {
    case NativeFmaPolicy::SEPARATE: return "SEPARATE";
    case NativeFmaPolicy::CONTRACT_ONE_PRODUCT: return "CONTRACT_ONE_PRODUCT";
    case NativeFmaPolicy::VENDOR_DECIDES: return "VENDOR_DECIDES";
    default: return "UNSPECIFIED";
  }
}

// One backward (highest node index to lowest) sensitivity walk over `graph`, computing, for every
// node, how a unit relative perturbation at that node would scale by the time it reaches the
// graph's own root -- the row's own ExprGraph is topologically ordered by construction (every
// child index strictly smaller than its parent's, ExprGraph's own class doc comment), so visiting
// indices in decreasing order visits every node strictly before any of its own children, which is
// exactly the order this walk needs (the reverse of the order KernelSpec.cpp's rowFmaSumShape walks
// the same graph forward in). ADD/SUB/DIV and a MUL whose two operands are NOT the same node pass
// a unit perturbation through unchanged (amplification 1) on the assumption the sibling operand
// carries none of it (ADR-0141's own "ADD/SUB/MUL/DIV glue" policy) -- MUL with the identical node
// on both sides (`root*root`) is the one case that is NOT glue: squaring doubles a value's own
// relative error, so that single edge alone carries amplification 2, and a repeated chain of such
// edges (root*root*root -- two MUL nodes, root->M1 edge at 2, M1->M2's own root-side edge at 1,
// summed with the first gives root a total of 3, matching a cube's true relative-error
// amplification) falls out of the same per-edge accumulation with no separate power-chain
// bookkeeping. A constant-exponent POW multiplies by the exponent's own magnitude once. SELECT's
// own two VALUE operands (not its condition) carry the taken branch's amplification unchanged,
// and so does STORAGE_ROUND's operand (the round to the row's own storage, see its case below).
// Every other op this switch does not name -- every unary transcendental, every comparison,
// MIN/MAX, every value-rounding op (FLOOR/CEIL/ROUND/RINT/TRUNC) -- is a hard boundary the walk does not cross: a leaf
// reachable only through one of those is silently excluded (sensitivity stays 0 there), not
// assigned a 0 ULP claim, and a real divergence that only reaches the output through such a
// boundary (an accept/reject decision flip, a different special-value outcome) still produces a
// difference the resulting bound does not cover, so Java's assertNotSignificantBound still fails
// it -- this walk only ever widens an already-zero-tolerance raw-bit comparison to one bounded
// under unit-gain glue (a sum that cancels downstream of a leaf amplifies it beyond the gain
// counted here; the per-element envelope, graph/reference/LeafEnvelope.h, refines the bound
// there), never the reverse.
//
// `logCarriesRelativeAsAbsolute` is set only for a program whose output is compared on an ABSOLUTE scale: a fold
// family whose magnitude is M = 1 + |result| (LOG_SOFTMAX, LOGSUMEXP; FoldUlpBounds.h), whose declared figure is
// in units of unit * M. There a relative error r in LOG's argument moves log(argument) by at most about r
// ABSOLUTELY (d log s = ds / s), and an absolute error of r is at most r * M because M >= 1: gain 1 in that
// metric. In every other walk LOG stays a hard boundary (a relative error in its argument is no flat relative
// multiple of its result near log = 0).
std::vector<double> exprGraphOutputSensitivity(const ExprGraph& graph, bool logCarriesRelativeAsAbsolute = false) {
  const auto& nodes = graph.nodes();
  const size_t n = nodes.size();
  std::vector<double> sensitivity(n, 0.0);
  const int32_t root = graph.rootIndex();
  if (root < 0 || static_cast<size_t>(root) >= n) return sensitivity;
  sensitivity[static_cast<size_t>(root)] = 1.0;
  for (size_t idx = n; idx-- > 0;) {
    const double s = sensitivity[idx];
    if (s == 0.0) continue;
    const ExprNode& node = nodes[idx];
    auto propagate = [&](int32_t child, double factor) {
      if (child < 0 || static_cast<size_t>(child) >= n) return;
      sensitivity[static_cast<size_t>(child)] += factor * s;
    };
    switch (node.op) {
      case ExprOp::ADD:
      case ExprOp::SUB:
      case ExprOp::DIV:
        propagate(node.a, 1.0);
        propagate(node.b, 1.0);
        break;
      case ExprOp::MUL:
        if (node.a == node.b) {
          propagate(node.a, 2.0);
        } else {
          propagate(node.a, 1.0);
          propagate(node.b, 1.0);
        }
        break;
      case ExprOp::POW:
        if (node.b >= 0 && static_cast<size_t>(node.b) < n &&
            nodes[static_cast<size_t>(node.b)].op == ExprOp::CONST_F) {
          propagate(node.a, std::fabs(nodes[static_cast<size_t>(node.b)].f));
        }
        // A non-constant exponent's own error is not a flat ULP multiple of its base's -- this
        // walk does not cross it, the same hard-boundary rule as every other unnamed op below.
        break;
      case ExprOp::SELECT:
        propagate(node.b, 1.0);
        propagate(node.c, 1.0);
        break;
      case ExprOp::NEG:
      case ExprOp::ABS:
        // Sign-only and exact: a leaf's relative error reaches the output unchanged. A boundary here
        // left LogSigmoid's -log1p(exp(-x)) with no reachable leaf at all.
        propagate(node.a, 1.0);
        break;
      case ExprOp::LOG:
        // Absolute-metric programs only (see the parameter's comment above); a hard boundary otherwise.
        if (logCarriesRelativeAsAbsolute) propagate(node.a, 1.0);
        break;
      case ExprOp::STORAGE_ROUND:
        // The identity at FLOAT32/DOUBLE storage, and at HALF/BFLOAT16 the rounding the policy
        // measures its bound after (NumericsPermission.h): a leaf within its bound before the
        // round lands on the same or the adjacent storage value. Every functor equation ends
        // in this node (expEquation is select(overflow, cap, storageRound(sdExp(x)))), so a
        // boundary here left the row that IS the approximate leaf with no bound at all.
        propagate(node.a, 1.0);
        break;
      default:
        break;
    }
  }
  return sensitivity;
}

// `graph`'s own declared-approximate-leaf ULP bound for a DELEGATE-route eager vendor call (ADR-
// 0141/ADR-0159 eager-vendor numerics facts) -- the lane-independent counterpart of the two-arg
// overload below, for a row whose output is produced by ONE vendor primitive call declared
// `approximateTranscendental` (KernelTemplates.h's ProgramApiMapping), never a compiled lane that
// TRANSLATES some leaves exactly and COMPOSES others. There is no per-leaf "translated exactly"
// option for an eager vendor black box: a mapping that declares the row approximate is asserting
// its ONE call reproduces the row's entire central program (`graph`) to within each
// declared-approximate leaf's own bound, so every sensitivity-reachable leaf with a nonzero
// exprCompositionApproximateUlpBound (KernelExprMath.h/.cpp, the SAME per-op declaration the
// lane-keyed overload reads, never a second list) contributes unconditionally. Zero leaves means
// zero bound, same as the lane-keyed overload.
double composedTranscendentalUlpBound(const ExprGraph& graph) {
  if (graph.empty()) return 0.0;
  const std::vector<double> sensitivity = exprGraphOutputSensitivity(graph);
  double bound = 0.0;
  for (const ApproximateLeaf& leaf : declaredApproximateLeaves(graph, nullptr)) {
    const double gain = sensitivity[static_cast<size_t>(leaf.node)];
    if (gain == 0.0) continue;
    bound += leaf.ulpBound * gain;
  }
  return bound;
}

// `graph`'s ULP bound for a DELEGATE-route eager vendor call whose mapping names the evaluator of its
// transcendental leaves (ProgramApiMapping::transcendentalEvaluator, not EXACT): every sensitivity-reachable
// node that evaluator evaluates contributes its declared FLOAT32 bound (TranscendentalUlpBounds.h's
// declaredTranscendentalUlp, the one declaration the TRANSCENDENTAL_ULP lines print) scaled by the same
// output sensitivity composedTranscendentalUlpBound uses. The vendor runs none of the shared compositions,
// so their exprCompositionApproximateUlpBound figures are not counted. FLOAT32 is the eager approximate
// rows' compute type; a HALF/BFLOAT16 output is that value rounded once. An argument-dependent declaration
// states no row-level figure and contributes nothing (the row stays strict there). A leaf reached only
// through a hard boundary of the walk is not counted: the bound under-counts there and the comparison fails
// loudly instead of admitting it.
//
// `absoluteMetric` is set for a program compared on an absolute scale (a LOG_SOFTMAX / LOGSUMEXP fold, M = 1 +
// |result| >= 1, normProgramUlpBound's metric). There a leaf's absolute component (TranscendentalUlpBound::
// ulpAbsAtUnit, oneDNN's jit log) is an error of at most ulpAbsAtUnit * unit <= ulpAbsAtUnit * unit * M, which reaches
// the output through the same unit-gain glue as the relative share, so it is added at the node's sensitivity. In a
// relative metric no flat figure states it, and the relative share alone is counted: the bound under-counts there and
// the comparison fails loudly.
double delegationVendorUlpBound(const ExprGraph& graph, TranscendentalEvaluator evaluator, bool absoluteMetric) {
  if (graph.empty()) return 0.0;
  const std::vector<double> sensitivity = exprGraphOutputSensitivity(graph);
  const auto& nodes = graph.nodes();
  double bound = 0.0;
  for (size_t idx = 0; idx < nodes.size(); ++idx) {
    if (sensitivity[idx] == 0.0) continue;
    const TranscendentalUlpBound declared = declaredTranscendentalUlp(evaluator, nodes[idx].op, DataType::FLOAT32);
    if (!declared.declared() || declared.inputDependent()) continue;
    bound += declared.ulp * sensitivity[idx];
    if (absoluteMetric) bound += declared.ulpAbsAtUnit * sensitivity[idx];
  }
  return bound;
}

namespace {

// The summed output sensitivity (exprGraphOutputSensitivity) of every INPUT(index) node of `graph`: how far a
// relative error carried by that input reaches the graph's output under the same glue the leaf walk uses.
double exprGraphInputSensitivity(const ExprGraph& graph, const std::vector<double>& sensitivity, int32_t index) {
  const auto& nodes = graph.nodes();
  double gain = 0.0;
  for (size_t idx = 0; idx < nodes.size() && idx < sensitivity.size(); ++idx)
    if (nodes[idx].op == ExprOp::INPUT && nodes[idx].index == index) gain += sensitivity[idx];
  return gain;
}

// The NormProgram counterpart of the per-graph delegation bound, for a NORMALIZATION row that states its math as
// a program (prologue, passes, epilogue) instead of one expression body -- softmax, log_softmax, lrn and every
// other normExpansion / normAuthored row. `graphBound` is the per-graph bound (delegationVendorUlpBound under a
// named evaluator, composedTranscendentalUlpBound otherwise), so a program row and a body row read the SAME
// declaration. Shares chain through NormContract.h's input conventions with the walk's own glue:
//   element   = prologue's share (0 when the element is the data operand's own);
//   pass q    = finalize_q's share + finalize_q's INPUT(0) (the accumulator) gain * (map_q's share +
//               map_q's INPUT(0) gain * element);
//   output    = epilogue's share + epilogue's INPUT(0) gain * element + sum_q epilogue's INPUT(1 + q) gain * pass q.
// A fold of terms carrying a relative error carries at most that relative error (the walk's unit-gain ADD glue).
//
// The figure is stated in the row's fold-family metric, units of unit(dtype) * M (FoldUlpBounds.h), the only
// metric a fold row's figure is read in (assertVendorFoldMatchesNative; a VENDOR-ordered delegation fold never
// reaches the per-element ULP comparison). For a relative family (SOFTMAX: M = |p|) that is the ordinary
// relative walk, because a result's own ULP is at most unit * |result|. For an absolute family (`absoluteMetric`:
// LOG_SOFTMAX, LOGSUMEXP, M = 1 + |result|) the walk lets LOG carry a relative error as an absolute one.
// log_softmax's derivation, per row with S = sum_j e^(x_j - m) in [1, n] and L = log S in [0, log n]:
//   - the SUM pass's exp leaves carry relative error <= d_exp * unit each, so S carries <= d_exp * unit
//     (positive terms, unit-gain fold);
//   - L = log S then moves by <= d_exp * unit ABSOLUTELY (d log s = ds / s), plus LOG's own declared d_log ULP
//     of L, <= d_log * unit * |L|;
//   - the output r_i = (x_i - m) - L carries L's absolute error unchanged, and for EVERY element
//     |L| <= |r_i| <= M: x_i - m <= 0 and L >= 0 give r_i <= -L <= 0, so |r_i| = L - (x_i - m) >= L = |L|;
//     and 1 <= M = 1 + |r_i|;
//   so |delta r| <= (d_exp + d_log) * unit * M: the figure is d_exp + d_log (oneDNN f32: 6 + 2 = 8).
template <typename GraphBound>
double normProgramUlpBound(const NormProgram& program, GraphBound graphBound, bool absoluteMetric) {
  const auto gainOf = [absoluteMetric](const ExprGraph& graph, int32_t input) {
    return exprGraphInputSensitivity(graph, exprGraphOutputSensitivity(graph, absoluteMetric), input);
  };
  const double element = program.prologue.empty() ? 0.0 : graphBound(program.prologue);
  std::vector<double> passShares;
  passShares.reserve(program.passes.size());
  for (size_t q = 0; q < program.passes.size(); ++q) {
    const ReducePass& pass = program.passes[q];
    double inputZeroShare = element;
    if (program.stagedPass == static_cast<int>(q) && !program.stagedTerm.empty()) {
      inputZeroShare = graphBound(program.stagedTerm);
      const std::vector<double> stagedSens = exprGraphOutputSensitivity(program.stagedTerm, absoluteMetric);
      if (element != 0.0) inputZeroShare += exprGraphInputSensitivity(program.stagedTerm, stagedSens, 0) * element;
      for (size_t r = 0; r < q; ++r) {
        if (passShares[r] != 0.0)
          inputZeroShare += exprGraphInputSensitivity(program.stagedTerm, stagedSens, static_cast<int32_t>(1 + r)) *
                            passShares[r];
      }
    }
    double mapShare = pass.map.empty() ? 0.0 : graphBound(pass.map);
    if (!pass.map.empty()) {
      const std::vector<double> mapSens = exprGraphOutputSensitivity(pass.map, absoluteMetric);
      if (inputZeroShare != 0.0) mapShare += exprGraphInputSensitivity(pass.map, mapSens, 0) * inputZeroShare;
      for (size_t r = 0; r < q; ++r) {
        if (passShares[r] != 0.0)
          mapShare += exprGraphInputSensitivity(pass.map, mapSens,
                                                static_cast<int32_t>(program.streams + r)) *
                      passShares[r];
      }
    }
    double share = pass.finalize.empty() ? mapShare : graphBound(pass.finalize);
    if (!pass.finalize.empty() && mapShare != 0.0) share += gainOf(pass.finalize, 0) * mapShare;
    passShares.push_back(share);
  }
  if (program.hasRowFolds()) {
    double gatherShare = 0.0;
    if (program.hasGather() && !program.gatherTerm.empty()) {
      gatherShare = graphBound(program.gatherTerm);
      const std::vector<double> gatherSens = exprGraphOutputSensitivity(program.gatherTerm, absoluteMetric);
      for (size_t q = 0; q < passShares.size(); ++q)
        if (passShares[q] != 0.0)
          gatherShare += exprGraphInputSensitivity(program.gatherTerm, gatherSens, static_cast<int32_t>(2 + q)) *
                         passShares[q];
    }
    if (program.rowsEpilogue.empty()) {
      double bound = 0.0;
      for (const int fold : program.rowFolds) {
        if (fold >= 0 && static_cast<size_t>(fold) < passShares.size())
          bound = std::max(bound, passShares[static_cast<size_t>(fold)]);
        else if (fold == static_cast<int>(passShares.size()))
          bound = std::max(bound, gatherShare);
      }
      return bound;
    }
    const std::vector<double> rowsSens = exprGraphOutputSensitivity(program.rowsEpilogue, absoluteMetric);
    double bound = graphBound(program.rowsEpilogue);
    for (size_t f = 0; f < program.rowFolds.size(); ++f) {
      const int fold = program.rowFolds[f];
      const double foldShare =
          (fold >= 0 && static_cast<size_t>(fold) < passShares.size())
              ? passShares[static_cast<size_t>(fold)]
              : (fold == static_cast<int>(passShares.size()) ? gatherShare : 0.0);
      if (foldShare != 0.0)
        bound += exprGraphInputSensitivity(program.rowsEpilogue, rowsSens, static_cast<int32_t>(f)) * foldShare;
    }
    return bound;
  }
  if (program.epilogue.empty()) return 0.0;
  const auto epilogueShareOf = [&](const ExprGraph& graph) {
    if (graph.empty()) return 0.0;
    const std::vector<double> sensitivity = exprGraphOutputSensitivity(graph, absoluteMetric);
    double share = graphBound(graph);
    if (element != 0.0) share += exprGraphInputSensitivity(graph, sensitivity, 0) * element;
    for (size_t q = 0; q < passShares.size(); ++q)
      if (passShares[q] != 0.0)
        share += exprGraphInputSensitivity(graph, sensitivity, static_cast<int32_t>(1 + q)) * passShares[q];
    return share;
  };
  double bound = epilogueShareOf(program.epilogue);
  for (const NormParamOutput& paramOut : program.paramOutputs) {
    bound = std::max(bound, epilogueShareOf(paramOut.term));
  }
  return bound;
}

// `row`'s NormProgram at its fewest parameter operands, when it states its math as one (an expression-bodied
// row, or a row with neither form, returns false).
bool delegatedNormProgram(const KernelSpec& row, NormProgram& program) {
  if (row.hasBody) return false;
  if (!row.normAuthored.present() && row.normExpansion == NormExpansion::NONE) return false;
  const int numParams =
      row.normAuthored.present() ? row.normAuthored.numParams : normExpansionMinParams(row.normExpansion);
  program = normProgramOf(row, numParams);
  return program.error.empty();
}

}  // namespace

// `graph`'s own declared-approximate-leaf ULP bound on `lane`: zero when the graph reaches no
// node whose op declares a nonzero exprCompositionApproximateUlpBound (KernelExprMath.h/.cpp) AND
// whose translation on this lane's OWN registered table (RegisteredLaneTables::exprPrimitive, the
// identical fact every admission decision already reads, never a second per-op list) is COMPOSED
// rather than TRANSLATED -- zero leaves means zero bound, which keeps the row on the existing
// raw-bit-exact path exactly as before this mechanism existed. A lane with no exprPrimitive
// accessor, or one that throws for a given op, is treated as declaring no approximate leaf for
// that op (the safe, under-counting default: it can only ever leave a row on the stricter
// raw-bit-exact path, never admit one this walk should not).
double composedTranscendentalUlpBound(const ExprGraph& graph, const RegisteredLaneTables& lane) {
  if (graph.empty() || lane.exprPrimitive == nullptr) return 0.0;
  const std::vector<double> sensitivity = exprGraphOutputSensitivity(graph);
  double bound = 0.0;
  for (const ApproximateLeaf& leaf : declaredApproximateLeaves(graph, &lane)) {
    const double gain = sensitivity[static_cast<size_t>(leaf.node)];
    if (gain == 0.0) continue;
    bound += leaf.ulpBound * gain;
  }
  return bound;
}

// The vendor-evaluated share of `graph`'s declared ULP bound on `lane` for an output of `outputType`
// (TranscendentalUlpBounds.h): each vendor leaf's declared bound scaled by the same output sensitivity
// composedTranscendentalUlpBound uses, in ULP of the OUTPUT dtype. The composed share is a separate line
// (CONTRACT_ROW_ULP), so the two never count one leaf twice. `leafShaped` is true when the row IS the vendor
// primitive: every node is an input, a constant, a comparison, a logical op, a SELECT, a STORAGE_ROUND or a vendor
// leaf the lane itself evaluates, and each vendor leaf reaches the output through SELECT value operands and
// STORAGE_ROUND only. Such a row is compared on the output dtype's own ULP lattice; any other row, with arithmetic
// around the leaf or a composition between, keeps the flat bound and the leaf envelope.
struct VendorRowBound {
  double bound = 0.0;
  bool leafShaped = false;
};

VendorRowBound vendorTranscendentalUlpBound(const ExprGraph& graph, const RegisteredLaneTables& lane,
                                            TranscendentalEvaluator evaluator, DataType outputType) {
  VendorRowBound result;
  if (graph.empty()) return result;
  const std::vector<ApproximateLeaf> vendor = declaredVendorLeaves(graph, lane, evaluator, outputType);
  if (vendor.empty()) return result;
  const std::vector<double> sensitivity = exprGraphOutputSensitivity(graph);
  for (const ApproximateLeaf& leaf : vendor) {
    const double gain = sensitivity[static_cast<size_t>(leaf.node)];
    if (gain == 0.0) continue;
    result.bound += leaf.vendorUlpBound * gain;
  }
  if (result.bound <= 0.0) return result;

  const std::vector<ExprNode>& nodes = graph.nodes();
  std::vector<uint8_t> vendorNode(nodes.size(), 0);
  for (const ApproximateLeaf& leaf : vendor)
    if (!leaf.vendorViaComposition) vendorNode[static_cast<size_t>(leaf.node)] = 1;
  std::vector<uint8_t> carried(nodes.size(), 0);
  const int32_t root = graph.rootIndex();
  if (root >= 0 && static_cast<size_t>(root) < nodes.size()) carried[static_cast<size_t>(root)] = 1;
  for (size_t idx = nodes.size(); idx-- > 0;) {
    if (!carried[idx]) continue;
    const ExprNode& node = nodes[idx];
    auto carry = [&](int32_t child) {
      if (child >= 0 && static_cast<size_t>(child) < nodes.size()) carried[static_cast<size_t>(child)] = 1;
    };
    if (node.op == ExprOp::STORAGE_ROUND) {
      carry(node.a);
    } else if (node.op == ExprOp::SELECT) {
      carry(node.b);
      carry(node.c);
    }
  }
  bool shaped = true;
  for (size_t idx = 0; idx < nodes.size() && shaped; ++idx) {
    switch (nodes[idx].op) {
      case ExprOp::INPUT:
      case ExprOp::SCALAR_PARAM:
      case ExprOp::CONST_F:
      case ExprOp::SELECT:
      case ExprOp::STORAGE_ROUND:
      case ExprOp::CMP_LT:
      case ExprOp::CMP_LE:
      case ExprOp::CMP_GT:
      case ExprOp::CMP_GE:
      case ExprOp::CMP_EQ:
      case ExprOp::CMP_NE:
      case ExprOp::AND:
      case ExprOp::OR:
      case ExprOp::NOT:
        break;
      default:
        if (!vendorNode[idx] || !carried[idx]) shaped = false;
        break;
    }
  }
  result.leafShaped = shaped;
  return result;
}
}  // namespace

namespace {
// Everything formatKernelSpecCatalogReport renders after its issue list: the
// registry index (CONTRACT_ROW and the other inventory lines) and the per-lane
// and per-row numerics facts. No cross-check and no lane sweep feed it, so
// formatKernelSpecCatalogInventory renders it alone.
// The strided-shape constructors' buffer sizing, as report lines PaddedBufferFlagTest parses:
// NDArray(shapeInfo, dtype, copyStrides=true) ("ctor7") and NDArray(other, copyStrides=true)
// ("ctor4") each keep the strides they are handed, so each must allocate at least the element
// span those strides reach, not lengthOf() elements. The operand is [3, 4] over a row-padded
// [3, 7] allocation, strides {7, 1}: span (3-1)*7 + (4-1)*1 + 1 = 18 elements. Two element
// widths check the byte arithmetic.
void appendStridedConstructorSpanLines(std::ostringstream& out) {
  for (const DataType type : {DataType::FLOAT32, DataType::DOUBLE}) {
    const LongType extents[] = {3, 4};
    LongType* strided = ShapeBuilders::createShapeInfo(type, 'c', 2, extents, nullptr, false);
    shape::stride(strided)[0] = 7;
    const LongType spanBytes = ((3 - 1) * 7 + (4 - 1) * 1 + 1) * static_cast<LongType>(DataTypeUtils::sizeOf(type));
    NDArray viaShapeInfo(strided, type, true, LaunchContext::defaultContext());
    delete[] strided;
    NDArray viaCopy(&viaShapeInfo, true, LaunchContext::defaultContext());
    const auto line = [&](const char* constructor, NDArray& array) {
      const LongType bufferBytes =
          array.getDataBuffer() == nullptr ? 0 : static_cast<LongType>(array.getDataBuffer()->getLenInBytes());
      out << "NDARRAY_STRIDED_CTOR_SPAN " << constructor << ' ' << DataTypeUtils::asString(type) << ' '
          << bufferBytes << ' ' << spanBytes << ' ' << (bufferBytes >= spanBytes ? 1 : 0) << '\n';
    };
    line("ctor7", viaShapeInfo);
    line("ctor4", viaCopy);
  }
}

void appendKernelSpecCatalogInventory(std::ostringstream& out, const std::string& indexReport) {
  out << indexReport;
  // ADR-0141 "Bounded-numerics admission": each lane's own registered native
  // arithmetic policy (LaneTableTraits::fmaPolicy, FmaSumContraction.h's NativeFmaPolicy), read
  // directly off its own registration -- the one native fact
  // KernelCatalogComparison.isVendorDecidesFmaLane reads per engine instead of a second,
  // hand-maintained {MLX, TPU, ANDROID_NNAPI} Java table.
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    if (lane.traits == nullptr) continue;
    NativeFmaPolicy policy = NativeFmaPolicy::UNSPECIFIED;
    try {
      policy = lane.traits(lane.accessor).fmaPolicy;
    } catch (const std::exception&) {
      continue;
    }
    out << "ENGINE_FMA_POLICY " << lane.engine << " " << fmaPolicyName(policy) << "\n";
  }
  // The declared bound of the contraction a VENDOR_DECIDES lane cannot keep unfused (ADR-0184, decision 5): the
  // one NumericsPermission.h pair, in ULP of the output storage type. Every parity comparison reads these two
  // figures from here and carries no copy of its own.
  out << "NOT_SIGNIFICANT_ULP WIDE " << kNotSignificantUlpWide << " NARROW " << kNotSignificantUlpNarrow << "\n";
  // ADR-0141 "Bounded-numerics admission", generalized (random-gamma-ulp-root.md
  // Section 4): one declared ULP bound per (row, lane) whose own ExprGraph body reaches a
  // declared-approximate transcendental leaf on that lane -- KernelCatalogComparison.java reads
  // this the same way it already reads CONTRACT_ROW's own fmaSum= field, never a second
  // hand-maintained list. Only a row with a plain ExprGraph body (KernelSpec::hasBody) is walked;
  // a RANDOM row composed through RandomStageHooks::schedule's own flat instruction program
  // (random_gamma, random_normal, truncated_normal) has no such body and is silently skipped
  // here -- it stays on the existing raw-bit-exact path exactly as before this mechanism existed,
  // never a claim that it has no approximate leaf. A zero bound is never emitted (zero leaves
  // means zero bound means no line, same as before).
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (!row->hasBody) continue;
    for (const RegisteredLaneTables& lane : registeredLaneTables()) {
      const double bound = composedTranscendentalUlpBound(row->body, lane);
      if (bound > 0.0) out << "CONTRACT_ROW_ULP " << row->name << " " << lane.engine << " " << bound << "\n";
    }
  }
  // The vendor-evaluated transcendentals (TranscendentalUlpBounds.h, ADR-0179): the one declaration of how far a
  // lane's own library may sit from native, read by every parity comparison and the census instead of an epsilon
  // of its own. ENGINE_TRANSCENDENTAL_EVALUATOR is each lane's registered evaluator (EXACT: bit-exact);
  // TRANSCENDENTAL_ULP is the declared bound of every (evaluator, op, output dtype) that carries one; and
  // CONTRACT_ROW_VENDOR_ULP is one row's vendor share on one lane at one output dtype, in ULP of that dtype, with
  // LEAF when the row is the vendor primitive itself (compared on the dtype's own ULP lattice) and GLUE when
  // arithmetic or a composition surrounds it (the flat bound and the leaf envelope). A zero bound prints nothing.
  {
    const std::vector<RegisteredLaneTables> lanes = registeredLaneTables();
    std::vector<TranscendentalEvaluator> laneEvaluators;
    laneEvaluators.reserve(lanes.size());
    for (const RegisteredLaneTables& lane : lanes) {
      const TranscendentalEvaluator evaluator = laneTranscendentalEvaluator(lane);
      laneEvaluators.push_back(evaluator);
      out << "ENGINE_TRANSCENDENTAL_EVALUATOR " << lane.engine << " " << transcendentalEvaluatorName(evaluator)
          << "\n";
    }
    for (const TranscendentalEvaluator evaluator : transcendentalEvaluators()) {
      for (const ExprOp op : transcendentalOps()) {
        for (const DataType type : transcendentalOutputTypes()) {
          const TranscendentalUlpBound declared = declaredTranscendentalUlp(evaluator, op, type);
          if (!declared.declared()) continue;
          out << "TRANSCENDENTAL_ULP " << transcendentalEvaluatorName(evaluator) << " " << exprOpName(op) << " "
              << DataTypeUtils::asString(type) << " " << declared.ulp << " " << declared.ulpPerAbsInput << " "
              << declared.source << "\n";
          // The absolute component, one line of its own so the relative line keeps its six fields.
          if (declared.hasAbsoluteComponent())
            out << "TRANSCENDENTAL_ULP_ABS " << transcendentalEvaluatorName(evaluator) << " " << exprOpName(op) << " "
                << DataTypeUtils::asString(type) << " " << declared.ulpAbsAtUnit << " " << declared.source << "\n";
        }
      }
    }
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      // A loss-reduction row has no body: its expressions are its authored element programs (LossReductionContract.h),
      // E for the forward row and for a _grad row's dLdw, plus the _grad row's dE/dp and its explicit dE/dl. A lane
      // evaluates their transcendental leaves (log_poisson's exp, log_loss's log) with its own library exactly as it
      // does a body's, so they carry the same vendor share. Weighting and the reduction mode surround every program,
      // so such a row is never LEAF-shaped.
      //
      // A normalization row states its math as a NormProgram, not a body (softmax, log_softmax, lrn): its passes and
      // epilogue are graphs a lane composes with its own library exactly as it does a body, so its vendor share is
      // the program's, chained pass by pass in its fold family's metric (normProgramUlpBound) -- the share the
      // delegation inventory below already states for a vendor helper running the same row
      // (COVERAGE_DELEGATION_ULP). Passes and an epilogue surround every leaf, so such a row is never LEAF-shaped.
      LossElementProgram loss;
      NormProgram norm;
      bool normRow = false;
      bool normAbsoluteMetric = false;
      std::vector<ExprGraph> recurrenceGraphs;
      std::vector<const ExprGraph*> programs;
      if (row->hasBody) {
        programs.push_back(&row->body);
      } else if (row->lossReductionAuthored.present()) {
        loss = row->lossReductionAuthored.build();
        if (loss.ok()) {
          programs.push_back(&loss.element);
          if (row->lossReductionAuthored.outputCount == 3) {
            programs.push_back(&loss.dElementDPred);
            if (loss.hasExplicitDLabels) programs.push_back(&loss.dElementDLabels);
          }
        }
      } else if (delegatedNormProgram(*row, norm)) {
        normRow = true;
        FoldFamily family = FoldFamily::SUM;
        normAbsoluteMetric = foldFamilyOfRow(*row, &family) &&
                             (family == FoldFamily::LOG_SOFTMAX || family == FoldFamily::LOGSUMEXP);
      } else if (row->denseRecurrenceExpansion != DenseRecurrenceExpansion::NONE) {
        // A dense-recurrence row (lstmLayer, gru, sru, static_rnn, dynamic_rnn) has no flat body:
        // its per-step nonlinearities are its gate, cell, and output activation graphs
        // (DenseRecurrenceContract.h). A lane with a non-EXACT transcendental evaluator (e.g.
        // OpenVINO's OPENVINO_JIT exp/tanh) evaluates those leaves with its own library, so its
        // vendor share is the sum of the step's activation shares (never LEAF-shaped because GEMM
        // projections and state combines surround every activation).
        auto addAct = [&](DenseRecurrenceActivationId id) {
          ExprGraph g;
          g.setRoot(denseRecurrenceActivation(g, static_cast<int>(id), g.input(0), 0));
          recurrenceGraphs.push_back(std::move(g));
        };
        switch (row->denseRecurrenceExpansion) {
          case DenseRecurrenceExpansion::LSTM_LAYER:
            addAct(DenseRecurrenceActivationId::SIGMOID);  // gateActivation (i, f, o)
            addAct(DenseRecurrenceActivationId::TANH);     // cellActivation (g)
            addAct(DenseRecurrenceActivationId::TANH);     // outActivation (tanh(c))
            break;
          case DenseRecurrenceExpansion::GRU:
            addAct(DenseRecurrenceActivationId::SIGMOID);  // gateActivation (r, u)
            addAct(DenseRecurrenceActivationId::TANH);     // cellActivation (candidate)
            break;
          case DenseRecurrenceExpansion::SRU:
            addAct(DenseRecurrenceActivationId::SIGMOID);  // gateActivation (forget, reset)
            addAct(DenseRecurrenceActivationId::TANH);     // outActivation (optional tanh(c))
            break;
          case DenseRecurrenceExpansion::ELMAN_RNN:
            addAct(DenseRecurrenceActivationId::TANH);     // cellActivation (tanh)
            break;
          default:
            break;
        }
      } else if (row->recurrentScanExpansion != RecurrentScanExpansion::NONE) {
        const RecurrentScanProgram scan = recurrentScanProgramOf(*row);
        if (scan.ok() && !scan.decay.empty()) recurrenceGraphs.push_back(scan.decay);
      } else if (row->constantGenExpansion == ConstantGenExpansion::RNG &&
                 (row->constantGenRngKind == ConstantGenRngKind::LOG_NORMAL ||
                  row->constantGenRngKind == ConstantGenRngKind::POISSON ||
                  row->constantGenRngKind == ConstantGenRngKind::GAMMA)) {
        // RandomGenerationContract evaluates ExprOp::EXP in LOG_NORMAL (buildLogNormalFromGaussian),
        // POISSON (poissonKnuthLimit), and GAMMA (gammaBoostRescale).
        ExprGraph g;
        g.setRoot(exp(g.input(0)));
        recurrenceGraphs.push_back(std::move(g));
      } else if (row->attentionArgs.present || row->attentionArgs.backward) {
        // Forward and backward attention rows evaluate softmax weights via ExprOp::EXP
        // (AttentionStageHooks.cpp attentionWeightGraph / AttentionBpTemplates.h), surrounded by
        // softmax normalization and contractions (never LEAF-shaped).
        ExprGraph g;
        g.setRoot(exp(g.input(0)));
        recurrenceGraphs.push_back(std::move(g));
      }
      if (programs.empty() && !normRow && recurrenceGraphs.empty()) continue;
      for (size_t laneIndex = 0; laneIndex < lanes.size(); ++laneIndex) {
        const TranscendentalEvaluator evaluator = laneEvaluators[laneIndex];
        if (evaluator == TranscendentalEvaluator::EXACT || !transcendentalEvaluatorHasRowBound(evaluator)) continue;
        for (const DataType type : transcendentalOutputTypes()) {
          VendorRowBound vendorBound;
          if (row->hasBody) {
            vendorBound = vendorTranscendentalUlpBound(row->body, lanes[laneIndex], evaluator, type);
          } else if (normRow) {
            const auto graphBound = [&](const ExprGraph& graph) {
              return vendorTranscendentalUlpBound(graph, lanes[laneIndex], evaluator, type).bound;
            };
            vendorBound.bound = normProgramUlpBound(norm, graphBound, normAbsoluteMetric);
          } else if (!recurrenceGraphs.empty()) {
            for (const ExprGraph& graph : recurrenceGraphs) {
              vendorBound.bound += vendorTranscendentalUlpBound(graph, lanes[laneIndex], evaluator, type).bound;
            }
          } else {
            for (const ExprGraph* program : programs) {
              const VendorRowBound share = vendorTranscendentalUlpBound(*program, lanes[laneIndex], evaluator, type);
              vendorBound.bound = std::max(vendorBound.bound, share.bound);
            }
          }
          if (vendorBound.bound <= 0.0) continue;
          out << "CONTRACT_ROW_VENDOR_ULP " << row->name << " " << lanes[laneIndex].engine << " "
              << DataTypeUtils::asString(type) << " " << vendorBound.bound << " "
              << (vendorBound.leafShaped ? "LEAF" : "GLUE") << "\n";
        }
      }
    }
  }
#if HAVE_ONEDNN
  // The oneDNN and OpenVINO 16-bit compute admissions (OneDnnElements.h oneDnnIsaComputesAt /
  // openVinoCpuIsaComputesAt), each mirror evaluated at every named dnnl_cpu_isa_t level so
  // OneDnnIsaAdmissionMirrorTest checks the mirrors themselves against the vendors' transcribed rules
  // (no host here runs most of those levels), then this host's effective ISA and its own answers.
  {
    const dnnl_cpu_isa_t effective = oneDnnEffectiveCpuIsa();
    out << "ONEDNN_ISA_EFFECTIVE " << oneDnnCpuIsaName(effective) << " " << static_cast<unsigned>(effective) << "\n";
    const DataType isaTypes[] = {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF};
    const OneDnnTypeCheck isaChecks[] = {OneDnnTypeCheck::DATA_TYPE, OneDnnTypeCheck::TRAINING};
    for (const auto& level : oneDnnCpuIsaLevels()) {
      for (const DataType type : isaTypes) {
        for (const OneDnnTypeCheck check : isaChecks)
          out << "ONEDNN_ISA_ADMISSION " << level.first << " " << DataTypeUtils::asString(type) << " "
              << oneDnnTypeCheckName(check) << " " << (oneDnnIsaComputesAt(type, check, level.second) ? 1 : 0)
              << "\n";
        out << "OPENVINO_ISA_ADMISSION " << level.first << " " << DataTypeUtils::asString(type) << " "
            << (openVinoCpuIsaComputesAt(type, level.second) ? 1 : 0) << "\n";
      }
    }
    for (const DataType type : isaTypes) {
      for (const OneDnnTypeCheck check : isaChecks)
        out << "ONEDNN_ISA_HOST " << DataTypeUtils::asString(type) << " " << oneDnnTypeCheckName(check) << " "
            << (oneDnnIsaComputes(type, check) ? 1 : 0) << "\n";
      out << "OPENVINO_ISA_HOST " << DataTypeUtils::asString(type) << " " << (openVinoCpuIsaComputes(type) ? 1 : 0)
          << "\n";
    }
    // Whether oneDNN's u8/s8 x s8 byte product is the exact integer product on this host (VNNI), the fact that
    // registers the quantized convolution / deconvolution / matmul rows. OneDnnIsa.int8ProductExact() reads it.
    out << "ONEDNN_INT8_PRODUCT_EXACT " << (oneDnnInt8ProductExact() ? 1 : 0) << "\n";
    // ADR-0197: what a oneDNN Graph compile that throws delivers to a recompile of its key, and whether another key
    // still compiles (cmake/patch_onednn.cmake). OneDnnGraphCompileFailureDeliveryTest reads these lines.
    out << graph::oneDnnGraphCompileFailureDelivery();
  }
#endif
  // ADR-0184 decision 5: who orders each contraction's K fold, read off the registrations (ContractionUlpBounds.h
  // ContractionOrder), never a hand-maintained engine table. ENGINE_CONTRACTION_ORDER: each registered lane's, from
  // its own tensor table's CONTRACT token; NATIVE_CONTRACTION_ORDER: native's GEMM on this artifact. ContractionUlp.java
  // reads both: two results owe each other their bits only when both are FRAMEWORK, and every other pair is held to
  // its registrant's CONTRACTION_ULP_RESIDUAL (below), capped by the envelope CONTRACTION_ULP_CEILING states, at the
  // call's own K. CONTRACTION_ULP_CEILING is that envelope at the
  // K of the measurement corpus, one line per dtype.
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    if (lane.tensorPrimitive == nullptr) continue;
    out << "ENGINE_CONTRACTION_ORDER " << lane.engine << " " << contractionOrderName(laneContractionOrder(lane)) << "\n";
  }
  for (const DataType type : contractionOutputTypes())
    out << "NATIVE_CONTRACTION_ORDER " << DataTypeUtils::asString(type) << " "
        << contractionOrderName(nativeContractionOrder(type)) << "\n";
  for (const DataType type : contractionOutputTypes()) {
    out << "CONTRACTION_ULP_CEILING " << DataTypeUtils::asString(type) << " " << kContractionMeasurementK << " "
        << contractionCeilingUlp(type, static_cast<double>(kContractionMeasurementK)) << "\n";
  }
  // The residual each registrant of this artifact declares (ContractionUlpBounds.h contractionResidualUlp; user ruling
  // 2026-11-19): one CONTRACTION_ULP_RESIDUAL line per (registrant, dtype), the figure at full precision or
  // UNMEASURED, then its source, read by ContractionUlp.java. A comparison is held to min(figure, the ceiling at its
  // own K), and to the ceiling where UNMEASURED. contractionResidualUlp throws for a registrant with no row, so no
  // registrant is ever left off.
  out << "CONTRACTION_ULP_ARTIFACT " << contractionArtifactName() << "\n";
  for (const std::string& registrant : contractionRegistrants()) {
    for (const DataType type : contractionOutputTypes()) {
      const ContractionResidualUlp& row = contractionResidualUlp(registrant, type);
      out << "CONTRACTION_ULP_RESIDUAL " << registrant << " " << DataTypeUtils::asString(type) << " ";
      if (row.state == ContractionResidualState::MEASURED) {
        std::ostringstream figure;
        figure.precision(17);
        figure << row.ulp;
        out << figure.str();
      } else {
        out << contractionResidualStateName(row.state);
      }
      out << " " << row.source << "\n";
    }
  }
  // Maps an eager vendor's DeviceProfile::engine spelling to its samediff::Engine helper engine name.
  for (const ContractionHelperAlias& alias : contractionHelperAliases()) {
    out << "CONTRACTION_HELPER_ENGINE " << alias.deviceProfileEngine << " " << alias.engine << "\n";
  }
  // A compiled-in helper engine whose helpers execute a registered lane eagerly (EagerLaneHelperEngines.h: the
  // relation its helpers registered) is no vendor: its contraction order is that lane's ENGINE_CONTRACTION_ORDER.
  {
    const std::string compiledIn = Environment::getInstance().compiledInHelperEngines();
    std::stringstream names(compiledIn);
    std::string name;
    while (std::getline(names, name, ',')) {
      samediff::Engine engine = samediff::ENGINE_ANY;
      if (name.empty() || !samediff::tryParseEngineName(name, engine)) continue;
      const std::string lane = eagerLaneOfHelperEngine(engine);
      if (!lane.empty()) out << "HELPER_ENGINE_LANE " << name << " " << lane << "\n";
    }
  }
  // The fold order (FoldUlpBounds.h FoldOrder, ADR-0184 decision 5), the sibling of the contraction block above: who
  // orders an engine's fold (a reduction, a normalization row, a pooling or LRN window, the T steps of a recurrence),
  // read off the registrations, never a hand-maintained engine table. Read by FoldUlp.java (platform-tests).
  // FOLD_FAMILY lists the family vocabulary. ENGINE_FOLD_ORDER: each registered lane's, from its own tensor table's
  // REDUCE token; NATIVE_FOLD_ORDER: native's on this artifact. Two folds owe each other their bits only when both are
  // FRAMEWORK (a RECURRENCE also needs its steps' contraction orders to); every other pair is held to the envelope
  // FOLD_ULP_CEILING states, the worst-case reassociation envelope at two fold lengths per (family, dtype), the last
  // the measurement corpus length. FOLD_ROW states which catalog row belongs to which family, read off the row's own
  // structural facts (its norm, reduce, convolution or recurrence expansion, or the shape of its reduction triple),
  // never off its name.
  {
    const std::streamsize previousPrecision = out.precision(std::numeric_limits<double>::max_digits10);
    for (const FoldFamily family : foldFamilies()) out << "FOLD_FAMILY " << foldFamilyName(family) << "\n";
    for (const RegisteredLaneTables& lane : registeredLaneTables()) {
      if (lane.tensorPrimitive == nullptr) continue;
      out << "ENGINE_FOLD_ORDER " << lane.engine << " " << foldOrderName(laneFoldOrder(lane)) << "\n";
    }
    out << "NATIVE_FOLD_ORDER " << foldOrderName(nativeFoldOrder()) << "\n";
    for (const FoldFamily family : foldFamilies()) {
      for (const DataType type : contractionOutputTypes()) {
        for (const FoldCeilingPoint& point : foldCeilingPoints(family)) {
          out << "FOLD_ULP_CEILING " << foldFamilyName(family) << " " << DataTypeUtils::asString(type) << " "
              << static_cast<long long>(point.n) << " " << point.aux << " "
              << foldCeilingUlp(family, type, point.n, point.aux) << "\n";
        }
      }
    }
    // The fold family of each registry row: the one structural mapping (FoldFamilyOfRow.h).
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      FoldFamily family = FoldFamily::SUM;
      if (foldFamilyOfRow(*row, &family)) out << "FOLD_ROW " << row->name << " " << foldFamilyName(family) << "\n";
    }
    out.precision(previousPrecision);
  }
  // ADR-0141/ADR-0159 eager-vendor numerics facts: the eager-delegation counterpart of
  // ENGINE_FMA_POLICY/CONTRACT_ROW_ULP above, for a `lane == null` row
  // (DelegationCatalogParityTest) that instead resolves through a DELEGATE-route
  // ProgramApiMapping (KernelTemplates.h) rather than a compiled lane --
  // KernelCatalogComparison's `lane == null` branch reads these the same way it reads the two
  // kinds of line above, keyed by the vendor's own DeviceProfile::engine string (e.g. "oneDNN",
  // the exact value DelegationCatalogParityTest already carries end to end as its own `device`
  // parameter) instead of LaneUnderTest.coverageEngineName. Per (device, row), never per
  // `device` alone (ENGINE_FMA_POLICY's own per-engine grain): unlike a lane's one compiler
  // backend, two DELEGATE rows on the SAME vendor device are two independent black-box
  // primitives and may legitimately declare different facts. Every approximate mapping runs, so
  // its COVERAGE_DELEGATION_ULP bound is always reported.
  for (const DelegationNumericsFactEntry& entry : derivedDelegationNumericsFacts()) {
    out << "COVERAGE_DELEGATION_FMA_POLICY " << entry.device << " " << entry.row << " "
        << fmaPolicyName(entry.fmaPolicy) << "\n";
    if (!entry.preservesSubnormals)
      out << "COVERAGE_DELEGATION_SUBNORMAL_FLUSH " << entry.device << " " << entry.row << "\n";
    // A vendor fold that rounds more often after its fold than its family's count (FoldUlpBounds.h) declares its
    // own count; the fold envelope comparing it with native takes the larger per side (FoldUlp.java).
    if (entry.foldEpilogueRoundings > 0)
      out << "COVERAGE_DELEGATION_FOLD_ROUNDINGS " << entry.device << " " << entry.row << " "
          << entry.foldEpilogueRoundings << "\n";
    // What the vendor computes differently from native, one line per declared fact (VendorEdgeFacts.h), read by
    // platform-tests' VendorEdgeContract.
    for (const VendorEdgeFact& fact : entry.vendorEdges) appendVendorEdgeLine(out, entry.device, entry.row, fact);
    if (entry.approximateTranscendental) {
      // The rows whose bound is a vendor's own declared figure, one line each: the inventory of vendor gaps
      // (ADR-0157 "Numerics"), read beside the TRANSCENDENTAL_ULP lines that state each figure's source.
      const bool vendorEvaluated = entry.transcendentalEvaluator != TranscendentalEvaluator::EXACT;
      if (vendorEvaluated)
        out << "COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR " << entry.device << " " << entry.row << " "
            << transcendentalEvaluatorName(entry.transcendentalEvaluator) << "\n";
      // An evaluator that declares no bound for any (op, dtype) has never been measured (ACL_NEON: delegated by
      // user ruling 2026-11-25, no ARM runner). Its rows are stated as untested, one line each, never given
      // another evaluator's bound. An evaluator that declares bounds elsewhere (ONEDNN_ELTWISE) keeps a
      // boundless row strict, as before.
      bool evaluatorDeclaresAnyBound = false;
      if (vendorEvaluated) {
        for (const ExprOp op : transcendentalOps())
          for (const DataType type : transcendentalOutputTypes())
            if (declaredTranscendentalUlp(entry.transcendentalEvaluator, op, type).declared())
              evaluatorDeclaresAnyBound = true;
        if (!evaluatorDeclaresAnyBound)
          out << "COVERAGE_DELEGATION_UNTESTED " << entry.device << " " << entry.row << " "
              << transcendentalEvaluatorName(entry.transcendentalEvaluator) << "\n";
      }
      const KernelSpec* delegatedRow = KernelSpecRegistry::getInstance().find(entry.row);
      // Set below for a program compared on an absolute scale, the one place a leaf's absolute component is read.
      bool absoluteMetric = false;
      const auto graphBound = [&](const ExprGraph& graph) {
        return vendorEvaluated ? delegationVendorUlpBound(graph, entry.transcendentalEvaluator, absoluteMetric)
                               : composedTranscendentalUlpBound(graph);
      };
      double bound = 0.0;
      NormProgram program;
      if (delegatedRow != nullptr && delegatedRow->hasBody && (!vendorEvaluated || evaluatorDeclaresAnyBound)) {
        bound = graphBound(delegatedRow->body);
      } else if (delegatedRow != nullptr && vendorEvaluated && evaluatorDeclaresAnyBound &&
                 delegatedNormProgram(*delegatedRow, program)) {
        // A normalization row states its math as a NormProgram, not a body (softmax, log_softmax, lrn): under a
        // vendor evaluator that declares bounds, its share is the program's, chained pass by pass, in its fold
        // family's metric. An EXACT-evaluated program row states nothing here: it runs no declared vendor leaf,
        // and a composed figure would describe the shared compositions the vendor never runs.
        FoldFamily family = FoldFamily::SUM;
        absoluteMetric = foldFamilyOfRow(*delegatedRow, &family) &&
                         (family == FoldFamily::LOG_SOFTMAX || family == FoldFamily::LOGSUMEXP);
        bound = normProgramUlpBound(program, graphBound, absoluteMetric);
      }
      if (bound > 0.0)
        out << "COVERAGE_DELEGATION_ULP " << entry.row << " " << entry.device << " " << bound << "\n";
    }
  }
  // A lane fusion rule's declared vendor edges (LaneFusionEdges.h), on the DELEGATE line above with the lane's engine
  // as the device: one line per fact for every row a dispatch of which can reach the rule.
  for (const LaneFusionEdges& rule : registeredLaneFusionEdges()) {
    if (rule.reachesRow == nullptr) continue;
    for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
      if (!rule.reachesRow(*row)) continue;
      for (const VendorEdgeFact& fact : rule.facts) appendVendorEdgeLine(out, rule.engine, row->name, fact);
    }
  }
  out << "primitivePolicy probes=scalar,simt,missing-policy,every-node,compare-child,scalar-storage,repeat-prefix\n";
  out << "gridFinish probes=tuple-offsets,ordered-stripes,identity-padding,all-state-members,scalar-broadcast,simt-graph,simt-grandchildren\n";
  // Query-only metadata for the existing report ABI. This is neither registry
  // mutation nor startup/backend-legalization generation, and proves no lowering.
  for (int ordinal = static_cast<int>(ExprOp::INPUT); ordinal < kExprOpCount; ++ordinal) {
    const auto op = static_cast<ExprOp>(ordinal);
    out << "exprOp ordinal=" << ordinal << " name=\"" << exprOpName(op)
        << "\" arity=" << exprOpArity(op)
        << " boolean=" << (exprOpIsBooleanProducing(op) ? 1 : 0) << "\n";
  }
  // ADR-0166: the type-promotion join and the per-type accumulator policy, for every
  // ordered pair / every one of the 15 arithmetic DataTypes (BOOL, 8 integer types, 6
  // float types -- ElementTypeTable's kElementKindCount domain minus NONE).
  // TypePromotionJoinConsistencyTest (platform-tests) parses these lines and cross-checks
  // them against Java's DataType.resultType()/accumulator().
  for (int kindOfA = 1; kindOfA < kElementKindCount; ++kindOfA) {
    const DataType a = dataTypeOf(static_cast<ElementKind>(kindOfA));
    for (int kindOfB = 1; kindOfB < kElementKindCount; ++kindOfB) {
      const DataType b = dataTypeOf(static_cast<ElementKind>(kindOfB));
      out << "promote policy=RESULT_TYPE a=" << DataTypeUtils::asInt(a) << " b=" << DataTypeUtils::asInt(b)
          << " result=" << DataTypeUtils::asInt(DataTypeUtils::resultType(a, b)) << "\n";
    }
    out << "promoteUnary policy=ACCUMULATOR a=" << DataTypeUtils::asInt(a)
        << " result=" << DataTypeUtils::asInt(DataTypeUtils::accumulatorType(a)) << "\n";
  }
#if HAVE_ONEDNN
  // The oneDNN LAYOUT/1 copy facts (onednnLayoutCopyFacts.h): every copy the layout rows run, measured over special
  // values at each operand's own element and through the byte carrier, with the implementation oneDNN chose for
  // each primitive. OneDnnLayoutCopyFactsTest (platform-tests) reads the ONEDNN_LAYOUT_COPY lines.
  out << sd::ops::platforms::oneDnnLayoutCopyFactsReport();
#endif
  appendStridedConstructorSpanLines(out);
  out << formatCatalogRowTypingReport(runCatalogRowTypingReport());
}
}  // namespace

std::string formatKernelSpecCatalogInventory() {
  std::ostringstream out;
  appendKernelSpecCatalogInventory(out, KernelSpecRegistry::getInstance().indexReport());
  return out.str();
}

std::string formatKernelSpecCatalogReport(const std::vector<KernelSpecCatalogIssue>& issues) {
  size_t specCount = 0;
  const auto indexReport = KernelSpecRegistry::getInstance().indexReport(&specCount);
  std::ostringstream out;
  out << "KernelSpec catalog cross-check: " << issues.size() << " issue(s), "
      << specCount << " spec(s) checked\n";
  for (const auto& issue : issues) {
    out << "  [" << issue.kind << "] " << issue.specName;
    if (issue.lookupName != issue.specName) out << " (as '" << issue.lookupName << "')";
    out << ": " << issue.detail << "\n";
  }
  appendKernelSpecCatalogInventory(out, indexReport);
  return out.str();
}

}  // namespace kernelspec
}  // namespace sd
