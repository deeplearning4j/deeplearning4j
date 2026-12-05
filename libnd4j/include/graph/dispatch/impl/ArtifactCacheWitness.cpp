/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// ADR-0194 phase-4 witness (ArtifactCacheWitness.h). Each witness function folds exactly the key fields its lane's
// lookup compares into `identity` and the instance-free subset the header's per-lane list names into `artifact`.

#include <graph/DspDiagnostics.h>
#include <graph/dispatch/ArtifactCacheWitness.h>
#include <graph/kernelspec/MapTemplates.h>

#include <cstdio>

namespace sd {
namespace kernelspec {

namespace {

thread_local const ArtifactLookupProgram* tCurrentProgram = nullptr;

const char* tierName(ArtifactCacheTier tier) { return tier == ArtifactCacheTier::DISK ? "disk" : "memory"; }

const char* scopeName(ArtifactCacheScope scope) {
  return scope == ArtifactCacheScope::SHARED ? "shared" : "segment";
}

const char* shapeTableName(int shapeTable) { return shapeTable < 0 ? "-" : (shapeTable == 0 ? "0" : "1"); }

uint64_t pointerWord(const void* pointer) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pointer)); }

uint64_t signedWord(LongType value) { return static_cast<uint64_t>(value); }

// A member's stage form (ruling d50ace7d(ii)): its kind's name, except MAP_FOLD for a MAP with at least one folding
// output (kernelExprMapFolds), whose folds run as stages of their own (appendFoldStages) beside the positions stage.
std::string memberFamily(const RowDispatch& member) {
  if (member.kind == RowProgramKind::MAP)
    for (const KernelExprMapOutput& output : member.map.outputs)
      if (kernelExprMapFolds(output)) return "MAP_FOLD";
  return rowProgramKindName(member.kind);
}

// Folds one member into `program`: its stage form into the family, a SHAPE_TABLE operand into shapeTable.
void addMember(ArtifactLookupProgram& program, const RowDispatch& member, bool first) {
  const std::string family = memberFamily(member);
  if (first) {
    program.shapeTable = 0;
    program.family = family;
  } else if (program.family != family) {
    program.family = "RANGE";
  }
  for (size_t state = 0; state < member.runtimeState.size(); ++state)
    if (runtimeStateContent(member, state) == RuntimeStateContent::SHAPE_TABLE) program.shapeTable = 1;
}

ArtifactLookupProgram rangeOnly(int startSlot, int endSlot) {
  ArtifactLookupProgram program;
  program.startSlot = startSlot;
  program.endSlot = endSlot;
  return program;
}

// The arguments' sourceIndex (instance-scoped) into an identity only.
void addArgumentSources(ArtifactIdentityBuilder& identity, const std::vector<graph::ArgMapping>& arguments) {
  identity.add(static_cast<uint64_t>(arguments.size()));
  for (const graph::ArgMapping& argument : arguments) identity.add(static_cast<uint64_t>(argument.sourceIndex));
}

// The arguments' roles in order and the fused binding (layouts, storage relations): the part of a fused-kernel
// variant the module is specialised to.
void addFusedKernelBinding(ArtifactIdentityBuilder& builder, const std::vector<graph::ArgMapping>& arguments,
                           const graph::FusedKernelBinding& binding) {
  builder.add(static_cast<uint64_t>(arguments.size()));
  for (const graph::ArgMapping& argument : arguments) builder.add(argument.isOutput ? 1u : 0u);
  builder.add(static_cast<uint64_t>(binding.layouts.size()));
  // Each layout through the one identity projection under the binding's record, as the lookup itself compares it
  // (sameCanonicalBindingLayout): one served artifact keeps one identity across ews values (INC-8937b0e9d3c2).
  for (size_t row = 0; row < binding.layouts.size(); ++row) {
    const std::vector<LongType>& layout = binding.layouts[row];
    const std::vector<LongType> words =
        layout.empty() ? layout : graph::canonicalBindingLayout(layout.data(), binding.baked, row);
    builder.add(static_cast<uint64_t>(words.size()));
    for (LongType word : words) builder.add(signedWord(word));
  }
  builder.add(static_cast<uint64_t>(binding.aliasing.size()));
  for (LongType word : binding.aliasing) builder.add(signedWord(word));
}

// The plan-local range of `program` into an identity.
void addRange(ArtifactIdentityBuilder& identity, const ArtifactLookupProgram& program) {
  identity.add(static_cast<uint64_t>(program.startSlot)).add(static_cast<uint64_t>(program.endSlot));
}

}  // namespace

ArtifactLookupProgram artifactLookupProgram(int startSlot, int endSlot, const std::vector<RowDispatch>* members) {
  ArtifactLookupProgram program = rangeOnly(startSlot, endSlot);
  if (members == nullptr) return program;
  for (size_t m = 0; m < members->size(); ++m) addMember(program, (*members)[m], m == 0);
  return program;
}

ArtifactLookupProgram artifactLookupProgram(int startSlot, int endSlot, const RowDispatch& member) {
  ArtifactLookupProgram program = rangeOnly(startSlot, endSlot);
  addMember(program, member, true);
  return program;
}

ArtifactLookupProgram admittedArtifactLookupProgram(int startSlot, int endSlot,
                                                    const std::vector<RowDispatch>& dispatches,
                                                    const std::vector<std::string>& rejections) {
  ArtifactLookupProgram program = rangeOnly(startSlot, endSlot);
  bool first = true;
  for (size_t s = 0; s < dispatches.size(); ++s) {
    if (s < rejections.size() && !rejections[s].empty()) continue;
    addMember(program, dispatches[s], first);
    first = false;
  }
  return program;
}

ArtifactLookupProgram delegatedArtifactLookupProgram(int startSlot, int endSlot) {
  ArtifactLookupProgram program = rangeOnly(startSlot, endSlot);
  program.shapeTable = 0;
  program.family = "DELEGATED";
  return program;
}

bool artifactCacheWitnessEnabled() { return DSP_DIAG_ENABLED(JIT); }

std::string ArtifactIdentityBuilder::hex() const {
  char text[17];
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash_));
  return std::string(text);
}

void recordArtifactCacheLookup(const char* engine, const ArtifactLookupProgram& program, bool hit,
                               ArtifactCacheTier tier, ArtifactCacheScope scope, const std::string& identity,
                               const std::string& artifact, const char* missReason) {
  if (!DSP_DIAG_ENABLED(JIT)) return;
  const char* artifactText = artifact.empty() ? "-" : artifact.c_str();
  if (!hit && missReason != nullptr && missReason[0] != '\0') {
    DSP_DIAG(JIT,
             "ARTIFACT_CACHE engine=%s seg[%d-%d] MISS tier=%s scope=%s identity=%s artifact=%s shapeTable=%s "
             "family=%s reason=%s",
             engine, program.startSlot, program.endSlot, tierName(tier), scopeName(scope), identity.c_str(),
             artifactText, shapeTableName(program.shapeTable), program.family.c_str(), missReason);
    return;
  }
  DSP_DIAG(JIT,
           "ARTIFACT_CACHE engine=%s seg[%d-%d] %s tier=%s scope=%s identity=%s artifact=%s shapeTable=%s family=%s",
           engine, program.startSlot, program.endSlot, hit ? "HIT" : "MISS", tierName(tier), scopeName(scope),
           identity.c_str(), artifactText, shapeTableName(program.shapeTable), program.family.c_str());
}

void witnessContentAddressedLookup(const char* engine, bool hit, ArtifactCacheTier tier, const std::string& key,
                                   const char* missReason) {
  if (!artifactCacheWitnessEnabled()) return;
  recordArtifactCacheLookup(engine, currentArtifactLookupProgram(), hit, tier, ArtifactCacheScope::SHARED, key, key,
                            missReason);
}

void witnessSharedModuleLookup(const char* engine, int startSlot, int endSlot, int deviceId,
                               const std::string& contentKey, bool hit) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactLookupProgram program = currentArtifactLookupProgram();
  if (program.startSlot < 0) {
    program.startSlot = startSlot;
    program.endSlot = endSlot;
  }
  ArtifactIdentityBuilder identity;
  identity.add(static_cast<uint64_t>(deviceId)).add(contentKey);
  recordArtifactCacheLookup(engine, program, hit, ArtifactCacheTier::MEMORY, ArtifactCacheScope::SHARED, identity.hex(),
                            contentKey);
}

void witnessDelegatedSegmentLookup(const char* engine, const void* owningSegment, int startSlot, int endSlot,
                                   LongType shapeKey, bool hit) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  identity.add(pointerWord(owningSegment)).add(signedWord(shapeKey));
  recordArtifactCacheLookup(engine, delegatedArtifactLookupProgram(startSlot, endSlot), hit, ArtifactCacheTier::MEMORY,
                            ArtifactCacheScope::SEGMENT, identity.hex(), std::string());
}

void witnessDelegatedSharedLookup(const char* engine, int startSlot, int endSlot, uint64_t contentHash, bool hit) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  identity.add(contentHash);
  recordArtifactCacheLookup(engine, delegatedArtifactLookupProgram(startSlot, endSlot), hit, ArtifactCacheTier::MEMORY,
                            ArtifactCacheScope::SHARED, identity.hex(), std::string());
}

void witnessUnmeasurableSegmentLookup(const char* engine, const void* owningSegment, int startSlot, int endSlot,
                                      LongType shapeKey, bool hit) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  identity.add(pointerWord(owningSegment)).add(signedWord(shapeKey));
  recordArtifactCacheLookup(engine, rangeOnly(startSlot, endSlot), hit, ArtifactCacheTier::MEMORY,
                            ArtifactCacheScope::SEGMENT, identity.hex(), std::string());
}

void witnessCpuMlirLookup(const void* owningSegment, LongType shapeKey, const std::vector<graph::ArgMapping>& arguments,
                          const graph::FusedKernelBinding& binding, const ArtifactLookupProgram& program, bool hit,
                          const char* missReason) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  identity.add(pointerWord(owningSegment)).add(signedWord(shapeKey));
  addArgumentSources(identity, arguments);
  addFusedKernelBinding(identity, arguments, binding);
  ArtifactIdentityBuilder artifact;
  addFusedKernelBinding(artifact, arguments, binding);
  recordArtifactCacheLookup(kEngineCpuMlir, program, hit, ArtifactCacheTier::MEMORY, ArtifactCacheScope::SEGMENT,
                            identity.hex(), artifact.hex(), missReason);
}

void witnessJitSegmentLookup(const char* engine, LongType shapeKey, const std::string& deviceProfileKey, int deviceId,
                             const void* segmentInstance, LongType bindingFingerprint, int totalSlots,
                             const ArtifactLookupProgram& program, bool hit, const char* missReason) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  addRange(identity, program);
  identity.add(signedWord(shapeKey)).add(deviceProfileKey).add(static_cast<uint64_t>(deviceId));
  identity.add(pointerWord(segmentInstance)).add(signedWord(bindingFingerprint)).add(static_cast<uint64_t>(totalSlots));
  ArtifactIdentityBuilder artifact;
  artifact.add(deviceProfileKey).add(signedWord(bindingFingerprint));
  recordArtifactCacheLookup(engine, program, hit, ArtifactCacheTier::MEMORY, ArtifactCacheScope::SEGMENT, identity.hex(),
                            artifact.hex(), missReason);
}

void witnessTritonSegmentLookup(LongType shapeKey, int deviceId, bool graphCapture, const void* segmentInstance,
                                size_t segInternalDtypeHash, uint64_t dispatchFingerprint,
                                const ArtifactLookupProgram& program, bool hit, const char* missReason) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  addRange(identity, program);
  identity.add(signedWord(shapeKey)).add(static_cast<uint64_t>(deviceId)).add(graphCapture ? 1u : 0u);
  identity.add(pointerWord(segmentInstance)).add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  ArtifactIdentityBuilder artifact;
  artifact.add(graphCapture ? 1u : 0u).add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  recordArtifactCacheLookup(kEngineTriton, program, hit, ArtifactCacheTier::MEMORY, ArtifactCacheScope::SEGMENT,
                            identity.hex(), artifact.hex(), missReason);
}

void witnessTritonCpuSegmentLookup(const void* owningSegment, LongType shapeKey, size_t segInternalDtypeHash,
                                   uint64_t dispatchFingerprint, const ArtifactLookupProgram& program, bool hit) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder identity;
  if (owningSegment != nullptr) identity.add(pointerWord(owningSegment));
  addRange(identity, program);
  identity.add(signedWord(shapeKey)).add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  ArtifactIdentityBuilder artifact;
  artifact.add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  recordArtifactCacheLookup("triton_cpu", program, hit, ArtifactCacheTier::MEMORY,
                            owningSegment != nullptr ? ArtifactCacheScope::SEGMENT : ArtifactCacheScope::SHARED,
                            identity.hex(), artifact.hex());
}

void witnessHexagonSegmentLookup(LongType shapeKey, size_t segInternalDtypeHash, uint64_t dispatchFingerprint,
                                 bool runtimeCompilationAllowed, const std::string& runtimeArtifactDirectory,
                                 const std::vector<graph::ArgMapping>& arguments,
                                 const graph::FusedKernelBinding& binding, const ArtifactLookupProgram& program,
                                 bool hit, const char* missReason) {
  if (!artifactCacheWitnessEnabled()) return;
  ArtifactIdentityBuilder artifact;
  artifact.add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  artifact.add(runtimeCompilationAllowed ? 1u : 0u).add(runtimeArtifactDirectory);
  addFusedKernelBinding(artifact, arguments, binding);
  ArtifactIdentityBuilder identity;
  addRange(identity, program);
  identity.add(signedWord(shapeKey)).add(static_cast<uint64_t>(segInternalDtypeHash)).add(dispatchFingerprint);
  identity.add(runtimeCompilationAllowed ? 1u : 0u).add(runtimeArtifactDirectory);
  addArgumentSources(identity, arguments);
  addFusedKernelBinding(identity, arguments, binding);
  recordArtifactCacheLookup(kEngineHexagon, program, hit, ArtifactCacheTier::MEMORY, ArtifactCacheScope::SHARED,
                            identity.hex(), artifact.hex(), missReason);
}

ArtifactLookupScope::ArtifactLookupScope(int startSlot, int endSlot, const std::vector<RowDispatch>* members)
    : previous_(tCurrentProgram) {
  // Described only while the witness records: a lookup scope costs a compile nothing otherwise.
  if (artifactCacheWitnessEnabled()) program_ = artifactLookupProgram(startSlot, endSlot, members);
  tCurrentProgram = &program_;
}

ArtifactLookupScope::ArtifactLookupScope(int startSlot, int endSlot, const RowDispatch& member)
    : previous_(tCurrentProgram) {
  if (artifactCacheWitnessEnabled()) program_ = artifactLookupProgram(startSlot, endSlot, member);
  tCurrentProgram = &program_;
}

ArtifactLookupScope::ArtifactLookupScope(const ArtifactLookupProgram& program)
    : program_(program), previous_(tCurrentProgram) {
  tCurrentProgram = &program_;
}

ArtifactLookupScope::~ArtifactLookupScope() { tCurrentProgram = previous_; }

const ArtifactLookupProgram& currentArtifactLookupProgram() {
  static const ArtifactLookupProgram kUnknown;
  return tCurrentProgram != nullptr ? *tCurrentProgram : kUnknown;
}

}  // namespace kernelspec
}  // namespace sd
