/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// ADR-0194 phase-4 witness: the one DSP_DIAG(JIT) event a compiled-artifact cache lookup emits, on every lane and at
// every tier it consults (coordinator rulings 167118a5, 5f7c7d8f):
//
//   ARTIFACT_CACHE engine=<engine> seg[<start>-<end>] <HIT|MISS> tier=<memory|disk> scope=<segment|shared>
//       identity=<hex> artifact=<hex|-> shapeTable=<0|1|-> family=<RowProgramKind|MAP_FOLD|RANGE|DELEGATED|->
//       [reason=<why>]
//
// identity is the key the lookup actually used. artifact is the part of that key a parity pair compares: the key with
// every plan- or segment-instance field left out, or "-" when nothing is compared. scope is SHARED when an entry may
// have been made by another plan or process (a process-wide or disk cache) and SEGMENT when only the looking-up
// segment makes its entries. shapeTable is 1 when a member of the segment's program reads its extents from a
// SHAPE_TABLE (the only extent-independence a dispatch states), 0 when none does, "-" when the lane holds no dispatch
// at that lookup (a hit served before the lane dispatches; the miss that built the entry carries it). A MISS that
// found an entry and rejected it names why (reason=).
//
// The event only observes. It is formatted only while DSP_DIAG(JIT) records; every witness function returns at once
// otherwise, and a lane builds the program it passes only under artifactCacheWitnessEnabled(). It reads only values
// the lookup already holds -- it computes no identity of its own, syncs nothing, allocates no device memory and calls
// no accessor that can migrate a buffer (INC-a446361bea71). It replaces each lane's earlier ad-hoc hit/miss line; a
// lane never emits a second line for the same lookup.
//
// The compared artifact of each lane, with every key field it leaves out and why that field is instance-scoped and
// not extent-scoped (the one per-lane list; the witness functions below implement exactly it):
//   - The shape key is left out on every central lane: computeSegmentShapeKey folds the plan-local start and end slot
//     into its one hash, so its extent content cannot be split from those positions. Each lane's artifact restates
//     that content (the boundary operands' layouts) through a field of its own key, named per lane.
//   - startSlot / endSlot: positions in one plan's slot table.
//   - segmentInstance / the owning GraphSegment: the live segment that owns a per-segment entry.
//   - deviceId: which device the module is loaded on, not what it computes.
//   - an argument's sourceIndex: a plan-local external-input or output-slot number.
//   - totalSlots: the plan's slot count.
//   cpu_mlir (CompiledBindings, SEGMENT): key = owning segment, shape key, then a variant by arguments and fused
//     binding. artifact = the arguments' roles in order + the fused binding (every argument's layout, the storage
//     relations), which the module is specialised to and which restates the boundary layouts.
//   nvrtc / ptx (JitSegmentCacheKey, SEGMENT): key = start, end, shape key, device profile key, deviceId,
//     segmentInstance; reuse also checks the binding fingerprint and totalSlots. artifact = device profile key +
//     binding fingerprint (jitSegmentBindingFingerprint: everything the module text bakes, every tensor's dtype and
//     shape included).
//   triton (SegmentCacheKey, SEGMENT): key = start, end, shape key, deviceId, graphCapture, segmentInstance,
//     segInternalDtypeHash, dispatch fingerprint. artifact = graphCapture + segInternalDtypeHash
//     (segmentEmissionIdentity: every member operand's layout, boundary included) + dispatch fingerprint.
//   triton_cpu: first the segment's own variants (SEGMENT; key = owning segment + the SegmentCacheKey), then the
//     backend's shared cache (SHARED; key = start, end, shape key, segInternalDtypeHash, dispatch fingerprint).
//     artifact = segInternalDtypeHash + dispatch fingerprint at both.
//   hexagon (SegmentCacheKey, SHARED, then a variant by arguments and fused binding): key = start, end, shape key,
//     segInternalDtypeHash, dispatch fingerprint, compilation policy (runtime compilation allowed, artifact
//     directory). artifact = everything but start, end, shape key and the arguments' sourceIndex.
//   content-addressed caches (Vulkan pipelines and SPIR-V, the Triton disk/override/bundle caches, the NVRTC/PTX disk
//     store): the key is the emitted program's own content, so artifact == identity and nothing is left out.
//   the Triton shared module (SHARED): key = device + content key; artifact = the content key.
//   delegation lanes (onednn_graph, openvino): the vendor graph a segment is translated to bakes every extent, so
//     shapeTable is 0 and nothing is compared (artifact "-").
//   mlx (segment-owned, keyed by owning segment + shape key): its compile holds no dispatch the witness can read at
//     the lookup and its key has no instance-free part, so it is UNMEASURABLE (artifact "-", shapeTable -) by name.

#ifndef LIBND4J_DISPATCH_ARTIFACT_CACHE_WITNESS_H
#define LIBND4J_DISPATCH_ARTIFACT_CACHE_WITNESS_H

#include <graph/FusedKernelAbi.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/RowDispatch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

enum class ArtifactCacheTier : uint8_t { MEMORY, DISK };
enum class ArtifactCacheScope : uint8_t { SEGMENT, SHARED };

// The segment program one lookup is for.
struct ArtifactLookupProgram {
  int startSlot = -1;
  int endSlot = -1;
  // 1, 0, or -1 when the lane holds no dispatch at the lookup.
  int shapeTable = -1;
  // The members' one stage form: rowProgramKindName of their kind, except MAP_FOLD for a MAP with a folding output
  // (kernelExprMapFolds; its folds are stages of their own, ruling d50ace7d(ii)). RANGE when the members' forms
  // differ, DELEGATED for a delegation lane, "-" unknown.
  std::string family = "-";
};

// The program of a central-dispatch segment [startSlot, endSlot] whose members are `members` (null: not held here).
ArtifactLookupProgram artifactLookupProgram(int startSlot, int endSlot, const std::vector<RowDispatch>* members);
// The program of a one-dispatch segment.
ArtifactLookupProgram artifactLookupProgram(int startSlot, int endSlot, const RowDispatch& member);
// The program of the slots a per-slot admission took: dispatches[i] where rejections[i] is empty.
ArtifactLookupProgram admittedArtifactLookupProgram(int startSlot, int endSlot,
                                                    const std::vector<RowDispatch>& dispatches,
                                                    const std::vector<std::string>& rejections);
// The program of a delegation lane's segment: its vendor graph bakes every extent, so shapeTable is 0.
ArtifactLookupProgram delegatedArtifactLookupProgram(int startSlot, int endSlot);

// Whether the witness records: DSP_DIAG(JIT).
bool artifactCacheWitnessEnabled();

// FNV-1a 64 over the fields of a key, rendered as 16 hex digits.
class ArtifactIdentityBuilder {
 public:
  ArtifactIdentityBuilder& add(uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
      hash_ ^= (value >> (byte * 8)) & 0xffu;
      hash_ *= kPrime;
    }
    return *this;
  }
  ArtifactIdentityBuilder& add(const std::string& text) {
    add(static_cast<uint64_t>(text.size()));
    for (unsigned char c : text) {
      hash_ ^= c;
      hash_ *= kPrime;
    }
    return *this;
  }
  std::string hex() const;

 private:
  static constexpr uint64_t kPrime = 1099511628211ULL;
  uint64_t hash_ = 1469598103934665603ULL;
};

// Records one lookup. `missReason` is null unless a MISS found an entry and rejected it.
void recordArtifactCacheLookup(const char* engine, const ArtifactLookupProgram& program, bool hit,
                               ArtifactCacheTier tier, ArtifactCacheScope scope, const std::string& identity,
                               const std::string& artifact, const char* missReason = nullptr);

// One lookup of a content-addressed cache: `key` is the emitted program's own content key, so it is both the identity
// and the artifact. The program is the calling thread's ArtifactLookupScope's.
void witnessContentAddressedLookup(const char* engine, bool hit, ArtifactCacheTier tier, const std::string& key,
                                   const char* missReason = nullptr);
// One lookup of a device-resident module shared by content: key = device + `contentKey`, artifact = `contentKey`.
// The program is the calling thread's ArtifactLookupScope's, its range [startSlot, endSlot] when the scope has none.
void witnessSharedModuleLookup(const char* engine, int startSlot, int endSlot, int deviceId,
                               const std::string& contentKey, bool hit);
// A delegation lane's segment-owned artifact (key = owning segment + shape key) and its shared vendor-model cache
// (key = the model's content hash).
void witnessDelegatedSegmentLookup(const char* engine, const void* owningSegment, int startSlot, int endSlot,
                                   LongType shapeKey, bool hit);
void witnessDelegatedSharedLookup(const char* engine, int startSlot, int endSlot, uint64_t contentHash, bool hit);
// A segment-owned lookup the witness cannot separate (mlx): artifact "-" and shapeTable -, never a pass.
void witnessUnmeasurableSegmentLookup(const char* engine, const void* owningSegment, int startSlot, int endSlot,
                                      LongType shapeKey, bool hit);

// The per-lane lookups of the list above, each given exactly its lane's key fields; [start, end] is the program's.
void witnessCpuMlirLookup(const void* owningSegment, LongType shapeKey, const std::vector<graph::ArgMapping>& arguments,
                          const graph::FusedKernelBinding& binding, const ArtifactLookupProgram& program, bool hit,
                          const char* missReason);
void witnessJitSegmentLookup(const char* engine, LongType shapeKey, const std::string& deviceProfileKey, int deviceId,
                             const void* segmentInstance, LongType bindingFingerprint, int totalSlots,
                             const ArtifactLookupProgram& program, bool hit, const char* missReason);
void witnessTritonSegmentLookup(LongType shapeKey, int deviceId, bool graphCapture, const void* segmentInstance,
                                size_t segInternalDtypeHash, uint64_t dispatchFingerprint,
                                const ArtifactLookupProgram& program, bool hit, const char* missReason);
// `owningSegment` null: the backend's shared cache; otherwise that segment's own variants.
void witnessTritonCpuSegmentLookup(const void* owningSegment, LongType shapeKey, size_t segInternalDtypeHash,
                                   uint64_t dispatchFingerprint, const ArtifactLookupProgram& program, bool hit);
void witnessHexagonSegmentLookup(LongType shapeKey, size_t segInternalDtypeHash, uint64_t dispatchFingerprint,
                                 bool runtimeCompilationAllowed, const std::string& runtimeArtifactDirectory,
                                 const std::vector<graph::ArgMapping>& arguments,
                                 const graph::FusedKernelBinding& binding, const ArtifactLookupProgram& program,
                                 bool hit, const char* missReason);

// The program a lane's segment compile is working on, for lookups made below it by a cache that sees no segment (the
// Vulkan pipeline cache, the JIT disk store, the Triton disk caches). Set on the compiling thread for the scope's
// lifetime and restored on exit; a lookup made on another thread sees none (seg[-1--1], shapeTable -).
class ArtifactLookupScope {
 public:
  ArtifactLookupScope(int startSlot, int endSlot, const std::vector<RowDispatch>* members);
  ArtifactLookupScope(int startSlot, int endSlot, const RowDispatch& member);
  // A program the caller built (only under artifactCacheWitnessEnabled(); an empty one otherwise).
  explicit ArtifactLookupScope(const ArtifactLookupProgram& program);
  ~ArtifactLookupScope();
  ArtifactLookupScope(const ArtifactLookupScope&) = delete;
  ArtifactLookupScope& operator=(const ArtifactLookupScope&) = delete;

 private:
  ArtifactLookupProgram program_;
  const ArtifactLookupProgram* previous_;
};

// The innermost ArtifactLookupScope's program on this thread, or an unknown program.
const ArtifactLookupProgram& currentArtifactLookupProgram();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_ARTIFACT_CACHE_WITNESS_H
