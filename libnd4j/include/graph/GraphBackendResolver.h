/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_GRAPH_BACKEND_RESOLVER_H
#define LIBND4J_GRAPH_BACKEND_RESOLVER_H

#include <graph/GraphBackend.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <vector>

namespace sd {
namespace graph {

/**
 * Shared resolver for every GraphBackend implementation.
 *
 * The catalog is the build-composition boundary: it lists implementations that
 * were compiled into the binary. All runtime capability and execution-mode
 * policy remains on GraphBackend itself.
 */
class GraphBackendResolver {
 public:
  static std::vector<GraphBackend*> resolve(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& catalog) {
    struct Candidate {
      GraphBackend* backend;
      int priority;
    };

    std::vector<Candidate> candidates;
    candidates.reserve(catalog.size());
    for (size_t i = 0; i < catalog.size(); ++i) {
      GraphBackend* backend = catalog[i];
      if (backend == nullptr || !backend->isAvailable() ||
          !backend->isResolvable(request)) {
        continue;
      }
      candidates.push_back(
          Candidate{backend, backend->resolutionPriority(request)});
    }

    std::stable_sort(
        candidates.begin(), candidates.end(),
        [](const Candidate& lhs, const Candidate& rhs) {
          return lhs.priority > rhs.priority;
        });

    std::vector<GraphBackend*> resolved;
    resolved.reserve(candidates.size());
    for (const auto& candidate : candidates) {
      resolved.push_back(candidate.backend);
    }
    return resolved;
  }

  /**
   * Apply the backend-neutral segment admission contract to a request-level
   * candidate chain. A previously selected backend is tried first when it is
   * still part of the chain; every remaining backend retains resolver order.
   */
  static std::vector<GraphBackend*> resolveSegment(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
      int start, int end, GraphBackend* preferred = nullptr,
      // Set by the caller (which has the complete NativeSlot definition and
      // already knows whether any slot in [start,end] carries
      // OP_TRAIT_DYNAMIC_OUTPUT_SIZE, e.g. where_np/NonZero) rather than
      // inspected here, so this header stays decoupled from NativeSlot's
      // layout. This is the central, backend-neutral safety net for
      // ADR-0144: only a backend whose GraphBackendPlanningPolicy sets
      // supportsDataDependentExtents may admit such a range, regardless of
      // what any individual backend's own canResolveSegment() checks.
      bool rangeHasDataDependentExtent = false) {
    std::vector<GraphBackend*> admitted;
    admitted.reserve(candidates.size());

    auto admit = [&](GraphBackend* backend) {
      if (backend == nullptr ||
          std::find(candidates.begin(), candidates.end(), backend) ==
              candidates.end() ||
          std::find(admitted.begin(), admitted.end(), backend) !=
              admitted.end() ||
          !backend->isAvailable() || !backend->isResolvable(request) ||
          (rangeHasDataDependentExtent &&
           !backend->planningPolicy(request).supportsDataDependentExtents) ||
          !backend->canResolveSegment(request, slots, start, end)) {
        return;
      }
      admitted.push_back(backend);
    };

    admit(preferred);
    for (GraphBackend* backend : candidates) {
      admit(backend);
    }
    return admitted;
  }

  /**
   * Short-circuiting variant of resolveSegment: return the first backend in
   * resolver order (preferred first when still in candidates) that admits
   * [start, end], or nullptr when none does. Avoids probing lower-priority
   * candidates (such as OpenVINO/OneDNN IR probes) when a higher-priority
   * candidate already admits the segment.
   */
  static GraphBackend* resolveFirstAdmitted(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
      int start, int end, GraphBackend* preferred = nullptr,
      bool rangeHasDataDependentExtent = false) {
    auto admits = [&](GraphBackend* backend) -> bool {
      return backend != nullptr &&
             std::find(candidates.begin(), candidates.end(), backend) !=
                 candidates.end() &&
             backend->isAvailable() && backend->isResolvable(request) &&
             (!rangeHasDataDependentExtent ||
              backend->planningPolicy(request).supportsDataDependentExtents) &&
             backend->canResolveSegment(request, slots, start, end);
    };
    if (admits(preferred)) return preferred;
    for (GraphBackend* backend : candidates) {
      if (backend == preferred) continue;
      if (admits(backend)) return backend;
    }
    return nullptr;
  }

  /**
   * Why resolveSegment admits none of the candidates: each one's own reason,
   * "<name>: <reason>", in resolver order and joined by "; ".
   */
  static std::string segmentRejection(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
      int start, int end, bool rangeHasDataDependentExtent = false) {
    std::string joined;
    for (GraphBackend* backend : candidates) {
      if (backend == nullptr) continue;
      std::string reason;
      if (!backend->isAvailable()) {
        reason = "is not available";
      } else if (!backend->isResolvable(request)) {
        reason = "does not resolve this request's execution mode";
      } else if (rangeHasDataDependentExtent &&
                 !backend->planningPolicy(request).supportsDataDependentExtents) {
        reason = "does not support data-dependent output extents "
                 "(where_np/NonZero-style) in this range";
      } else {
        reason = backend->segmentRejection(request, slots, start, end);
      }
      if (reason.empty()) continue;
      if (!joined.empty()) joined += "; ";
      joined += backend->name();
      joined += ": ";
      joined += reason;
    }
    return joined;
  }

  /**
   * Return the resolver-ordered capability set for one operation. This is the
   * backend-neutral primitive used to partition a generic DSP slot stream into
   * ranges with coherent lowering candidates.
   */
  static std::vector<GraphBackend*> resolveSlot(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates, NativeSlot* slots,
      int slotIndex) {
    std::vector<GraphBackend*> admitted;
    admitted.reserve(candidates.size());
    for (GraphBackend* backend : candidates) {
      if (backend == nullptr || !backend->isAvailable() ||
          !backend->isResolvable(request) ||
          !backend->canResolveSlot(request, slots, slotIndex)) {
        continue;
      }
      admitted.push_back(backend);
    }
    return admitted;
  }

  struct LoweringAttempt {
    GraphBackend* backend = nullptr;
    bool succeeded = false;
    bool prerequisitesReady = true;
    std::string prerequisiteFailureReason;
    std::vector<CompilationAuditEntry> audit;
  };

  struct LoweringResult {
    GraphBackend* backend = nullptr;
    std::vector<LoweringAttempt> attempts;
    GraphBackend* prerequisiteBlockedBackend = nullptr;
    std::string prerequisiteFailureReason;

    bool anyBackendAdmitted() const { return !attempts.empty(); }
    bool succeeded() const { return backend != nullptr; }
    bool prerequisiteBlocked() const {
      return prerequisiteBlockedBackend != nullptr;
    }
  };

  // Kept out of this header: diagnostics resolve KernelSpec identities and
  // bound tensor metadata, never tensor values or device synchronization.
  static SD_LIB_EXPORT std::string compilationFailureMessage(
      const GraphBackend& backend, const GraphBackendRequest& request,
      NativeSlot* slots, int start, int end, NDArray** externalInputs,
      int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
      int totalSlots, const std::vector<CompilationAuditEntry>& audit,
      const std::string& reason);

  // DSP_DIAG(COMPILE) receipt of a lowered segment's kernelspec::segmentEmissionIdentity -- the
  // identity the shared-artifact caches (Triton GPU/CPU, Hexagon) key on -- recorded at lowering
  // time, while the external inputs are live, so a test can assert that two plans lower to one key:
  // "SEGMENT_EMISSION_IDENTITY backend=<name> slots=[a-b] identity=0x<hex>". Hashes only while
  // COMPILE diagnostics are enabled.
  static SD_LIB_EXPORT void recordLoweredSegmentIdentity(
      const GraphBackend& backend, NativeSlot* slots, int start, int end,
      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
      int totalOutputSlots);

  /**
   * Run the single generic admission/lowering boundary used by every platform.
   * Capability declines and pending prerequisites do not start compilation.
   * Once an admitted, ready backend starts, failure is terminal (ADR-0141):
   * neither another backend nor native execution may replace that attempt.
   */
  static LoweringResult lowerSegment(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates, GraphBackend* preferred,
      GraphSegment& segment, NativeSlot* slots, int start, int end,
      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
      int totalOutputSlots, LongType shapeKey, int totalSlots,
      int* requestedOutputSlotIndices, int numRequestedOutputs) {
    LoweringResult result;
    GraphBackend* const firstAdmitted =
        resolveFirstAdmitted(request, candidates, slots, start, end, preferred);
    if (firstAdmitted != nullptr) {
      result.attempts.reserve(1);
      GraphBackend* backend = firstAdmitted;
      for (int attemptIdx = 0; attemptIdx < 1; ++attemptIdx) {
      segment.compilationAudit.clear();
      const auto readiness =
          backend->compilationReadiness(request, slots, start, end);
      if (!readiness.ready) {
        LoweringAttempt attempt;
        attempt.backend = backend;
        attempt.prerequisitesReady = false;
        attempt.prerequisiteFailureReason = readiness.reason;
        result.attempts.push_back(std::move(attempt));
        result.prerequisiteBlockedBackend = backend;
        result.prerequisiteFailureReason = readiness.reason;
        break;
      }
      bool succeeded = false;
      std::string failureReason;
      try {
        succeeded = backend->compileSegment(
            request, segment, slots, externalInputs, numExternalInputs,
            outputSlots, totalOutputSlots, shapeKey, totalSlots,
            requestedOutputSlotIndices, numRequestedOutputs);
      } catch (const std::exception& failure) {
        failureReason = failure.what();
      } catch (...) {
        failureReason = "non-standard exception during admitted compilation";
      }
      // A backend that keeps its audit (Triton) reports it only through
      // getLastCompilationAudit(). The segment still owns the queryable
      // copy, whichever caller lowered it.
      if (segment.compilationAudit.empty()) {
        segment.compilationAudit = backend->getLastCompilationAudit();
      }
      if (!succeeded) {
        if (segment.compilationAudit.empty()) {
          CompilationAuditEntry entry;
          entry.slotIndex = start;
          entry.reason = failureReason.empty()
              ? "compileSegment returned false after admission" : failureReason;
          segment.compilationAudit.push_back(std::move(entry));
        }
        for (auto& entry : segment.compilationAudit) {
          // An unpublished partial artifact did not compile or execute a
          // replacement native supplier for this invocation.
          entry.wasCompiled = false;
          entry.isNativeHandled = false;
        }
      }
      // D3 (ADR-0141 audit propagation): snapshot before
      // clearCompiledGraphBackendArtifact() below, whose body
      // (GraphSegment::clearCompiledGraphBackendArtifact,
      // NativeDynamicShapePlan.h) does `compilationAudit.clear()` as part of
      // discarding the now-invalid cached artifact. Reading
      // segment.compilationAudit *after* that call -- as both attempt.audit
      // and compilationFailureMessage's audit parameter used to -- always
      // observed an empty vector, regardless of backend or decline reason.
      // That is the actual root cause behind every "ADR-0141 admitted
      // compilation failed ... reason=compileSegment returned false after
      // admission" message carrying no per-slot "audit[slot=... ]=..."
      // detail: the real reason (island.declineReason for OpenVINO, or
      // whatever the backend's own getLastCompilationAudit() reported) was
      // computed correctly and then wiped one statement later, every time.
      const std::vector<CompilationAuditEntry> auditSnapshot =
          segment.compilationAudit;
      if (!succeeded) {
        segment.clearCompiledGraphBackendArtifact();
        // Publish the failed attempt's sanitized audit on the segment before throwing so callers inspecting
        // segment.compilationAudit observe the failure record (wasCompiled=false, isNativeHandled=false).
        segment.compilationAudit = auditSnapshot;
      }
      LoweringAttempt attempt;
      attempt.backend = backend;
      attempt.succeeded = succeeded;
      attempt.audit = auditSnapshot;
      result.attempts.push_back(std::move(attempt));
      if (!succeeded) {
        // Publish the failed attempt's audit before throwing. Returning a
        // LoweringResult here lets callers mistake a build defect for a
        // capability decline and execute a different implementation.
        throw std::runtime_error(compilationFailureMessage(
            *backend, request, slots, start, end, externalInputs,
            numExternalInputs, outputSlots, totalOutputSlots, totalSlots,
            auditSnapshot, failureReason));
      }
      recordLoweredSegmentIdentity(*backend, slots, start, end, externalInputs,
                                   numExternalInputs, outputSlots, totalOutputSlots);
      result.backend = backend;
      break;
      }
    }
    return result;
  }

  /**
   * Conservatively combine lifecycle requirements for an ordered fallback
   * chain. The plan must satisfy every prerequisite that may be required by a
   * later candidate, because admission and lowering are segment-specific.
   */
  static GraphBackendPlanningPolicy aggregatePlanningPolicy(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates) {
    GraphBackendPlanningPolicy combined;
    for (GraphBackend* backend : candidates) {
      if (backend == nullptr) continue;
      const auto policy = backend->planningPolicy(request);
      combined.requiresShapePrePass |= policy.requiresShapePrePass;
      combined.requiresSuccessfulShapePrePass |=
          policy.requiresSuccessfulShapePrePass;
      combined.precompileBeforeFirstExecution |=
          policy.precompileBeforeFirstExecution;
      combined.allowsShapeOnlyWarmup |= policy.allowsShapeOnlyWarmup;
      combined.deferCompilationUntilPlanFreeze |=
          policy.deferCompilationUntilPlanFreeze;
      combined.requiresPrecommitFunctionalWarmup |=
          policy.requiresPrecommitFunctionalWarmup;
      combined.requiresCapabilityPartitioning |=
          policy.requiresCapabilityPartitioning;
      combined.requiresCompleteLowering |= policy.requiresCompleteLowering;
      combined.requiresPlatformReplayHandle |=
          policy.requiresPlatformReplayHandle;
      combined.requiresCaptureSafeNativeRanges |= policy.requiresCaptureSafeNativeRanges;
      combined.supportsDataDependentExtents |= policy.supportsDataDependentExtents;
      combined.separateMatrixMultiplySegments |=
          policy.separateMatrixMultiplySegments;
      if (policy.preferredMaxSegmentOps > 0 &&
          (combined.preferredMaxSegmentOps == 0 ||
           policy.preferredMaxSegmentOps <
               combined.preferredMaxSegmentOps)) {
        combined.preferredMaxSegmentOps = policy.preferredMaxSegmentOps;
      }
    }
    return combined;
  }

  /**
   * Conservatively combine runtime controls for an ordered fallback chain.
   * Any candidate may become the selected backend for a concrete segment, so
   * the generic lifecycle honors every requested safety/debug control.
   */
  static GraphBackendExecutionPolicy aggregateExecutionPolicy(
      const GraphBackendRequest& request,
      const std::vector<GraphBackend*>& candidates) {
    GraphBackendExecutionPolicy combined;
    for (GraphBackend* backend : candidates) {
      if (backend == nullptr) continue;
      const auto policy = backend->executionPolicy(request);
      combined.bypassCompiledExecution |= policy.bypassCompiledExecution;
      combined.allowPlatformGraphReplay |= policy.allowPlatformGraphReplay;
      combined.verifyCompiledExecution |= policy.verifyCompiledExecution;
    }
    return combined;
  }
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_BACKEND_RESOLVER_H
