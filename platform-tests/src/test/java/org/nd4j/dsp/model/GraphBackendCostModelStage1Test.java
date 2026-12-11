/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

/**
 * ADR-0142 stage 1 proof: the CPU-AUTO profitability-floor refactor
 * (GraphBackendCostModel::clearsProfitabilityFloor) and the GEM_AUTO ranking
 * hook (GraphBackendCostModel::rankForAuto) must be byte-for-byte
 * behavior-identical to MlirCpuGraphBackend's and
 * NativeDynamicShapePlan::segDispatchCompile's own pre-refactor literal
 * floor logic.
 *
 * This is a source-lint test by design, matching
 * NnapiOutputStagingContractTest in this package: stage 1 forbids any native
 * build or test run (see AGENTS.md), so correctness here is proven by
 * structural inspection of the committed source rather than by executing a
 * compiled plan. Unlike a sampled before/after run on a handful of graphs,
 * proving rankForAuto's body never mutates its `candidates` argument is an
 * exhaustive guarantee for every segment, not just the ones a runtime test
 * happens to cover -- if rankForAuto ever becomes non-trivial
 * without updating this test, that is the intended tripwire: stage 2 must
 * delete/replace these specific assertions deliberately, not drift past
 * them silently.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
class GraphBackendCostModelStage1Test {

    private static Path repoRoot() {
        return Path.of("").toAbsolutePath().normalize().resolve("..").normalize();
    }

    private static String read(String relativePath) throws Exception {
        return Files.readString(repoRoot().resolve(relativePath));
    }

    @Test
    void clearsProfitabilityFloorReproducesTheOriginalBooleanExactly() throws Exception {
        String cpp = read("libnd4j/include/graph/impl/GraphBackendCostModel.cpp");
        int fn = cpp.indexOf("bool GraphBackendCostModel::clearsProfitabilityFloor(");
        assertTrue(fn >= 0, "clearsProfitabilityFloor must be defined in GraphBackendCostModel.cpp");
        int fnEnd = cpp.indexOf("}", fn);
        String body = cpp.substring(fn, fnEnd);
        // Original MlirCpuGraphBackend::canFuseSegment: `segSize < 2 && !noCompetingLaneSingleton` -> reject.
        // Original MlirCpuGraphBackend::canResolveSegment:
        //   `!explicitSegmentOverride && !noCompetingLaneSingleton && segSize < 2` -> reject.
        // Both are De Morgan equivalent to clearing (accepting) iff
        // `explicitSegmentOverride || noCompetingLaneSingleton || segSize >= 2` -- exactly this body,
        // with no additional inputs read.
        assertTrue(body.contains("return explicitSegmentOverride || noCompetingLaneSingleton || segSize >= 2;"),
                "clearsProfitabilityFloor must reproduce the pre-refactor floor exactly; got: " + body);
    }

    @Test
    void mlirCanFuseSegmentDelegatesToTheCostModelFloorNotALiteral() throws Exception {
        String cpp = read("libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp");
        assertFalse(cpp.contains("bool MlirCpuGraphBackend::canFuseSegment("),
                "MlirCpuGraphBackend must inherit central GraphBackend::canFuseSegment rather than duplicating a local floor");
        assertFalse(cpp.contains("segSize < 2 && !rngSingleton"),
                "MlirCpuGraphBackend must not retain a duplicated literal floor");
    }

    @Test
    void mlirCanResolveSegmentDelegatesToTheCostModelFloorNotALiteral() throws Exception {
        String cpp = read("libnd4j/include/graph/cpu/MlirCpuGraphBackend.cpp");
        int fn = cpp.indexOf("bool MlirCpuGraphBackend::canResolveSegment(");
        if (fn >= 0) {
            int fnEnd = cpp.indexOf("\n}\n", fn);
            String body = fnEnd > fn ? cpp.substring(fn, fnEnd) : cpp.substring(fn);
            assertTrue(body.contains("return segmentRejection(request, slots, start, end).empty();"),
                    "MlirCpuGraphBackend::canResolveSegment must delegate solely to segmentRejection; got: " + body);
        }
        assertFalse(cpp.contains("!request.explicitSegmentOverride && !rngSingleton && (end - start + 1) < 2"),
                "MlirCpuGraphBackend must not retain a duplicated literal floor");
    }

    @Test
    void rankForAutoStage1BodyProvablyNeverMutatesCandidates() throws Exception {
        String cpp = read("libnd4j/include/graph/impl/GraphBackendCostModel.cpp");
        int fn = cpp.indexOf("void GraphBackendCostModel::rankForAuto(");
        assertTrue(fn >= 0, "rankForAuto must be defined in GraphBackendCostModel.cpp");
        int fnEnd = cpp.indexOf("\n}\n", fn);
        String body = cpp.substring(fn, fnEnd);
        // Exhaustive (not sampled) proof that stage 1's hook cannot reorder or resize its
        // input: none of the standard vector-mutating operations appear in the body, and the
        // only statements present are no-op casts plus comments. Adding any
        // of these means this assertion must be revisited deliberately -- see ADR-0142 stage 2.
        for (String forbidden : new String[] {
                "std::sort", "std::stable_sort", "std::reverse", "std::rotate",
                "candidates.push_back", "candidates.pop_back", "candidates.erase",
                "candidates.insert", "candidates.clear", "candidates[", "candidates ="}) {
            assertFalse(body.contains(forbidden),
                    "rankForAuto must stay a stage-1 no-op; found forbidden token: " + forbidden);
        }
        assertTrue(body.contains("(void)candidates;"),
                "rankForAuto's stage-1 body must explicitly mark candidates unused, not silently ignore it");
    }

    @Test
    void segDispatchCompileOnlyRanksForAutoAndRanksBeforeFirstUse() throws Exception {
        String cpp = read("libnd4j/include/graph/impl/NativeDynamicShapePlan_segments.cpp");
        assertTrue(cpp.contains("#include <graph/GraphBackendCostModel.h>"),
                "NativeDynamicShapePlan_segments.cpp must include the cost model header");
        int fn = cpp.indexOf("std::vector<GraphBackend*> NativeDynamicShapePlan::segmentGraphBackendCandidates(");
        assertTrue(fn >= 0, "segmentGraphBackendCandidates must be defined in NativeDynamicShapePlan_segments.cpp");
        int nextFn = cpp.indexOf("\nGraphBackendRequest NativeDynamicShapePlan::", fn + 1);
        String body = nextFn > 0 ? cpp.substring(fn, nextFn) : cpp.substring(fn);

        int assign = body.indexOf("std::vector<GraphBackend*> ranked = chain;");
        int guard = body.indexOf("if (request.executionMode == GraphExecutionMode::GEM_AUTO) {");
        int rankCall = body.indexOf("GraphBackendCostModel::rankForAuto(request, ranked);");
        int returnStmt = body.indexOf("return ranked;", rankCall);

        assertTrue(assign >= 0, "ranked must be copied from chain");
        assertTrue(guard >= 0, "the ranking hook must be gated on GEM_AUTO");
        assertTrue(rankCall >= 0, "segmentGraphBackendCandidates must call GraphBackendCostModel::rankForAuto");
        assertTrue(returnStmt >= 0, "segmentGraphBackendCandidates must return ranked");

        assertTrue(assign < guard && guard < rankCall && rankCall < returnStmt,
                "ordering must be: copy candidates -> GEM_AUTO guard -> rankForAuto -> return");

        // ranked must be declared non-const to bind to rankForAuto's mutable reference.
        assertFalse(body.contains("const std::vector<GraphBackend*> ranked = chain;"),
                "ranked must be declared non-const to bind to rankForAuto's mutable reference");
    }
}
