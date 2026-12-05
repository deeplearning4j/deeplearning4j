/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The per-node held-type plan of the KernelExpr walk (ADR-0161; {@code typeExprWalk} in
 * KernelExprTyping.cpp). The plan has no Java entry point of its own: checkComposedExprLane types
 * every body it admits, and a body whose held types have no defined conversion declines under
 * {@code CENTRAL_COMPUTE_TYPE}, which the catalog cross-check reports as one issue per
 * (lane, row, dtype) cell. This class reads that report, so it types every builtin row's body on
 * every registered lane at every dtype the row admits -- the status graphs of
 * {@code kv_scatter_dynamic} (a FLOAT32 BITCAST decode, an INT32 write-once select, an INT32
 * BITCAST encode) among them.
 *
 * <p>What the plan holds for a caller's declared inputs, the two declaration types a caller states
 * them in (raw predicates and held types), its float-walk rule over a SELECT's arms and a
 * comparison's operands, the one cross-check of a lane's value against the plan (emitExpr) and the
 * shared node policy that realizes the plan are exercised by one catalog probe,
 * {@code crossCheckTypedPlan} (KernelSpecConsistency.cpp). It runs in the registration half of the
 * cross-check over the catalog's policy probe lane and reports a failed case as one
 * {@code TYPED_PLAN_REGRESSION} issue whose detail starts with the case's tag; each test below
 * names the cases of one behavior.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelExprTypePlanTest {
    // First line of formatKernelSpecCatalogReport (KernelSpecConsistency.cpp).
    private static final Pattern CHECKED_HEADER = Pattern.compile(
            "^KernelSpec catalog cross-check: (\\d+) issue\\(s\\), (\\d+) spec\\(s\\) checked$", Pattern.MULTILINE);
    // The wording typeExprWalk's rejection starts with (KernelExprTyping.cpp's reject).
    private static final String TYPED_PLAN_REJECTION = "the typed expression plan rejects node";
    // The wording of the float-walk rule's rejection (KernelExprTyping.cpp, TypedPlanWalker::typeNode): a
    // SELECT's arms or a comparison's operands that a float walk decides in two types.
    private static final String FLOAT_WALK_RULE = "are one type in a float walk";
    private static final String CENTRAL_ISSUE = "[CENTRAL_COMPUTE_TYPE]";
    // crossCheckTypedPlan reports a failed case as
    // "  [TYPED_PLAN_REGRESSION] KernelExpr/TypedPlan: <tag>: <what drifted>".
    private static final String PROBE_ISSUE = "[TYPED_PLAN_REGRESSION] KernelExpr/TypedPlan: ";
    // The row whose three status graphs mix a BITCAST result with an INT32 select (KvCacheStageHooks.h).
    private static final String STATUS_ROW = "kv_scatter_dynamic";
    // formatKernelSpecCatalogReport lists a row that carries an ExprGraph body as "spec name=..." and a
    // body-less op-table row as "opRow name=...". kv_scatter_dynamic runs KvCacheStageHooks.h's programs
    // from an op-table row, so it is the second form.
    private static final Pattern STATUS_ROW_LINE =
            Pattern.compile("^(?:spec|opRow) name=\"" + STATUS_ROW + "\" ", Pattern.MULTILINE);

    private static String cachedCatalogReport;
    private static String cachedRegistrationReport;

    // The full catalog report, computed once: every test below reads the same text. Every section, since the plan's
    // rejection wording can surface in any lane admission or probe. Batch-shared when two or more consumer classes
    // run (SharedCatalogReport, ADR-0202 Decision 6); there a failed section throws instead of reading as no line.
    private static synchronized String catalogReport() {
        if (cachedCatalogReport == null) {
            cachedCatalogReport = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
        }
        return cachedCatalogReport;
    }

    // The registration half of the cross-check: the probe's cases run inside it, with no lane sweep.
    private static synchronized String registrationReport() {
        if (cachedRegistrationReport == null) {
            NativeOps nativeOps = Nd4j.getNativeOps();
            cachedRegistrationReport = nativeOps.kernelSpecCatalogRegistrationReport();
        }
        return cachedRegistrationReport;
    }

    private static List<String> linesContaining(String report, String text) {
        List<String> lines = new ArrayList<>();
        for (String line : report.split("\\R")) {
            if (line.contains(text)) {
                lines.add(line);
            }
        }
        return lines;
    }

    /** The registration report, once it is known to have walked spec rows (the probe runs inside that walk). */
    private static String probedRegistrationReport() {
        String report = registrationReport();
        Matcher checked = CHECKED_HEADER.matcher(report);
        assertTrue(checked.find(), report);
        assertTrue(Integer.parseInt(checked.group(2)) > 0, "the registration cross-check walked no spec rows");
        return report;
    }

    /** No probe case tagged with one of {@code tags} failed; with no tag, no probe case of any kind failed. */
    private static void assertProbeCasesPass(String report, String... tags) {
        List<String> failed = new ArrayList<>();
        for (String line : linesContaining(report, PROBE_ISSUE)) {
            if (tags.length == 0) {
                failed.add(line);
                continue;
            }
            for (String tag : tags) {
                if (line.contains(PROBE_ISSUE + tag + ":")) {
                    failed.add(line);
                }
            }
        }
        assertEquals(0, failed.size(), "typed-plan probe case(s) failed:\n" + String.join("\n", failed));
    }

    /**
     * No cell the catalog sweeps is rejected by the typed plan: neither as a CENTRAL_COMPUTE_TYPE
     * issue nor as any other line (a lane-coverage cell, a probe reason) that carries the plan's
     * rejection wording. The cross-check must also have walked rows, or the absence proves nothing.
     */
    @Test
    public void everyCatalogBodyTypes() {
        String report = catalogReport();
        Matcher checked = CHECKED_HEADER.matcher(report);
        assertTrue(checked.find(), report);
        assertTrue(Integer.parseInt(checked.group(2)) > 0, "the catalog cross-check walked no spec rows");

        List<String> rejected = linesContaining(report, TYPED_PLAN_REJECTION);
        assertEquals(0, rejected.size(),
                "the typed expression plan rejected a catalog body (node, op and the two types are in each line):\n"
                        + String.join("\n", rejected));
    }

    /**
     * The status graphs of kv_scatter_dynamic hold one type per graph by construction (the decode and
     * encode BITCASTs flip FLOAT32 <-> INT32 at the record boundary, every value between them is an
     * INT32). The row must be part of the swept catalog, and none of its cells may be a central
     * compute-type issue.
     */
    @Test
    public void statusGraphsOfKvScatterDynamicType() {
        String report = catalogReport();
        assertTrue(STATUS_ROW_LINE.matcher(report).find(),
                "the catalog report does not list the " + STATUS_ROW + " row");
        List<String> central = new ArrayList<>();
        for (String line : linesContaining(report, CENTRAL_ISSUE)) {
            if (line.contains(STATUS_ROW)) {
                central.add(line);
            }
        }
        assertEquals(0, central.size(),
                STATUS_ROW + " has a central compute-type issue:\n" + String.join("\n", central));
    }

    /**
     * A type the caller declares for an INPUT ordinal (ExprInputTypes: a MAP row's per-input
     * conversion, the token key program's FLOAT32 value, a raw predicate's storage) is decided in the
     * plan, and an input the caller states nothing about is not: the verifier judges declared types
     * only.
     */
    @Test
    public void declaredInputTypesAreDecidedInThePlan() {
        assertProbeCasesPass(probedRegistrationReport(), "declared-input-decided");
    }

    /**
     * The float-walk rule: in a float walk a SELECT's arms and a comparison's operands that the plan
     * decides in two types decline under CENTRAL_COMPUTE_TYPE, and only an explicit CONVERT or a
     * computeType scope reconciles them. The cases build the shapes over the policy probe lane: unequal
     * comparison operands, unequal SELECT arms, the same arms reconciled by a CONVERT and by a scoped
     * arm, and the central verifier's verdict (cause and marker) for the unequal arms.
     */
    @Test
    public void floatWalkRuleRejectsUnequalDecidedOperands() {
        assertProbeCasesPass(probedRegistrationReport(),
                "float-walk-compare", "float-walk-select", "float-walk-verifier");
    }

    /**
     * The same rule over every body of the catalog the lane sweep walks: no row on any lane at any
     * dtype pairs two decided types in a SELECT or a comparison, so no cell carries the rule's wording.
     */
    @Test
    public void floatWalkRuleHoldsForEveryCatalogBody() {
        String report = catalogReport();
        Matcher checked = CHECKED_HEADER.matcher(report);
        assertTrue(checked.find(), report);
        assertTrue(Integer.parseInt(checked.group(2)) > 0, "the catalog cross-check walked no spec rows");

        List<String> tripped = linesContaining(report, FLOAT_WALK_RULE);
        assertEquals(0, tripped.size(),
                "a catalog body pairs two decided types in a SELECT or a comparison of a float walk (node, op and the"
                        + " two types are in each line):\n" + String.join("\n", tripped));
    }

    /**
     * The one post-emission cross-check (emitExpr): a lane statement whose value does not hold the
     * type the plan holds its node in throws, naming the node, the op and both types, and the walk
     * converts nothing to hide it; a lane value that does hold the type emits. The cases run through
     * the policy probe lane, whose INPUT statement returns its compute type, with a declared input
     * type that disagrees and one that agrees.
     */
    @Test
    public void crossCheckThrowsOnLaneTypeMismatch() {
        assertProbeCasesPass(probedRegistrationReport(), "cross-check-throws", "cross-check-agrees");
    }

    /**
     * The shared node policy (ScopedComputeNodePolicy) that realizes the plan converts an operand only
     * where its child holds another type than the plan reads it in, and a result only where the lane's
     * own value does not hold the type the plan holds: none for a lane that rescopes, one per scoped
     * node for a lane that does not.
     */
    @Test
    public void nodePolicyConvertsOnlyWhereTheTypesDiffer() {
        assertProbeCasesPass(probedRegistrationReport(), "policy-holds", "policy-converts");
    }

    /**
     * The comparison the cross-check and the policy's result gate share (exprValueHoldsType): exact
     * for floats, tolerant only of a register that cannot tell two types apart.
     */
    @Test
    public void heldTypeComparatorIsExactForFloats() {
        assertProbeCasesPass(probedRegistrationReport(), "held-type-comparator");
    }

    /**
     * The two declarations a caller makes of the values it binds to the walk are two types
     * (ExprRawInputs: a raw predicate's storage type, ExprInputTypes: the type a value is held in),
     * so a call that gives one where the other belongs does not compile. A swap changes the
     * verdict: the per-input types of a SELECT's arms, declared as held inputs, decline under the
     * float-walk rule, and the same types declared as raw predicates are not judged. The case runs
     * both declarations through one admission and one emission over the policy probe lane.
     */
    @Test
    public void declarationTypesAreDistinct() {
        assertProbeCasesPass(probedRegistrationReport(), "declaration-types-distinct");
    }

    /**
     * STORAGE_ROUND (KernelExpr.h: round to the op's storage dtype, then return to compute dtype): an
     * unscoped barrier of a float walk reads its operand in the type the operand holds and holds the
     * walk's compute type, whatever the operand holds -- a DOUBLE-scoped value leaving through it, the
     * shape of affine_grid's coordinate, is held in the compute type, not in DOUBLE. A scoped barrier
     * holds its scope, and the unscoped barrier of an INTEGRAL walk, the identity the walk resolves,
     * holds its operand's type. The emission case runs a lane whose STORAGE_ROUND returns its compute
     * type through the cross-check over a DOUBLE-scoped operand.
     */
    @Test
    public void storageRoundHoldsTheWalkComputeType() {
        assertProbeCasesPass(probedRegistrationReport(), "storage-round-held", "storage-round-scoped",
                "storage-round-integral", "storage-round-emits");
    }

    /** No typed-plan probe case of any kind failed. */
    @Test
    public void typedPlanProbeReportsNoIssue() {
        assertProbeCasesPass(probedRegistrationReport());
    }
}
