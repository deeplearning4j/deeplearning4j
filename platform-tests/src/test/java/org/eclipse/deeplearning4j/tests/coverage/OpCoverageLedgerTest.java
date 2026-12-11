/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.tests.coverage;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.SharedCatalogReport;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpCoverageLedgerBridge;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.util.HashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0151 section 3: exercises the native op-coverage execution ledger directly, through
 * the same {@link NativeOps} entry points {@link OpCoverageLedgerExtension} calls
 * ({@link OpCoverageLedgerBridge#setEnabled}/{@code opCoverageLedgerDrainJson}), rather than
 * relying on that extension's class/test lifecycle timing. Cross-checks every recorded
 * cell's identity/dtype/lane against the loaded artifact's own coverage census
 * ({@code kernelSpecCatalogReport}, the same registry {@link OpBackendCoverageCensusTest}
 * exports), so a ledger cell can never silently name a key the census does not enumerate.
 */
@Tag(TagNames.FULL_CI)
public class OpCoverageLedgerTest {

    private static final Set<String> LEDGER_MODES = Set.of("EMIT", "SUPPLY", "NATIVE");

    private NativeOps nativeOps;
    private boolean dspWasEnabled;
    private boolean ledgerWasEnabled;

    @BeforeEach
    public void setUp() {
        nativeOps = Nd4j.getNativeOps();
        dspWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        // OpCoverageLedgerExtension enables recording once per fork when nd4j.coverage.dir is
        // set; restoring (not clearing) the flag keeps the rest of that fork recording.
        ledgerWasEnabled = nativeOps.opCoverageLedgerIsEnabled();
        nativeOps.opCoverageLedgerDrainJson();  // discard residue from an earlier test in this fork
        OpCoverageLedgerBridge.setEnabled(nativeOps, true);
    }

    @AfterEach
    public void tearDown() {
        OpCoverageLedgerBridge.setEnabled(nativeOps, ledgerWasEnabled);
        nativeOps.opCoverageLedgerDrainJson();
        InferenceSession.setDynamicShapePlanEnabled(dspWasEnabled);
    }

    @Test
    public void recordsNativeAndLaneExecutionMatchingTheCensus() throws IOException {
        // 1. Slot-by-slot / pure native: DSP off, so "add" runs through DeclarableOp::execute()
        //    directly with no compiled lane involved.
        InferenceSession.setDynamicShapePlanEnabled(false);
        INDArray result;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.var("x", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2));
            SDVariable y = sd.var("y", Nd4j.createFromArray(new float[]{5f, 6f, 7f, 8f}).reshape(2, 2));
            SDVariable z = x.add(y);
            result = z.eval();
        }
        assertEquals(Nd4j.createFromArray(new float[]{6f, 8f, 10f, 12f}).reshape(2, 2), result);

        // 2. AUTO mode, DSP on: may compile "add" onto whatever lane this artifact admits, or
        //    decline back to native -- both are valid, and either way "add" is recorded below.
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.var("x", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2));
            SDVariable y = sd.var("y", Nd4j.createFromArray(new float[]{5f, 6f, 7f, 8f}).reshape(2, 2));
            SDVariable z = x.add(y);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            z.eval();
        }

        ObjectMapper mapper = new ObjectMapper();
        JsonNode cells = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        assertTrue(cells.isArray() && cells.size() > 0, "expected recorded cells, got: " + cells);

        boolean sawNativeAdd = false;
        for (JsonNode cell : cells) {
            if ("native".equals(cell.path("lane").asText()) && cell.path("identity").asText().endsWith("/add")) {
                sawNativeAdd = true;
                assertEquals("NATIVE", cell.path("mode").asText());
                assertTrue(cell.path("executed").asInt() > 0);
            }
        }
        assertTrue(sawNativeAdd, "expected a native/add cell in: " + cells);

        // Cross-check every recorded cell against the same artifact's own census: a cell the
        // ledger names must be a cell (or native identity/dtype) the census also enumerates. The census is the
        // catalog report's export document: batch-shared when run_test_batch.sh wrote it (SharedCatalogReport,
        // verified against this JVM's dispatch state), rendered here otherwise.
        {
            JsonNode census = mapper.readTree(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.EXPORT));

            Set<String> nativeIdentityDtypes = new HashSet<>();
            for (JsonNode identity : census.path("identities")) {
                String key = identity.path("identity").asText();
                String mask = identity.path("nativeDtypeMask").asText("-");
                if (mask.isEmpty() || "-".equals(mask)) {
                    nativeIdentityDtypes.add(key + "|NONE");
                } else {
                    for (String dtype : mask.split(",")) {
                        nativeIdentityDtypes.add(key + "|" + dtype);
                    }
                }
            }
            Set<String> laneCells = new HashSet<>();
            for (JsonNode cell : census.path("cells")) {
                // Keyed rows (e.g. cast: BOOL>I64) are enumerated per (input, output)
                // pair in census.cells rather than as single base dtypes in nativeDtypeMask.
                nativeIdentityDtypes.add(cell.path("identity").asText() + "|" + cell.path("dtype").asText());
                if (cell.path("declared").asBoolean(false)) {
                    laneCells.add(cell.path("lane").asText() + "|" + cell.path("identity").asText() + "|"
                            + cell.path("dtype").asText());
                }
            }

            for (JsonNode cell : cells) {
                String lane = cell.path("lane").asText();
                String identity = cell.path("identity").asText();
                String dtype = cell.path("dtype").asText();
                if ("native".equals(lane)) {
                    assertTrue(nativeIdentityDtypes.contains(identity + "|" + dtype),
                            "ledger recorded native/" + identity + "/" + dtype
                                    + " but the census enumerates no such native identity/dtype");
                } else {
                    assertTrue(laneCells.contains(lane + "|" + identity + "|" + dtype),
                            "ledger recorded " + lane + "/" + identity + "/" + dtype
                                    + " but the census declares no such lane cell");
                }
            }
        }
    }

    @Test
    public void recordsFailedNativeOpExecutionWithItsMessage() throws IOException {
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            // "a" is rank 2 but not square: solve's DECLARE_SHAPE_FN never checks this (it just
            // copies "b"'s shape -- see libnd4j/include/ops/declarable/generic/linalg/solve.cpp),
            // so execution reaches CUSTOM_OP_IMPL(solve, ...)'s own REQUIRE_TRUE square-matrix
            // check and throws from inside the op body itself, not from shape inference.
            SDVariable a = sd.var("a", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f}).reshape(2, 3));
            SDVariable b = sd.var("b", Nd4j.createFromArray(new float[]{1f, 2f}).reshape(2, 1));
            SDVariable z = sd.linalg().solve(a, b);
            assertThrows(RuntimeException.class, z::eval);
        }

        ObjectMapper mapper = new ObjectMapper();
        JsonNode cells = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        boolean sawFailedSolve = false;
        for (JsonNode cell : cells) {
            if ("native".equals(cell.path("lane").asText()) && cell.path("identity").asText().endsWith("/solve")) {
                sawFailedSolve = true;
                assertTrue(cell.path("failed").asInt() > 0, "expected a failed solve execution, got: " + cell);
                assertTrue(!cell.path("failure").asText("").isEmpty(),
                        "expected a non-empty failure message, got: " + cell);
            }
        }
        assertTrue(sawFailedSolve, "expected a failed native/solve cell in: " + cells);
    }

    @Test
    public void recordsShapeFunctionFailureBeforeExecution() throws IOException {
        // ADR-0151 section 3: a throw out of shape inference, before
        // DeclarableOp::execute()'s own try/catch, must still be recorded failed -- not just a
        // throw from inside the op body (recordsFailedNativeOpExecutionWithItsMessage above
        // covers that case; this one exercises the OpCoveragePrepGuard added for the gap).
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            // 6 elements reshaped to a shape holding 5: reshape's own DECLARE_SHAPE_FN
            // REQUIRE_TRUE (libnd4j/include/ops/declarable/generic/shape/reshape.cpp, "lengths
            // before and after reshape should match") rejects the length mismatch inside
            // prepareOutputs(), before validateAndExecute() ever runs.
            SDVariable x = sd.var("x", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f, 5f, 6f}));
            SDVariable z = x.reshape(5);
            assertThrows(RuntimeException.class, z::eval);
        }

        ObjectMapper mapper = new ObjectMapper();
        JsonNode cells = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        boolean sawFailedReshape = false;
        for (JsonNode cell : cells) {
            if ("native".equals(cell.path("lane").asText()) && cell.path("identity").asText().endsWith("/reshape")) {
                sawFailedReshape = true;
                assertTrue(cell.path("failed").asInt() > 0, "expected a failed reshape execution, got: " + cell);
                assertTrue(!cell.path("failure").asText("").isEmpty(),
                        "expected a non-empty shape-function failure message, got: " + cell);
            }
        }
        assertTrue(sawFailedReshape, "expected a failed native/reshape cell (shape-function failure) in: " + cells);
    }

    @Test
    public void recordsLegacyOpExecutedDirectlyThroughNdj4Exec() throws IOException {
        // ADR-0151 section 3: Nd4j.getExecutioner().exec(Op) reaches the
        // native exec* JNI entry points directly (OpCoverageLedgerBridge, wired into
        // NativeOpExecutioner/CudaExecutioner/VulkanExecutioner), never DeclarableOp::execute() --
        // a distinct path from every other test in this class, which all go through SameDiff.
        INDArray x = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2);
        INDArray result = Nd4j.getExecutioner().exec(new ScalarAdd(x, 1.0));
        assertEquals(Nd4j.createFromArray(new float[]{2f, 3f, 4f, 5f}).reshape(2, 2), result);

        ObjectMapper mapper = new ObjectMapper();
        JsonNode cells = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        boolean sawLegacyScalar = false;
        for (JsonNode cell : cells) {
            if ("native".equals(cell.path("lane").asText()) && cell.path("identity").asText().startsWith("legacy/")
                    && "NATIVE".equals(cell.path("mode").asText())) {
                sawLegacyScalar = true;
                assertTrue(cell.path("executed").asInt() > 0, "expected an executed legacy cell, got: " + cell);
            }
        }
        assertTrue(sawLegacyScalar,
                "expected a legacy/ native cell from Nd4j.getExecutioner().exec(ScalarAdd) in: " + cells);
    }

    @Test
    public void recordsSupplyModeWhenTheArtifactHasASupplierLane() throws IOException {
        // ADR-0151 section 3 item 3: mode must come from the compiled
        // segment's OWN per-slot compilation audit (GraphSegment.compilationAudit's
        // CompilationAuditEntry.isNativeHandled, set by OpenVINO/ACL/MLX/oneDNN Graph at their
        // own per-slot decisions -- see NativeDynamicShapePlan.cpp's recordSegmentLedgerCells()),
        // not a static "could a region back this slot" eligibility predicate. Not every
        // artifact/graph combination produces a SUPPLY cell (that depends on which lanes are
        // registered and whether any op here lacks an exact lane primitive on this artifact),
        // so the SUPPLY-specific assertions below are conditional on actually observing one --
        // the EMIT-or-SUPPLY sanity check on every lane cell, and the EMIT-only-lane check
        // below, are both unconditional.
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.var("x", Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f}).reshape(2, 2));
            SDVariable y = sd.var("y", Nd4j.createFromArray(new float[]{5f, 6f, 7f, 8f}).reshape(2, 2));
            SDVariable z = x.add(y).mul(x).sub(y);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            z.eval();
        }

        // Lanes with no native-supply mechanism at all (no NativeSlotRegion/equivalent
        // concept): every admitted slot is lane-emitted code, so a cell on one of these lanes
        // must never read SUPPLY, regardless of what artifact/graph combination this runs on.
        Set<String> emitOnlyLanes = new HashSet<>();
        emitOnlyLanes.add("triton");
        emitOnlyLanes.add("nvrtc");
        emitOnlyLanes.add("ptx");
        emitOnlyLanes.add("vulkan");
        emitOnlyLanes.add("cpu_mlir");

        ObjectMapper mapper = new ObjectMapper();
        JsonNode cells = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        boolean sawSupply = false;
        boolean sawEmitOnlyLaneCell = false;
        for (JsonNode cell : cells) {
            String lane = cell.path("lane").asText();
            if ("native".equals(lane)) {
                continue;
            }
            String mode = cell.path("mode").asText();
            assertTrue("EMIT".equals(mode) || "SUPPLY".equals(mode),
                    "lane cell mode must be EMIT or SUPPLY, never hardcoded to one, got: " + cell);
            if (emitOnlyLanes.contains(lane)) {
                sawEmitOnlyLaneCell = true;
                assertEquals("EMIT", mode,
                        "lane '" + lane + "' has no native-supply mechanism; every one of its cells must "
                                + "record EMIT, never SUPPLY, got: " + cell);
            }
            if ("SUPPLY".equals(mode)) {
                sawSupply = true;
                assertTrue(cell.path("executed").asInt() > 0 || cell.path("failed").asInt() > 0,
                        "expected a SUPPLY cell with at least one recorded outcome, got: " + cell);
            }
        }
        if (!sawSupply) {
            // Not a failure: this artifact's registered lanes admitted every op in this graph
            // without needing a native-op-backed region, or no compiled lane was used at all.
            System.out.println("recordsSupplyModeWhenTheArtifactHasASupplierLane: no SUPPLY cell observed "
                    + "on this artifact/graph combination; EMIT-or-SUPPLY sanity check still ran.");
        }
        if (!sawEmitOnlyLaneCell) {
            // Not a failure: this artifact registered none of triton/nvrtc/ptx/vulkan/cpu_mlir,
            // or AUTO mode did not compile this graph onto one of them.
            System.out.println("recordsSupplyModeWhenTheArtifactHasASupplierLane: no triton/nvrtc/ptx/vulkan/"
                    + "cpu_mlir cell observed on this artifact/graph combination; EMIT-only check still ran.");
        }
    }

    @Test
    public void everyRegisteredBackendsDisplayNameResolvesToItsOwnLane() {
        // ADR-0151 section 3 item 3: nativeCoverageLaneNameForBackend()
        // must be total over every backend this artifact actually registers -- this is the
        // native-side round-trip audit (KernelLaneCoverage.cpp) exposed as one JNI call.
        String failures = nativeOps.opCoverageLedgerLaneAudit();
        assertTrue(failures.isEmpty(),
                "lane-name resolution is not total over this artifact's registered backends: " + failures);
    }

    @Test
    public void drainClearsTheLedger() throws IOException {
        execAdd();
        ObjectMapper mapper = new ObjectMapper();
        JsonNode firstDrain = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        assertTrue(firstDrain.isArray() && firstDrain.size() > 0,
                "expected the first drain to carry the recorded add cell, got: " + firstDrain);
        JsonNode secondDrain = mapper.readTree(nativeOps.opCoverageLedgerDrainJson());
        assertTrue(secondDrain.isArray() && secondDrain.size() == 0,
                "a second drain with no new executions must be empty, got: " + secondDrain);
    }

    @Test
    public void disabledRecordingRecordsNothing() throws IOException {
        OpCoverageLedgerBridge.setEnabled(nativeOps, false);
        nativeOps.opCoverageLedgerDrainJson();
        execAdd();
        Nd4j.getExecutioner().exec(new ScalarAdd(Nd4j.create(DataType.FLOAT, 4).assign(1.0), 1.0));
        JsonNode cells = new ObjectMapper().readTree(nativeOps.opCoverageLedgerDrainJson());
        assertTrue(cells.isArray() && cells.size() == 0,
                "no cells may be recorded while the ledger is disabled, got: " + cells);
    }

    @Test
    public void drainedCellsSatisfyTheReporterLedgerSchema() throws IOException {
        execAdd();
        Nd4j.getExecutioner().exec(new ScalarAdd(Nd4j.create(DataType.FLOAT, 4).assign(1.0), 1.0));
        JsonNode cells = new ObjectMapper().readTree(nativeOps.opCoverageLedgerDrainJson());
        assertTrue(cells.isArray() && cells.size() > 0, "expected recorded cells, got: " + cells);
        for (JsonNode cell : cells) {
            assertValidLedgerCell(cell);
        }
    }

    private static void execAdd() {
        INDArray x = Nd4j.create(DataType.FLOAT, 4).assign(1.0);
        INDArray y = Nd4j.create(DataType.FLOAT, 4).assign(2.0);
        INDArray z = Nd4j.create(DataType.FLOAT, 4);
        Nd4j.exec(DynamicCustomOp.builder("add").addInputs(x, y).addOutputs(z).build());
    }

    /** The per-cell checks {@code tools/coverage/op_coverage.py load_ledger} applies to every cell. */
    private static void assertValidLedgerCell(JsonNode cell) {
        assertTrue(cell.isObject(), "ledger cell must be an object: " + cell);
        for (String field : new String[] {"lane", "identity", "dtype", "mode"}) {
            assertTrue(cell.path(field).isTextual() && !cell.path(field).asText().isEmpty(),
                    field + " must be a non-empty string: " + cell);
        }
        assertTrue(LEDGER_MODES.contains(cell.path("mode").asText()), "unknown execution mode: " + cell);
        JsonNode executed = cell.path("executed");
        JsonNode failed = cell.path("failed");
        assertTrue(executed.isIntegralNumber() && executed.asLong() >= 0, "executed must be a count: " + cell);
        assertTrue(failed.isIntegralNumber() && failed.asLong() >= 0, "failed must be a count: " + cell);
        assertTrue(executed.asLong() + failed.asLong() > 0, "a ledger cell must record at least one execution: " + cell);
        JsonNode failure = cell.path("failure");
        assertTrue(failure.isMissingNode() || failure.isTextual(), "failure must be a string: " + cell);
        assertFalse(failed.asLong() > 0 && failure.asText("").isEmpty(),
                "a failed execution must carry its failure reason: " + cell);
    }
}
