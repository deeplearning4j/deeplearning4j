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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0144: data-dependent-extent ops (where_np/NonZero-style; {@code hasDynamicOutputSize()})
 * on compiler lanes as a backend CAPABILITY, independent of CUDA-graph capturability.
 *
 * <p>{@code where_np}'s single-input coordinate form (see {@code where_np.cpp}'s
 * {@code DECLARE_SHAPE_FN}) produces one 1-D INT64 output per condition axis, each of length
 * {@code numOfTrue(condition)} -- a count only known after the condition's VALUES are read, not
 * from its shape alone. OpenVINO lowers this with {@code ov::op::v3::NonZero} +
 * {@code ov::op::v8::Gather} (existing, unmodified lowering); the island's compiled OpenVINO
 * program is shaped once per condition PLACEHOLDER shape, while the actual extent of the
 * where_np output is read back from OpenVINO's own post-inference tensor shape and applied via
 * {@code DynamicOutputResizer} (ADR-0144) -- the only backend-safe way to resize/reallocate a
 * dynamic-output NDArray slot. No fallback to native/slot-by-slot execution and no plan
 * recompilation is required when only the TRUE-count changes across calls with the same
 * condition shape.
 *
 * <p>This test drives the same placeholder shape across four calls with varying true-counts
 * (zero, some, all, zero again), with a {@code castTo(INT32)} downstream consumer in the same
 * graph, and checks: (1) bit-exact agreement with the native eager oracle ({@link
 * Nd4j#where(INDArray, INDArray, INDArray)}) for both the where_np output and its downstream
 * consumer, (2) via {@link DspHandle#segmentCompilationAudit(int)} that OpenVINO itself compiled
 * (not merely natively handled) the where_np op, and (3) that the plan's segment count and
 * compiling backend are identical across all four calls -- i.e. no recompilation was triggered by
 * the changing output extent. CPU/native backend only.
 */
@Tag("dsp")
class DspOpenVinoWhereNpCoordinatesTest {

    private static final int LENGTH = 16;

    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    @Test
    void coordinatesMatchNativeAcrossVaryingTrueCounts() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");

        boolean[][] masks = {
                maskWithTrueAt(),
                maskWithTrueAt(2, 5, 11),
                allTrue(),
                maskWithTrueAt()
        };

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            Integer segmentsAfterFirstCall = null;
            String backendAfterFirstCall = null;
            for (int call = 0; call < masks.length; call++) {
                INDArray condition = Nd4j.create(masks[call], new long[]{LENGTH}, DataType.BOOL);
                INDArray expected = Nd4j.where(condition, null, null)[0];

                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("condition", condition);
                Map<String, INDArray> outputs = sd.output(inputs, "out", "shifted");
                INDArray actual = outputs.get("out");
                INDArray shifted = outputs.get("shifted");

                // where_np's own DECLARE_SHAPE_FN always types the coordinate output(s) INT64,
                // for both the non-empty (vectorShapeInfo) and empty (emptyShapeInfo) cases --
                // Nd4j.where()'s empty-case oracle falls back to Nd4j.dataType() (not
                // necessarily INT64), so the contract is asserted directly rather than against
                // the oracle for the empty case.
                assertEquals(DataType.INT64, actual.dataType(), "call " + call + ": where_np output dtype");
                assertEquals(DataType.INT32, shifted.dataType(), "call " + call + ": downstream cast dtype");

                if (expected.isEmpty()) {
                    assertTrue(actual.isEmpty(), "call " + call + ": expected an empty where_np output");
                    assertTrue(shifted.isEmpty(), "call " + call + ": expected an empty downstream consumer output");
                } else {
                    assertArrayEquals(expected.shape(), actual.shape(), "call " + call + ": where_np output shape");
                    long[] expectedCoords = expected.dup().data().asLong();
                    assertArrayEquals(expectedCoords, actual.dup().data().asLong(),
                            "call " + call + ": where_np coordinates not bit-exact with native");
                    long[] shiftedAsLong = Arrays.stream(shifted.dup().data().asInt())
                            .asLongStream().toArray();
                    assertArrayEquals(expectedCoords, shiftedAsLong,
                            "call " + call + ": downstream cast did not preserve where_np's coordinates");
                }

                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), "call " + call + ": the DSP plan was not compiled");
                String backendForCall = assertOpenVinoCompiledWhereNp(call, handle);
                if (segmentsAfterFirstCall == null) {
                    segmentsAfterFirstCall = handle.numSegments();
                    backendAfterFirstCall = backendForCall;
                } else {
                    assertEquals(segmentsAfterFirstCall.intValue(), handle.numSegments(),
                            "call " + call + ": segment count changed across same-shape calls "
                                    + "(a data-dependent output extent must never force a recompile)");
                    assertEquals(backendAfterFirstCall, backendForCall,
                            "call " + call + ": the compiling backend changed across same-shape calls");
                }
            }
        }
    }

    /**
     * A rank-2 condition: OpenVINO's NonZero yields one [2, count] matrix and the lowering gathers
     * each row into its own coordinate output, which must equal native where_np's per-axis vectors.
     * With no true element native returns a single empty INT64 output, so only output 0 is
     * compared in that case.
     */
    @Test
    void rank2CoordinatesMatchNativePerAxis() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase();
        assumeTrue(backendName.contains("cpu") || backendName.contains("native"),
                "the OpenVINO lane runs on the CPU/native backend");

        boolean[][] masks = {
                maskWithTrueAt(1, 6, 7, 12),
                allTrue(),
                maskWithTrueAt(),
                maskWithTrueAt(0, 15)
        };

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable condition = sd.placeHolder("condition", DataType.BOOL, 4, 4);
            SDVariable[] outs = new WhereNumpy(sd, new SDVariable[]{condition}).outputVariables();
            outs[0].rename("rows");
            outs[1].rename("cols");
            sd.setOutputs("rows", "cols");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int call = 0; call < masks.length; call++) {
                INDArray mask = Nd4j.create(masks[call], new long[]{4, 4}, DataType.BOOL);
                INDArray[] expected = Nd4j.where(mask, null, null);

                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("condition", mask);
                Map<String, INDArray> outputs = sd.output(inputs, "rows", "cols");
                INDArray[] actual = {outputs.get("rows"), outputs.get("cols")};

                if (expected[0].isEmpty()) {
                    assertEquals(DataType.INT64, actual[0].dataType(), "call " + call + ": empty output dtype");
                    assertTrue(actual[0].isEmpty(), "call " + call + ": expected an empty where_np output");
                } else {
                    assertEquals(2, expected.length, "call " + call + ": native coordinate output count");
                    for (int axis = 0; axis < 2; axis++) {
                        assertEquals(DataType.INT64, actual[axis].dataType(), "call " + call + " axis " + axis + ": dtype");
                        assertArrayEquals(expected[axis].shape(), actual[axis].shape(),
                                "call " + call + " axis " + axis + ": shape");
                        assertArrayEquals(expected[axis].dup().data().asLong(), actual[axis].dup().data().asLong(),
                                "call " + call + " axis " + axis + ": coordinates not bit-exact with native");
                    }
                }
                assertOpenVinoCompiledWhereNp(call, sd.dsp());
            }
        }
    }

    private static boolean[] maskWithTrueAt(int... trueIndices) {
        boolean[] mask = new boolean[LENGTH];
        for (int index : trueIndices) {
            mask[index] = true;
        }
        return mask;
    }

    private static boolean[] allTrue() {
        boolean[] mask = new boolean[LENGTH];
        Arrays.fill(mask, true);
        return mask;
    }

    private static SameDiff graph() {
        SameDiff sd = SameDiff.create();
        SDVariable condition = sd.placeHolder("condition", DataType.BOOL, LENGTH);
        SDVariable[] outs = new WhereNumpy(sd, new SDVariable[]{condition}).outputVariables();
        outs[0].rename("out");
        outs[0].castTo("shifted", DataType.INT32);
        sd.setOutputs("out", "shifted");
        return sd;
    }

    /**
     * Every segment's audit (DspHandle#segmentCompilationAudit: compiledByBackend and
     * operations[{slotIndex, opName, wasCompiled, isNativeHandled, reason}]). Returns the
     * compiling backend's name once the where_np op is found compiled (not merely natively
     * handled) by an OpenVINO-owned segment.
     */
    private static String assertOpenVinoCompiledWhereNp(int call, DspHandle handle) {
        StringBuilder audits = new StringBuilder();
        String compilingBackend = null;
        for (int s = 0; s < handle.numSegments(); s++) {
            String auditJson = handle.segmentCompilationAudit(s);
            if (auditJson == null || auditJson.isEmpty()) continue;
            audits.append(auditJson).append('\n');
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
            if (!backend.contains("OpenVINO") || !audit.has("operations")) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                if (!"where_np".equals(op.get("opName").getAsString())) continue;
                boolean compiled = op.get("wasCompiled").getAsBoolean();
                boolean nativeHandled = op.get("isNativeHandled").getAsBoolean();
                assertTrue(compiled && !nativeHandled,
                        "call " + call + ": OpenVINO did not compile where_np as a data-dependent-extent op: " + op);
                compilingBackend = backend;
            }
        }
        assertNotNull(compilingBackend,
                "call " + call + ": no OpenVINO segment compiled where_np. Audits:\n" + audits);
        return compilingBackend;
    }
}
