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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code OneDnnGraphBackend.cpp}'s {@code canFuseSegment} (admission) and
 * {@code buildGraph} (build) must agree on a slot's output-storage dtype: only
 * {@code buildGraph} applies the FLOAT32/BOOL
 * output-storage restriction {@code OneDnnGraphKernelExprLane.cpp}'s {@code oneDnnDtype()}
 * enforces at emission time (no probe-proven-exact NARROW form exists for a bf16/f16-storage
 * output, see that function's own comment). If {@code canFuseSegment} did not apply the same
 * restriction, a {@code matmul(HALF/BFLOAT16) -> add(HALF/BFLOAT16)}
 * segment would report {@code canFuseSegment [..]: anchors=1 mappable=2/2 canFuse=true} and
 * win backend placement over any competing backend, then {@code buildGraph [..]: totalOps=2
 * mappable=0}, compiling zero operations into any real oneDNN partition while still returning
 * {@code CompiledSegment} success -- a 0-partition oneDNN "win" that would starve whichever backend
 * (or plain native/slot-by-slot dispatch) should otherwise take the range.
 *
 * <p>The restriction is factored into one pair of functions,
 * {@code oneDnnResolveSlotOutputType}/{@code oneDnnLaneOutputStorageRejection}
 * (immediately above {@code canFuseSegment} in {@code OneDnnGraphBackend.cpp}), resolvable from
 * either a bound {@code NDArray} (build time) or the plan's own
 * {@code slot.shapeCache.cachedOutputShapes} (admission time, mirroring
 * {@code OpenVinoGraphBackend.cpp}'s {@code resolveSlotOutputDataType}). Both {@code canFuseSegment}
 * and {@code buildGraph} call the identical function, so a HALF/BFLOAT16-output row can never
 * be counted as mapped in one place and rejected in the other: {@code canFuseSegment} credits
 * it as an anchor only (never {@code mappableOps}), which pushes the segment below
 * {@code MIN_MAPPABLE_OPS} and declines it with the existing coverage-floor message -- the SAME
 * truthful decline {@code buildGraph} would reach, so placement moves to the next backend in
 * priority (or to native/slot-by-slot) instead of a dishonest 0-partition oneDNN "win".
 *
 * <p>This is a genuine semantic limit, not a feature gap: {@code OneDnnGraphKernelExprLane.cpp}'s
 * own file-header investigation (a direct probe against this build's real {@code libdnnl.a})
 * tried five distinct fused or
 * direct-dst NARROW (f32-&gt;bf16/f16) forms and found every one unsafe or unsupported (sign-of-zero
 * loss, denormal flushing, schema rejection, partition-fusion failure, or plain non-support); only
 * the WIDEN direction (bf16/f16 input, FLOAT32 output) is mapped and proven exact. No new
 * HALF/BFLOAT16 output lowering is implemented here -- this test only proves admission and build
 * agree on the existing, already-justified decline.
 *
 * <p>Every case uses {@code GraphExecutionMode#AUTO} (never {@code ONEDNN}): strict
 * {@code GEM_ONEDNN} mode routes through {@code canResolveSegment}'s capability-only branch, which
 * bypasses {@code canFuseSegment} entirely (see that method's own comment: "GEM_ONEDNN ... has no
 * competitor -- admission IS execution"), so it cannot exercise an admission/build disagreement.
 * {@link DspHandle#setBackendPriority} biases {@code AUTO} resolution to try the
 * oneDNN Graph backend first -- still through its own {@code canFuseSegment}/{@code canResolveSegment}
 * admission, not a forced bypass -- so the FLOAT case deterministically exercises a real oneDNN
 * compile and the HALF/BFLOAT16 cases deterministically exercise the decline-and-move-on path.
 *
 * <p>Every input is a dyadic rational (k/16 for small integer k), so every product and sum in this
 * M=8,K=16,N=6 contraction is exactly representable in FLOAT32 (and in HALF/BFLOAT16 at the input
 * scale used here) regardless of accumulation order -- the same fixture
 * {@code OneDnnGraphPartitionCountGateTest}/{@code OneDnnGraphMatmulArgumentsTest} use so a
 * storage-rounding regression cannot hide behind a contraction-order tolerance. Bit-exactness is
 * therefore asserted directly against helpers-off native eager execution, regardless of which
 * backend (or plain native dispatch) actually ends up executing the segment.
 */
@Tag("dsp")
class OneDnnGraphOutputStorageAdmissionParityTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final String ONEDNN_BACKEND_NAME = "OneDNN Graph";

    private boolean previousDsp;
    private boolean previousHelpers;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "oneDNN Graph is a CPU/native-backend lane");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN");
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
    }

    /**
     * {@code matmul(dtype) -> add(dtype)}, DSP-routed under {@code AUTO} with the oneDNN Graph
     * backend eligible (and prioritized). FLOAT must see oneDNN actually compile at least one
     * operation into a real partition wherever it claims the segment; HALF/BFLOAT16 must see
     * oneDNN never claim the segment at all. Every case must stay bit-exact with helpers-off
     * native eager execution, whichever backend (or native dispatch) actually ran it.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "HALF", "BFLOAT16"})
    void matmulAddAdmissionAndBuildAgreeOnOutputStorageDtype(DataType dtype) {
        String context = "matmul(" + dtype + ")->add(" + dtype + ")";

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", dyadic(M, K, 7).castTo(dtype));

        INDArray expected;
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff reference = graphFor(dtype)) {
            expected = reference.output(inputs, "out").get("out").dup();
        }

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFor(dtype)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            // DspHandle needs an executor; compile without executing before setting priority.
            sd.compileNativeDynamicShapePlan("out");
            DspHandle handle = sd.dsp();
            handle.setBackendPriority(ONEDNN_BACKEND_NAME);

            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(inputs, "out").get("out"), context);

            assertRawBitExact(expected, actual, dtype, context);
            assertAdmissionBuildAgreement(handle, dtype, context);
        }
    }

    // ── Graph construction ──────────────────────────────────────────────────

    private static SameDiff graphFor(DataType dtype) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, M, K);
        SDVariable w = sd.var("w", dyadic(K, N, 3).castTo(dtype));
        SDVariable bias = sd.var("bias", dyadic(1, N, 11).reshape(N).castTo(dtype));
        SDVariable product = new Mmul(sd, x, w, 1.0, 0.0, false, false).outputVariable();
        product.add(bias).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    // All products and sums below are k/16-scaled dyadic rationals, exactly representable at
    // every intermediate step in FLOAT32, HALF and BFLOAT16 alike, so accumulation order never
    // matters -- see the class Javadoc.
    private static INDArray dyadic(long rows, long columns, int phase) {
        float[] values = new float[Math.toIntExact(rows * columns)];
        for (int i = 0; i < values.length; i++) values[i] = ((i + phase) % 17 + 1) * 0.0625f;
        return Nd4j.createFromArray(values).reshape(rows, columns);
    }

    // ── Assertions ──────────────────────────────────────────────────────────

    /**
     * Compare actual storage bytes of dense C-order copies, without converting floating values.
     * INDArray.getInt(int...) takes coordinates, not a linear index for a rank-2 output.
     */
    private static void assertRawBitExact(INDArray expected, INDArray actual, DataType dtype, String context) {
        String storage = context + ": expected dtype=" + expected.dataType()
                + ", actual dtype=" + actual.dataType() + ", input dtype=" + dtype;
        long expectedBytes = Math.multiplyExact(expected.length(), (long) expected.dataType().width());
        long actualBytes = Math.multiplyExact(actual.length(), (long) actual.dataType().width());
        assertEquals(expectedBytes, actualBytes, storage + ": output byte length");
        assertEquals(expected.dataType(), actual.dataType(), storage + ": output dtype");
        assertArrayEquals(expected.shape(), actual.shape(), storage + ": output shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            byte[] expectedRaw = new byte[Math.toIntExact(expectedBytes)];
            byte[] actualRaw = new byte[Math.toIntExact(actualBytes)];
            e.data().asNio().duplicate().get(expectedRaw);
            a.data().asNio().duplicate().get(actualRaw);
            assertEquals(expectedRaw.length, actualRaw.length, storage + ": raw byte length");
            assertArrayEquals(expectedRaw, actualRaw,
                    storage + ": raw storage differs from helpers-off native eager");
        }
    }

    /**
     * The exact invariant maintained here: for every segment, either the oneDNN Graph backend
     * is not {@code segmentCompiledBackend}, or it compiled at least one operation into a real
     * partition ({@code wasCompiled=true} in {@code segmentCompilationAudit}'s {@code operations}
     * array) -- never a 0-partition "win". HALF/BFLOAT16 additionally must never see the oneDNN
     * Graph backend claim the segment at all, since no probe-proven-exact NARROW output-storage
     * form exists for either dtype.
     */
    private static void assertAdmissionBuildAgreement(DspHandle handle, DataType dtype, String context) {
        assertTrue(handle.isCompiled(), context + ": DSP plan did not compile");
        boolean oneDnnClaimedSegment = false;
        for (int s = 0; s < handle.numSegments(); s++) {
            String backend = handle.segmentCompiledBackend(s);
            if (backend == null || !backend.contains("OneDNN")) continue;
            oneDnnClaimedSegment = true;

            String auditJson = handle.segmentCompilationAudit(s);
            assertTrue(auditJson != null && !auditJson.isEmpty(),
                    context + ": segment " + s + " reports compiledByBackend=" + backend
                            + " but has no compilation audit");
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            boolean anyRealPartition = false;
            if (audit.has("operations")) {
                for (JsonElement element : audit.getAsJsonArray("operations")) {
                    JsonObject op = element.getAsJsonObject();
                    if (op.get("wasCompiled").getAsBoolean()) {
                        anyRealPartition = true;
                    }
                }
            }
            assertTrue(anyRealPartition,
                    context + ": segment " + s + " is placed on the oneDNN Graph backend (compiledByBackend="
                            + backend + ") but compiled ZERO operations into a real oneDNN partition -- this "
                            + "is exactly the admission/build parity break this test guards against (canFuseSegment "
                            + "must decline a segment it cannot actually build; placement must move to the "
                            + "next backend instead of a 0-partition oneDNN \"win\"). Audit: " + auditJson);
        }
        if (dtype == DataType.HALF || dtype == DataType.BFLOAT16) {
            assertFalse(oneDnnClaimedSegment,
                    context + ": the oneDNN Graph backend claimed a " + dtype + "-output segment, but "
                            + "OneDnnGraphKernelExprLane.cpp's oneDnnDtype() has no probe-proven-exact NARROW "
                            + "form for " + dtype + " output storage (see that function's own comment) -- "
                            + "canFuseSegment must decline this segment so placement moves to the next "
                            + "backend, not win it.");
        }
    }
}
