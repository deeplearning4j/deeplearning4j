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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

/**
 * gru and lstmLayer on the OpenVINO lane with one special value (NaN, +inf, -inf) in one operand at a time, against
 * native's eager result: every output element's special-value outcome (NaN or not, which infinity, the sign of a
 * zero) must be native's. The KernelPrimitiveConformance cells this localizes (gru FLOAT NaN -&gt; 1.0, lstmLayer
 * FLOAT NaN -&gt; finite, lstmLayer HALF NaN -&gt; 0) carry their specials at harness-chosen positions; here each
 * operand, special and position is its own case, so a failure names the operand and the output element as (t, b,
 * unit), the gate path that drops the special. Finite distances are not asserted: the lane's exp and tanh leaves
 * carry their own declared bounds.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native \
 *       -Dtest=OpenVinoRecurrentSpecialValueTest 2&gt;&amp;1 | tee /tmp/ov-recurrent-special.log
 * </pre>
 */
@Tag("dsp")
@Isolated("Changes the process-wide DSP and vendor-helper switches")
class OpenVinoRecurrentSpecialValueTest {

    private static final String OPENVINO = "OpenVINO";
    private static final int TIME = 3;
    private static final int BATCH = 2;
    private static final int N_IN = 4;
    private static final int N_OUT = 5;
    private static final int FAILURE_LIMIT = 24;

    private enum Op {
        GRU(new String[] {"x", "hI", "Wx", "Wh", "b"},
                new long[][] {{TIME, BATCH, N_IN}, {BATCH, N_OUT}, {N_IN, 3 * N_OUT}, {N_OUT, 3 * N_OUT}, {3 * N_OUT}}),
        LSTM_LAYER(new String[] {"x", "Wx", "Wr"},
                new long[][] {{TIME, BATCH, N_IN}, {N_IN, 4 * N_OUT}, {N_OUT, 4 * N_OUT}});

        final String[] names;
        final long[][] shapes;

        Op(String[] names, long[][] shapes) {
            this.names = names;
            this.shapes = shapes;
        }

        SDVariable build(SameDiff sd, SDVariable[] in) {
            if (this == GRU) return sd.rnn().gru(in[0], in[1], in[2], in[3], in[4]);
            final LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(in[1]).rWeights(in[2]).build();
            return sd.rnn().lstmLayer(in[0], weights, LSTMLayerConfig.builder().build())[0];
        }
    }

    private enum Special {
        NAN(Double.NaN), POSITIVE_INFINITY(Double.POSITIVE_INFINITY), NEGATIVE_INFINITY(Double.NEGATIVE_INFINITY);

        final double value;

        Special(double value) {
            this.value = value;
        }
    }

    private enum Position {
        FIRST, MIDDLE;

        long index(long length) {
            return this == FIRST ? 0 : length / 2;
        }
    }

    static Stream<Arguments> cases() {
        final List<Arguments> cases = new ArrayList<>();
        for (Op op : Op.values()) {
            final DataType[] dtypes = op == Op.GRU ? new DataType[] {DataType.FLOAT}
                    : new DataType[] {DataType.FLOAT, DataType.HALF};
            for (DataType dtype : dtypes)
                for (int operand = 0; operand < op.names.length; operand++)
                    for (Special special : Special.values())
                        for (Position position : Position.values())
                            cases.add(Arguments.of(op, dtype, operand, special, position));
        }
        return cases.stream();
    }

    private boolean prepared;
    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"),
                "HAVE_OPENVINO is not compiled into this build");
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        prepared = true;
    }

    @AfterEach
    void tearDown() {
        if (!prepared) return;
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        prepared = false;
    }

    @ParameterizedTest(name = "{0} {1} {2} {3} {4}")
    @MethodSource("cases")
    void specialValueOutcomesMatchNative(Op op, DataType dtype, int operand, Special special, Position position) {
        final String label = op + "/" + dtype + " " + op.names[operand] + "[" + position.index(length(op.shapes[operand]))
                + "]=" + special;
        final Map<String, INDArray> inputs = new LinkedHashMap<>();
        for (int k = 0; k < op.names.length; k++) {
            final double[] values = base(length(op.shapes[k]), k);
            if (k == operand) values[(int) position.index(values.length)] = special.value;
            inputs.put(op.names[k], Nd4j.createFromArray(values).reshape(op.shapes[k]).castTo(dtype));
        }

        final INDArray expected;
        try (SameDiff eager = graph(op, dtype)) {
            expected = WholeSpaceLaneRun.runEager(eager, inputs, WholeSpaceLaneRun.noGenerator(), "out").get("out");
        }
        final INDArray actual;
        try (SameDiff sd = graph(op, dtype)) {
            actual = runOnOpenVino(label, sd, inputs);
        }

        final double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertTrue(e.length == a.length, label + ": element count " + e.length + " vs " + a.length);
        final List<String> failures = new ArrayList<>();
        long mismatches = 0;
        for (int i = 0; i < e.length; i++) {
            if (sameOutcome(e[i], a[i])) continue;
            ++mismatches;
            if (failures.size() < FAILURE_LIMIT) {
                failures.add("[" + i + " = t" + (i / (BATCH * N_OUT)) + " b" + ((i / N_OUT) % BATCH) + " u"
                        + (i % N_OUT) + "] native=" + e[i] + " lane=" + a[i]);
            }
        }
        assertTrue(mismatches == 0, label + ": " + mismatches + " output element(s) whose special-value outcome "
                + "differs from native: " + failures);
    }

    /** NaN against NaN, the same infinity, or two finite values; a finite zero must keep native's sign. */
    private static boolean sameOutcome(double want, double got) {
        if (Double.isNaN(want) || Double.isNaN(got)) return Double.isNaN(want) && Double.isNaN(got);
        if (Double.isInfinite(want) || Double.isInfinite(got)) return want == got;
        if (want == 0.0 || got == 0.0) {
            return want != 0.0 && got != 0.0
                    || Double.doubleToRawLongBits(want) == Double.doubleToRawLongBits(got);
        }
        return true;
    }

    /** Moderate, distinct, finite values in (-0.6, 0.6): no gate saturates and nothing overflows on its own. */
    private static double[] base(long length, int operand) {
        final double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = 0.6 * Math.sin(0.7 * i + 1.3 * operand + 0.25);
        return values;
    }

    private static long length(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }

    private static SameDiff graph(Op op, DataType dtype) {
        final SameDiff sd = SameDiff.create();
        final SDVariable[] in = new SDVariable[op.names.length];
        for (int k = 0; k < in.length; k++) in[k] = sd.placeHolder(op.names[k], dtype, op.shapes[k]);
        op.build(sd, in).rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /**
     * Segment 0 pinned to OpenVINO through the production admission and executed until the lane ran it, compiled by
     * the lane with no native supplier inside. A pin the lane refuses skips the case with the refusal.
     */
    private static INDArray runOnOpenVino(String context, SameDiff sd, Map<String, INDArray> inputs) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.output(inputs, "out");
        final DspHandle handle = sd.dsp();
        DspPlanCompilation.requireCompiled(handle, context + " warm-up");
        assumeTrue(handle.availableBackends().contains(OPENVINO),
                context + ": the OpenVINO lane is unavailable: " + handle.availableBackends());
        assertTrue(handle.numSegments() > 0, context + ": a segment is required");
        try {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), 0, OPENVINO);
        } catch (IllegalStateException refused) {
            assumeTrue(false, context + ": the lane does not admit the graph: " + refused.getMessage());
        }
        handle.invalidateSegmentCache(0);
        final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle, () -> { },
                () -> sd.output(inputs, "out").get("out").dup(), DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS,
                context + " settle after override");
        final String compiled = handle.segmentCompiledBackend(0);
        assertTrue(compiled != null && compiled.contains(OPENVINO),
                context + ": segment 0 was not compiled by " + OPENVINO + ", was " + compiled);
        final String audit = handle.segmentCompilationAudit(0);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true") && !audit.contains("\"isNativeHandled\":true"),
                context + ": the lane did not compile segment 0 without a native supplier: " + audit);
        return actual;
    }
}
