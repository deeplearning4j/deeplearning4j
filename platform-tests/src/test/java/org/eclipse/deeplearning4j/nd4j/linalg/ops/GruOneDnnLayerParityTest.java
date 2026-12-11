/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Validates the new {@code PLATFORM_IMPL(gru, ENGINE_ONEDNN)} full-layer CPU helper
 * (ADR-0148, {@code platform/mkldnn/gru.cpp}) against the generic native {@code gru}
 * implementation it is admitted alongside. {@code linearBeforeReset} selects between
 * oneDNN's {@code dnnl_lbr_gru} and {@code dnnl_vanilla_gru} primitives, and the
 * optional recurrent bias {@code bRc} is folded differently in each case, so every
 * combination is driven through both the oneDNN path ({@code allowHelpers(true)}) and
 * the generic path ({@code allowHelpers(false)}) on identical inputs and compared --
 * never against a hand-derived reference value.
 */
public class GruOneDnnLayerParityTest extends BaseNd4jTestWithBackends {

    private static final long SEED = 20261021L;
    private static final int LANE_RUNS = 4;

    private static boolean oneDnnCpuAvailable() {
        if (!Nd4j.getEnvironment().isCPU()) {
            return false;
        }
        String info = Nd4j.getBackend().buildInfo();
        return Environment.buildInfoDeclares(info, "HAVE_ONEDNN");
    }

    private static INDArray gru(DataType type, long seqLen, long batchSize, long inputSize, long hiddenSize,
                                 boolean linearBeforeReset, boolean withRecurrentBias, boolean allowHelpers) {
        Nd4j.getRandom().setSeed(SEED);
        INDArray x = Nd4j.rand(type, seqLen, batchSize, inputSize);
        INDArray hI = Nd4j.rand(type, batchSize, hiddenSize);
        INDArray wx = Nd4j.rand(type, inputSize, 3 * hiddenSize);
        INDArray wh = Nd4j.rand(type, hiddenSize, 3 * hiddenSize);
        INDArray b = Nd4j.rand(type, 3 * hiddenSize);
        INDArray bRc = withRecurrentBias ? Nd4j.rand(type, hiddenSize) : null;
        INDArray h = Nd4j.create(type, seqLen, batchSize, hiddenSize);

        GRU op = new GRU(x, hI, wx, wh, b, bRc, linearBeforeReset);
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.allowHelpers(allowHelpers);
            context.setInputArrays(op.inputArguments());
            context.setOutputArrays(h);
            context.setBArguments(op.bArgs());
            Nd4j.exec(op, context);
        } catch (Exception e) {
            throw new RuntimeException("gru execution/context close failed (allowHelpers=" + allowHelpers + ")", e);
        }
        return h;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testOneDnnLayerMatchesGenericLayer(Nd4jBackend backend) {
        assumeTrue(oneDnnCpuAvailable(), "oneDNN not compiled into this CPU build");
        long[] seqLens = {1, 5};
        long[] batchSizes = {1, 3};
        long[] hiddenSizes = {4, 6};
        for (long seqLen : seqLens) {
            for (long batchSize : batchSizes) {
                for (long hiddenSize : hiddenSizes) {
                    for (boolean linearBeforeReset : new boolean[]{true, false}) {
                        for (boolean withRecurrentBias : new boolean[]{true, false}) {
                            INDArray oneDnn = gru(DataType.FLOAT, seqLen, batchSize, 3, hiddenSize,
                                    linearBeforeReset, withRecurrentBias, true);
                            INDArray generic = gru(DataType.FLOAT, seqLen, batchSize, 3, hiddenSize,
                                    linearBeforeReset, withRecurrentBias, false);
                            String info = backend + " seqLen=" + seqLen + " batchSize=" + batchSize
                                    + " hiddenSize=" + hiddenSize + " linearBeforeReset=" + linearBeforeReset
                                    + " withRecurrentBias=" + withRecurrentBias;
                            assertEquals(generic.dataType(), oneDnn.dataType(), info);
                            for (long t = 0; t < seqLen; t++) {
                                for (long bs = 0; bs < batchSize; bs++) {
                                    for (long hs = 0; hs < hiddenSize; hs++) {
                                        double expected = generic.getDouble(t, bs, hs);
                                        double actual = oneDnn.getDouble(t, bs, hs);
                                        assertEquals(expected, actual, 1e-3,
                                                info + " t=" + t + " bs=" + bs + " hs=" + hs);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Validates the DenseRecurrenceContract DENSE_RECURRENCE {@code gru} Triton lane
     * (ADR-0148 Decision 3d) against the same generic native {@code gru}
     * reference used above, instead of the oneDNN CPU helper. GRU (like every other
     * DENSE_RECURRENCE kind) is unconditionally eligible for the runtime {@code scf::ForOp} path
     * in {@code TritonDenseRecurrenceProgram.cpp} -- there is no retLastC/retFullSequence-style
     * output-shape restriction -- and the bounded/runtime-loop schedule choice is now a budget on
     * total unrolled scalar MAC terms ({@code kDenseRecurrenceMaxUnrolledTermsPerStep} == 4096,
     * DenseRecurrenceContract.h) rather than a flat hiddenSize cap, so the hidden-size sweep below
     * (gru's 3 gates * hiddenSize * (inputSize + hiddenSize) crosses 4096 between hiddenSize=4 and
     * 64) still deliberately exercises both the bounded/unrolled path and the runtime-loop path in
     * the same method. The Triton lane requires the 6-input form (recurrent
     * bias {@code bRc} present). The lane under test is selected with
     * {@code GraphExecutionMode.TRITON}, the same forced-mode lane selection the shared
     * {@code LaneUnderTest} harness uses, and the graph runs {@link #LANE_RUNS} times so every
     * replay is compared against the native reference too.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void testTritonLaneGruMatchesGeneric(Nd4jBackend backend) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(),
                "Triton not compiled/available (Triton is multi-backend, not CUDA-only)");
        long seqLen = 5, batchSize = 3, inputSize = 4;
        long[] hiddenSizes = {4, 64, 65, 128};
        for (long hiddenSize : hiddenSizes) {
            for (boolean linearBeforeReset : new boolean[]{true, false}) {
                // Matches the exact generation order inside the gru(...) helper above (x, hI, wx,
                // wh, b, bRc) under the same fixed SEED, so these arrays and the helper's
                // internally-generated native-reference arrays are bit-identical.
                Nd4j.getRandom().setSeed(SEED);
                INDArray xArr = Nd4j.rand(DataType.FLOAT, seqLen, batchSize, inputSize);
                INDArray hIArr = Nd4j.rand(DataType.FLOAT, batchSize, hiddenSize);
                INDArray wxArr = Nd4j.rand(DataType.FLOAT, inputSize, 3 * hiddenSize);
                INDArray whArr = Nd4j.rand(DataType.FLOAT, hiddenSize, 3 * hiddenSize);
                INDArray bArr = Nd4j.rand(DataType.FLOAT, 3 * hiddenSize);
                INDArray bRcArr = Nd4j.rand(DataType.FLOAT, hiddenSize);

                INDArray expected = gru(DataType.FLOAT, seqLen, batchSize, inputSize, hiddenSize,
                        linearBeforeReset, true, false);
                String info = backend + " hiddenSize=" + hiddenSize + " linearBeforeReset=" + linearBeforeReset;

                boolean prevTritonCompileAll = Nd4j.getEnvironment().tritonCompileAll();
                Nd4j.getEnvironment().setTritonCompileAll(true);
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable x = sd.var("x", xArr);
                    SDVariable hI = sd.var("hI", hIArr);
                    SDVariable wx = sd.var("wx", wxArr);
                    SDVariable wh = sd.var("wh", whArr);
                    SDVariable b = sd.var("b", bArr);
                    SDVariable bRc = sd.var("bRc", bRcArr);
                    SDVariable h = new GRU(sd, x, hI, wx, wh, b, bRc, linearBeforeReset).outputVariable();
                    sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

                    for (int run = 0; run < LANE_RUNS; run++) {
                        Map<String, INDArray> result = sd.output(Collections.emptyMap(), h.name());
                        INDArray actual = result.get(h.name());
                        String runInfo = info + " run=" + run;
                        assertEquals(expected.dataType(), actual.dataType(), runInfo);
                        for (long t = 0; t < seqLen; t++) {
                            for (long bs = 0; bs < batchSize; bs++) {
                                for (long hs = 0; hs < hiddenSize; hs++) {
                                    assertEquals(expected.getDouble(t, bs, hs), actual.getDouble(t, bs, hs), 1e-3,
                                            runInfo + " t=" + t + " bs=" + bs + " hs=" + hs);
                                }
                            }
                        }
                    }

                    String expectedTritonBackend = Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
                    assertEquals(expectedTritonBackend, DspPlanAssertions.getSegmentCompiledBackend(sd, 0),
                            info + ": gru row must compile through Triton, not silently decline to native"
                                    + " (ADR-0141)");
                } finally {
                    Nd4j.getEnvironment().setTritonCompileAll(prevTritonCompileAll);
                }
            }
        }
    }
}
