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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldMagnitude;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity tests for the ADR-0159 item E conversion of oneDNN's lstmLayer/gru
 * platform helpers from hand-written {@code PLATFORM_IMPL}/{@code PLATFORM_CHECK} bodies
 * (platform/mkldnn/lstmLayer.cpp, gru.cpp) to derived {@code DENSE_RECURRENCE/1} delegation
 * ({@code OneDnnLstmLayerPrimitive}/{@code OneDnnGruPrimitive}, fed by
 * {@code kernelspec::decodeDenseRecurrenceRegion}). Unlike the LAYOUT/1 migration
 * (OneDnnHelperParityTest's own note on alongside-coexistence), the old hand-written admission
 * bodies for these two ops were deleted outright in the same change, so there is no unused
 * hand-written fallback to fall back on if the new VendorPrimitive's {@code capability()} wrongly
 * admits or its {@code run()} computes something different -- this test class is the one safety
 * net for that migration, exactly like every other parity test in this package enforces the
 * AGENTS.md contract: an optional platform helper must either decline an unsupported contract (and
 * fall through to the generic op), or, once admitted, produce the same result as the generic op.
 */
@Isolated("Toggles the process-wide helper switch")
public class DenseRecurrenceOneDnnParityTest {

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Declined-to-native cases run the exact same generic codepath and must match bit for bit. */
    private static void assertParity(INDArray expectedGeneric, INDArray actualHelper, String what) {
        KernelCatalogComparison.assertBitExact(what, expectedGeneric, actualHelper);
    }

    /**
     * Admitted oneDNN recurrence cases fold contractions in vendor order, held to the central
     * ADR-0184 {@link FoldUlp.Family#RECURRENCE} envelope ({@link FoldMagnitude#recurrenceStep}).
     */
    private static void assertRecurrenceParity(INDArray expectedGeneric, INDArray actualHelper, String what,
                                               INDArray x, INDArray Wx, INDArray Wr, INDArray b,
                                               long seqLen) {
        double step;
        long k;
        if (Wr.rank() == 3) {
            step = 0.0;
            for (int d = 0; d < Wr.size(0); d++) {
                step = Math.max(step, FoldMagnitude.recurrenceStep(
                        Wr.slice(d).transpose(), Wx.slice(d).transpose(), x, b == null ? null : b.slice(d)));
            }
            k = Wx.size(1) + Wr.size(1);
        } else {
            step = FoldMagnitude.recurrenceStep(Wr.transpose(), Wx.transpose(), x, b);
            k = Wx.size(0) + Wr.size(0);
        }
        INDArray magnitude = Nd4j.zeros(DataType.DOUBLE, expectedGeneric.shape()).addi(step);
        KernelCatalogComparison.assertFoldMatchesNative("onednn", FoldUlp.Family.RECURRENCE, what,
                expectedGeneric, actualHelper, magnitude, k, seqLen);
    }

    private static float[] seqFloats(int n, float start, float step) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = start + i * step;
        return out;
    }

    // ------------------------------------------------------------------------------------------------------------
    // lstmLayer: default config (sigmoid gate, tanh cell/output, TNS, forward, no peephole, no cellClip, no
    // initial state) is exactly OneDnnLstmLayerPrimitive::capability()'s admitted combination.
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray[] lstmLayerDefault(boolean helpers, INDArray x, INDArray Wx, INDArray Wr, INDArray b) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable WxVar = sd.constant("Wx", Wx);
            SDVariable WrVar = sd.constant("Wr", Wr);
            SDVariable bVar = sd.constant("b", b);
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(WxVar).rWeights(WrVar).bias(bVar).build();
            LSTMLayerConfig config = LSTMLayerConfig.builder().retLastH(true).retLastC(true).build();
            SDVariable[] out = sd.rnn().lstmLayer(xVar, weights, config);
            INDArray h = sd.outputSingle(Collections.emptyMap(), out[0].name()).dup();
            INDArray hL = sd.outputSingle(Collections.emptyMap(), out[1].name()).dup();
            INDArray cL = sd.outputSingle(Collections.emptyMap(), out[2].name()).dup();
            return new INDArray[]{h, hL, cL};
        });
    }

    @Test
    void lstmLayerDefaultConfigMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 3, batch = 2, nIn = 4, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.0f, 0.07f), new long[]{seqLen, batch, nIn});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 4 * nOut, -0.5f, 0.015f), new long[]{nIn, 4 * nOut});
        INDArray Wr = Nd4j.create(seqFloats(nOut * 4 * nOut, -0.3f, 0.02f), new long[]{nOut, 4 * nOut});
        INDArray b = Nd4j.create(seqFloats(4 * nOut, 0.1f, 0.03f), new long[]{4 * nOut});

        INDArray[] helperOut = lstmLayerDefault(true, x, Wx, Wr, b);
        INDArray[] nativeOut = lstmLayerDefault(false, x, Wx, Wr, b);

        assertRecurrenceParity(nativeOut[0], helperOut[0], "lstmLayer h", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[1], helperOut[1], "lstmLayer hL", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[2], helperOut[2], "lstmLayer cL", x, Wx, Wr, b, seqLen);
    }

    // ------------------------------------------------------------------------------------------------------------
    // gru: x, hLast, Wx, Wh, biases -- no bRc, no seqLen, default sigmoid/tanh activations. Exactly
    // OneDnnGruPrimitive::capability()'s admitted combination.
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray gruDefault(boolean helpers, INDArray x, INDArray hLast, INDArray Wx, INDArray Wh,
                                        INDArray b) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable hLastVar = sd.constant("hLast", hLast);
            SDVariable WxVar = sd.constant("Wx", Wx);
            SDVariable WhVar = sd.constant("Wh", Wh);
            SDVariable bVar = sd.constant("b", b);
            SDVariable out = sd.rnn().gru(xVar, hLastVar, WxVar, WhVar, bVar);
            return sd.outputSingle(Collections.emptyMap(), out.name()).dup();
        });
    }

    @Test
    void gruDefaultConfigMatchesGeneric() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 3, batch = 2, nIn = 4, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.2f, 0.05f), new long[]{seqLen, batch, nIn});
        INDArray hLast = Nd4j.create(seqFloats(batch * nOut, 0.2f, 0.04f), new long[]{batch, nOut});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 3 * nOut, -0.4f, 0.017f), new long[]{nIn, 3 * nOut});
        INDArray Wh = Nd4j.create(seqFloats(nOut * 3 * nOut, -0.25f, 0.021f), new long[]{nOut, 3 * nOut});
        INDArray b = Nd4j.create(seqFloats(3 * nOut, -0.1f, 0.025f), new long[]{3 * nOut});

        INDArray helperOut = gruDefault(true, x, hLast, Wx, Wh, b);
        INDArray nativeOut = gruDefault(false, x, hLast, Wx, Wh, b);

        assertRecurrenceParity(nativeOut, helperOut, "gru h", x, Wx, Wh, b, seqLen);
    }

    // ------------------------------------------------------------------------------------------------------------
    // ADR-0159 item E (hasSeqLen/cellClip admission): DenseRecurrenceContract no longer
    // declines the whole contract when the native op has a real sequence_lens input or a nonzero cellClip/clip --
    // each vendor's own capability() now decides. OneDnnLstmLayerPrimitive/OneDnnGruPrimitive still decline both
    // (region.seqLenInput >= 0, region.clipValue != 0.0 for lstmLayer / >= 0.0 for gru), so on CPU every one of
    // these cases MUST fall through to the exact same generic-native codepath whether helpers are enabled or not --
    // these tests assert "decline to native, still correct", not "oneDNN computes it". A cuDNN VendorPrimitive that
    // actually admits seqLen/cellClip (and the delegated-vs-native parity tests for that admission) is tracked
    // separately in ADR-0159 Section 3b-E pending the cuDNN conversion.
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray[] lstmLayerWithOptions(boolean helpers, INDArray x, INDArray Wx, INDArray Wr, INDArray b,
                                                    INDArray maxTSLength, double cellClip) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable WxVar = sd.constant("Wx", Wx);
            SDVariable WrVar = sd.constant("Wr", Wr);
            SDVariable bVar = sd.constant("b", b);
            SDVariable maxTSLengthVar = maxTSLength != null ? sd.constant("seqLen", maxTSLength) : null;
            LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(WxVar).rWeights(WrVar).bias(bVar).build();
            LSTMLayerConfig config = LSTMLayerConfig.builder().cellClip(cellClip).retLastH(true).retLastC(true).build();
            SDVariable[] out = sd.rnn().lstmLayer(xVar, null, null, maxTSLengthVar, weights, config);
            INDArray h = sd.outputSingle(Collections.emptyMap(), out[0].name()).dup();
            INDArray hL = sd.outputSingle(Collections.emptyMap(), out[1].name()).dup();
            INDArray cL = sd.outputSingle(Collections.emptyMap(), out[2].name()).dup();
            return new INDArray[]{h, hL, cL};
        });
    }

    @Test
    void lstmLayerNonzeroCellClipDeclinesToNativeOnCpu() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 4, batch = 2, nIn = 3, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.0f, 0.09f), new long[]{seqLen, batch, nIn});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 4 * nOut, -0.5f, 0.015f), new long[]{nIn, 4 * nOut});
        INDArray Wr = Nd4j.create(seqFloats(nOut * 4 * nOut, -0.3f, 0.02f), new long[]{nOut, 4 * nOut});
        INDArray b = Nd4j.create(seqFloats(4 * nOut, 0.1f, 0.03f), new long[]{4 * nOut});
        // A real (nonzero) cellClip: OneDnnLstmLayerPrimitive::capability() must decline
        // (region.clipValue != 0.0) -- oneDNN's primitive-desc creator has no clip parameter at all.
        final double cellClip = 0.5;

        INDArray[] helperOut = lstmLayerWithOptions(true, x, Wx, Wr, b, null, cellClip);
        INDArray[] nativeOut = lstmLayerWithOptions(false, x, Wx, Wr, b, null, cellClip);

        assertRecurrenceParity(nativeOut[0], helperOut[0], "lstmLayer cellClip h", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[1], helperOut[1], "lstmLayer cellClip hL", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[2], helperOut[2], "lstmLayer cellClip cL", x, Wx, Wr, b, seqLen);
    }

    @Test
    void lstmLayerSeqLenDeclinesToNativeOnCpu() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 4, batch = 3, nIn = 3, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.0f, 0.09f), new long[]{seqLen, batch, nIn});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 4 * nOut, -0.5f, 0.015f), new long[]{nIn, 4 * nOut});
        INDArray Wr = Nd4j.create(seqFloats(nOut * 4 * nOut, -0.3f, 0.02f), new long[]{nOut, 4 * nOut});
        INDArray b = Nd4j.create(seqFloats(4 * nOut, 0.1f, 0.03f), new long[]{4 * nOut});
        // Non-trivial per-batch lengths (one full, two short) so the test is not vacuously true were
        // masking silently skipped. OneDnnLstmLayerPrimitive::capability() must decline
        // (region.seqLenInput >= 0) -- oneDNN's LSTM primitive has no sequence-length operand at all.
        INDArray maxTSLength = Nd4j.createFromArray(new int[]{4, 2, 3});

        INDArray[] helperOut = lstmLayerWithOptions(true, x, Wx, Wr, b, maxTSLength, 0.0);
        INDArray[] nativeOut = lstmLayerWithOptions(false, x, Wx, Wr, b, maxTSLength, 0.0);

        assertRecurrenceParity(nativeOut[0], helperOut[0], "lstmLayer seqLen h", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[1], helperOut[1], "lstmLayer seqLen hL", x, Wx, Wr, b, seqLen);
        assertRecurrenceParity(nativeOut[2], helperOut[2], "lstmLayer seqLen cL", x, Wx, Wr, b, seqLen);
    }

    private static INDArray gruWithOptions(boolean helpers, INDArray x, INDArray hLast, INDArray Wx, INDArray Wh,
                                           INDArray b, INDArray sequenceLengths, double clip) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable hLastVar = sd.constant("hLast", hLast);
            SDVariable WxVar = sd.constant("Wx", Wx);
            SDVariable WhVar = sd.constant("Wh", Wh);
            SDVariable bVar = sd.constant("b", b);
            SDVariable seqLenVar = sequenceLengths != null ? sd.constant("seqLen", sequenceLengths) : null;
            // gateActivation=2 (SIGMOID), candidateActivation=0 (TANH): the exact defaults
            // OneDnnGruPrimitive::capability() otherwise admits, so only clip/seqLen is under test.
            SDVariable out = sd.rnn().gruWithOptions(xVar, hLastVar, WxVar, WhVar, bVar, null, seqLenVar, true, 2, 0,
                    clip, 0.0, 0.0, 0.0, 0.0);
            return sd.outputSingle(Collections.emptyMap(), out.name()).dup();
        });
    }

    @Test
    void gruNonzeroClipDeclinesToNativeOnCpu() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 3, batch = 2, nIn = 4, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.2f, 0.05f), new long[]{seqLen, batch, nIn});
        INDArray hLast = Nd4j.create(seqFloats(batch * nOut, 0.2f, 0.04f), new long[]{batch, nOut});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 3 * nOut, -0.4f, 0.017f), new long[]{nIn, 3 * nOut});
        INDArray Wh = Nd4j.create(seqFloats(nOut * 3 * nOut, -0.25f, 0.021f), new long[]{nOut, 3 * nOut});
        INDArray b = Nd4j.create(seqFloats(3 * nOut, -0.1f, 0.025f), new long[]{3 * nOut});
        // gru's sentinel is clip < 0 means absent; 0.5 is a real clip. OneDnnGruPrimitive::capability()
        // must decline (region.clipValue >= 0.0) -- gruLayerMKLDNN takes no clip parameter at all.
        final double clip = 0.5;

        INDArray helperOut = gruWithOptions(true, x, hLast, Wx, Wh, b, null, clip);
        INDArray nativeOut = gruWithOptions(false, x, hLast, Wx, Wh, b, null, clip);

        assertRecurrenceParity(nativeOut, helperOut, "gru clip h", x, Wx, Wh, b, seqLen);
    }

    @Test
    void gruSeqLenDeclinesToNativeOnCpu() {
        assumeTrue(Nd4j.getEnvironment().isCPU());

        final int seqLen = 4, batch = 3, nIn = 4, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.2f, 0.05f), new long[]{seqLen, batch, nIn});
        INDArray hLast = Nd4j.create(seqFloats(batch * nOut, 0.2f, 0.04f), new long[]{batch, nOut});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 3 * nOut, -0.4f, 0.017f), new long[]{nIn, 3 * nOut});
        INDArray Wh = Nd4j.create(seqFloats(nOut * 3 * nOut, -0.25f, 0.021f), new long[]{nOut, 3 * nOut});
        INDArray b = Nd4j.create(seqFloats(3 * nOut, -0.1f, 0.025f), new long[]{3 * nOut});
        // Non-trivial per-batch lengths (one full, two short). OneDnnGruPrimitive::capability() must
        // decline (region.seqLenInput >= 0) -- oneDNN's GRU primitive has no sequence-length operand.
        INDArray sequenceLengths = Nd4j.createFromArray(new int[]{4, 1, 3});

        INDArray helperOut = gruWithOptions(true, x, hLast, Wx, Wh, b, sequenceLengths, -1.0);
        INDArray nativeOut = gruWithOptions(false, x, hLast, Wx, Wh, b, sequenceLengths, -1.0);

        assertRecurrenceParity(nativeOut, helperOut, "gru seqLen h", x, Wx, Wh, b, seqLen);
    }

    // ------------------------------------------------------------------------------------------------------------
    // Admission, proven from op timing (DelegationHelperProbe.helperRan) on the eager path: the parity checks above
    // cannot tell "oneDNN computed it correctly" from "the oneDNN row never resolved and native ran twice" -- which
    // is exactly what happened while the oneDNN device profile did not enumerate onednn.dense_recurrence. Batch-major
    // data and a bidirectional layer are admitted again now that the DENSE_RECURRENCE contract carries dataFormat
    // and directionMode for vendors (only the translated lowering loop declines them).
    // ------------------------------------------------------------------------------------------------------------

    private static INDArray[] eagerLstmLayer(boolean helpers, INDArray x, INDArray Wx, INDArray Wr, INDArray b,
                                             INDArray seqLen, LSTMLayerConfig config) {
        return withHelpers(helpers, () -> {
            LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(Wx).irWeights(Wr).iBias(b).build();
            INDArray[] out = Nd4j.exec(new LSTMLayer(x, null, null, seqLen, weights, config));
            INDArray[] copies = new INDArray[out.length];
            for (int i = 0; i < out.length; i++) copies[i] = out[i].dup();
            return copies;
        });
    }

    private static void assertLstmAdmission(String name, LSTMDataFormat format, LSTMDirectionMode direction,
                                            double cellClip, boolean withSeqLen, boolean admitted) {
        final int sL = 4, bS = 3, nIn = 4, nOut = 3;
        final boolean bidir = direction == LSTMDirectionMode.BIDIR_CONCAT || direction == LSTMDirectionMode.BIDIR_SUM;
        final long[] xShape = format == LSTMDataFormat.NTS ? new long[]{bS, sL, nIn} : new long[]{sL, bS, nIn};
        INDArray x = Nd4j.create(seqFloats(sL * bS * nIn, -1.0f, 0.07f), xShape);
        INDArray Wx = Nd4j.create(seqFloats((bidir ? 2 : 1) * nIn * 4 * nOut, -0.5f, 0.0075f),
                bidir ? new long[]{2, nIn, 4 * nOut} : new long[]{nIn, 4 * nOut});
        INDArray Wr = Nd4j.create(seqFloats((bidir ? 2 : 1) * nOut * 4 * nOut, -0.3f, 0.01f),
                bidir ? new long[]{2, nOut, 4 * nOut} : new long[]{nOut, 4 * nOut});
        INDArray b = Nd4j.create(seqFloats((bidir ? 2 : 1) * 4 * nOut, 0.1f, 0.015f),
                bidir ? new long[]{2, 4 * nOut} : new long[]{4 * nOut});
        INDArray seqLen = withSeqLen ? Nd4j.createFromArray(4, 2, 3) : null;
        LSTMLayerConfig config = LSTMLayerConfig.builder().lstmdataformat(format).directionMode(direction)
                .cellClip(cellClip).retFullSequence(true).retLastH(true).retLastC(true).build();

        INDArray[] nativeOut = eagerLstmLayer(false, x, Wx, Wr, b, seqLen, config);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = DelegationHelperProbe.helperRanOn("lstmLayer", HelperEngineTiming.ONEDNN,
                () -> helperOut[0] = eagerLstmLayer(true, x, Wx, Wr, b, seqLen, config));
        boolean expected = admitted && DelegationHelperProbe.buildDeclares("HAVE_ONEDNN");
        assertEquals(expected, ran, "lstmLayer " + name + ": oneDNN helper " + (expected ? "never ran" : "ran"));
        String[] names = {"h", "hL", "cL"};
        for (int i = 0; i < nativeOut.length; i++) {
            // Even when lstmLayer itself declines oneDNN, native lstmLayer dispatches internal gate
            // sigmoid/tanh transforms to oneDNN eltwise_logistic/eltwise_tanh when helpers are enabled
            // (NumericsPermission.h), so hold both paths to the ADR-0184 RECURRENCE envelope.
            assertRecurrenceParity(nativeOut[i], helperOut[0][i], "lstmLayer " + name + " " + names[i],
                    x, Wx, Wr, b, sL);
        }
    }

    @Test
    void lstmLayerAdmissionIsProvenByOpTiming() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assertLstmAdmission("default", LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, false, true);
        assertLstmAdmission("batchMajor", LSTMDataFormat.NTS, LSTMDirectionMode.FWD, 0.0, false, true);
        assertLstmAdmission("bidirConcat", LSTMDataFormat.TNS, LSTMDirectionMode.BIDIR_CONCAT, 0.0, false, true);
        assertLstmAdmission("cellClip", LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.5, false, false);
        assertLstmAdmission("seqLen", LSTMDataFormat.TNS, LSTMDirectionMode.FWD, 0.0, true, false);
    }

    @Test
    void gruAdmissionIsProvenByOpTiming() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        final int seqLen = 3, batch = 2, nIn = 4, nOut = 3;
        INDArray x = Nd4j.create(seqFloats(seqLen * batch * nIn, -1.2f, 0.05f), new long[]{seqLen, batch, nIn});
        INDArray hLast = Nd4j.create(seqFloats(batch * nOut, 0.2f, 0.04f), new long[]{batch, nOut});
        INDArray Wx = Nd4j.create(seqFloats(nIn * 3 * nOut, -0.4f, 0.017f), new long[]{nIn, 3 * nOut});
        INDArray Wh = Nd4j.create(seqFloats(nOut * 3 * nOut, -0.25f, 0.021f), new long[]{nOut, 3 * nOut});
        INDArray b = Nd4j.create(seqFloats(3 * nOut, -0.1f, 0.025f), new long[]{3 * nOut});
        final boolean oneDnn = DelegationHelperProbe.buildDeclares("HAVE_ONEDNN");

        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new GRU(x, hLast, Wx, Wh, b))[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.ONEDNN,
                () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(new GRU(x, hLast, Wx, Wh, b))[0].dup()));
        assertEquals(oneDnn, ran, "gru default: oneDNN helper " + (oneDnn ? "never ran" : "ran"));
        if (oneDnn) {
            assertRecurrenceParity(nativeOut, helperOut[0], "gru default h (eager)", x, Wx, Wh, b, seqLen);
        } else {
            assertParity(nativeOut, helperOut[0], "gru default h (eager)");
        }

        // gateActivation 2 = sigmoid, candidateActivation 0 = tanh; clip 0.5 >= 0 is a real clip oneDNN cannot express.
        INDArray nativeClip = withHelpers(false, () -> Nd4j.exec(
                new GRU(x, hLast, Wx, Wh, b, null, null, true, 2, 0, 0.5, 0.0, 0.0, 0.0, 0.0))[0].dup());
        INDArray[] helperClip = new INDArray[1];
        boolean ranClip = DelegationHelperProbe.helperRanOn("gru", HelperEngineTiming.ONEDNN, () -> helperClip[0] = withHelpers(true, () -> Nd4j.exec(
                new GRU(x, hLast, Wx, Wh, b, null, null, true, 2, 0, 0.5, 0.0, 0.0, 0.0, 0.0))[0].dup()));
        assertEquals(false, ranClip, "gru clip: oneDNN has no clip parameter, the helper must decline");
        assertRecurrenceParity(nativeClip, helperClip[0], "gru clip h (eager)", x, Wx, Wh, b, seqLen);
    }
}
