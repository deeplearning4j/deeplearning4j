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

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.RecurrentCellMath;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.RnnDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.GRUWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Gradient checks for the recurrent-cell second-order-gradient campaign: second-order
 * {@code doDiff} for {@link GRUBp} (including sequence-length masking), {@link LSTMLayerBp}
 * (including bidirectional SUM/CONCAT and sequence-length masking), {@link SRUBp} (each
 * reconstructs its own first-order value as an unrolled SameDiff graph and is differentiated a
 * second time through that reconstruction - see {@code RecurrentCellMath}), and first-order
 * {@code doDiff} for {@link GRUCell}, {@link LSTMBlock}, {@link LSTMBlockCell}, and
 * {@link SRUCell}. Each gradient-check case builds {@code loss = sum(op(...) * w)} and verifies
 * the analytic gradient against GradCheckUtil's numerical derivative, exactly as
 * {@code SecondOrderGradientTestLayers} does for the non-recurrent Bp family. The optional SRU
 * dropout mask is given a deliberate zero gradient (the same codebase-wide convention as
 * DropOutBp/AlphaDropOutBp's mask) and is passed via {@code skipVars}. A separate set of cases
 * (see {@code testUnrolledForwardMatchesNative}) checks that {@code RecurrentCellMath}'s shared
 * {@code lstmLayerUnrolledForward}/{@code gruLayerUnrolledForward} forward reconstructions - sweep
 * 1 of LSTMLayerBp/GRUBp's own second-order {@code doDiff} - produce the exact same value as the
 * real native {@link LSTMLayer}/{@link GRU} forward op.
 */
public class SecondOrderGradientTestRecurrent extends BaseNd4jTestWithBackends {

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("recurrentGradientOps")
    public void testRecurrentGradient(Nd4jBackend backend, String opName, Supplier<SameDiff> builder, String[] skipVars,
            Map<String, INDArray> placeholders) {
        SameDiff sd = builder.get();
        assertTrue(GradCheckUtil.checkGradients(sd, placeholders, skipVars), "Gradient check failed for " + opName);
    }

    /**
     * Coordinator review item 2 (forward-value check, not a gradcheck): native lstmBlockTimeLoop
     * (libnd4j/include/ops/declarable/helpers/impl/lstm.cpp) took {@code maxSeqLength} but never
     * read it, always running to x's full time extent - a real bug, since LSTMBlock is the TF
     * BlockLSTM import target and TF BlockLSTM computes only the first {@code seq_len_max} steps,
     * zero-filling every output (i,cs,f,o,ci,co,h) for {@code t >= seq_len_max}. This checks that
     * semantics directly: running the op with maxTSLength=2 over a longer T=3 input must (a) zero
     * every one of the 7 outputs at t=2 and (b) produce the exact same t=0/t=1 values as running
     * the op over a genuinely T=2 input with nothing beyond it - i.e. truncating must not merely
     * zero the tail, it must make the valid prefix independent of whatever data sits past the
     * limit. {@link #buildLSTMBlockMaxTSLengthTruncated} is the companion gradcheck through the
     * same truncation.
     */
    @Test
    public void testLSTMBlockMaxTSLengthZeroFillSemantics() {
        INDArray xFullArr = Nd4j.linspace(DataType.DOUBLE, 0.1, 0.02, 12).reshape(3, 2, 2);
        INDArray xShortArr = xFullArr.get(NDArrayIndex.interval(0, 2), NDArrayIndex.all(), NDArrayIndex.all()).dup();

        INDArray[] fullOut = runLSTMBlockForwardForZeroFillCheck(xFullArr);
        INDArray[] shortOut = runLSTMBlockForwardForZeroFillCheck(xShortArr);

        double eps = 1e-6;
        INDArray zero = Nd4j.zeros(DataType.DOUBLE, 2, 2);
        for (int i = 0; i < fullOut.length; i++) {
            INDArray fullT0 = fullOut[i].get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray fullT1 = fullOut[i].get(NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray fullT2 = fullOut[i].get(NDArrayIndex.point(2), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray shortT0 = shortOut[i].get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
            INDArray shortT1 = shortOut[i].get(NDArrayIndex.point(1), NDArrayIndex.all(), NDArrayIndex.all());
            assertTrue(fullT0.equalsWithEps(shortT0, eps),
                    "LSTMBlock output " + i + " at t=0 must not depend on data past maxTSLength");
            assertTrue(fullT1.equalsWithEps(shortT1, eps),
                    "LSTMBlock output " + i + " at t=1 must not depend on data past maxTSLength");
            assertTrue(fullT2.equalsWithEps(zero, eps),
                    "LSTMBlock output " + i + " at t=2 (>= maxTSLength=2) must be zero-filled per TF BlockLSTM semantics");
        }
    }

    private static INDArray[] runLSTMBlockForwardForZeroFillCheck(INDArray xArr) {
        SameDiff sd = SameDiff.create();
        SDVariable maxTSLength = sd.constant("maxTSLength", Nd4j.createFromArray(new long[]{2L, 2L}));
        SDVariable x = sd.var("x", xArr);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable W = var(sd, "W", 0.1, 0.01, 4, 8);
        SDVariable Wci = var(sd, "Wci", 0.05, -0.01, 2);
        SDVariable Wcf = var(sd, "Wcf", -0.04, 0.012, 2);
        SDVariable Wco = var(sd, "Wco", 0.06, 0.015, 2);
        SDVariable b = var(sd, "b", 0.05, 0.01, 1, 8);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(true).forgetBias(1.0)
                .clippingCellValue(0.0).dataFormat(RnnDataFormat.TNS).build();
        SDVariable[] outs = new LSTMBlock(sd, maxTSLength, x, cLast, yLast, weights, config).outputVariables();
        String[] names = new String[outs.length];
        for (int i = 0; i < outs.length; i++) names[i] = outs[i].name();
        Map<String, INDArray> result = sd.output((Map<String, INDArray>) null, names);
        INDArray[] arr = new INDArray[outs.length];
        for (int i = 0; i < outs.length; i++) arr[i] = result.get(names[i]);
        return arr;
    }

    private static Stream<Arguments> recurrentGradientOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.builder, c.skipVars, c.placeholders)));
    }

    private static final class OpCase {
        final String name;
        final Supplier<SameDiff> builder;
        final String[] skipVars;
        final Map<String, INDArray> placeholders;

        OpCase(String name, Supplier<SameDiff> builder) {
            this(name, builder, null, null);
        }

        OpCase(String name, Supplier<SameDiff> builder, String[] skipVars) {
            this(name, builder, skipVars, null);
        }

        OpCase(String name, Supplier<SameDiff> builder, String[] skipVars, Map<String, INDArray> placeholders) {
            this.name = name;
            this.builder = builder;
            this.skipVars = skipVars;
            this.placeholders = placeholders;
        }
    }

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(new OpCase("GRUBp_linearBeforeReset_noBRc", SecondOrderGradientTestRecurrent::buildGRUBpLinearNoBRc));
        cases.add(new OpCase("GRUBp_linearBeforeReset_withBRc", SecondOrderGradientTestRecurrent::buildGRUBpLinearWithBRc));
        cases.add(new OpCase("GRUBp_notLinearBeforeReset_noBRc", SecondOrderGradientTestRecurrent::buildGRUBpNotLinearNoBRc));
        cases.add(new OpCase("GRUBp_notLinearBeforeReset_withBRc", SecondOrderGradientTestRecurrent::buildGRUBpNotLinearWithBRc));
        cases.add(new OpCase("GRUBp_raggedSeqLen", SecondOrderGradientTestRecurrent::buildGRUBpRaggedSeqLen));
        cases.add(new OpCase("GRUBp_arrayInput_unknownT", SecondOrderGradientTestRecurrent::buildGRUBpArrayInputUnknownT,
                null, gruBpArrayInputUnknownTPlaceholders()));
        cases.add(new OpCase("GRUBp_arrayWeights", SecondOrderGradientTestRecurrent::buildGRUBpArrayWeights));

        cases.add(new OpCase("SRUBp_noMask_rank3InGradCt", SecondOrderGradientTestRecurrent::buildSRUBpNoMaskRank3));
        cases.add(new OpCase("SRUBp_noMask_rank2InGradCt", SecondOrderGradientTestRecurrent::buildSRUBpNoMaskRank2));
        cases.add(new OpCase("SRUBp_withMask_rank3InGradCt", SecondOrderGradientTestRecurrent::buildSRUBpWithMaskRank3, new String[]{"mask"}));
        cases.add(new OpCase("SRUBp_arrayInput", SecondOrderGradientTestRecurrent::buildSRUBpArrayInput));
        cases.add(new OpCase("SRUBp_arrayWeights", SecondOrderGradientTestRecurrent::buildSRUBpArrayWeights));

        cases.add(new OpCase("LSTMLayerBp_fwd_tns_noPeephole", SecondOrderGradientTestRecurrent::buildLSTMLayerBpFwdTnsNoPeephole));
        cases.add(new OpCase("LSTMLayerBp_bwd_tns_peephole_allOutputs", SecondOrderGradientTestRecurrent::buildLSTMLayerBpBwdTnsPeepholeAllOutputs));
        cases.add(new OpCase("LSTMLayerBp_fwd_nts_peephole_clip", SecondOrderGradientTestRecurrent::buildLSTMLayerBpFwdNtsPeepholeClip));
        cases.add(new OpCase("LSTMLayerBp_fwd_nst_hardSigmoid", SecondOrderGradientTestRecurrent::buildLSTMLayerBpFwdNstHardSigmoid));
        cases.add(new OpCase("LSTMLayerBp_fwd_tns_softsign_clip", SecondOrderGradientTestRecurrent::buildLSTMLayerBpFwdTnsSoftsignClip));
        cases.add(new OpCase("LSTMLayerBp_bidirSum_tns", SecondOrderGradientTestRecurrent::buildLSTMLayerBpBidirSum));
        cases.add(new OpCase("LSTMLayerBp_bidirConcat_tns", SecondOrderGradientTestRecurrent::buildLSTMLayerBpBidirConcat));
        cases.add(new OpCase("LSTMLayerBp_fwd_tns_seqLen", SecondOrderGradientTestRecurrent::buildLSTMLayerBpFwdTnsSeqLen));
        cases.add(new OpCase("LSTMLayerBp_arrayInput", SecondOrderGradientTestRecurrent::buildLSTMLayerBpArrayInput));
        cases.add(new OpCase("LSTMLayerBp_arrayWeights", SecondOrderGradientTestRecurrent::buildLSTMLayerBpArrayWeights));

        cases.add(new OpCase("SRUCell", SecondOrderGradientTestRecurrent::buildSRUCell));
        cases.add(new OpCase("SRUCell_arrayWeights", SecondOrderGradientTestRecurrent::buildSRUCellArrayWeights));

        cases.add(new OpCase("GRUCell", SecondOrderGradientTestRecurrent::buildGRUCell));

        cases.add(new OpCase("LSTMBlock_tns", SecondOrderGradientTestRecurrent::buildLSTMBlockTns));
        cases.add(new OpCase("LSTMBlock_nst", SecondOrderGradientTestRecurrent::buildLSTMBlockNst));
        cases.add(new OpCase("LSTMBlock_nts", SecondOrderGradientTestRecurrent::buildLSTMBlockNts));
        cases.add(new OpCase("LSTMBlock_maxTSLengthTruncated", SecondOrderGradientTestRecurrent::buildLSTMBlockMaxTSLengthTruncated));
        cases.add(new OpCase("LSTMBlock_arrayInput", SecondOrderGradientTestRecurrent::buildLSTMBlockArrayInput));
        cases.add(new OpCase("LSTMBlock_arrayWeights", SecondOrderGradientTestRecurrent::buildLSTMBlockArrayWeights));

        cases.add(new OpCase("LSTMBlockCell_noPeephole_noClip", SecondOrderGradientTestRecurrent::buildLSTMBlockCellNoPeepholeNoClip));
        cases.add(new OpCase("LSTMBlockCell_peephole_noClip", SecondOrderGradientTestRecurrent::buildLSTMBlockCellPeepholeNoClip));
        cases.add(new OpCase("LSTMBlockCell_noPeephole_clip", SecondOrderGradientTestRecurrent::buildLSTMBlockCellNoPeepholeClip));
        cases.add(new OpCase("LSTMBlockCell_peephole_clip", SecondOrderGradientTestRecurrent::buildLSTMBlockCellPeepholeClip));
        return cases;
    }

    private static SDVariable var(SameDiff sd, String name, double lower, double step, long... shape) {
        long len = 1;
        for (long d : shape) {
            len *= d;
        }
        return sd.var(name, Nd4j.linspace(DataType.DOUBLE, lower, step, len).reshape(shape));
    }

    // ================= GRUBp (second-order) =================

    private static SameDiff buildGRUBpLinearNoBRc() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, 2, 6);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, 2, 6);
        SDVariable b = var(sd, "b", 0.05, 0.02, 6);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, dLdh).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 6);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, 2, 6);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGRUBpLinearWithBRc() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, 2, 6);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, 2, 6);
        SDVariable b = var(sd, "b", 0.05, 0.02, 6);
        SDVariable bRc = var(sd, "bRc", 0.03, -0.015, 2);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, bRc, dLdh, true).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 6);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, 2, 6);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 6);
        SDVariable w6 = var(sd, "w6", -0.05, 0.02, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGRUBpNotLinearNoBRc() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, 2, 6);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, 2, 6);
        SDVariable b = var(sd, "b", 0.05, 0.02, 6);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, null, dLdh, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 6);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, 2, 6);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildGRUBpNotLinearWithBRc() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, 2, 6);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, 2, 6);
        SDVariable b = var(sd, "b", 0.05, 0.02, 6);
        SDVariable bRc = var(sd, "bRc", 0.03, -0.015, 2);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, bRc, dLdh, false).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 6);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, 2, 6);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 6);
        SDVariable w6 = var(sd, "w6", -0.05, 0.02, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Coordinator review: GRUBp had no public constructor exposing native {@code sequence_lens}
     * directly (only reachable indirectly through {@link GRU#doDiff}) - a real API gap, not a
     * deferral. Fixed by adding a constructor mirroring every input {@link GRU}'s own
     * sequenceLengths constructor accepts (see {@link GRUBp}'s javadoc). Row 0 is valid for the
     * full T=3 steps, row 1 for only 2 of the 3 - exactly the ragged-length shape the coordinator
     * asked for, exercised through the constructor a direct caller would actually use.
     */
    private static SameDiff buildGRUBpRaggedSeqLen() {
        SameDiff sd = SameDiff.create();
        int T = 3, bS = 2, nIn = 2, nOut = 2;
        SDVariable x = var(sd, "x", 0.1, 0.02, T, bS, nIn);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, bS, nOut);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, nIn, 3 * nOut);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, nOut, 3 * nOut);
        SDVariable b = var(sd, "b", 0.05, 0.02, 3 * nOut);
        SDVariable bRc = var(sd, "bRc", 0.03, -0.015, nOut);
        SDVariable lengths = sd.constant("lengths", Nd4j.createFromArray(new long[]{3L, 2L}));
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, T, bS, nOut);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, bRc, lengths, dLdh, true).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, T, bS, nIn);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, bS, nOut);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, nIn, 3 * nOut);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, nOut, 3 * nOut);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 3 * nOut);
        SDVariable w6 = var(sd, "w6", -0.05, 0.02, nOut);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Coordinator review item 4: an ARRAY-input variant with a -1 (unknown) time dimension. {@code x}
     * comes from {@code tanh(placeholder)} rather than being a leaf, and the placeholder's own
     * declared shape has an unknown leading time dim - {@code x.getShape()} is null regardless
     * (ARRAY variables never expose a static shape), exercising {@link GRUBp#doDiff}'s
     * {@code dynamicT} branch (via {@link RecurrentCellMath#gruBpDynamicSecondOrder}) with a T that
     * is not even statically declared anywhere in the graph, not just one that happens to be an
     * ARRAY. The concrete bound value (T=3) is supplied via the {@code placeholders} map rather
     * than at graph-construction time.
     */
    private static SameDiff buildGRUBpArrayInputUnknownT() {
        SameDiff sd = SameDiff.create();
        int T = 3, bS = 2, nIn = 2, nOut = 2;
        SDVariable xPh = sd.placeHolder("xPh", DataType.DOUBLE, -1, bS, nIn);
        SDVariable x = sd.math().tanh(xPh);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, bS, nOut);
        SDVariable Wx = var(sd, "Wx", 0.15, 0.01, nIn, 3 * nOut);
        SDVariable Wh = var(sd, "Wh", -0.12, 0.015, nOut, 3 * nOut);
        SDVariable b = var(sd, "b", 0.05, 0.02, 3 * nOut);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, T, bS, nOut);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, dLdh).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, T, bS, nIn);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, bS, nOut);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, nIn, 3 * nOut);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, nOut, 3 * nOut);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 3 * nOut);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    private static Map<String, INDArray> gruBpArrayInputUnknownTPlaceholders() {
        Map<String, INDArray> m = new HashMap<>();
        m.put("xPh", Nd4j.linspace(DataType.DOUBLE, 0.1, 0.02, 3L * 2L * 2L).reshape(3, 2, 2));
        return m;
    }

    /**
     * Wx/Wh/b are ARRAY-typed (the output of {@code .mul(1.0)}, not a plain leaf), reproducing a
     * weight that is itself a cast/concat/PEFT-merged/optimizer-cast tensor, for which
     * {@code getShape()} returns null. {@link RecurrentCellMath#gruLayerForward}/
     * {@link RecurrentCellMath#gruLayerBackward}/{@link RecurrentCellMath#gruLayerBackwardGrad}
     * derive gate widths from these weights via {@code sd.split} rather than {@code getShape()},
     * so this must gradient-check without an NPE.
     */
    private static SameDiff buildGRUBpArrayWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, 2, 2);
        SDVariable WxLeaf = var(sd, "WxLeaf", 0.15, 0.01, 2, 6);
        SDVariable WhLeaf = var(sd, "WhLeaf", -0.12, 0.015, 2, 6);
        SDVariable bLeaf = var(sd, "bLeaf", 0.05, 0.02, 6);
        SDVariable Wx = WxLeaf.mul(1.0);
        SDVariable Wh = WhLeaf.mul(1.0);
        SDVariable b = bLeaf.mul(1.0);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable[] outs = new GRUBp(sd, x, hI, Wx, Wh, b, dLdh).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 6);
        SDVariable w4 = var(sd, "w4", -0.12, 0.015, 2, 6);
        SDVariable w5 = var(sd, "w5", 0.08, -0.01, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= SRUBp (second-order) =================

    private static SameDiff buildSRUBpNoMaskRank3() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable w = var(sd, "w", 0.15, 0.01, 6, 2);
        SDVariable b = var(sd, "b", 0.05, -0.01, 4);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable c = var(sd, "c", 0.08, 0.015, 2, 2, 2);
        SDVariable inGradCt = var(sd, "inGradCt", 0.2, -0.02, 2, 2, 2);
        SDVariable inGradH = var(sd, "inGradH", 0.18, 0.01, 2, 2, 2);
        SDVariable[] outs = new SRUBp(sd, x, w, b, c0, c, inGradCt, inGradH).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 6, 2);
        SDVariable w3 = var(sd, "w3", 0.12, 0.015, 4);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSRUBpNoMaskRank2() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable w = var(sd, "w", 0.15, 0.01, 6, 2);
        SDVariable b = var(sd, "b", 0.05, -0.01, 4);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable c = var(sd, "c", 0.08, 0.015, 2, 2, 2);
        SDVariable inGradCt = var(sd, "inGradCt", 0.22, -0.03, 2, 2);
        SDVariable inGradH = var(sd, "inGradH", 0.18, 0.01, 2, 2, 2);
        SDVariable[] outs = new SRUBp(sd, x, w, b, c0, c, inGradCt, inGradH).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 6, 2);
        SDVariable w3 = var(sd, "w3", 0.12, 0.015, 4);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildSRUBpWithMaskRank3() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable w = var(sd, "w", 0.15, 0.01, 6, 2);
        SDVariable b = var(sd, "b", 0.05, -0.01, 4);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable c = var(sd, "c", 0.08, 0.015, 2, 2, 2);
        SDVariable inGradCt = var(sd, "inGradCt", 0.2, -0.02, 2, 2, 2);
        SDVariable inGradH = var(sd, "inGradH", 0.18, 0.01, 2, 2, 2);
        SDVariable mask = sd.var("mask", Nd4j.create(new double[][]{{1.0, 1.0}, {1.0, 0.0}}));
        SDVariable[] outs = new SRUBp(sd, x, w, b, c0, c, inGradCt, inGradH, mask).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 6, 2);
        SDVariable w3 = var(sd, "w3", 0.12, 0.015, 4);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Coordinator review item 4: ARRAY-input variant. {@code x} comes from {@code tanh(leaf)}
     * rather than being a leaf directly, so {@code x.getShape()} is null and {@link SRUBp#doDiff}
     * takes its {@code dynamicT} branch (via {@link RecurrentCellMath#sruBpDynamicSecondOrder})
     * even though the leaf feeding it has an entirely ordinary, concrete T=3 shape - ARRAY, not
     * just "unknown-shape", is what gates the dynamic path. x's time axis is axis 2 ({@code
     * [bS,inSize,time]}), unlike GRUBp/LSTMLayerBp's leading-axis convention.
     */
    private static SameDiff buildSRUBpArrayInput() {
        SameDiff sd = SameDiff.create();
        int bS = 2, inSize = 2, T = 3;
        SDVariable xLeaf = var(sd, "xLeaf", 0.1, 0.02, bS, inSize, T);
        SDVariable x = sd.math().tanh(xLeaf);
        SDVariable w = var(sd, "w", 0.15, 0.01, 3 * inSize, inSize);
        SDVariable b = var(sd, "b", 0.05, -0.01, 2 * inSize);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, bS, inSize);
        SDVariable c = var(sd, "c", 0.08, 0.015, bS, inSize, T);
        SDVariable inGradCt = var(sd, "inGradCt", 0.2, -0.02, bS, inSize, T);
        SDVariable inGradH = var(sd, "inGradH", 0.18, 0.01, bS, inSize, T);
        SDVariable[] outs = new SRUBp(sd, x, w, b, c0, c, inGradCt, inGradH).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, bS, inSize, T);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 3 * inSize, inSize);
        SDVariable w3 = var(sd, "w3", 0.12, 0.015, 2 * inSize);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, bS, inSize);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * w/b are ARRAY-typed (the output of {@code .mul(1.0)}, not a plain leaf), so
     * {@code getShape()} on them returns null. {@link SRUBp#doDiff} derives the gate split point
     * via {@code sd.sizeAt} and {@link RecurrentCellMath#sruBpDynamicSecondOrder} equal-splits
     * {@code UW}/{@code Ub} via {@code sd.split}, so this must gradient-check without an NPE.
     */
    private static SameDiff buildSRUBpArrayWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable wLeaf = var(sd, "wLeaf", 0.15, 0.01, 6, 2);
        SDVariable bLeaf = var(sd, "bLeaf", 0.05, -0.01, 4);
        SDVariable w = wLeaf.mul(1.0);
        SDVariable b = bLeaf.mul(1.0);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable c = var(sd, "c", 0.08, 0.015, 2, 2, 2);
        SDVariable inGradCt = var(sd, "inGradCt", 0.2, -0.02, 2, 2, 2);
        SDVariable inGradH = var(sd, "inGradH", 0.18, 0.01, 2, 2, 2);
        SDVariable[] outs = new SRUBp(sd, x, w, b, c0, c, inGradCt, inGradH).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 6, 2);
        SDVariable w3 = var(sd, "w3", 0.12, 0.015, 4);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= LSTMLayerBp (second-order) =================

    private static LSTMLayerConfig lstmLayerConfig(LSTMDataFormat format, LSTMDirectionMode direction,
            LSTMActivations gateAct, LSTMActivations cellAct, LSTMActivations outAct, double clip,
            boolean retLastH, boolean retLastC) {
        return LSTMLayerConfig.builder()
                .lstmdataformat(format)
                .directionMode(direction)
                .gateAct(gateAct)
                .cellAct(cellAct)
                .outAct(outAct)
                .cellClip(clip)
                .retFullSequence(true)
                .retLastH(retLastH)
                .retLastC(retLastC)
                .build();
    }

    private static SameDiff buildLSTMLayerBpFwdTnsNoPeephole() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMLayerBpBwdTnsPeepholeAllOutputs() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable Wp = var(sd, "Wp", 0.07, -0.01, 6);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        SDVariable dLdhL = var(sd, "dLdhL", 0.15, 0.01, 2, 2);
        SDVariable dLdcL = var(sd, "dLdcL", -0.12, 0.02, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).peepholeWeights(Wp).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.BWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, true, true);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, dLdhL, dLdcL)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMLayerBpFwdNtsPeepholeClip() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", 2.0, 0.3, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable Wp = var(sd, "Wp", 0.07, -0.01, 6);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).peepholeWeights(Wp).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.NTS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 1.5, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMLayerBpFwdNstHardSigmoid() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.NST, LSTMDirectionMode.FWD,
                LSTMActivations.HARD_SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMLayerBpFwdTnsSoftsignClip() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", 2.0, 0.3, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable Wp = var(sd, "Wp", 0.07, -0.01, 6);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).peepholeWeights(Wp).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.SOFTSIGN, LSTMActivations.SIGMOID, 1.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 6);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * BIDIR_SUM (native lstmLayer.cpp:288-333, 894-1150): weights/biases/states carry a leading
     * size-2 axis, h = hFwd + hBwd so the full-sequence output/gradient stays {@code [T,bS,nOut]}
     * (lstmLayer.cpp:106-111) while hLast/cLast stay per-direction {@code [2,bS,nOut]}.
     */
    private static SameDiff buildLSTMLayerBpBidirSum() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 2, 8);
        SDVariable b = var(sd, "b", 0.05, 0.015, 2, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.BIDIR_SUM,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * BIDIR_CONCAT (native lstmLayer.cpp:288-333, 894-1150): same leading-size-2 weight/state axis
     * as BIDIR_SUM, but h = concat(hFwd, hBwd) along the feature axis so the full-sequence
     * output/gradient is {@code [T,bS,2*nOut]} (lstmLayer.cpp:109-111) while hLast/cLast stay
     * per-direction {@code [2,bS,nOut]} exactly like BIDIR_SUM.
     */
    private static SameDiff buildLSTMLayerBpBidirConcat() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 2, 8);
        SDVariable b = var(sd, "b", 0.05, 0.015, 2, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 4);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.BIDIR_CONCAT,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Ragged sequence lengths (native lstmLayerTimeLoop, lstmLayer.cpp:951-1150): row 0 uses the
     * full T=3 steps, row 1 is valid for only 2 of the 3 steps, exercising the forward-anchored
     * mask (prefix {@code t<limit}) that FWD shares with both halves of a bidirectional pair. The
     * {@code dSeqLen} output slot (outs[4], always {@code zerosLike(seqLen)}) is intentionally not
     * part of the loss - {@code seqLen} is a SameDiff constant, which GradCheckUtil already excludes
     * from numerical perturbation, exactly like LSTMBlock's existing {@code maxTSLength} case.
     */
    private static SameDiff buildLSTMLayerBpFwdTnsSeqLen() {
        SameDiff sd = SameDiff.create();
        int T = 3, bS = 2, nIn = 3, nOut = 2;
        SDVariable x = var(sd, "x", 0.1, 0.02, T, bS, nIn);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, bS, nOut);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, bS, nOut);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, nIn, 4 * nOut);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, nOut, 4 * nOut);
        SDVariable b = var(sd, "b", 0.05, 0.015, 4 * nOut);
        SDVariable seqLen = sd.constant("seqLen", Nd4j.createFromArray(new long[]{3L, 2L}));
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, T, bS, nOut);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, seqLen, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, T, bS, nIn);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, nIn, 4 * nOut);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, nOut, 4 * nOut);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 4 * nOut);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, bS, nOut);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, bS, nOut);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[5].mul(w5).sum()).add(outs[6].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Coordinator review item 4: ARRAY-input variant. {@code x} comes from {@code tanh(leaf)}
     * rather than being a leaf directly, so {@code x.getShape()} is null and
     * {@link LSTMLayerBp#doDiff} takes its {@code dynamicT} branch (via
     * {@code LSTMLayerBp#runSingleDirectionDynamic}) even though the leaf feeding it has an
     * entirely ordinary, concrete shape. FWD/TNS/no-peephole/no-seqLen keeps this isolated to the
     * ARRAY-input dimension alone - every other configuration axis is already covered by the
     * static-T cases above.
     */
    private static SameDiff buildLSTMLayerBpArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable xLeaf = var(sd, "xLeaf", 0.1, 0.02, 2, 2, 2);
        SDVariable x = sd.math().tanh(xLeaf);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, 2, 8);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, 2, 8);
        SDVariable b = var(sd, "b", 0.05, 0.015, 8);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Wx/Wr/b are ARRAY-typed (the output of {@code .mul(1.0)}, not a plain leaf), so
     * {@code getShape()} on them returns null. {@link LSTMLayerBp#doDiff} derives gate/peephole
     * widths from these weights via {@code sd.split}/{@code sd.sizeAt}, so this must
     * gradient-check without an NPE.
     */
    private static SameDiff buildLSTMLayerBpArrayWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable WxLeaf = var(sd, "WxLeaf", 0.12, 0.01, 2, 8);
        SDVariable WrLeaf = var(sd, "WrLeaf", -0.1, 0.012, 2, 8);
        SDVariable bLeaf = var(sd, "bLeaf", 0.05, 0.015, 8);
        SDVariable Wx = WxLeaf.mul(1.0);
        SDVariable Wr = WrLeaf.mul(1.0);
        SDVariable b = bLeaf.mul(1.0);
        SDVariable dLdh = var(sd, "dLdh", 0.2, -0.02, 2, 2, 2);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS, LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable[] outs = new LSTMLayerBp(sd, x, cLast, yLast, null, weights, config, dLdh, null, null)
                .outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 8);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 8);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 8);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= SRUCell (first-order) =================

    /**
     * Exercises {@link SRUCell#doDiff}, added this campaign (previously absent, inheriting
     * {@code DynamicCustomOp}'s throwing default) by transpose-adapting {@link RecurrentCellMath}'s
     * sru/SRUBp-convention helpers to native sruCell's non-transposed {@code w=[inSize,3*inSize]}
     * (libnd4j/include/ops/declarable/helpers/cpu/sru.cpp:51-114).
     */
    private static SameDiff buildSRUCell() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable w = var(sd, "w", 0.12, 0.01, 2, 6);
        SDVariable b = var(sd, "b", 0.05, -0.01, 4);
        SRUWeights weights = SRUWeights.builder().weights(w).bias(b).build();
        SDVariable[] outs = new SRUCell(sd, x, c0, weights).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * w/b are ARRAY-typed (the output of {@code .mul(1.0)}, not a plain leaf), so
     * {@code getShape()} on them returns null. {@link SRUCell#doDiff} derives the gate split
     * point from {@code w} via {@code sd.split}, so this must gradient-check without an NPE.
     */
    private static SameDiff buildSRUCellArrayWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2);
        SDVariable c0 = var(sd, "c0", -0.1, 0.03, 2, 2);
        SDVariable wLeaf = var(sd, "wLeaf", 0.12, 0.01, 2, 6);
        SDVariable bLeaf = var(sd, "bLeaf", 0.05, -0.01, 4);
        SDVariable w = wLeaf.mul(1.0);
        SDVariable b = bLeaf.mul(1.0);
        SRUWeights weights = SRUWeights.builder().weights(w).bias(b).build();
        SDVariable[] outs = new SRUCell(sd, x, c0, weights).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= GRUCell (first-order) =================

    private static SameDiff buildGRUCell() {
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2);
        SDVariable hLast = var(sd, "hLast", -0.1, 0.03, 2, 2);
        SDVariable ruWeight = var(sd, "ruWeight", 0.12, 0.01, 4, 4);
        SDVariable cWeight = var(sd, "cWeight", -0.08, 0.015, 4, 2);
        SDVariable ruBias = var(sd, "ruBias", 0.05, -0.01, 4);
        SDVariable cBias = var(sd, "cBias", 0.03, 0.02, 2);
        GRUWeights weights = GRUWeights.builder().ruWeight(ruWeight).cWeight(cWeight).ruBias(ruBias).cBias(cBias).build();
        SDVariable[] outs = new GRUCell(sd, x, hLast, weights).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.015, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, -0.02, 2, 2);
        SDVariable w4 = var(sd, "w4", -0.12, 0.02, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= LSTMBlock (first-order, data formats) =================

    private static SameDiff buildLSTMBlockWithFormat(RnnDataFormat format) {
        SameDiff sd = SameDiff.create();
        SDVariable maxTSLength = sd.constant("maxTSLength", Nd4j.createFromArray(new long[]{2L, 2L}));
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable W = var(sd, "W", 0.1, 0.01, 4, 8);
        SDVariable Wci = var(sd, "Wci", 0.05, -0.01, 2);
        SDVariable Wcf = var(sd, "Wcf", -0.04, 0.012, 2);
        SDVariable Wco = var(sd, "Wco", 0.06, 0.015, 2);
        SDVariable b = var(sd, "b", 0.05, 0.01, 1, 8);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(true).forgetBias(1.0)
                .clippingCellValue(0.0).dataFormat(format).build();
        SDVariable[] outs = new LSTMBlock(sd, maxTSLength, x, cLast, yLast, weights, config).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2, 2);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2, 2);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMBlockTns() {
        return buildLSTMBlockWithFormat(RnnDataFormat.TNS);
    }

    private static SameDiff buildLSTMBlockNst() {
        return buildLSTMBlockWithFormat(RnnDataFormat.NST);
    }

    private static SameDiff buildLSTMBlockNts() {
        return buildLSTMBlockWithFormat(RnnDataFormat.NTS);
    }

    /**
     * Coordinator review item 2: a gradcheck with maxTSLength &lt; T. Both rows truncate at 2 of
     * T=3 steps - native lstmBlockTimeLoop (libnd4j/include/ops/declarable/helpers/impl/lstm.cpp)
     * only ever reads {@code maxSeqLength[0]} (a single scalar limit shared by the whole batch,
     * not a per-row ragged length like GRU/LSTMLayer's seqLen), zero-filling every one of the 7
     * outputs for t&gt;=limit. {@link #testLSTMBlockMaxTSLengthZeroFillSemantics} checks the
     * corresponding forward VALUE against that exact TF BlockLSTM zero-fill semantics; this case
     * checks the GRADIENT through the same truncation.
     */
    private static SameDiff buildLSTMBlockMaxTSLengthTruncated() {
        SameDiff sd = SameDiff.create();
        int T = 3, bS = 2, nIn = 2, nOut = 2;
        SDVariable maxTSLength = sd.constant("maxTSLength", Nd4j.createFromArray(new long[]{2L, 2L}));
        SDVariable x = var(sd, "x", 0.1, 0.02, T, bS, nIn);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, bS, nOut);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, bS, nOut);
        SDVariable W = var(sd, "W", 0.1, 0.01, nIn + nOut, 4 * nOut);
        SDVariable Wci = var(sd, "Wci", 0.05, -0.01, nOut);
        SDVariable Wcf = var(sd, "Wcf", -0.04, 0.012, nOut);
        SDVariable Wco = var(sd, "Wco", 0.06, 0.015, nOut);
        SDVariable b = var(sd, "b", 0.05, 0.01, 1, 4 * nOut);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(true).forgetBias(1.0)
                .clippingCellValue(0.0).dataFormat(RnnDataFormat.TNS).build();
        SDVariable[] outs = new LSTMBlock(sd, maxTSLength, x, cLast, yLast, weights, config).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, T, bS, nOut);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, T, bS, nOut);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, T, bS, nOut);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, T, bS, nOut);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, T, bS, nOut);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, T, bS, nOut);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, T, bS, nOut);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * Coordinator review item 4: ARRAY-input variant. {@code x} comes from {@code tanh(leaf)}
     * rather than being a leaf directly, so {@code x.getShape()} is null and
     * {@link LSTMBlock#doDiff} takes its {@code dynamicT} branch even though maxTSLength==T (no
     * truncation) and the leaf feeding x has an entirely ordinary, concrete shape - isolating the
     * ARRAY-input dimension from the truncation dimension
     * {@link #buildLSTMBlockMaxTSLengthTruncated} already covers.
     */
    private static SameDiff buildLSTMBlockArrayInput() {
        SameDiff sd = SameDiff.create();
        SDVariable maxTSLength = sd.constant("maxTSLength", Nd4j.createFromArray(new long[]{2L, 2L}));
        SDVariable xLeaf = var(sd, "xLeaf", 0.1, 0.02, 2, 2, 2);
        SDVariable x = sd.math().tanh(xLeaf);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable W = var(sd, "W", 0.1, 0.01, 4, 8);
        SDVariable Wci = var(sd, "Wci", 0.05, -0.01, 2);
        SDVariable Wcf = var(sd, "Wcf", -0.04, 0.012, 2);
        SDVariable Wco = var(sd, "Wco", 0.06, 0.015, 2);
        SDVariable b = var(sd, "b", 0.05, 0.01, 1, 8);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(true).forgetBias(1.0)
                .clippingCellValue(0.0).dataFormat(RnnDataFormat.TNS).build();
        SDVariable[] outs = new LSTMBlock(sd, maxTSLength, x, cLast, yLast, weights, config).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2, 2);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2, 2);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    /**
     * W/Wci/Wcf/Wco/b are ARRAY-typed (the output of {@code .mul(1.0)}, not a plain leaf), so
     * {@code getShape()} on them returns null. {@link RecurrentCellMath#lstmBlockForward}/
     * {@link RecurrentCellMath#lstmBlockBackward} derive gate/peephole widths from these weights
     * via {@code sd.split}/{@code sd.sizeAt}, so this must gradient-check without an NPE.
     */
    private static SameDiff buildLSTMBlockArrayWeights() {
        SameDiff sd = SameDiff.create();
        SDVariable maxTSLength = sd.constant("maxTSLength", Nd4j.createFromArray(new long[]{2L, 2L}));
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2, 2);
        SDVariable cLast = var(sd, "cLast", -0.1, 0.03, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable WLeaf = var(sd, "WLeaf", 0.1, 0.01, 4, 8);
        SDVariable WciLeaf = var(sd, "WciLeaf", 0.05, -0.01, 2);
        SDVariable WcfLeaf = var(sd, "WcfLeaf", -0.04, 0.012, 2);
        SDVariable WcoLeaf = var(sd, "WcoLeaf", 0.06, 0.015, 2);
        SDVariable bLeaf = var(sd, "bLeaf", 0.05, 0.01, 1, 8);
        SDVariable W = WLeaf.mul(1.0);
        SDVariable Wci = WciLeaf.mul(1.0);
        SDVariable Wcf = WcfLeaf.mul(1.0);
        SDVariable Wco = WcoLeaf.mul(1.0);
        SDVariable b = bLeaf.mul(1.0);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(true).forgetBias(1.0)
                .clippingCellValue(0.0).dataFormat(RnnDataFormat.TNS).build();
        SDVariable[] outs = new LSTMBlock(sd, maxTSLength, x, cLast, yLast, weights, config).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2, 2);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2, 2);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 2, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    // ================= LSTMBlockCell (first-order, peephole x clip) =================

    private static SameDiff buildLSTMBlockCell(boolean peephole, double clip) {
        SameDiff sd = SameDiff.create();
        double cLastLower = clip > 0.0 ? 2.0 : -0.1;
        double cLastStep = clip > 0.0 ? 0.4 : 0.03;
        SDVariable x = var(sd, "x", 0.1, 0.02, 2, 2);
        SDVariable cLast = var(sd, "cLast", cLastLower, cLastStep, 2, 2);
        SDVariable yLast = var(sd, "yLast", 0.08, -0.02, 2, 2);
        SDVariable W = var(sd, "W", 0.1, 0.01, 4, 8);
        SDVariable Wci = var(sd, "Wci", 0.05, -0.01, 2);
        SDVariable Wcf = var(sd, "Wcf", -0.04, 0.012, 2);
        SDVariable Wco = var(sd, "Wco", 0.06, 0.015, 2);
        SDVariable b = var(sd, "b", 0.05, 0.01, 1, 8);
        LSTMWeights weights = LSTMWeights.builder().weights(W).inputPeepholeWeights(Wci)
                .forgetPeepholeWeights(Wcf).outputPeepholeWeights(Wco).bias(b).build();
        LSTMConfiguration config = LSTMConfiguration.builder().peepHole(peephole).forgetBias(1.0)
                .clippingCellValue(clip).build();
        SDVariable[] outs = new LSTMBlockCell(sd, x, cLast, yLast, weights, config).outputVariables();
        SDVariable w1 = var(sd, "w1", 0.2, 0.01, 2, 2);
        SDVariable w2 = var(sd, "w2", -0.1, 0.012, 2, 2);
        SDVariable w3 = var(sd, "w3", 0.15, 0.01, 2, 2);
        SDVariable w4 = var(sd, "w4", -0.08, 0.02, 2, 2);
        SDVariable w5 = var(sd, "w5", 0.1, -0.015, 2, 2);
        SDVariable w6 = var(sd, "w6", -0.12, 0.02, 2, 2);
        SDVariable w7 = var(sd, "w7", 0.09, -0.012, 2, 2);
        SDVariable loss = outs[0].mul(w1).sum().add(outs[1].mul(w2).sum()).add(outs[2].mul(w3).sum())
                .add(outs[3].mul(w4).sum()).add(outs[4].mul(w5).sum()).add(outs[5].mul(w6).sum())
                .add(outs[6].mul(w7).sum());
        loss.markAsLoss();
        return sd;
    }

    private static SameDiff buildLSTMBlockCellNoPeepholeNoClip() {
        return buildLSTMBlockCell(false, 0.0);
    }

    private static SameDiff buildLSTMBlockCellPeepholeNoClip() {
        return buildLSTMBlockCell(true, 0.0);
    }

    private static SameDiff buildLSTMBlockCellNoPeepholeClip() {
        return buildLSTMBlockCell(false, 1.5);
    }

    private static SameDiff buildLSTMBlockCellPeepholeClip() {
        return buildLSTMBlockCell(true, 1.5);
    }

    // ================= Unrolled forward reconstruction matches the native op =================
    //
    // RecurrentCellMath.lstmLayerUnrolledForward/gruLayerUnrolledForward are sweep 1 of
    // LSTMLayerBp/GRUBp's own second-order doDiff (see each op's class javadoc). Rebuilding each
    // op's forward value through the SAME shared helper and comparing it to the actual native op's
    // output - rather than hand-writing an independent replica of the cell math in the test - makes
    // sure the production reconstruction and the test both exercise byte-identical logic, so this
    // catches a divergence in the helper itself that a from-scratch test replica could not.

    private static final class NamedCheck {
        final String name;
        final Runnable check;

        NamedCheck(String name, Runnable check) {
            this.name = name;
            this.check = check;
        }
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("unrolledForwardMatchesNativeCases")
    public void testUnrolledForwardMatchesNative(Nd4jBackend backend, String caseName, Runnable check) {
        check.run();
    }

    private static Stream<Arguments> unrolledForwardMatchesNativeCases() {
        List<NamedCheck> cases = Arrays.asList(
                new NamedCheck("LSTMLayer_unrolled_matches_native_fwd",
                        () -> checkLstmLayerUnrolledMatchesNative(false)),
                new NamedCheck("LSTMLayer_unrolled_matches_native_bwd",
                        () -> checkLstmLayerUnrolledMatchesNative(true)),
                new NamedCheck("GRU_unrolled_matches_native", SecondOrderGradientTestRecurrent::checkGruUnrolledMatchesNative));
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.check)));
    }

    /**
     * Builds the native {@link LSTMLayer} (TNS, FWD or BWD, with peephole) and
     * {@link RecurrentCellMath#lstmLayerUnrolledForward} on the same leaf tensors and asserts their
     * full-sequence {@code h} output is identical within floating-point round-off. TNS is used
     * directly (no permutation) since {@code lstmLayerUnrolledForward}'s {@code xTns} parameter is
     * already in TNS layout, matching native's dataFormat=0 exactly.
     */
    private static void checkLstmLayerUnrolledMatchesNative(boolean bwdTraversal) {
        int T = 3, bS = 2, nIn = 3, nOut = 2;
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, T, bS, nIn);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, bS, nOut);
        SDVariable cI = var(sd, "cI", 0.08, -0.02, bS, nOut);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, nIn, 4 * nOut);
        SDVariable Wr = var(sd, "Wr", -0.1, 0.012, nOut, 4 * nOut);
        SDVariable Wp = var(sd, "Wp", 0.07, -0.01, 3 * nOut);
        SDVariable b = var(sd, "b", 0.05, 0.015, 4 * nOut);
        LSTMLayerWeights weights = LSTMLayerWeights.builder().weights(Wx).rWeights(Wr).bias(b).peepholeWeights(Wp).build();
        LSTMLayerConfig config = lstmLayerConfig(LSTMDataFormat.TNS,
                bwdTraversal ? LSTMDirectionMode.BWD : LSTMDirectionMode.FWD,
                LSTMActivations.SIGMOID, LSTMActivations.TANH, LSTMActivations.TANH, 0.0, false, false);
        SDVariable hNative = new LSTMLayer(sd, x, cI, hI, null, weights, config).outputVariables()[0];

        RecurrentCellMath.LstmLayerUnrolledForward unrolled = RecurrentCellMath.lstmLayerUnrolledForward(sd, x, hI,
                cI, Wx, Wr, b, Wp, null, bwdTraversal, false, LSTMActivations.SIGMOID.ordinal(),
                LSTMActivations.TANH.ordinal(), LSTMActivations.TANH.ordinal(), 0.0, T, DataType.DOUBLE);
        SDVariable hUnrolled = sd.stack(0, unrolled.hOutput);

        INDArray expected = hNative.eval();
        INDArray actual = hUnrolled.eval();
        assertTrue(expected.equalsWithEps(actual, 1e-10),
                "lstmLayerUnrolledForward diverged from native LSTMLayer output (bwdTraversal=" + bwdTraversal
                        + "): expected " + expected + " but got " + actual);
    }

    /**
     * Builds the native {@link GRU} (linear-before-reset, no recurrent cell bias) and
     * {@link RecurrentCellMath#gruLayerUnrolledForward} on the same leaf tensors and asserts their
     * full-sequence {@code h} output is identical within floating-point round-off.
     */
    private static void checkGruUnrolledMatchesNative() {
        int T = 3, bS = 2, nIn = 3, nOut = 2;
        SameDiff sd = SameDiff.create();
        SDVariable x = var(sd, "x", 0.1, 0.02, T, bS, nIn);
        SDVariable hI = var(sd, "hI", -0.1, 0.03, bS, nOut);
        SDVariable Wx = var(sd, "Wx", 0.12, 0.01, nIn, 3 * nOut);
        SDVariable Wh = var(sd, "Wh", -0.1, 0.012, nOut, 3 * nOut);
        SDVariable b = var(sd, "b", 0.05, 0.015, 3 * nOut);
        SDVariable hNative = new GRU(sd, x, hI, Wx, Wh, b).outputVariables()[0];

        RecurrentCellMath.GruLayerUnrolledForward unrolled = RecurrentCellMath.gruLayerUnrolledForward(sd, x, hI, Wx,
                Wh, b, null, null, true, T, DataType.DOUBLE);
        SDVariable hUnrolled = sd.stack(0, unrolled.hOutput);

        INDArray expected = hNative.eval();
        INDArray actual = hUnrolled.eval();
        assertTrue(expected.equalsWithEps(actual, 1e-10),
                "gruLayerUnrolledForward diverged from native GRU output: expected " + expected + " but got " + actual);
    }
}
