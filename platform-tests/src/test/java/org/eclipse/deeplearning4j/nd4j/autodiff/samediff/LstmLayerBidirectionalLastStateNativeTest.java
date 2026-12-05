/*
 *  ******************************************************************************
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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Invariant: in every bidirectional lstmLayer mode, the forward slot of the last-step outputs
 * (hL[0], cL[0]) is exactly what a forward-only lstmLayer with the same forward weights and the
 * same per-batch sequence lengths returns. The forward pass of a bidirectional layer is the
 * forward-only recurrence, so the two can differ only if the bidirectional op mishandles its
 * forward slot. The backward slot has no forward-only counterpart: with sequence lengths the
 * bidirectional backward pass starts at limit - 1, while BWD-only starts at sL - 1.
 */
public class LstmLayerBidirectionalLastStateNativeTest {

    private static final long N_IN = 3;
    private static final long N_OUT = 4;

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (LSTMDirectionMode mode : new LSTMDirectionMode[]{LSTMDirectionMode.BIDIR_SUM,
                LSTMDirectionMode.BIDIR_CONCAT, LSTMDirectionMode.BIDIR_EXTRA_DIM}) {
            for (long sL : new long[]{1, 3}) {
                for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
                    for (boolean fullSequence : new boolean[]{true, false}) {
                        for (boolean lastC : new boolean[]{true, false}) {
                            cases.add(Arguments.of(mode, sL, dtype, fullSequence, lastC));
                        }
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} sL={1} {2} retFullSequence={3} retLastC={4}")
    @MethodSource("cases")
    public void forwardSlotOfLastStateMatchesForwardOnlyLayer(LSTMDirectionMode mode, long sL, DataType dtype,
                                                              boolean fullSequence, boolean lastC) {
        long bS = 3;
        Nd4j.getRandom().setSeed(4242 + sL);
        INDArray x = Nd4j.rand(dtype, sL, bS, N_IN);
        INDArray wx = Nd4j.rand(dtype, 2, N_IN, 4 * N_OUT);
        INDArray wh = Nd4j.rand(dtype, 2, N_OUT, 4 * N_OUT);
        INDArray b = Nd4j.rand(dtype, 2, 4 * N_OUT);
        INDArray seqLen = Nd4j.createFromArray(0, 1, (int) sL);

        List<INDArray> biOutputs = new ArrayList<>();
        if (fullSequence) biOutputs.add(Nd4j.create(dtype, bidirectionalOutputShape(mode, sL, bS)));
        INDArray biHL = Nd4j.create(dtype, 2, bS, N_OUT);
        INDArray biCL = Nd4j.create(dtype, 2, bS, N_OUT);
        biOutputs.add(biHL);
        if (lastC) biOutputs.add(biCL);
        runNative(x, wx, wh, b, seqLen, config(mode, fullSequence, lastC), biOutputs);

        List<INDArray> fwdOutputs = new ArrayList<>();
        if (fullSequence) fwdOutputs.add(Nd4j.create(dtype, sL, bS, N_OUT));
        INDArray fwdHL = Nd4j.create(dtype, bS, N_OUT);
        INDArray fwdCL = Nd4j.create(dtype, bS, N_OUT);
        fwdOutputs.add(fwdHL);
        if (lastC) fwdOutputs.add(fwdCL);
        runNative(x, wx.slice(0).dup(), wh.slice(0).dup(), b.slice(0).dup(), seqLen,
                config(LSTMDirectionMode.FWD, fullSequence, lastC), fwdOutputs);

        String context = mode + " sL=" + sL + " " + dtype + " retFullSequence=" + fullSequence + " retLastC=" + lastC;
        boolean hLMatches = fwdHL.equals(biHL.slice(0));
        boolean cLMatches = !lastC || fwdCL.equals(biCL.slice(0));
        assertTrue(hLMatches && cLMatches, context + ": forward slot hL matches=" + hLMatches + " cL matches="
                + cLMatches + "\nfwdHL=" + fwdHL + "\nbiHL=" + biHL + "\nfwdCL=" + fwdCL + "\nbiCL=" + biCL);
    }

    private static long[] bidirectionalOutputShape(LSTMDirectionMode mode, long sL, long bS) {
        switch (mode) {
            case BIDIR_CONCAT:
                return new long[]{sL, bS, 2 * N_OUT};
            case BIDIR_EXTRA_DIM:
                return new long[]{sL, 2, bS, N_OUT};
            default:
                return new long[]{sL, bS, N_OUT};
        }
    }

    private static LSTMLayerConfig config(LSTMDirectionMode mode, boolean fullSequence, boolean lastC) {
        return LSTMLayerConfig.builder()
                .lstmdataformat(LSTMDataFormat.TNS)
                .directionMode(mode)
                .gateAct(LSTMActivations.SIGMOID)
                .cellAct(LSTMActivations.TANH)
                .outAct(LSTMActivations.TANH)
                .retFullSequence(fullSequence)
                .retLastH(true)
                .retLastC(lastC)
                .cellClip(0)
                .build();
    }

    private static void runNative(INDArray x, INDArray wx, INDArray wh, INDArray b, INDArray seqLen,
                                  LSTMLayerConfig config, List<INDArray> outputs) {
        LSTMLayerWeights weights = LSTMLayerWeights.builder().iWeights(wx).irWeights(wh).iBias(b).build();
        LSTMLayer op = new LSTMLayer(x, null, null, seqLen, weights, config);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(op.inputArguments());
            ctx.setOutputArrays(outputs.toArray(new INDArray[0]));
            ctx.setIArguments(op.iArgs());
            ctx.setTArguments(op.tArgs());
            ctx.setBArguments(op.bArgs());
            Nd4j.exec(op, ctx);
        } catch (Exception e) {
            throw new IllegalStateException("native lstmLayer " + config.getDirectionMode() + " failed", e);
        }
    }
}
