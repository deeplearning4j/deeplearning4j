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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Forward output of {@code deconv3d} executed through a SameDiff output plan, compared with eager execution of the
 * same op on the same arrays, over every lifecycle step of repeated execution (warmup, freeze, capture, replay).
 *
 * <p>The graph mirrors the deconv3d case of {@code TestLayerOpValidation#testConv3d}: an input variable, weights and
 * an optional bias, {@code l2Loss} on the output, and (optionally) an analytic gradient pass before the forward passes,
 * the order the gradient check uses.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestDeconv3dPlanForward extends BaseOpValidation {

    private static final int EXECUTIONS = 8;

    static Stream<Arguments> deconvConfigs() {
        List<Arguments> out = new ArrayList<>();
        for (boolean ncdhw : new boolean[]{true, false}) {
            for (boolean bias : new boolean[]{true, false}) {
                for (boolean setArray : new boolean[]{true, false}) {
                    for (boolean gradFirst : new boolean[]{true, false}) {
                        String name = (ncdhw ? "NCDHW" : "NDHWC") + (bias ? "_bias" : "_noBias")
                                + (setArray ? "_setArray" : "_varArray") + (gradFirst ? "_gradFirst" : "_outputOnly");
                        out.add(Arguments.of(Named.of(name, new boolean[]{ncdhw, bias, setArray, gradFirst})));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest
    @MethodSource("deconvConfigs")
    public void testForwardMatchesEager(boolean[] config) {
        boolean ncdhw = config[0];
        boolean bias = config[1];
        boolean setArray = config[2];
        boolean gradFirst = config[3];

        Nd4j.getRandom().setSeed(12345);
        int nIn = 3;
        int[] shape = ncdhw ? new int[]{2, 3, 4, 5, 5} : new int[]{2, 4, 5, 5, 3};
        INDArray wArr = Nd4j.rand(new int[]{2, 2, 2, 3, nIn}).castTo(DataType.DOUBLE);   //[kD, kH, kW, oC, iC]
        INDArray bArr = Nd4j.rand(new int[]{3}).castTo(DataType.DOUBLE);
        INDArray inArr = Nd4j.rand(shape).muli(10).castTo(DataType.DOUBLE);

        DeConv3DConfig conf = DeConv3DConfig.builder()
                .kD(2).kH(2).kW(2)
                .isSameMode(true)
                .dataFormat(ncdhw ? DeConv3DConfig.NCDHW : DeConv3DConfig.NDHWC)
                .build();

        INDArray expected = Nd4j.exec(new DeConv3D(inArr.dup(), wArr.dup(), bias ? bArr.dup() : null, conf))[0];
        double expectedLoss = expected.mul(expected).sumNumber().doubleValue() / 2.0;

        SameDiff sd = SameDiff.create();
        SDVariable in;
        if (setArray) {
            in = sd.var("in", DataType.DOUBLE, shape);
        } else {
            in = sd.var("in", inArr.dup());
        }
        SDVariable w = sd.var(wArr.dup());
        SDVariable out;
        if (bias) {
            SDVariable b = sd.var(bArr.dup());
            out = sd.cnn().deconv3d("Deconv3d", in, w, b, conf);
        } else {
            out = sd.cnn().deconv3d("Deconv3d", in, w, conf);
        }
        if (setArray) {
            in.setArray(inArr.dup());
        }
        SDVariable loss = sd.loss.l2Loss("loss", out);
        sd.setLossVariables("loss");

        if (gradFirst) {
            Set<String> inputs = new HashSet<>();
            for (SDVariable v : sd.variables()) {
                if (!v.name().equals("Deconv3d") && !v.name().equals("loss") && v.dataType().isFPType()
                        && v.getVariableType() == VariableType.VARIABLE) {
                    inputs.add(v.name());
                }
            }
            sd.markDynamicShapePlanInputsMutable(inputs);
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), inputs);
            assertEquals(inputs.size(), grads.size());
        }

        List<String> failures = new ArrayList<>();
        for (int i = 0; i < EXECUTIONS; i++) {
            Map<String, INDArray> m = sd.output(Collections.emptyMap(), "loss");
            double actualLoss = m.get("loss").sumNumber().doubleValue();
            if (Math.abs(actualLoss - expectedLoss) > 1e-6 * Math.max(1.0, Math.abs(expectedLoss))) {
                failures.add("execution " + i + ": loss " + actualLoss + " expected " + expectedLoss);
            }
        }
        for (int i = 0; i < EXECUTIONS; i++) {
            INDArray actual = sd.output(Collections.emptyMap(), "Deconv3d").get("Deconv3d");
            double maxDiff = actual.sub(expected).amaxNumber().doubleValue();
            if (maxDiff > 1e-8) {
                failures.add("output execution " + i + ": max |diff| " + maxDiff);
            }
        }
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }
}
