/*
 * ******************************************************************************
 * *
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * See the NOTICE file distributed with this work for additional
 * * information regarding copyright ownership.
 * * Unless required by applicable law or agreed to in writing, software
 * * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * * License for the specific language governing permissions and limitations
 * * under the License.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.serialization;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.BaseND4JTest;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.SizeAt;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A custom op serializes its arguments plus the field-backed properties its op-def descriptor names past them
 * ({@link DynamicCustomOp#propertiesForFunction()}), and loading writes those properties back into the argument
 * lists by descriptor index. FusedRoPE's cos/sin form supplies ropeType only: writing the descriptor's rotaryDims
 * (INT slot 2) back used to pad the unsupplied slot 1 with null, and configureFromArguments then failed on load.
 */
public class CustomOpArgsRoundTripTest extends BaseND4JTest {

    @Test
    void fusedRoPEWithCosSinCachesSurvivesSdnbRoundTrip() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.linspace(-1.0, 1.0, 64, DataType.FLOAT).reshape(1, 4, 2, 8));
        INDArray angles = Nd4j.linspace(0.0, 1.5, 16, DataType.FLOAT).reshape(1, 4, 4);
        SDVariable cos = sd.constant("cos", Transforms.cos(angles, true));
        SDVariable sin = sd.constant("sin", Transforms.sin(angles, true));
        FusedRoPE rope = new FusedRoPE(sd, input, cos, sin, FusedRoPE.ROPE_TYPE_NEOX);
        String output = rope.outputVariable().name();
        INDArray expected = sd.outputSingle(Collections.emptyMap(), output);

        SameDiff copy = sd.dup();

        DynamicCustomOp loaded = (DynamicCustomOp) copy.getVariableOutputOp(output);
        assertArgumentsStartWith(rope.iArgs(), loaded.iArgs());
        assertArgumentsStartWith(rope.tArgs(), loaded.tArgs());
        assertEquals(expected, copy.outputSingle(Collections.emptyMap(), output));
    }

    @Test
    void fusedRoPEBpKeepsEveryArgumentThroughSdnbRoundTrip() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", Nd4j.linspace(-1.0, 1.0, 64, DataType.FLOAT).reshape(1, 4, 2, 8));
        SDVariable gradOut = sd.var("gradOut", Nd4j.linspace(0.5, -0.5, 64, DataType.FLOAT).reshape(1, 4, 2, 8));
        FusedRoPEBp ropeBp = new FusedRoPEBp(sd, input, gradOut, FusedRoPE.ROPE_TYPE_STANDARD, 3, 10000.0, 1.0, 4);
        String output = ropeBp.outputVariable().name();
        INDArray expected = sd.outputSingle(Collections.emptyMap(), output);

        SameDiff copy = sd.dup();

        DynamicCustomOp loaded = (DynamicCustomOp) copy.getVariableOutputOp(output);
        assertArrayEquals(ropeBp.iArgs(), loaded.iArgs());
        assertArrayEquals(ropeBp.tArgs(), loaded.tArgs());
        assertEquals(expected, copy.outputSingle(Collections.emptyMap(), output));
    }

    @Test
    void propertyPastAnUnsuppliedSlotLeavesTheArgumentsUnpadded() {
        FusedRoPE op = new FusedRoPE();
        op.addIArgument(FusedRoPE.ROPE_TYPE_GPTJ);
        Map<String, Object> properties = new HashMap<>();
        // rotaryDims is INT slot 2 of fused_rope; slot 1 (positionOffset) is not supplied
        properties.put("rotaryDims", 4L);

        op.setPropertiesForFunction(properties);
        op.configureFromArguments();

        assertArrayEquals(new long[]{FusedRoPE.ROPE_TYPE_GPTJ}, op.iArgs());
    }

    @Test
    void llmCustomOpsRoundTripDescriptorNamedPropertiesAndFp8RmsNorm() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", Nd4j.linspace(-1.0, 1.0, 16, DataType.FLOAT).reshape(2, 8));
        SDVariable skip = sd.var("skip", Nd4j.linspace(0.5, -0.5, 16, DataType.FLOAT).reshape(2, 8));
        SDVariable gamma = sd.constant("gamma", Nd4j.ones(DataType.FLOAT, 8));

        RmsNorm rms = new RmsNorm(sd, x, gamma, 1e-6);
        String rmsOutName = rms.outputVariable().name();
        SkipRmsNorm skipRms = new SkipRmsNorm(sd, x, skip, gamma, 1e-6);
        String skipRmsOutName = skipRms.outputVariable().name();
        SizeAt sizeAt = new SizeAt(sd, x, 1);
        String sizeAtOutName = sizeAt.outputVariable().name();

        SDVariable q = sd.var("q", Nd4j.linspace(-0.5, 0.5, 16, DataType.FLOAT).reshape(1, 2, 2, 4));
        SDVariable k = sd.var("k", Nd4j.linspace(-0.25, 0.25, 16, DataType.FLOAT).reshape(1, 2, 2, 4));
        SDVariable v = sd.var("v", Nd4j.linspace(0.1, 0.9, 16, DataType.FLOAT).reshape(1, 2, 2, 4));
        DotProductAttentionV2 attn = new DotProductAttentionV2(
                sd, q, v, k, null, null, null, null, null, null, 0.5, 0.0, true, false);
        String attnOutName = attn.outputVariables()[0].name();

        SameDiff copy = sd.dup();

        RmsNorm loadedRms = (RmsNorm) copy.getVariableOutputOp(rmsOutName);
        SkipRmsNorm loadedSkipRms = (SkipRmsNorm) copy.getVariableOutputOp(skipRmsOutName);
        SizeAt loadedSizeAt = (SizeAt) copy.getVariableOutputOp(sizeAtOutName);
        DotProductAttentionV2 loadedAttn = (DotProductAttentionV2) copy.getVariableOutputOp(attnOutName);

        assertArrayEquals(new double[]{1e-6}, loadedRms.tArgs(), 1e-12);
        assertArrayEquals(new double[]{1e-6}, loadedSkipRms.tArgs(), 1e-12);
        assertArrayEquals(new long[]{1L}, loadedSizeAt.iArgs());
        assertEquals(0.5, loadedAttn.tArgs()[0], 1e-12);

        // Verify rms_norm and skip_rms_norm succeed under WIDEN_COMPUTE FP8 shape inference & execution
        for (DataType fp8 : new DataType[]{DataType.FLOAT8, DataType.FLOAT8_E5M2}) {
            INDArray fx = Nd4j.linspace(-1.0, 1.0, 16, DataType.FLOAT).reshape(2, 8).castTo(fp8);
            INDArray fskip = Nd4j.linspace(0.25, -0.25, 16, DataType.FLOAT).reshape(2, 8).castTo(fp8);
            INDArray fgamma = Nd4j.ones(fp8, 8);
            INDArray rmsOut = Nd4j.exec(new RmsNorm(fx, fgamma, null, 1e-6))[0];
            assertEquals(fp8, rmsOut.dataType());
            assertArrayEquals(new long[]{2, 8}, rmsOut.shape());
            INDArray skipOut = Nd4j.exec(new SkipRmsNorm(fx, fskip, fgamma, null, 1e-6))[0];
            assertEquals(fp8, skipOut.dataType());
            assertArrayEquals(new long[]{2, 8}, skipOut.shape());
        }
    }

    private static void assertArgumentsStartWith(long[] original, long[] loaded) {
        assertTrue(loaded.length >= original.length, Arrays.toString(original) + " vs " + Arrays.toString(loaded));
        assertArrayEquals(original, Arrays.copyOf(loaded, original.length));
    }

    private static void assertArgumentsStartWith(double[] original, double[] loaded) {
        assertTrue(loaded.length >= original.length, Arrays.toString(original) + " vs " + Arrays.toString(loaded));
        assertArrayEquals(original, Arrays.copyOf(loaded, original.length));
    }
}
