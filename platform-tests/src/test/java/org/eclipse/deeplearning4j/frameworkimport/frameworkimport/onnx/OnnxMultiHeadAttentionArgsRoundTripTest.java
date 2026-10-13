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
package org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * onnx_multi_head_attention reads numHeads from INT_ARG(0), useCausalMask from INT_ARG(1) and scale
 * from T_ARG(0). SameDiff#dup and an SDZ reload rebuild the op from its saved properties through the
 * op descriptor, so the descriptor must map those properties onto the same arguments. A descriptor that
 * mapped numOutputs to INT_ARG(1) made every reloaded op causal.
 */
@Tag(TagNames.ONNX)
public class OnnxMultiHeadAttentionArgsRoundTripTest {

    private static final int NUM_HEADS = 2;
    private static final int HEAD_DIM = 4;
    private static final int SEQ = 3;
    private static final double SCALE = 0.3;
    private static final double TOLERANCE = 1e-5;

    @TempDir
    Path tempDir;

    @Test
    public void testNonCausalAttentionSurvivesReloads() throws Exception {
        assertSurvivesReloads(false, 1);
        assertSurvivesReloads(false, 3);
    }

    @Test
    public void testCausalAttentionSurvivesReloads() throws Exception {
        assertSurvivesReloads(true, 1);
        assertSurvivesReloads(true, 3);
    }

    private void assertSurvivesReloads(boolean causal, int numOutputs) throws Exception {
        String scenario = (causal ? "causal" : "non-causal") + " attention with " + numOutputs + " output(s)";
        Nd4j.getRandom().setSeed(4231);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("query", Nd4j.randn(DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM));
        inputs.put("key", Nd4j.randn(DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM));
        inputs.put("value", Nd4j.randn(DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM));

        // The comparisons below only catch a flipped causal flag if masking changes the result.
        INDArray flipped = Nd4j.exec(new OnnxMultiHeadAttention(inputs.get("query"), inputs.get("key"),
                inputs.get("value"), null, null, null, NUM_HEADS, SCALE, !causal, 1))[0];

        File saved = tempDir.resolve((causal ? "causal-" : "noncausal-") + numOutputs + ".sdz").toFile();
        File resaved = tempDir.resolve((causal ? "causal-" : "noncausal-") + numOutputs + "-again.sdz").toFile();
        Map<String, INDArray> expected;
        try (SameDiff sd = attentionGraph(causal, numOutputs)) {
            assertArgs(sd, causal, numOutputs, scenario + " as built");
            expected = run(sd, inputs);
            assertTrue(maxAbsDiff(expected.get("attention"), flipped) > 1e-3,
                    scenario + ": the inputs must give a different result with the causal flag flipped");

            try (SameDiff dup = sd.dup()) {
                assertArgs(dup, causal, numOutputs, scenario + " after dup");
                assertSameOutputs(expected, run(dup, inputs), scenario + " after dup");
            }
            SDZSerializer.save(sd, saved, false, Map.of());
        }

        // The optimized model cache saves a graph that was itself loaded from SDZ, so reload twice.
        try (SameDiff reloaded = SDZSerializer.load(saved, false)) {
            assertArgs(reloaded, causal, numOutputs, scenario + " after an SDZ reload");
            assertSameOutputs(expected, run(reloaded, inputs), scenario + " after an SDZ reload");
            SDZSerializer.save(reloaded, resaved, false, Map.of());
        }
        try (SameDiff reloadedTwice = SDZSerializer.load(resaved, false)) {
            assertArgs(reloadedTwice, causal, numOutputs, scenario + " after two SDZ reloads");
            assertSameOutputs(expected, run(reloadedTwice, inputs), scenario + " after two SDZ reloads");
        }
    }

    private static SameDiff attentionGraph(boolean causal, int numOutputs) {
        SameDiff sd = SameDiff.create();
        SDVariable query = sd.placeHolder("query", DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM);
        SDVariable key = sd.placeHolder("key", DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM);
        SDVariable value = sd.placeHolder("value", DataType.FLOAT, 1, SEQ, NUM_HEADS * HEAD_DIM);
        SDVariable[] outputs = new OnnxMultiHeadAttention(sd, query, key, value, null, null, null,
                NUM_HEADS, SCALE, causal, numOutputs).outputVariables();
        outputs[0].rename("attention");
        if (numOutputs == 3) {
            outputs[1].rename("present_key");
            outputs[2].rename("present_value");
        }
        return sd;
    }

    private static void assertArgs(SameDiff sd, boolean causal, int numOutputs, String where) {
        List<SameDiffOp> attention = new ArrayList<>();
        for (SameDiffOp op : sd.getOps().values()) {
            if (op.getOp() instanceof OnnxMultiHeadAttention) {
                attention.add(op);
            }
        }
        assertEquals(1, attention.size(), where + ": attention ops");
        OnnxMultiHeadAttention op = (OnnxMultiHeadAttention) attention.get(0).getOp();
        assertArrayEquals(new long[]{NUM_HEADS, causal ? 1 : 0}, op.iArgs(), where + ": numHeads and useCausalMask");
        assertArrayEquals(new double[]{SCALE}, op.tArgs(), 0.0, where + ": scale");
        assertEquals(0, op.bArgs().length, where + ": the native op takes no boolean arguments");
        assertEquals(numOutputs, op.getNumOutputs(), where + ": numOutputs");
        assertEquals(numOutputs, attention.get(0).getOutputsOfOp().size(), where + ": op outputs");
    }

    /** Every attention output the graph has, copied so it outlives the graph's session. */
    private static Map<String, INDArray> run(SameDiff sd, Map<String, INDArray> inputs) {
        List<String> names = new ArrayList<>();
        for (String name : new String[]{"attention", "present_key", "present_value"}) {
            if (sd.hasVariable(name)) {
                names.add(name);
            }
        }
        Map<String, INDArray> outputs = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> output : sd.output(inputs, names).entrySet()) {
            outputs.put(output.getKey(), output.getValue().dup());
        }
        return outputs;
    }

    private static void assertSameOutputs(Map<String, INDArray> expected, Map<String, INDArray> actual, String where) {
        assertEquals(expected.keySet(), actual.keySet(), where + ": outputs");
        for (String name : expected.keySet()) {
            assertArrayEquals(expected.get(name).shape(), actual.get(name).shape(), where + ": shape of " + name);
            double diff = maxAbsDiff(expected.get(name), actual.get(name));
            assertTrue(diff <= TOLERANCE, where + ": " + name + " differs by " + diff);
        }
    }

    private static double maxAbsDiff(INDArray expected, INDArray actual) {
        return Transforms.abs(expected.sub(actual.castTo(expected.dataType())), false).maxNumber().doubleValue();
    }
}
