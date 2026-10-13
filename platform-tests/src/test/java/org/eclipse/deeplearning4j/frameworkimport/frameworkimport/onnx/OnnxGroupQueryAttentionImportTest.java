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

import onnx.Onnx;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * com.microsoft GroupQueryAttention imports as causal onnx_multi_head_attention over past ++ current.
 * It used to import non-causal and pass the INT32 seqlens_k into the op's INT64 cache_position slot,
 * so every prompt token attended to the tokens after it. ORT is the reference: GQA is always causal,
 * with seqlens_k = total length - 1 when no sequence is padded. Features the op does not implement
 * must fail the import instead of being dropped.
 */
@Tag(TagNames.ONNX)
public class OnnxGroupQueryAttentionImportTest {

    private static final int NUM_HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_DIM = 8;
    private static final double TOLERANCE = 1e-4;
    private static final List<String> OUTPUTS = List.of("output", "present_key", "present_value");

    @TempDir
    Path tempDir;

    @Test
    public void testPromptWithoutPastMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(2, 4, 0);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(false), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    @Test
    public void testDecodeStepAfterPastMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(2, 1, 3);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(true), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    /** The same decode step for one sequence, which separates the batch handling from the decode itself. */
    @Test
    public void testDecodeStepAfterPastForOneSequenceMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 1, 3);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(true), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    /** A one-token prompt for two sequences: a decode-shaped query without a past. */
    @Test
    public void testOneTokenPromptMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(2, 1, 0);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(false), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    /** The second decode step for two sequences: both the past and the new token span one position. */
    @Test
    public void testDecodeStepAfterOneTokenPastMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(2, 1, 1);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(true), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    /** A multi-token chunk after a past: query i sees the past and the chunk up to itself. */
    @Test
    public void testChunkAfterPastMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 3);
        SameDiff sd = assertMatchesOrt(model(gqaGraph(inputs, nodeInputs(true), OUTPUTS)), inputs);
        assertImportedAsCausalAttention(sd);
    }

    @Test
    public void testRotaryInsideTheOpFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        inputs.put("cos_cache", Nd4j.ones(DataType.FLOAT, 8, HEAD_DIM / 2));
        inputs.put("sin_cache", Nd4j.zeros(DataType.FLOAT, 8, HEAD_DIM / 2));
        List<String> nodeInputs = new ArrayList<>(nodeInputs(false));
        nodeInputs.addAll(List.of("cos_cache", "sin_cache"));
        assertImportRejected(model(gqaGraph(inputs, nodeInputs, OUTPUTS, intAttr("do_rotary", 1))),
                inputs, "do_rotary");
    }

    @Test
    public void testSlidingWindowFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        assertImportRejected(model(gqaGraph(inputs, nodeInputs(false), OUTPUTS, intAttr("local_window_size", 2))),
                inputs, "local_window_size");
    }

    @Test
    public void testSoftcapFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        assertImportRejected(model(gqaGraph(inputs, nodeInputs(false), OUTPUTS, floatAttr("softcap", 1.0f))),
                inputs, "softcap");
    }

    @Test
    public void testSmoothSoftmaxFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        assertImportRejected(model(gqaGraph(inputs, nodeInputs(false), OUTPUTS, intAttr("smooth_softmax", 1))),
                inputs, "smooth_softmax");
    }

    @Test
    public void testAttentionScoreOutputFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        List<String> outputs = new ArrayList<>(OUTPUTS);
        outputs.add("output_qk");
        assertImportRejected(model(gqaGraph(inputs, nodeInputs(false), outputs, intAttr("qk_output", 1))),
                inputs, "qk_output");
    }

    @Test
    public void testPackedQkvFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        inputs.put("query", Nd4j.randn(DataType.FLOAT, 1, 2, (NUM_HEADS + 2 * KV_HEADS) * HEAD_DIM));
        inputs.remove("key");
        inputs.remove("value");
        List<String> nodeInputs = List.of("query", "", "", "", "", "seqlens_k", "total_sequence_length");
        assertImportRejected(model(gqaGraph(inputs, nodeInputs, OUTPUTS)), inputs, "packed QKV");
    }

    @Test
    public void testPositionIdsInputFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 2, 0);
        inputs.put("position_ids", Nd4j.createFromArray(new long[][]{{0L, 1L}}));
        List<String> nodeInputs = new ArrayList<>(nodeInputs(false));
        nodeInputs.addAll(List.of("", "", "position_ids"));
        assertImportRejected(model(gqaGraph(inputs, nodeInputs, OUTPUTS)), inputs, "position_ids");
    }

    @Test
    public void testPastKeyWithoutPastValueFailsImport() throws Exception {
        Map<String, INDArray> inputs = gqaInputs(1, 1, 3);
        inputs.remove("past_value");
        List<String> nodeInputs = List.of("query", "key", "value", "past_key", "", "seqlens_k", "total_sequence_length");
        assertImportRejected(model(gqaGraph(inputs, nodeInputs, OUTPUTS)), inputs,
                "past_key and past_value must be given together");
    }

    /** Unpadded GQA inputs: every sequence has past + seq valid positions. */
    private static Map<String, INDArray> gqaInputs(int batch, int seq, int past) {
        Nd4j.getRandom().setSeed(1234L + 31L * seq + past);
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("query", Nd4j.randn(DataType.FLOAT, batch, seq, NUM_HEADS * HEAD_DIM));
        inputs.put("key", Nd4j.randn(DataType.FLOAT, batch, seq, KV_HEADS * HEAD_DIM));
        inputs.put("value", Nd4j.randn(DataType.FLOAT, batch, seq, KV_HEADS * HEAD_DIM));
        if (past > 0) {
            inputs.put("past_key", Nd4j.randn(DataType.FLOAT, batch, KV_HEADS, past, HEAD_DIM));
            inputs.put("past_value", Nd4j.randn(DataType.FLOAT, batch, KV_HEADS, past, HEAD_DIM));
        }
        int[] seqlensK = new int[batch];
        Arrays.fill(seqlensK, past + seq - 1);
        inputs.put("seqlens_k", Nd4j.createFromArray(seqlensK));
        // A 1-element vector rather than a scalar: GQA accepts both, and the runner feeds rank 0 badly.
        inputs.put("total_sequence_length", Nd4j.createFromArray(new int[]{past + seq}));
        return inputs;
    }

    private static List<String> nodeInputs(boolean withPast) {
        return withPast
                ? List.of("query", "key", "value", "past_key", "past_value", "seqlens_k", "total_sequence_length")
                : List.of("query", "key", "value", "", "", "seqlens_k", "total_sequence_length");
    }

    /** One GroupQueryAttention node; the graph inputs are the given arrays. */
    private static Onnx.GraphProto gqaGraph(Map<String, INDArray> inputs, List<String> nodeInputs,
                                           List<String> nodeOutputs, Onnx.AttributeProto... extraAttributes) {
        Onnx.NodeProto.Builder node = Onnx.NodeProto.newBuilder()
                .setOpType("GroupQueryAttention").setDomain("com.microsoft").setName("gqa")
                .addAllInput(nodeInputs).addAllOutput(nodeOutputs)
                .addAttribute(intAttr("num_heads", NUM_HEADS))
                .addAttribute(intAttr("kv_num_heads", KV_HEADS));
        for (Onnx.AttributeProto attribute : extraAttributes) {
            node.addAttribute(attribute);
        }
        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder()
                .setName("group_query_attention")
                .addNode(node);
        for (Map.Entry<String, INDArray> input : inputs.entrySet()) {
            graph.addInput(makeValueInfo(input.getKey(), input.getValue().dataType(), input.getValue().shape()));
        }
        for (String output : nodeOutputs) {
            graph.addOutput(makeValueInfo(output, DataType.FLOAT, null));
        }
        return graph.build();
    }

    private static Onnx.ModelProto model(Onnx.GraphProto graph) {
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(DEFAULT_OPSET))
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("com.microsoft").setVersion(1))
                .build();
    }

    /** Runs the model through ONNX Runtime and the SameDiff import, and compares every output. */
    private SameDiff assertMatchesOrt(Onnx.ModelProto model, Map<String, INDArray> inputs) throws Exception {
        File modelFile = write(model);
        Nd4j.getExecutioner().commit();

        Map<String, INDArray> expected;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            expected = runner.exec(inputs);
        }
        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false);
        Map<String, INDArray> actual = sd.output(inputs, OUTPUTS);

        // Every output is compared before failing, per batch row, so a mismatch shows whether the
        // attention, the past copy or one sequence of the batch went wrong.
        List<String> mismatches = new ArrayList<>();
        for (String output : OUTPUTS) {
            INDArray want = expected.get(output);
            INDArray got = actual.get(output);
            assertNotNull(got, "SameDiff did not produce " + output);
            assertArrayEquals(want.shape(), got.shape(), "shape of " + output);
            double maxDiff = maxAbsDiff(want, got);
            if (maxDiff > TOLERANCE) {
                List<Double> perRow = new ArrayList<>();
                for (int row = 0; row < want.size(0); row++) {
                    perRow.add(maxAbsDiff(want.slice(row), got.slice(row)));
                }
                mismatches.add(output + " differs from ORT by up to " + maxDiff + ", per batch row " + perRow);
            }
        }
        assertTrue(mismatches.isEmpty(), String.join("; ", mismatches));
        return sd;
    }

    private static double maxAbsDiff(INDArray want, INDArray got) {
        return Transforms.abs(want.sub(got.castTo(want.dataType())), false).maxNumber().doubleValue();
    }

    /** One causal attention op over query, key, value, bias, past key and past value; no sequence lengths. */
    private static void assertImportedAsCausalAttention(SameDiff sd) {
        List<SameDiffOp> attention = new ArrayList<>();
        for (SameDiffOp op : sd.getOps().values()) {
            if (op.getOp() != null && "onnx_multi_head_attention".equals(op.getOp().opName())) {
                attention.add(op);
            }
        }
        assertEquals(1, attention.size(), "attention ops");
        SameDiffOp op = attention.get(0);
        List<String> inputs = op.getInputsToOp();
        assertEquals(6, inputs.size(), "query, key, value, bias, past key, past value: " + inputs);
        assertFalse(inputs.contains("seqlens_k") || inputs.contains("total_sequence_length"),
                "sequence lengths are not attention inputs: " + inputs);
        assertEquals(1L, ((DynamicCustomOp) op.getOp()).iArgs()[1], "GroupQueryAttention is causal");
    }

    private void assertImportRejected(Onnx.ModelProto model, Map<String, INDArray> inputs, String feature)
            throws Exception {
        File modelFile = write(model);
        Exception thrown = assertThrows(Exception.class,
                () -> new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false));
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            if (cause instanceof IllegalArgumentException && cause.getMessage() != null
                    && cause.getMessage().contains("GroupQueryAttention") && cause.getMessage().contains(feature)) {
                return;
            }
        }
        fail("Import must reject " + feature + ", but failed with: " + thrown);
    }

    private File write(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "gqa", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }
}
