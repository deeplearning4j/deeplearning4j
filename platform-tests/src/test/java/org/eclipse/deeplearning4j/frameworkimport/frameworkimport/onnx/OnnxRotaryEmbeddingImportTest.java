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
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnx.OnnxTensorUtils;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.frameworkimport.frameworkimport.onnx.OnnxOpTestHelper.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * RotaryEmbedding imports onto fused_rope, both the com.microsoft contrib op and ai.onnx
 * RotaryEmbedding-23. The import used to take every input as [B,S,hidden] with [B,S] position ids,
 * read ai.onnx inputs in the contrib order, multiply by the scale attribute that onnxruntime never
 * applies and ignore rotary_embedding_dim, so 4D input, a start position and partial rotation imported
 * wrong without an error. ONNX Runtime is the reference, except where it is stricter than the ONNX
 * spec; there the spec's own implementation is. Contracts the lowering cannot honour must fail the
 * import.
 */
@Tag(TagNames.ONNX)
public class OnnxRotaryEmbeddingImportTest {

    private static final int BATCH = 2;
    private static final int HEADS = 3;
    private static final int SEQ = 5;
    private static final int HEAD = 8;
    private static final int HIDDEN = HEADS * HEAD;
    private static final int MAX_POS = 12;
    private static final String MICROSOFT = "com.microsoft";
    private static final String OUTPUT = "output";
    private static final double TOLERANCE = 1e-5;
    /** Out of order and different per sequence, so a row read for the wrong token or sequence shows. */
    private static final long[][] POSITIONS = {{3, 4, 5, 6, 7}, {11, 0, 9, 2, 5}};
    private static final List<String> MICROSOFT_INPUTS = List.of("x", "position_ids", "cos_cache", "sin_cache");
    private static final List<String> ONNX_INPUTS = List.of("x", "cos_cache", "sin_cache", "position_ids");

    @TempDir
    Path tempDir;

    @BeforeEach
    public void seed() {
        Nd4j.getRandom().setSeed(12345L);
    }

    /**
     * The SmolVLM shape: the rotated tensor is an intermediate whose rank only value_info declares, and
     * the position ids have symbolic dims. It must stay one fused_rope between two reshapes.
     */
    @Test
    public void testDeclaredIntermediateMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2),
                identity("x", "hidden"),
                rope(MICROSOFT, List.of("hidden", "position_ids", "cos_cache", "sin_cache")))
                .addValueInfo(declared("hidden", DataType.FLOAT, -1, -1, HIDDEN));
        redeclare(graph, declared("position_ids", DataType.LONG, -1, -1));
        SameDiff sd = assertMatchesOrt(contribModel(graph), inputs);
        assertEquals(1, ops(sd, "fused_rope"), "fused_rope ops");
        assertEquals(2, ops(sd, "reshape"), "reshapes into heads and back");
        for (String op : List.of("slice", "concat", "tile", "range")) {
            assertEquals(0, ops(sd, op), op + " ops");
        }
    }

    /** One start position p0 gives every sequence the positions p0 .. p0+S-1. */
    @Test
    public void testStartPositionMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{4L}));
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2)), inputs);
    }

    /** A rank-0 start position. It is an initializer because the runner feeds rank 0 badly. */
    @Test
    public void testScalarStartPositionMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.remove("position_ids");
        Map<String, INDArray> constants = caches(HEAD / 2);
        constants.put("position_ids", Nd4j.scalar(6L));
        assertMatchesOrt(microsoftRope(inputs, constants), inputs);
    }

    @Test
    public void testInterleavedMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2), intAttr("interleaved", 1)), inputs);
    }

    /** rotary_embedding_dim rotates the first channels of every head and passes the rest through. */
    @Test
    public void testPartialRotationMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(microsoftRope(inputs, caches(2),
                intAttr("num_heads", HEADS), intAttr("rotary_embedding_dim", 4)), inputs);
    }

    @Test
    public void testInterleavedPartialRotationMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(microsoftRope(inputs, caches(2),
                intAttr("num_heads", HEADS), intAttr("rotary_embedding_dim", 4), intAttr("interleaved", 1)), inputs);
    }

    @Test
    public void testNumHeadsWithoutRotaryDimMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2), intAttr("num_heads", HEADS)), inputs);
    }

    /** onnxruntime reads scale but never applies it to the rotation, so the import must not either. */
    @Test
    public void testScaleIsIgnoredLikeOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2), floatAttr("scale", 0.5f)), inputs);
    }

    @Test
    public void testHeadsLayoutWithStartPositionMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{3L}));
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2)), inputs);
    }

    @Test
    public void testHeadsLayoutWithPositionIdsMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        assertMatchesOrt(microsoftRope(inputs, caches(HEAD / 2)), inputs);
    }

    /** A [B,N,S,H] intermediate, whose rank only value_info declares. */
    @Test
    public void testDeclaredHeadsLayoutIntermediateMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{2L}));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2),
                identity("x", "hidden"),
                rope(MICROSOFT, List.of("hidden", "position_ids", "cos_cache", "sin_cache")))
                .addValueInfo(declared("hidden", DataType.FLOAT, -1, HEADS, -1, HEAD));
        assertMatchesOrt(contribModel(graph), inputs);
    }

    /**
     * Nothing declares a rank: the input is taken as [B,S,hidden] and the position ids as [B,S], which
     * the graph checks when it runs. Both are fed only then: the import evaluates what it can over the
     * arrays it is given, so a sample would tell it their shapes.
     */
    @Test
    public void testUndeclaredIntermediatesMatchOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2),
                identity("x", "hidden"), identity("position_ids", "positions"),
                rope(MICROSOFT, List.of("hidden", "positions", "cos_cache", "sin_cache")));
        redeclare(graph, makeValueInfo("x", DataType.FLOAT, null));
        redeclare(graph, makeValueInfo("position_ids", DataType.LONG, null));
        SameDiff sd = assertMatchesOrt(contribModel(graph), without(inputs, "x", "position_ids"), inputs);
        assertChecksWhenRun(sd, "expects_rank_3");
        assertChecksWhenRun(sd, "expects_one_position_per_token");
    }

    /**
     * An undeclared intermediate is taken as [B,S,hidden]. When it is [B,N,S,H] instead, the graph
     * must refuse to run rather than rotate the wrong positions.
     */
    @Test
    public void testUndeclaredHeadsLayoutFailsAtRunTime() throws Exception {
        Map<String, INDArray> inputs = heads();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{3L}));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2),
                identity("x", "hidden"),
                rope(MICROSOFT, List.of("hidden", "position_ids", "cos_cache", "sin_cache")));
        redeclare(graph, makeValueInfo("x", DataType.FLOAT, null));
        assertFailsAtRunTime(contribModel(graph), inputs, "expects_rank_3");
    }

    /**
     * The shape of a 1D input has one entry, which a reshape would spread over the three that an
     * undeclared input is taken to have. The graph must refuse to run instead.
     */
    @Test
    public void testUndeclaredFlatInputFailsAtRunTime() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("x", uniform(BATCH * SEQ * HIDDEN));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2), rope(MICROSOFT, MICROSOFT_INPUTS));
        redeclare(graph, makeValueInfo("x", DataType.FLOAT, null));
        assertFailsAtRunTime(contribModel(graph), without(inputs, "x"), inputs, "expects_rank_3");
    }

    /** A 1D position_ids of undeclared length that holds one start position. */
    @Test
    public void testUndeclaredLengthStartPositionMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{4L}));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2), rope(MICROSOFT, MICROSOFT_INPUTS));
        redeclare(graph, declared("position_ids", DataType.LONG, -1));
        SameDiff sd = assertMatchesOrt(contribModel(graph), without(inputs, "position_ids"), inputs);
        assertChecksWhenRun(sd, "expects_one_start_position");
    }

    /**
     * A 1D position_ids of undeclared length is taken as one start position. When it holds a position
     * per token instead, the graph must refuse to run rather than add them to p0..p0+S-1.
     */
    @Test
    public void testUndeclaredLengthStartPositionFailsAtRunTime() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("position_ids", Nd4j.createFromArray(POSITIONS[0]));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2), rope(MICROSOFT, MICROSOFT_INPUTS));
        redeclare(graph, declared("position_ids", DataType.LONG, -1));
        assertFailsAtRunTime(contribModel(graph), inputs, "expects_one_start_position");
    }

    /**
     * Undeclared position ids are taken as [B,S]. When they turn out to be one start position, the
     * graph must refuse to run rather than look up every token's row from that one id. They are fed
     * only when the graph runs: the import evaluates what it can over the arrays it is given, so a
     * sample would tell it their shape.
     */
    @Test
    public void testUndeclaredPositionIdsHoldingAStartPositionFailAtRunTime() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{4L}));
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2), rope(MICROSOFT, MICROSOFT_INPUTS));
        redeclare(graph, makeValueInfo("position_ids", DataType.LONG, null));
        assertFailsAtRunTime(contribModel(graph), without(inputs, "position_ids"), inputs,
                "expects_one_position_per_token");
    }

    /** Undeclared position ids for [B,N,S,H] input are checked against B and S, not the heads. */
    @Test
    public void testHeadsLayoutWithUndeclaredPositionIdsMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        Onnx.GraphProto.Builder graph = graph(inputs, caches(HEAD / 2), rope(MICROSOFT, MICROSOFT_INPUTS));
        redeclare(graph, makeValueInfo("position_ids", DataType.LONG, null));
        SameDiff sd = assertMatchesOrt(contribModel(graph), without(inputs, "position_ids"), inputs);
        assertChecksWhenRun(sd, "expects_one_position_per_token");
    }

    @Test
    public void testOnnxHeadsLayoutMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        assertMatchesOrt(onnxRope(inputs, caches(HEAD / 2)), inputs);
    }

    /** Without position_ids the caches hold a row per token: [B,S,w]. */
    @Test
    public void testOnnxHeadsLayoutWithPerTokenCachesMatchesOrt() throws Exception {
        Map<String, INDArray> inputs = heads();
        inputs.remove("position_ids");
        inputs.put("cos_cache", uniform(BATCH, SEQ, HEAD / 2));
        inputs.put("sin_cache", uniform(BATCH, SEQ, HEAD / 2));
        assertMatchesOrt(onnxModel(graph(inputs, Map.of(), rope("", ONNX_INPUTS.subList(0, 3)))), inputs);
    }

    @Test
    public void testOnnxTokensWithPerTokenCachesMatchOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.remove("position_ids");
        inputs.put("cos_cache", uniform(BATCH, SEQ, HEAD / 2));
        inputs.put("sin_cache", uniform(BATCH, SEQ, HEAD / 2));
        assertMatchesOrt(onnxModel(graph(inputs, Map.of(),
                rope("", ONNX_INPUTS.subList(0, 3), intAttr("num_heads", HEADS)))), inputs);
    }

    @Test
    public void testOnnxInterleavedTokensMatchOrt() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertMatchesOrt(onnxRope(inputs, caches(HEAD / 2),
                intAttr("num_heads", HEADS), intAttr("interleaved", 1)), inputs);
    }

    /**
     * Partial rotation against ORT, which also checks the spec implementation that
     * {@link #testOnnxWideCacheRotatesWithItsFirstColumns} relies on.
     */
    @Test
    public void testOnnxPartialRotationMatchesOrtAndTheSpec() throws Exception {
        for (boolean interleaved : new boolean[]{false, true}) {
            Map<String, INDArray> inputs = heads();
            Map<String, INDArray> caches = caches(2);
            File modelFile = write(onnxRope(inputs, caches,
                    intAttr("rotary_embedding_dim", 4), intAttr("interleaved", interleaved ? 1 : 0)));
            INDArray ort = runOrt(modelFile, inputs);
            INDArray spec = specRotaryEmbedding(inputs.get("x"), caches.get("cos_cache"), caches.get("sin_cache"),
                    POSITIONS, 4, interleaved);
            assertTrue(maxAbsDiff(ort, spec) <= TOLERANCE,
                    "the spec implementation differs from ORT by " + maxAbsDiff(ort, spec) + ", interleaved=" + interleaved);
            assertImportComputes(modelFile, inputs, ort, "ORT, interleaved=" + interleaved);
        }
    }

    /**
     * The spec rotates with the first rotary_embedding_dim/2 columns of a wider cache. onnxruntime
     * rejects any cache that is not exactly that wide, so the reference is the spec's implementation.
     */
    @Test
    public void testOnnxWideCacheRotatesWithItsFirstColumns() throws Exception {
        for (boolean interleaved : new boolean[]{false, true}) {
            Map<String, INDArray> inputs = heads();
            Map<String, INDArray> caches = caches(HEAD / 2);
            File modelFile = write(onnxRope(inputs, caches,
                    intAttr("rotary_embedding_dim", 4), intAttr("interleaved", interleaved ? 1 : 0)));
            INDArray spec = specRotaryEmbedding(inputs.get("x"), caches.get("cos_cache"), caches.get("sin_cache"),
                    POSITIONS, 4, interleaved);
            assertImportComputes(modelFile, inputs, spec, "the spec implementation, interleaved=" + interleaved);
        }
    }

    @Test
    public void testPackedBatchingFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(HEAD / 2), intAttr("is_packed_batching", 1)),
                inputs, "is_packed_batching");
    }

    @Test
    public void testRotaryDimWithoutNumHeadsFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(2), intAttr("rotary_embedding_dim", 4)),
                inputs, "needs num_heads");
    }

    @Test
    public void testOnnxTokensWithoutNumHeadsFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(onnxRope(inputs, caches(HEAD / 2)), inputs, "3D input needs num_heads");
    }

    @Test
    public void testOddRotaryDimFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(HEAD / 2),
                intAttr("num_heads", HEADS), intAttr("rotary_embedding_dim", 3)), inputs, "must be even");
    }

    @Test
    public void testRotaryDimBeyondTheHeadFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(HEAD),
                intAttr("num_heads", HEADS), intAttr("rotary_embedding_dim", 2 * HEAD)), inputs, "exceeds the head size");
    }

    /** onnxruntime reads position p at p*rotary_embedding_dim/2, which is row p only for a cache that wide. */
    @Test
    public void testContribCacheWiderThanTheRotationFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(HEAD / 2),
                intAttr("num_heads", HEADS), intAttr("rotary_embedding_dim", 4)), inputs, "flat offset");
    }

    @Test
    public void testOnnxCacheNarrowerThanTheRotationFailsImport() throws Exception {
        Map<String, INDArray> inputs = heads();
        assertImportRejected(onnxRope(inputs, caches(2)), inputs, "narrower than");
    }

    /**
     * A cache whose width nothing declares is sliced to the columns that rotate. When it is narrower,
     * the graph must refuse to run rather than read past the end of its rows.
     */
    @Test
    public void testUndeclaredNarrowOnnxCacheFailsAtRunTime() throws Exception {
        Map<String, INDArray> inputs = heads();
        inputs.putAll(caches(2));
        Onnx.GraphProto.Builder graph = graph(inputs, Map.of(),
                identity("cos_cache", "cos"), identity("sin_cache", "sin"),
                rope("", List.of("x", "cos", "sin", "position_ids")));
        redeclare(graph, makeValueInfo("cos_cache", DataType.FLOAT, null));
        redeclare(graph, makeValueInfo("sin_cache", DataType.FLOAT, null));
        // The slice of the 2-wide rows to the 4 columns that rotate 8 channels.
        assertFailsAtRunTime(onnxModel(graph), inputs, "interval [0, 4] is out of bounds for dimension 2 with size 2");
    }

    @Test
    public void testHiddenSizeOfPartialHeadsFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        assertImportRejected(microsoftRope(inputs, caches(5)), inputs, "whole number of heads");
    }

    @Test
    public void testHeadsLayoutWithOtherHeadSizeFailsImport() throws Exception {
        Map<String, INDArray> inputs = heads();
        assertImportRejected(microsoftRope(inputs, caches(3)), inputs, "has H=8 but heads of 6 channels");
    }

    @Test
    public void testHeadsLayoutWithOtherNumHeadsFailsImport() throws Exception {
        Map<String, INDArray> inputs = heads();
        assertImportRejected(microsoftRope(inputs, caches(HEAD / 2), intAttr("num_heads", 2)),
                inputs, "has N=3 but num_heads=2");
    }

    @Test
    public void testCacheOfWrongRankFailsImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        Map<String, INDArray> caches = new LinkedHashMap<>();
        caches.put("cos_cache", uniform(MAX_POS, HEAD / 2, 1));
        caches.put("sin_cache", uniform(MAX_POS, HEAD / 2, 1));
        assertImportRejected(microsoftRope(inputs, caches), inputs, "cos_cache must be 2D");
    }

    @Test
    public void testCachesOfDifferentWidthsFailImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        Map<String, INDArray> caches = caches(HEAD / 2);
        caches.put("sin_cache", uniform(MAX_POS, 2));
        assertImportRejected(microsoftRope(inputs, caches), inputs, "but sin_cache is 2 wide");
    }

    @Test
    public void testSeveralStartPositionsFailImport() throws Exception {
        Map<String, INDArray> inputs = tokens();
        inputs.put("position_ids", Nd4j.createFromArray(new long[]{0L, 1L, 2L}));
        assertImportRejected(microsoftRope(inputs, caches(HEAD / 2)), inputs,
                "one start position or [batch, sequence]");
    }

    /** [B,S,hidden] input with [B,S] position ids. */
    private static Map<String, INDArray> tokens() {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", uniform(BATCH, SEQ, HIDDEN));
        inputs.put("position_ids", Nd4j.createFromArray(POSITIONS));
        return inputs;
    }

    /** [B,N,S,H] input with [B,S] position ids. */
    private static Map<String, INDArray> heads() {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", uniform(BATCH, HEADS, SEQ, HEAD));
        inputs.put("position_ids", Nd4j.createFromArray(POSITIONS));
        return inputs;
    }

    /** The inputs but the named ones, for an import that must not see their samples. */
    private static Map<String, INDArray> without(Map<String, INDArray> inputs, String... names) {
        Map<String, INDArray> rest = new LinkedHashMap<>(inputs);
        for (String name : names) {
            rest.remove(name);
        }
        return rest;
    }

    /** [maxPos, width] caches. Random rather than real angles: the import must not depend on them. */
    private static Map<String, INDArray> caches(long width) {
        Map<String, INDArray> caches = new LinkedHashMap<>();
        caches.put("cos_cache", uniform(MAX_POS, width));
        caches.put("sin_cache", uniform(MAX_POS, width));
        return caches;
    }

    private static INDArray uniform(long... shape) {
        return Nd4j.rand(DataType.FLOAT, shape).muli(2).subi(1);
    }

    private static Onnx.NodeProto rope(String domain, List<String> inputs, Onnx.AttributeProto... attributes) {
        Onnx.NodeProto.Builder node = Onnx.NodeProto.newBuilder()
                .setOpType("RotaryEmbedding").setName("rope")
                .addAllInput(inputs).addOutput(OUTPUT);
        if (!domain.isEmpty()) {
            node.setDomain(domain);
        }
        for (Onnx.AttributeProto attribute : attributes) {
            node.addAttribute(attribute);
        }
        return node.build();
    }

    private static Onnx.NodeProto identity(String input, String output) {
        return Onnx.NodeProto.newBuilder()
                .setOpType("Identity").setName("identity_" + output)
                .addInput(input).addOutput(output)
                .build();
    }

    /** The nodes over the given graph inputs, declared with their shapes, and initializers. */
    private static Onnx.GraphProto.Builder graph(Map<String, INDArray> inputs, Map<String, INDArray> constants,
                                                 Onnx.NodeProto... nodes) {
        Onnx.GraphProto.Builder graph = Onnx.GraphProto.newBuilder().setName("rotary_embedding");
        for (Onnx.NodeProto node : nodes) {
            graph.addNode(node);
        }
        for (Map.Entry<String, INDArray> input : inputs.entrySet()) {
            graph.addInput(makeValueInfo(input.getKey(), input.getValue().dataType(), input.getValue().shape()));
        }
        for (Map.Entry<String, INDArray> constant : constants.entrySet()) {
            graph.addInitializer(OnnxTensorUtils.toTensorProto(constant.getValue(), constant.getKey()));
        }
        graph.addOutput(makeValueInfo(OUTPUT, DataType.FLOAT, null));
        return graph;
    }

    /** Replaces the declaration of a graph input. */
    private static void redeclare(Onnx.GraphProto.Builder graph, Onnx.ValueInfoProto input) {
        for (int i = 0; i < graph.getInputCount(); i++) {
            if (graph.getInput(i).getName().equals(input.getName())) {
                graph.setInput(i, input);
                return;
            }
        }
        throw new IllegalArgumentException("No graph input " + input.getName());
    }

    /** A tensor declaration in which a negative dim is symbolic. */
    private static Onnx.ValueInfoProto declared(String name, DataType dataType, long... dims) {
        Onnx.TensorShapeProto.Builder shape = Onnx.TensorShapeProto.newBuilder();
        for (int axis = 0; axis < dims.length; axis++) {
            Onnx.TensorShapeProto.Dimension.Builder dim = Onnx.TensorShapeProto.Dimension.newBuilder();
            if (dims[axis] < 0) {
                dim.setDimParam(name + "_" + axis);
            } else {
                dim.setDimValue(dims[axis]);
            }
            shape.addDim(dim);
        }
        Onnx.ValueInfoProto.Builder info = makeValueInfo(name, dataType, null).toBuilder();
        info.getTypeBuilder().getTensorTypeBuilder().setShape(shape);
        return info.build();
    }

    /** com.microsoft RotaryEmbedding over the given graph inputs and initializers. */
    private static Onnx.ModelProto microsoftRope(Map<String, INDArray> inputs, Map<String, INDArray> constants,
                                                 Onnx.AttributeProto... attributes) {
        return contribModel(graph(inputs, constants, rope(MICROSOFT, MICROSOFT_INPUTS, attributes)));
    }

    /** ai.onnx RotaryEmbedding with position ids over the given graph inputs and initializers. */
    private static Onnx.ModelProto onnxRope(Map<String, INDArray> inputs, Map<String, INDArray> constants,
                                            Onnx.AttributeProto... attributes) {
        return onnxModel(graph(inputs, constants, rope("", ONNX_INPUTS, attributes)));
    }

    private static Onnx.ModelProto contribModel(Onnx.GraphProto.Builder graph) {
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .setGraph(graph)
                .addOpsetImport(opset("", DEFAULT_OPSET))
                .addOpsetImport(opset(MICROSOFT, 1))
                .build();
    }

    /** RotaryEmbedding joined the default domain in opset 23, which comes with IR version 11. */
    private static Onnx.ModelProto onnxModel(Onnx.GraphProto.Builder graph) {
        return Onnx.ModelProto.newBuilder()
                .setIrVersion(11)
                .setGraph(graph)
                .addOpsetImport(opset("", 23))
                .build();
    }

    private static Onnx.OperatorSetIdProto opset(String domain, long version) {
        return Onnx.OperatorSetIdProto.newBuilder().setDomain(domain).setVersion(version).build();
    }

    private SameDiff assertMatchesOrt(Onnx.ModelProto model, Map<String, INDArray> inputs) throws Exception {
        return assertMatchesOrt(model, inputs, inputs);
    }

    /** As above, with the import given only some of the inputs the run is fed. */
    private SameDiff assertMatchesOrt(Onnx.ModelProto model, Map<String, INDArray> importInputs,
                                      Map<String, INDArray> runInputs) throws Exception {
        File modelFile = write(model);
        return assertImportComputes(modelFile, importInputs, runInputs, runOrt(modelFile, runInputs), "ORT");
    }

    private static INDArray runOrt(File modelFile, Map<String, INDArray> inputs) throws Exception {
        Nd4j.getExecutioner().commit();
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            return runner.exec(inputs).get(OUTPUT);
        }
    }

    /** Imports the model, runs it and compares the output, per batch row when it differs. */
    private static SameDiff assertImportComputes(File modelFile, Map<String, INDArray> inputs, INDArray expected,
                                                 String reference) throws Exception {
        return assertImportComputes(modelFile, inputs, inputs, expected, reference);
    }

    /** As above, with the import given only some of the inputs the run is fed. */
    private static SameDiff assertImportComputes(File modelFile, Map<String, INDArray> importInputs,
                                                 Map<String, INDArray> runInputs, INDArray expected,
                                                 String reference) throws Exception {
        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), importInputs, false, false);
        INDArray actual = sd.output(runInputs, OUTPUT).get(OUTPUT);
        assertNotNull(actual, "SameDiff did not produce " + OUTPUT);
        assertArrayEquals(expected.shape(), actual.shape(), "shape of " + OUTPUT);
        double maxDiff = maxAbsDiff(expected, actual);
        if (maxDiff > TOLERANCE) {
            List<Double> perRow = new ArrayList<>();
            for (int row = 0; row < expected.size(0); row++) {
                perRow.add(maxAbsDiff(expected.slice(row), actual.slice(row)));
            }
            fail(OUTPUT + " differs from " + reference + " by up to " + maxDiff + ", per batch row " + perRow);
        }
        return sd;
    }

    private static double maxAbsDiff(INDArray want, INDArray got) {
        return Transforms.abs(want.sub(got.castTo(want.dataType())), false).maxNumber().doubleValue();
    }

    /**
     * The ONNX reference implementation for [B,N,S,H] input and [maxPos, w] caches read at the given
     * positions: the first rotated/2 columns of a row rotate the first rotated channels of every head,
     * as two halves or as adjacent pairs, and the other channels pass through.
     */
    private static INDArray specRotaryEmbedding(INDArray x, INDArray cosCache, INDArray sinCache,
                                                long[][] positions, int rotated, boolean interleaved) {
        long[] shape = x.shape();
        int heads = (int) shape[1];
        int seq = (int) shape[2];
        int head = (int) shape[3];
        int width = (int) cosCache.size(1);
        int half = rotated / 2;
        float[] in = x.dup('c').data().asFloat();
        float[] cos = cosCache.dup('c').data().asFloat();
        float[] sin = sinCache.dup('c').data().asFloat();
        float[] out = in.clone();
        for (int b = 0; b < shape[0]; b++) {
            for (int n = 0; n < heads; n++) {
                for (int s = 0; s < seq; s++) {
                    int base = ((b * heads + n) * seq + s) * head;
                    int row = (int) positions[b][s] * width;
                    for (int i = 0; i < half; i++) {
                        int first = base + (interleaved ? 2 * i : i);
                        int second = base + (interleaved ? 2 * i + 1 : i + half);
                        float c = cos[row + i];
                        float sn = sin[row + i];
                        out[first] = in[first] * c - in[second] * sn;
                        out[second] = in[first] * sn + in[second] * c;
                    }
                }
            }
        }
        return Nd4j.create(out, shape, 'c');
    }

    private static long ops(SameDiff sd, String opName) {
        return sd.getOps().values().stream()
                .filter(op -> op.getOp() != null && opName.equals(op.getOp().opName()))
                .count();
    }

    /** The import must have built the named check, which the graph makes when it runs. */
    private static void assertChecksWhenRun(SameDiff sd, String guard) {
        assertTrue(sd.getVariables().keySet().stream().anyMatch(name -> name.contains(guard)),
                "The graph must check " + guard + " when it runs");
    }

    private static boolean mentions(Throwable thrown, String text) {
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            if (cause.getMessage() != null && cause.getMessage().contains(text)) {
                return true;
            }
        }
        return false;
    }

    private void assertImportRejected(Onnx.ModelProto model, Map<String, INDArray> inputs, String feature)
            throws Exception {
        File modelFile = write(model);
        Exception thrown = assertThrows(Exception.class,
                () -> new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), inputs, false, false));
        for (Throwable cause = thrown; cause != null; cause = cause.getCause()) {
            if (cause instanceof IllegalArgumentException && cause.getMessage() != null
                    && cause.getMessage().contains("RotaryEmbedding") && cause.getMessage().contains(feature)) {
                return;
            }
        }
        fail("Import must reject " + feature + ", but failed with: " + thrown);
    }

    /** The model must import and then fail to run, with the given text somewhere in the cause chain. */
    private void assertFailsAtRunTime(Onnx.ModelProto model, Map<String, INDArray> inputs, String text)
            throws Exception {
        assertFailsAtRunTime(model, inputs, inputs, text);
    }

    /** As above, with the import given only some of the inputs the run is fed. */
    private void assertFailsAtRunTime(Onnx.ModelProto model, Map<String, INDArray> importInputs,
                                      Map<String, INDArray> runInputs, String text) throws Exception {
        File modelFile = write(model);
        SameDiff sd = new OnnxFrameworkImporter().runImport(modelFile.getAbsolutePath(), importInputs, false, false);
        Exception thrown = assertThrows(Exception.class, () -> sd.output(runInputs, OUTPUT));
        assertTrue(mentions(thrown, text), "The run must fail with " + text + ", but failed with: " + thrown);
    }

    private File write(Onnx.ModelProto model) throws Exception {
        File modelFile = Files.createTempFile(tempDir, "rope", ".onnx").toFile();
        Files.write(modelFile.toPath(), model.toByteArray());
        return modelFile;
    }
}
