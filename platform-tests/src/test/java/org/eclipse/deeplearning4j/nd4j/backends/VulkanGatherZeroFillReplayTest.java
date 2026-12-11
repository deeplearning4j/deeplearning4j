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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.Split;
import org.nd4j.linalg.api.ops.impl.shape.Unstack;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Out-of-range index contract for gather and embedding_lookup under Vulkan DSP replay.
 *
 * <p>Contract (ADR 0128): an index that is negative or {@code >= dim} contributes ZERO for the
 * whole slice it would have selected -- it is never clamped to the nearest valid element
 * (TensorFlow-GPU semantics; the same policy as CPU and CUDA). The index values live on the
 * device and change between replays, so the zero-fill must be evaluated by the replayed kernel
 * itself on every step - a capture-time host check or a value baked into the recorded command
 * buffer would return the step-0 rows on later steps.</p>
 *
 * <p>Each case is a one-op SameDiff graph compiled into a DSP plan that must reach the
 * REPLAYING state on Vulkan ({@link DspPlanAssertions#assertFullyReplaying}) with no
 * slot-by-slot or fallback execution. Step 0 captures; steps 1..3 replay with new table data
 * and new indices, including negative, {@code == dim}, far-above-dim and int32-extreme values.
 * The gather node carries an explicit {@code checkIndices=false} boolean argument (gather.cpp
 * defaults B_ARG(0) to true when absent). embedding_lookup has no checkIndices argument; its eager
 * path delegates to a gather with checkIndices=false (embedding_lookup.cpp), and its capture step
 * still uses in-range ids so that every out-of-range id is seen only by replays. Both the axis-0
 * and the axis-1 gather lower to ONE GatherToSpirv dispatch (VulkanOpLowerings.cpp; the recorder's
 * GatherPolicy admits any static axis).</p>
 *
 * <p>Grid-stride movement: gather, gather_nd, split, unstack and concat each run once with more
 * output elements than 65535 (the portable maxComputeWorkGroupCount[0]) x 256 (the largest row
 * workgroup size). Every movement/copy lowering launches {@code vulkanRowSchedule(elements, 1)}
 * workgroups (grid clamped to 65535) and strides {@code i += gridX * workgroupSize}, and the
 * recorder sizes the dispatch with the same {@code rowKernelGeometry}, so the eager path and
 * DSP replay must both produce exactly one dispatch and the exact CPU result. split, unstack and
 * concat run both through DSP replay and eagerly (one op, one commit).</p>
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):</p>
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanGatherZeroFillReplayTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan gather / embedding_lookup zero-fill on every DSP replay; movement ops grid-stride past 65535 x 256")
public class VulkanGatherZeroFillReplayTest {

    private static final String VULKAN_BINDINGS_CLASS =
            "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /** Step 0 captures; every later step replays the captured dispatches with new data. */
    private static final int STEPS = 4;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(),
                "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanGatherZeroFillReplayTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance()
                .getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanGatherZeroFillReplayTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN",
                System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanGatherZeroFillReplayTest selected device[{}]='{}'",
                selectedDeviceId, selectedDeviceName);
    }

    // ── gather ──────────────────────────────────────────────────────────────

    @Test
    @DisplayName("gather axis 0: changing in-range / negative / >= dim row ids zero-fill on capture and every replay")
    void gatherAxis0ZeroFillsOnEveryReplay() {
        final int rows = 6;
        final int cols = 4;
        final long[] tableShape = {rows, cols};
        final long[] indexShape = {6};
        runCase("gather axis 0 [6,4] x INT32[6]", "gather",
                List.of(
                        new InputSpec("x", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), tableShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT32, indexShape,
                                step -> Nd4j.createFromArray(gatherRowIds(step, rows)))),
                (sd, v) -> gatherNode(sd, v, 0),
                new OutputSpec(DataType.FLOAT, new long[]{6, cols},
                        step -> gatherRowsOracle(tableValues(step, rows * cols), gatherRowIds(step, rows),
                                rows, cols)));
    }

    @Test
    @DisplayName("gather axis 1: changing column ids incl. -1 and int32 extremes zero-fill on every replay")
    void gatherAxis1ZeroFillsOnEveryReplay() {
        final int rows = 3;
        final int cols = 7;
        final long[] tableShape = {rows, cols};
        final long[] indexShape = {5};
        runCase("gather axis 1 [3,7] x INT32[5]", "gather",
                List.of(
                        new InputSpec("x", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), tableShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT32, indexShape,
                                step -> Nd4j.createFromArray(gatherColumnIds(step, cols)))),
                (sd, v) -> gatherNode(sd, v, 1),
                new OutputSpec(DataType.FLOAT, new long[]{rows, 5},
                        step -> gatherColumnsOracle(tableValues(step, rows * cols), gatherColumnIds(step, cols),
                                rows, cols)));
    }

    // ── embedding_lookup ────────────────────────────────────────────────────

    @Test
    @DisplayName("embedding_lookup rank-3 table: out-of-range ids on every replay step zero-fill")
    void embeddingLookupZeroFillsOnEveryReplay() {
        final int rows = 5;
        final int height = 2;
        final int width = 3;
        final long[] tableShape = {rows, height, width};
        final long[] indexShape = {4};
        runCase("embedding_lookup [5,2,3] x INT32[4]", "embedding_lookup",
                List.of(
                        new InputSpec("table", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * height * width), tableShape,
                                        DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT32, indexShape,
                                step -> Nd4j.createFromArray(embeddingIds(step, rows)))),
                (sd, v) -> new EmbeddingLookup(sd, v.get("table"), v.get("indices"), PartitionMode.MOD)
                        .outputVariable(),
                new OutputSpec(DataType.FLOAT, new long[]{4, height, width},
                        step -> gatherRowsOracle(tableValues(step, rows * height * width), embeddingIds(step, rows),
                                rows, height * width)));
    }

    // ── narrow id dtypes (widened in-shader, CUDA static_cast<LongType> zero-fill) ──

    @Test
    @DisplayName("gather axis 0 with INT8 ids: -128 / -1 / 127 / >= dim zero-fill on capture and every replay")
    void gatherInt8IdsZeroFillOnEveryReplay() {
        final int rows = 6;
        final int cols = 4;
        final long[] tableShape = {rows, cols};
        final long[] indexShape = {6};
        runCase("gather axis 0 [6,4] x INT8[6]", "gather",
                List.of(
                        new InputSpec("x", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), tableShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT8, indexShape,
                                step -> Nd4j.createFromArray(toBytes(int8RowIds(step, rows))))),
                (sd, v) -> gatherNode(sd, v, 0),
                new OutputSpec(DataType.FLOAT, new long[]{6, cols},
                        step -> gatherRowsOracle(tableValues(step, rows * cols), int8RowIds(step, rows),
                                rows, cols)));
    }

    @Test
    @DisplayName("gather axis 1 with UINT8 ids: 128..255 are large positive ids (never negative) and zero-fill when >= dim")
    void gatherUint8IdsZeroFillOnEveryReplay() {
        final int rows = 3;
        final int cols = 7;
        final long[] tableShape = {rows, cols};
        final long[] indexShape = {6};
        runCase("gather axis 1 [3,7] x UINT8[6]", "gather",
                List.of(
                        new InputSpec("x", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), tableShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.UINT8, indexShape,
                                step -> Nd4j.createFromArray(uint8ColumnIds(step, cols)).castTo(DataType.UINT8))),
                (sd, v) -> gatherNode(sd, v, 1),
                new OutputSpec(DataType.FLOAT, new long[]{rows, 6},
                        step -> gatherColumnsOracle(tableValues(step, rows * cols), uint8ColumnIds(step, cols),
                                rows, cols)));
    }

    @Test
    @DisplayName("embedding_lookup with INT16 ids: -32768 / 32767 / negative / >= rows zero-fill on every replay")
    void embeddingLookupInt16IdsZeroFillOnEveryReplay() {
        final int rows = 5;
        final int height = 2;
        final int width = 3;
        final long[] tableShape = {rows, height, width};
        final long[] indexShape = {4};
        runCase("embedding_lookup [5,2,3] x INT16[4]", "embedding_lookup",
                List.of(
                        new InputSpec("table", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * height * width), tableShape,
                                        DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT16, indexShape,
                                step -> Nd4j.createFromArray(toShorts(int16EmbeddingIds(step, rows))))),
                (sd, v) -> new EmbeddingLookup(sd, v.get("table"), v.get("indices"), PartitionMode.MOD)
                        .outputVariable(),
                new OutputSpec(DataType.FLOAT, new long[]{4, height, width},
                        step -> gatherRowsOracle(tableValues(step, rows * height * width),
                                int16EmbeddingIds(step, rows), rows, height * width)));
    }

    @Test
    @DisplayName("gather_nd with INT16 coordinates: every out-of-range coordinate zero-fills its point on every replay")
    void gatherNdInt16CoordinatesZeroFillOnEveryReplay() {
        final int rows = 5;
        final int cols = 4;
        final int points = 6;
        final long[] dataShape = {rows, cols};
        final long[] indexShape = {points, 2};
        runCase("gather_nd [5,4] x INT16[6,2]", "gather_nd",
                List.of(
                        new InputSpec("x", DataType.FLOAT, dataShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), dataShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT16, indexShape,
                                step -> Nd4j.createFromArray(toShorts(gatherNdCoordinates(step, rows, cols)))
                                        .reshape(indexShape))),
                (sd, v) -> new GatherNd(sd, v.get("x"), v.get("indices")).outputVariable(),
                new OutputSpec(DataType.FLOAT, new long[]{points},
                        step -> gatherNdOracle(tableValues(step, rows * cols),
                                gatherNdCoordinates(step, rows, cols), rows, cols)));
    }

    // ── grid-stride: more output elements than 65535 workgroups x workgroup size ──

    /**
     * 4097 x 4096 = 16,781,312 output elements, more than 65535 (the portable
     * maxComputeWorkGroupCount[0]) x 256 (the largest row workgroup size) = 16,776,960. The
     * previous one-workgroup-per-element launch could not dispatch this; the grid-stride launch
     * (grid clamped to 65535) must make every invocation cover at least two elements.
     */
    @Test
    @DisplayName("gather axis 0 with > 65535 x 256 output elements: one grid-stride dispatch, exact on every replay")
    void gatherBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int rows = 16;
        final int cols = 4096;
        final int ids = 4097;
        final long[] tableShape = {rows, cols};
        final long[] indexShape = {ids};
        runCase("gather axis 0 [16,4096] x INT32[4097]", "gather",
                List.of(
                        new InputSpec("x", DataType.FLOAT, tableShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), tableShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT32, indexShape,
                                step -> Nd4j.createFromArray(largeRowIds(step, ids, rows)))),
                (sd, v) -> gatherNode(sd, v, 0),
                new OutputSpec(DataType.FLOAT, new long[]{ids, cols},
                        step -> gatherRowsOracle(tableValues(step, rows * cols), largeRowIds(step, ids, rows),
                                rows, cols)));
    }

    /** Same element count through the generic movement lowering (gather_nd, INT16 coordinates). */
    @Test
    @DisplayName("gather_nd with > 65535 x 256 output elements: one grid-stride dispatch, exact on every replay")
    void gatherNdBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int rows = 16;
        final int cols = 4096;
        final int ids = 4097;
        final long[] dataShape = {rows, cols};
        final long[] indexShape = {ids, 1};
        runCase("gather_nd [16,4096] x INT16[4097,1]", "gather_nd",
                List.of(
                        new InputSpec("x", DataType.FLOAT, dataShape,
                                step -> Nd4j.create(tableValues(step, rows * cols), dataShape, DataType.FLOAT)),
                        new InputSpec("indices", DataType.INT16, indexShape,
                                step -> Nd4j.createFromArray(toShorts(largeRowIds(step, ids, rows)))
                                        .reshape(indexShape))),
                (sd, v) -> new GatherNd(sd, v.get("x"), v.get("indices")).outputVariable(),
                new OutputSpec(DataType.FLOAT, new long[]{ids, cols},
                        step -> gatherRowsOracle(tableValues(step, rows * cols), largeRowIds(step, ids, rows),
                                rows, cols)));
    }

    /** Rows of every grid-stride movement case; LARGE_ROWS x LARGE_COLS = 16,781,312 > 65535 x 256. */
    private static final int LARGE_ROWS = 4097;
    private static final int LARGE_COLS = 4096;

    @Test
    @DisplayName("split [4097,8192] into 2 along axis 1 (2 x 16,781,312 elements): one grid-stride dispatch, exact on every replay")
    void splitBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final long[] inputShape = {LARGE_ROWS, 2L * LARGE_COLS};
        runMultiOutputCase("split [4097,8192] -> 2 x [4097,4096]", "split",
                List.of(new InputSpec("x", DataType.FLOAT, inputShape,
                        step -> Nd4j.create(tableValues(step, LARGE_ROWS * 2 * LARGE_COLS), inputShape,
                                DataType.FLOAT))),
                (sd, v) -> new Split(sd, v.get("x"), 2, 1).outputVariables(),
                List.of(halfOutputSpec(0), halfOutputSpec(1)));
    }

    @Test
    @DisplayName("unstack [4097,2,4096] along axis 1 (strided 2 x 16,781,312 elements): one grid-stride dispatch, exact on every replay")
    void unstackBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final long[] inputShape = {LARGE_ROWS, 2, LARGE_COLS};
        runMultiOutputCase("unstack [4097,2,4096] axis 1 -> 2 x [4097,4096]", "unstack",
                List.of(new InputSpec("x", DataType.FLOAT, inputShape,
                        step -> Nd4j.create(tableValues(step, LARGE_ROWS * 2 * LARGE_COLS), inputShape,
                                DataType.FLOAT))),
                (sd, v) -> new Unstack(sd, v.get("x"), 1, 2).outputVariables(),
                List.of(halfOutputSpec(0), halfOutputSpec(1)));
    }

    @Test
    @DisplayName("concat 2 x [4097,2048] along axis 1 (16,781,312 elements): one grid-stride dispatch, exact on every replay")
    void concatBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int half = LARGE_COLS / 2;
        final long[] inputShape = {LARGE_ROWS, half};
        runCase("concat 2 x [4097,2048] axis 1 -> [4097,4096]", "concat",
                List.of(
                        new InputSpec("a", DataType.FLOAT, inputShape,
                                step -> Nd4j.create(concatLeftValues(step), inputShape, DataType.FLOAT)),
                        new InputSpec("b", DataType.FLOAT, inputShape,
                                step -> Nd4j.create(concatRightValues(step), inputShape, DataType.FLOAT))),
                (sd, v) -> new Concat(sd, 1, v.get("a"), v.get("b")).outputVariable(),
                new OutputSpec(DataType.FLOAT, new long[]{LARGE_ROWS, LARGE_COLS},
                        step -> concatColumnsOracle(concatLeftValues(step), concatRightValues(step),
                                LARGE_ROWS, half, half)));
    }

    // ── grid-stride movement, eager (no SameDiff, no DSP plan) ──────────────

    @Test
    @DisplayName("eager split [4097,8192] into 2 along axis 1: one grid-stride dispatch, exact vs CPU")
    void eagerSplitBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int step = 1;
        try (INDArray input = Nd4j.create(tableValues(step, LARGE_ROWS * 2 * LARGE_COLS),
                new long[]{LARGE_ROWS, 2L * LARGE_COLS}, DataType.FLOAT)) {
            runEagerCase("eager split [4097,8192] -> 2 x [4097,4096]", new Split(input, 2, 1),
                    List.of(halfOutputSpec(0), halfOutputSpec(1)), step);
        }
    }

    @Test
    @DisplayName("eager unstack [4097,2,4096] along axis 1: one grid-stride dispatch, exact vs CPU")
    void eagerUnstackBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int step = 2;
        try (INDArray input = Nd4j.create(tableValues(step, LARGE_ROWS * 2 * LARGE_COLS),
                new long[]{LARGE_ROWS, 2, LARGE_COLS}, DataType.FLOAT)) {
            runEagerCase("eager unstack [4097,2,4096] axis 1 -> 2 x [4097,4096]", new Unstack(input, 1, 2),
                    List.of(halfOutputSpec(0), halfOutputSpec(1)), step);
        }
    }

    @Test
    @DisplayName("eager concat 2 x [4097,2048] along axis 1: one grid-stride dispatch, exact vs CPU")
    void eagerConcatBeyondWorkgroupCountLimitIsOneGridStrideDispatch() {
        final int step = 3;
        final int half = LARGE_COLS / 2;
        final long[] inputShape = {LARGE_ROWS, half};
        try (INDArray left = Nd4j.create(concatLeftValues(step), inputShape, DataType.FLOAT);
             INDArray right = Nd4j.create(concatRightValues(step), inputShape, DataType.FLOAT)) {
            runEagerCase("eager concat 2 x [4097,2048] axis 1 -> [4097,4096]", new Concat(1, left, right),
                    List.of(new OutputSpec(DataType.FLOAT, new long[]{LARGE_ROWS, LARGE_COLS},
                            s -> concatColumnsOracle(concatLeftValues(s), concatRightValues(s),
                                    LARGE_ROWS, half, half))),
                    step);
        }
    }

    /**
     * Output {@code part} of splitting a C-order [LARGE_ROWS, 2 * LARGE_COLS] table (or unstacking
     * a [LARGE_ROWS, 2, LARGE_COLS] table along axis 1 - the same element mapping) into two
     * [LARGE_ROWS, LARGE_COLS] halves.
     */
    private static OutputSpec halfOutputSpec(int part) {
        return new OutputSpec(DataType.FLOAT, new long[]{LARGE_ROWS, LARGE_COLS},
                step -> halfColumnsOracle(tableValues(step, LARGE_ROWS * 2 * LARGE_COLS),
                        LARGE_ROWS, LARGE_COLS, part));
    }

    private static float[] concatLeftValues(int step) {
        return tableValues(step, LARGE_ROWS * (LARGE_COLS / 2));
    }

    /** Offset from the left input so a swapped or duplicated input is visible. */
    private static float[] concatRightValues(int step) {
        return tableValues(step + 7, LARGE_ROWS * (LARGE_COLS / 2));
    }

    private static SDVariable gatherNode(SameDiff sd, Map<String, SDVariable> v, int axis) {
        Gather gather = new Gather(sd, v.get("x"), v.get("indices"), axis, false);
        // gather.cpp: B_ARG(0) is checkIndices and defaults to true when absent.
        gather.addBArgument(false);
        return gather.outputVariable();
    }

    // ── per-step indices ────────────────────────────────────────────────────

    /**
     * Row ids for {@code rows} rows. Every step mixes in-range ids with -1 (must read row 0, not
     * wrap to the last row), {@code rows}, a step-dependent far-above-dim id and an int32
     * extreme; the in-range ids move every step so a stale replay is visible.
     */
    private static int[] gatherRowIds(int step, int rows) {
        return new int[]{
                Math.floorMod(step * 2 + 1, rows),
                -1 - step * 3,
                rows + step * 5,
                (step % 2 == 0) ? Integer.MAX_VALUE : Integer.MIN_VALUE,
                Math.floorMod(rows - 2 - step, rows),
                (step % 2 == 0) ? -rows : 2 * rows + step
        };
    }

    private static int[] gatherColumnIds(int step, int cols) {
        return new int[]{
                (step % 2 == 0) ? -1 : cols,
                Math.floorMod(step + 2, cols),
                (step % 2 == 0) ? Integer.MIN_VALUE : Integer.MAX_VALUE,
                cols + 3 + step,
                -2 - step
        };
    }

    /** Step 0 (capture) is in range; every replay step carries negative and >= rows ids. */
    private static int[] embeddingIds(int step, int rows) {
        if (step == 0) {
            return new int[]{rows - 1, 0, 2, 1};
        }
        return new int[]{
                -step,
                rows + step,
                Math.floorMod(step + 1, rows),
                (step % 2 == 0) ? Integer.MAX_VALUE : Integer.MIN_VALUE
        };
    }

    /** INT8 row ids: the int8 extremes and in-range ids that move every step. */
    private static int[] int8RowIds(int step, int rows) {
        return new int[]{
                Math.floorMod(step * 2 + 1, rows),
                -1 - step,
                rows + step,
                (step % 2 == 0) ? Byte.MAX_VALUE : Byte.MIN_VALUE,
                Math.floorMod(rows - 2 - step, rows),
                (step % 2 == 0) ? -rows : 2 * rows + step
        };
    }

    /**
     * UINT8 column ids in [0, 255]. Values >= 128 have the int8 sign bit set; CUDA reads them as
     * positive (static_cast of an unsigned char), so they zero-fill against {@code cols}, never
     * against 0.
     */
    private static int[] uint8ColumnIds(int step, int cols) {
        return new int[]{
                (step % 2 == 0) ? cols : 255,
                Math.floorMod(step + 2, cols),
                128 + step,
                Math.floorMod(cols - 1 - step, cols),
                200 - step,
                step
        };
    }

    /** INT16 ids; step 0 (capture) in range, every replay carries the int16 extremes. */
    private static int[] int16EmbeddingIds(int step, int rows) {
        if (step == 0) {
            return new int[]{rows - 1, 0, 2, 1};
        }
        return new int[]{
                -step,
                rows + step,
                Math.floorMod(step + 1, rows),
                (step % 2 == 0) ? Short.MAX_VALUE : Short.MIN_VALUE
        };
    }

    /** Six (row, col) coordinate pairs, row-major; each pair mixes zero-filled and in-range values. */
    private static int[] gatherNdCoordinates(int step, int rows, int cols) {
        return new int[]{
                Math.floorMod(step + 1, rows), Math.floorMod(step * 3, cols),
                -1 - step, cols + step,
                rows + step, -2,
                (step % 2 == 0) ? Short.MAX_VALUE : Short.MIN_VALUE, Math.floorMod(step + 1, cols),
                Math.floorMod(rows - 1 - step, rows), (step % 2 == 0) ? Short.MIN_VALUE : Short.MAX_VALUE,
                2, 1
        };
    }

    /** Row ids for the grid-stride case: every id class, in a step-dependent pattern. */
    private static int[] largeRowIds(int step, int count, int rows) {
        int[] out = new int[count];
        for (int i = 0; i < count; i++) {
            switch (Math.floorMod(i + step, 5)) {
                case 0: out[i] = -1 - i % 7; break;
                case 1: out[i] = rows + i % 11; break;
                default: out[i] = Math.floorMod(i * 7 + step * 3, rows); break;
            }
        }
        return out;
    }

    private static byte[] toBytes(int[] values) {
        byte[] out = new byte[values.length];
        for (int i = 0; i < values.length; i++) {
            assertEquals(values[i], (byte) values[i], "int8 id out of range");
            out[i] = (byte) values[i];
        }
        return out;
    }

    private static short[] toShorts(int[] values) {
        short[] out = new short[values.length];
        for (int i = 0; i < values.length; i++) {
            assertEquals(values[i], (short) values[i], "int16 id out of range");
            out[i] = (short) values[i];
        }
        return out;
    }

    // ── pure-Java references ────────────────────────────────────────────────

    /** Values k/64, |k| <= 32, step-dependent so stale table data is visible. */
    private static float[] tableValues(int step, int length) {
        float[] out = new float[length];
        for (int i = 0; i < length; i++) {
            out[i] = (Math.floorMod(i * 37L + step * 11L + 5L, 65L) - 32L) / 64.0f;
        }
        return out;
    }

    /** ADR 0128: an out-of-range index is never clamped -- it contributes zero. */
    private static boolean inRange(int index, int dim) {
        return index >= 0 && index < dim;
    }

    /** Row gather of a C-order [rows, rowWidth] table; out-of-range ids zero-fill their row. */
    private static float[] gatherRowsOracle(float[] table, int[] ids, int rows, int rowWidth) {
        assertEquals(rows * rowWidth, table.length, "gather oracle table length");
        float[] out = new float[ids.length * rowWidth];
        for (int i = 0; i < ids.length; i++) {
            if (!inRange(ids[i], rows)) continue; // out[] is already zero-initialized
            System.arraycopy(table, ids[i] * rowWidth, out, i * rowWidth, rowWidth);
        }
        return out;
    }

    /**
     * Axis-1 gather of a C-order [rows, cols] table; out-of-range ids zero-fill their column.
     * Result [rows, ids].
     */
    private static float[] gatherColumnsOracle(float[] table, int[] ids, int rows, int cols) {
        assertEquals(rows * cols, table.length, "gather oracle table length");
        float[] out = new float[rows * ids.length];
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < ids.length; j++) {
                if (!inRange(ids[j], cols)) continue; // zero-fill (ADR 0128)
                out[r * ids.length + j] = table[r * cols + ids[j]];
            }
        }
        return out;
    }

    /**
     * gather_nd over a C-order [rows, cols] table with (row, col) pairs; a pair with either
     * coordinate out of range zero-fills that point (ADR 0128).
     */
    private static float[] gatherNdOracle(float[] table, int[] coordinates, int rows, int cols) {
        assertEquals(rows * cols, table.length, "gather_nd oracle table length");
        float[] out = new float[coordinates.length / 2];
        for (int i = 0; i < out.length; i++) {
            final int row = coordinates[2 * i];
            final int col = coordinates[2 * i + 1];
            if (!inRange(row, rows) || !inRange(col, cols)) continue; // zero-fill (ADR 0128)
            out[i] = table[row * cols + col];
        }
        return out;
    }

    /** Columns [part * cols, (part + 1) * cols) of a C-order [rows, 2 * cols] table. */
    private static float[] halfColumnsOracle(float[] table, int rows, int cols, int part) {
        assertEquals((long) rows * 2L * cols, table.length, "split oracle table length");
        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(table, r * 2 * cols + part * cols, out, r * cols, cols);
        }
        return out;
    }

    /** C-order [rows, leftCols + rightCols] concatenation of [rows, leftCols] and [rows, rightCols]. */
    private static float[] concatColumnsOracle(float[] left, float[] right, int rows, int leftCols,
                                               int rightCols) {
        assertEquals((long) rows * leftCols, left.length, "concat oracle left length");
        assertEquals((long) rows * rightCols, right.length, "concat oracle right length");
        int width = leftCols + rightCols;
        float[] out = new float[rows * width];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(left, r * leftCols, out, r * width, leftCols);
            System.arraycopy(right, r * rightCols, out, r * width + leftCols, rightCols);
        }
        return out;
    }

    // ── strict replay runner ────────────────────────────────────────────────

    private void runCase(String label, String canonicalOpName, List<InputSpec> inputSpecs,
                         GraphBuilder graphBuilder, OutputSpec expected) {
        runMultiOutputCase(label, canonicalOpName, inputSpecs,
                (sd, v) -> new SDVariable[]{graphBuilder.build(sd, v)},
                Collections.singletonList(expected));
    }

    private void runMultiOutputCase(String label, String canonicalOpName, List<InputSpec> inputSpecs,
                                    MultiOutputGraphBuilder graphBuilder, List<OutputSpec> expected) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                label + ": setDevice must succeed");
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, SDVariable> variables = new LinkedHashMap<>();
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            for (InputSpec spec : inputSpecs) {
                variables.put(spec.name, sameDiff.placeHolder(spec.name, spec.dataType, spec.shape));
                inputs.put(spec.name, spec.arrayAt(0));
            }
            SDVariable[] outputs = graphBuilder.build(sameDiff, variables);
            assertEquals(expected.size(), outputs.length, label + ": graph output count");
            List<String> outputNameList = new ArrayList<>(outputs.length);
            for (int o = 0; o < outputs.length; o++) {
                String name = outputs.length == 1 ? OUTPUT : OUTPUT + o;
                sameDiff.updateVariableNameAndReference(outputs[o], name);
                outputNameList.add(name);
            }
            String[] outputNames = outputNameList.toArray(new String[0]);
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(outputNames).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            for (int step = 0; step < STEPS; step++) {
                if (step > 0) {
                    for (InputSpec spec : inputSpecs) {
                        // assign keeps the step-0 array bound, so replay reads the new values in place.
                        inputs.get(spec.name).assign(spec.arrayAt(step));
                    }
                }
                Map<String, INDArray> results = sameDiff.output(inputs, outputNames);
                for (int o = 0; o < outputNames.length; o++) {
                    INDArray result = results.get(outputNames[o]);
                    String where = outputNames[o] + " at step " + step;
                    assertNotNull(result, label + ": no output " + where);
                    OutputSpec spec = expected.get(o);
                    assertEquals(spec.dataType, result.dataType(), label + ": dtype of " + where);
                    assertArrayEquals(spec.shape, result.shape(), label + ": shape of " + where);
                    // Pure data movement: every element must match exactly.
                    assertArrayEquals(spec.oracle.apply(step), result.dup('c').toFloatVector(), 0.0f,
                            () -> label + ": values of " + where + describeIndices(inputs));
                }
            }

            assertEquals(1, sameDiff.dsp().numSegments(),
                    label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpPresentInPlan(sameDiff, canonicalOpName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0,
                    label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertMovementDispatches(label, diagnosticJson, expected.size());
        log.info("{}: PASS ({} steps, {} dispatch(es))", label, STEPS, expected.size());
    }

    /**
     * Eager path: executes {@code op} once outside SameDiff, commits, and asserts the eager
     * capture/replay recorded one grid-stride dispatch per output and every output equals the oracle exactly.
     */
    private void runEagerCase(String label, CustomOp op, List<OutputSpec> expected, int step) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                label + ": setDevice must succeed");
        DspDiagnostics.clear();
        INDArray[] results;
        String diagnosticJson;
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary read below
        // (no assertNoFallbacks here, so FALLBACK is not needed).
        try (DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY)) {
            results = Nd4j.exec(op);
            Nd4j.getExecutioner().commit();
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        }

        assertNotNull(results, label + ": no outputs");
        assertEquals(expected.size(), results.length, label + ": output count");
        for (int o = 0; o < results.length; o++) {
            OutputSpec spec = expected.get(o);
            String where = "output " + o;
            assertNotNull(results[o], label + ": null " + where);
            assertEquals(spec.dataType, results[o].dataType(), label + ": dtype of " + where);
            assertArrayEquals(spec.shape, results[o].shape(), label + ": shape of " + where);
            assertArrayEquals(spec.oracle.apply(step), results[o].dup('c').toFloatVector(), 0.0f,
                    label + ": values of " + where);
        }
        assertMovementDispatches(label, diagnosticJson, expected.size());
        log.info("{}: PASS (eager, {} dispatch(es))", label, expected.size());
    }

    private static void assertOneMovementDispatch(String label, String diagnosticJson) {
        assertMovementDispatches(label, diagnosticJson, 1L);
    }

    private static void assertMovementDispatches(String label, String diagnosticJson, long expectedDispatches) {
        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        assertEquals(expectedDispatches, jsonLongMetric(diagnosticJson, "num_dispatches"),
                () -> label + ": a movement op must be exactly one grid-stride compute dispatch per output:\n"
                        + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "replay_count") > 0,
                () -> label + ": replay_count must be positive:\n" + diagnosticJson);
        assertEquals(selectedDeviceName, jsonStringMetric(diagnosticJson, "device_name"),
                label + ": replay ran on a different Vulkan device");
        if (Boolean.getBoolean("nd4j.vulkan.test.requireHardware")) {
            String lower = selectedDeviceName.toLowerCase(Locale.ROOT);
            assertFalse(lower.contains("lavapipe") || lower.contains("llvmpipe"),
                    label + ": strict hardware mode selected a software device");
        }
    }

    /** Index inputs in a failure message; movement cases without indices print nothing. */
    private static String describeIndices(Map<String, INDArray> inputs) {
        INDArray indices = inputs.get("indices");
        return indices == null ? "" : " (indices " + indices.dup('c') + ")";
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    @FunctionalInterface
    private interface GraphBuilder {
        SDVariable build(SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    @FunctionalInterface
    private interface MultiOutputGraphBuilder {
        SDVariable[] build(SameDiff sameDiff, Map<String, SDVariable> variables);
    }

    private static final class InputSpec {
        private final String name;
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<INDArray> arrays;

        private InputSpec(String name, DataType dataType, long[] shape, IntFunction<INDArray> arrays) {
            this.name = name;
            this.dataType = dataType;
            this.shape = shape;
            this.arrays = arrays;
        }

        private INDArray arrayAt(int step) {
            INDArray result = arrays.apply(step);
            assertEquals(dataType, result.dataType(), name + ": generated input dtype");
            assertArrayEquals(shape, result.shape(), name + ": generated input shape");
            return result;
        }
    }

    private static final class OutputSpec {
        private final DataType dataType;
        private final long[] shape;
        private final IntFunction<float[]> oracle;

        private OutputSpec(DataType dataType, long[] shape, IntFunction<float[]> oracle) {
            this.dataType = dataType;
            this.shape = shape;
            this.oracle = oracle;
        }
    }
}
