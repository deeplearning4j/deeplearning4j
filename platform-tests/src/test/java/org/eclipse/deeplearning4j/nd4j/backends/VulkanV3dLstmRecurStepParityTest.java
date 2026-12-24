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

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMActivations;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.factory.DeviceProfileOverride;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * Verifies 0-ULP bit-exact parity of Wave 125's narrowSubgroup (Pi 4B V3D 4.2: stepJTile=16,
 * blockSize=64, 4-way software-pipelined mLoop4, ~4.3 KB SMEM, 0 subgroups, grid=(dirs*ceil(H/16),1,1))
 * {@code lstmLayer:recur_step} (stage 103) against desktop Vulkan {@code lstmLayer:recur_step}
 * (stepJTile=32, blockSize=128, 8-way mLoop8) across Kokoro-82M BiLSTM shapes and non-multiple-of-16
 * hidden-size edge cases.
 */
@Tag(TagNames.VULKAN)
@Isolated("Mutates process-wide DeviceProfileOverride")
@Execution(ExecutionMode.SAME_THREAD)
@DisplayName("Vulkan V3D narrowSubgroup lstmLayer:recur_step 0-ULP parity")
public class VulkanV3dLstmRecurStepParityTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String V3D_NO_SUBGROUP = "vulkan=-FP16,-STORAGE16,-FP64,-INT64,-INT8,-SUBGROUP";
    private static final String MALI_SG16 = "vulkan=vulkan:mali,-FP16,-STORAGE16,-FP64,-INT64,-INT8";

    private static NativeOps nativeOps;
    private static int selectedDeviceId;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "Vulkan backend must initialize");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "Vulkan NativeOps must initialize");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "Must run with -Dbackend.artifactId=nd4j-vulkan");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps);
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "Requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selection.activate();
    }

    static Stream<Arguments> cases() {
        return Stream.of(
                Arguments.of("kokoro_bilstm_t15_h256", 15, 512, 256, LSTMDirectionMode.BIDIR_CONCAT, false),
                Arguments.of("kokoro_bilstm_t63_h256", 63, 512, 256, LSTMDirectionMode.BIDIR_CONCAT, false),
                Arguments.of("bilstm_non_mult16_h130", 8, 64, 130, LSTMDirectionMode.BIDIR_CONCAT, true),
                Arguments.of("unidir_fwd_t8_h128_last", 8, 64, 128, LSTMDirectionMode.FWD, true)
        );
    }

    @ParameterizedTest(name = "{0} (T={1}, in={2}, H={3}, {4}, retLast={5})")
    @MethodSource("cases")
    void narrowSubgroupRecurStepMatchesDesktopBitExact(String name, int seqLen, int inDim, int hidden,
                                                       LSTMDirectionMode dirMode, boolean retLast) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId));
        final boolean bidir = dirMode != LSTMDirectionMode.FWD && dirMode != LSTMDirectionMode.BWD;
        Nd4j.getRandom().setSeed(125000L + seqLen * 31L + hidden);
        final INDArray xData = Nd4j.rand(DataType.FLOAT, seqLen, 1, inDim).subi(0.5f).muli(0.25f);
        final INDArray wxData = bidir
                ? Nd4j.rand(DataType.FLOAT, 2, inDim, 4 * hidden).subi(0.5f).muli(0.1f)
                : Nd4j.rand(DataType.FLOAT, inDim, 4 * hidden).subi(0.5f).muli(0.1f);
        final INDArray whData = bidir
                ? Nd4j.rand(DataType.FLOAT, 2, hidden, 4 * hidden).subi(0.5f).muli(0.1f)
                : Nd4j.rand(DataType.FLOAT, hidden, 4 * hidden).subi(0.5f).muli(0.1f);
        final INDArray bData = bidir
                ? Nd4j.rand(DataType.FLOAT, 2, 4 * hidden).subi(0.5f).muli(0.1f)
                : Nd4j.rand(DataType.FLOAT, 4 * hidden).subi(0.5f).muli(0.1f);

        final float[][] desktop;
        try (DeviceProfileOverride ignored = DeviceProfileOverride.scope("")) {
            desktop = runLstmSegment(xData, wxData, whData, bData, seqLen, inDim, hidden, dirMode, retLast);
        }

        final float[][] v3dNoSg;
        try (DeviceProfileOverride ignored = DeviceProfileOverride.scope(V3D_NO_SUBGROUP)) {
            v3dNoSg = runLstmSegment(xData, wxData, whData, bData, seqLen, inDim, hidden, dirMode, retLast);
        }
        assertBitExact(name + " vs V3D(-SUBGROUP)", desktop, v3dNoSg);

        final float[][] maliSg16;
        try (DeviceProfileOverride ignored = DeviceProfileOverride.scope(MALI_SG16)) {
            maliSg16 = runLstmSegment(xData, wxData, whData, bData, seqLen, inDim, hidden, dirMode, retLast);
        }
        assertBitExact(name + " vs Mali(subgroupSize=16)", desktop, maliSg16);
    }

    private static float[][] runLstmSegment(INDArray xData, INDArray wxData, INDArray whData, INDArray bData,
                                            int seqLen, int inDim, int hidden,
                                            LSTMDirectionMode dirMode, boolean retLast) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, seqLen, 1, inDim);
            SDVariable wx = sd.constant("wx", wxData.dup());
            SDVariable wh = sd.constant("wh", whData.dup());
            SDVariable b = sd.constant("b", bData.dup());
            LSTMLayerWeights weights = LSTMLayerWeights.builder()
                    .weights(wx)
                    .rWeights(wh)
                    .bias(b)
                    .build();
            LSTMLayerConfig cfg = LSTMLayerConfig.builder()
                    .lstmdataformat(LSTMDataFormat.TNS)
                    .directionMode(dirMode)
                    .gateAct(LSTMActivations.SIGMOID)
                    .cellAct(LSTMActivations.TANH)
                    .outAct(LSTMActivations.TANH)
                    .retFullSequence(true)
                    .retLastH(retLast)
                    .retLastC(retLast)
                    .build();
            SDVariable[] outs = sd.rnn().lstmLayer(x, weights, cfg);
            // Add a trailing zero-add so the Vulkan segment has >= 2 ops and enters segment replay (recur_step).
            SDVariable zero = sd.constant("zero", Nd4j.zeros(DataType.FLOAT, 1));
            SDVariable ySeq = outs[0].add("ySeq", zero);
            String[] outputNames;
            if (retLast) {
                SDVariable yLastH = outs[1].add("yLastH", zero);
                SDVariable yLastC = outs[2].add("yLastC", zero);
                outputNames = new String[]{ySeq.name(), yLastH.name(), yLastC.name()};
            } else {
                outputNames = new String[]{ySeq.name()};
            }
            sd.setOutputs(outputNames);

            Map<String, INDArray> feed = Collections.singletonMap("x", xData);
            Map<String, INDArray> result = null;
            // 3 executions: exec=0 slot-by-slot, exec=1 freeze/capture, exec=2 Vulkan segment replay.
            for (int iter = 0; iter < 3; iter++) {
                result = sd.output(feed, outputNames);
            }
            float[][] captured = new float[outputNames.length][];
            for (int i = 0; i < outputNames.length; i++) {
                captured[i] = result.get(outputNames[i]).toFloatVector();
            }
            return captured;
        }
    }

    private static void assertBitExact(String label, float[][] expected, float[][] actual) {
        assertEquals(expected.length, actual.length, label + ": output count mismatch");
        for (int o = 0; o < expected.length; o++) {
            assertEquals(expected[o].length, actual[o].length, label + " out[" + o + "]: length mismatch");
            int mismatches = 0;
            int firstIdx = -1;
            for (int i = 0; i < expected[o].length; i++) {
                if (Float.floatToRawIntBits(expected[o][i]) != Float.floatToRawIntBits(actual[o][i])) {
                    if (firstIdx < 0) firstIdx = i;
                    mismatches++;
                }
            }
            if (mismatches > 0) {
                final int outIdx = o;
                final int count = mismatches;
                final int idx = firstIdx;
                assertEquals(0, count, label + " out[" + outIdx + "]: " + count
                        + " non-0-ULP elements (first at " + idx
                        + ": expected=" + expected[outIdx][idx]
                        + " (0x" + Integer.toHexString(Float.floatToRawIntBits(expected[outIdx][idx])) + ")"
                        + " actual=" + actual[outIdx][idx]
                        + " (0x" + Integer.toHexString(Float.floatToRawIntBits(actual[outIdx][idx])) + "))");
            }
        }
    }
}
