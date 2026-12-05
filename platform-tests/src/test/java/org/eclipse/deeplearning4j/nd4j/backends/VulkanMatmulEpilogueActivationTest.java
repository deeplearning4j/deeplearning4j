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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Vulkan eager matmul activation epilogue (lowerVulkan1, finding C): {@code MmulHelper.cpp}'s
 * {@code claimVulkanMatmulEpilogue}/{@code executeMatmulDescriptor} admit RELU/SIGMOID/TANH
 * because {@code vulkanEpilogueActivationOp} actually maps and executes them (never admitted
 * without being computed -- see the report's "C implementation" section). This test exercises
 * {@code matmul -> add(bias) -> activation} through the same {@code FusionPass}
 * {@code MATMUL_BIAS_ACTIVATION} candidate {@link
 * org.eclipse.deeplearning4j.frameworks.samediff.dsp.DspMatmulEpilogueFusionParityTest} already
 * covers for RELU/GELU across backends, adding Vulkan-specific SIGMOID and TANH coverage and a
 * BFLOAT16 case gated on {@code DeviceProfile.bf16} at the claim site.
 *
 * <p>Whether or not the fusion pass actually elides the add/activation slots on this device
 * (fusion is a profitability/eligibility decision, not a correctness requirement), the final
 * result must match a plain, independent eager {@link INDArray} reference. The one invariant this
 * file does NOT exercise as a reachable Java/SameDiff test: "an activation claimed but unmapped
 * throws". {@code vulkanMatmulEpilogueProfile()} derives {@code p.activations} BY PROBING
 * {@code vulkanEpilogueActivationOp} over every {@code EpilogueActivation} ordinal, so the central
 * {@code EpilogueDescriptor} classifier can never offer Vulkan an activation absent from that
 * mapping in the first place -- any graph activation outside {RELU, SIGMOID, TANH} is simply never
 * classified as epilogue-eligible for Vulkan (runs unfused, still correct), so the throw in
 * {@code executeMatmulDescriptor} is unreachable from this public API by construction. Verifying
 * the throw itself requires a native unit test that hand-forges an {@code EpilogueClaim} bypassing
 * normal admission; see the report for the exact call this would need.</p>
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):</p>
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanMatmulEpilogueActivationTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan matmul bias+activation epilogue: relu/sigmoid/tanh, FLOAT32 and BFLOAT16")
public class VulkanMatmulEpilogueActivationTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final int M = 6;
    private static final int K = 9;
    private static final int N = 7;
    private static final int EXECUTIONS = 4;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;

    enum Activation { RELU, SIGMOID, TANH }

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanMatmulEpilogueActivationTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanMatmulEpilogueActivationTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
    }

    static Stream<Arguments> float32Cases() {
        return Stream.of(Activation.RELU, Activation.SIGMOID, Activation.TANH).map(Arguments::of);
    }

    @ParameterizedTest(name = "FLOAT32 matmul+bias+{0}")
    @MethodSource("float32Cases")
    void matmulBiasActivationFloat32(Activation activation) {
        runCase(DataType.FLOAT, activation);
    }

    @ParameterizedTest(name = "BFLOAT16 matmul+bias+{0}")
    @MethodSource("float32Cases")
    void matmulBiasActivationBfloat16(Activation activation) {
        // BFLOAT16 output: claimVulkanMatmulEpilogue gates the epilogue claim on the live
        // device's DeviceProfile.bf16 (finding E). On a device that lacks it the claim
        // declines (epilogueMembers stays at 1, bias-only) and add/activation run unfused --
        // still numerically correct, just not fused; this case checks correctness
        // unconditionally and does not require fusion to have fired.
        runCase(DataType.BFLOAT16, activation);
    }

    private void runCase(DataType dtype, Activation activation) {
        String ctx = dtype + "/" + activation;
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), ctx + ": setDevice must succeed");
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable xVar = sd.placeHolder("x", dtype, M, K);
            SDVariable wVar = sd.placeHolder("w", dtype, K, N);
            SDVariable biasVar = sd.placeHolder("bias", dtype, N);

            SDVariable mm = xVar.mmul("mm", wVar);
            SDVariable added = mm.add("added", biasVar);
            SDVariable out;
            switch (activation) {
                case RELU:
                    out = sd.nn().relu("out", added, 0.0);
                    break;
                case SIGMOID:
                    out = sd.nn().sigmoid("out", added);
                    break;
                case TANH:
                default:
                    out = sd.math().tanh("out", added);
                    break;
            }
            sd.setOutputs(out.name());

            float tol = dtype == DataType.BFLOAT16 ? 6.0e-2f : 2.0e-3f;
            for (int step = 0; step < EXECUTIONS; step++) {
                INDArray xArr = Nd4j.rand(DataType.FLOAT, M, K).subi(0.5f).castTo(dtype);
                INDArray wArr = Nd4j.rand(DataType.FLOAT, K, N).subi(0.5f).castTo(dtype);
                INDArray biasArr = Nd4j.rand(DataType.FLOAT, N).subi(0.5f).castTo(dtype);

                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("x", xArr);
                feeds.put("w", wArr);
                feeds.put("bias", biasArr);

                INDArray actual = sd.output(feeds, out.name()).get(out.name());

                INDArray xRef = xArr.castTo(DataType.DOUBLE);
                INDArray wRef = wArr.castTo(DataType.DOUBLE);
                INDArray biasRef = biasArr.castTo(DataType.DOUBLE);
                INDArray addedRef = xRef.mmul(wRef).addRowVector(biasRef);
                INDArray expected = applyActivation(addedRef, activation);

                assertNotNull(actual, ctx + ": no output at step " + step);
                assertArrayEquals(expected.shape(), actual.shape(), ctx + ": output shape at step " + step);
                INDArray actualD = actual.castTo(DataType.DOUBLE);
                for (int i = 0; i < expected.length(); i++) {
                    double e = expected.getDouble(i);
                    double a = actualD.getDouble(i);
                    double allowed = tol + tol * Math.abs(e);
                    if (Math.abs(e - a) > allowed) {
                        fail(ctx + ": step " + step + " element[" + i + "] expected=" + e + " actual=" + a
                                + " difference=" + Math.abs(e - a) + " allowed=" + allowed);
                    }
                }
            }
            log.info("{}: PASS ({} steps)", ctx, EXECUTIONS);
        }
    }

    private static INDArray applyActivation(INDArray added, Activation activation) {
        switch (activation) {
            case RELU:
                return Transforms.max(added, 0.0);
            case SIGMOID: {
                INDArray out = added.dup();
                for (int i = 0; i < out.length(); i++) {
                    out.putScalar(i, 1.0 / (1.0 + Math.exp(-out.getDouble(i))));
                }
                return out;
            }
            case TANH:
            default: {
                INDArray out = added.dup();
                for (int i = 0; i < out.length(); i++) {
                    out.putScalar(i, Math.tanh(out.getDouble(i)));
                }
                return out;
            }
        }
    }
}
