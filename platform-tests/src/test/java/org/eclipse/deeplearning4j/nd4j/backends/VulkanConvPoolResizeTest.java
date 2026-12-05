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
import org.bytedeco.javacpp.indexer.HalfIndexer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.buffer.HalfPrecisionRounding;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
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
 * The Vulkan convolution family (VulkanLoweringContract::CONVOLUTION): conv1d, conv2d, conv3dnew,
 * depthwise_conv2d, sconv2d and deconv2d with their backprops, im2col / im2col_bp / col2im,
 * maxpool2d / avgpool2d with their backprops, resize_bilinear and resize_nearest_neighbor.
 *
 * <p>The kernels follow the CUDA ConvolutionUtils design: vol2col into an op-owned col buffer, one
 * block-matmul GEMM against the weights, a separate bias stage; backprops as col^T x gradO,
 * per-channel gradO sums and col2vol(gradO x W^T); direct grid-stride pooling and resize kernels.
 *
 * <p>Every case is a one-op SameDiff graph compiled into a DSP plan that captures on step 0 and
 * replays with new input data on every later step, with no slot-by-slot or fallback execution. The
 * references are pure Java in double precision, written from the libnd4j op definitions
 * (ops/declarable/generic/nn/convo, nn/pooling, images and helpers/cuda/convolutions*.cu,
 * image_resize.cu). The Vulkan profile runs this JVM on the Vulkan backend only, so the CPU backend
 * cannot run beside it; the references reproduce the CPU/CUDA results the ops define. Input values
 * are k/64 with |k| <= 32, exact in f32, f16 and bf16, so the references see exactly the stored
 * operands and the tolerances only cover accumulation order and output rounding.
 *
 * <p>Coverage: NCHW / NHWC (NCW / NWC, NCDHW / NDHWC), VALID / SAME (and conv1d CAUSAL), strides,
 * dilations, explicit padding, odd extents, every weight format, with and without bias, in f32, f16
 * and bf16 (plus INT32 max pooling and nearest resize).
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanConvPoolResizeTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan convolution, pooling and resize kernels against pure-Java references")
public class VulkanConvPoolResizeTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final String OUTPUT = "out";
    /**
     * Step 0 captures; every later step replays the captured dispatches with new data. The plan
     * itself seals (SHAPES_FROZEN -> REPLAYING) only after two consecutive pointer-stable
     * observations, which NativeDynamicShapePlan::advancePlanPhase starts recording at the second
     * post-freeze execution; the first execution auto-seals SLOT_BY_SLOT -> SHAPES_FROZEN, so the
     * plan reaches REPLAYING on the fourth execution (PlanLifecycle::pointersStable needs >= 2).
     */
    private static final int STEPS = 4;
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
    private static final int CHANNELS_FIRST = 0;
    private static final int CHANNELS_LAST = 1;
    private static final int VALID = 0;
    private static final int SAME = 1;
    private static final int CAUSAL = 2;

    private static NativeOps nativeOps;
    private static int selectedDeviceId;
    private static String selectedDeviceName;

    private final List<String> failures = new ArrayList<>();
    private int cases;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanConvPoolResizeTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanConvPoolResizeTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selectedDeviceName = selection.deviceName();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
        log.info("VulkanConvPoolResizeTest selected device[{}]='{}'", selectedDeviceId, selectedDeviceName);
    }

    @BeforeEach
    void resetCases() {
        failures.clear();
        cases = 0;
    }

    // ── conv2d ──────────────────────────────────────────────────────────────

    /** The four conv2d geometries: plain VALID, strided SAME, padded dilated VALID, and 1x1 (no col buffer). */
    private static final long[][][] CONV2D_GEOMETRIES = {
            // in, kernel, stride, pad, dilation, {mode, wFormat, bias}
            {{7, 6}, {3, 3}, {1, 1}, {0, 0}, {1, 1}, {VALID, 0, 1}},
            {{9, 7}, {3, 2}, {2, 1}, {0, 0}, {1, 1}, {SAME, 1, 1}},
            {{8, 9}, {2, 3}, {1, 2}, {1, 0}, {2, 1}, {VALID, 2, 0}},
            {{5, 4}, {1, 1}, {1, 1}, {0, 0}, {1, 1}, {VALID, 0, 1}},
    };

    @Test
    @DisplayName("conv2d: NCHW / NHWC, VALID / SAME, stride, dilation, padding, weight formats, f32 / f16 / bf16")
    void conv2dForward() {
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : CONV2D_GEOMETRIES) {
                    convCase("conv2d", type, format, (int) g[5][1], 2, 3, 4, g[0], g[1], g[2], g[3], g[4],
                            (int) g[5][0], g[5][2] != 0, false);
                }
            }
        }
        report();
    }

    @Test
    @DisplayName("conv2d_bp: gradI, gradW and gradB over the conv2d geometries")
    void conv2dBackward() {
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : CONV2D_GEOMETRIES) {
                    convCase("conv2d_bp", type, format, (int) g[5][1], 2, 3, 4, g[0], g[1], g[2], g[3], g[4],
                            (int) g[5][0], g[5][2] != 0, true);
                }
            }
        }
        report();
    }

    // ── conv1d / conv3dnew ──────────────────────────────────────────────────

    @Test
    @DisplayName("conv1d and conv1d_bp: NCW / NWC, VALID / SAME / CAUSAL")
    void conv1d() {
        long[][][] geometries = {
                {{11}, {3}, {2}, {1}, {1}, {VALID}},
                {{9}, {3}, {1}, {0}, {2}, {SAME}},
                {{10}, {2}, {1}, {0}, {2}, {CAUSAL}},
        };
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : geometries) {
                    // conv1d reshapes the weights to [1, w0, w1, w2] for conv2d, so only the
                    // [kW, iC, oC] weight format describes a 1-D convolution.
                    convCase("conv1d", type, format, 0, 2, 3, 4, g[0], g[1], g[2], g[3], g[4], (int) g[5][0],
                            true, false);
                    if (g[5][0] != CAUSAL) {
                        convCase("conv1d_bp", type, format, 0, 2, 3, 4, g[0], g[1], g[2], g[3], g[4],
                                (int) g[5][0], true, true);
                    }
                }
            }
        }
        report();
    }

    @Test
    @DisplayName("conv3dnew and conv3dnew_bp: NCDHW / NDHWC, VALID / SAME, weight formats")
    void conv3d() {
        // conv3dnew pads VALID with 0 (calcPadding3D) and SAME symmetrically; these geometries keep
        // the SAME total pad even, which is the shape conv3dnew's output-size rule produces.
        long[][][] geometries = {
                {{4, 5, 6}, {2, 2, 3}, {2, 1, 2}, {0, 0, 0}, {1, 1, 1}, {VALID, 0}},
                {{4, 5, 5}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {SAME, 1}},
                {{5, 6, 5}, {2, 2, 2}, {1, 1, 1}, {0, 0, 0}, {2, 1, 2}, {VALID, 2}},
        };
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : geometries) {
                    for (boolean backward : new boolean[]{false, true}) {
                        convCase(backward ? "conv3dnew_bp" : "conv3dnew", type, format, (int) g[5][1], 2, 2, 3,
                                g[0], g[1], g[2], g[3], g[4], (int) g[5][0], true, backward);
                    }
                }
            }
        }
        report();
    }

    // ── depthwise / separable ───────────────────────────────────────────────

    @Test
    @DisplayName("depthwise_conv2d and depthwise_conv2d_bp: NCHW / NHWC, VALID / SAME, weight formats")
    void depthwise() {
        long[][][] geometries = {
                {{7, 6}, {3, 3}, {1, 1}, {0, 0}, {1, 1}, {SAME, 0, 1}},
                {{9, 8}, {2, 2}, {2, 2}, {1, 0}, {2, 2}, {VALID, 1, 1}},
                {{6, 7}, {3, 2}, {1, 2}, {0, 0}, {1, 1}, {VALID, 2, 0}},
        };
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : geometries) {
                    for (boolean backward : new boolean[]{false, true}) {
                        depthwiseCase(type, format, (int) g[5][1], g[0], g[1], g[2], g[3], g[4], (int) g[5][0],
                                g[5][2] != 0, backward);
                    }
                }
            }
        }
        report();
    }

    @Test
    @DisplayName("sconv2d and sconv2d_bp: with and without pointwise weights, single input channel")
    void separable() {
        long[] in = {7, 6};
        long[] k = {3, 2};
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (int wFormat : new int[]{0, 1, 2}) {
                    int mode = wFormat == 1 ? SAME : VALID;
                    long[] s = wFormat == 2 ? new long[]{2, 1} : new long[]{1, 1};
                    sconvCase(type, format, wFormat, 3, 2, 5, in, k, s, mode, true, false);
                    sconvCase(type, format, wFormat, 3, 2, 5, in, k, s, mode, false, false);
                    sconvCase(type, format, wFormat, 3, 2, 5, in, k, s, mode, true, true);
                    sconvCase(type, format, wFormat, 3, 2, 5, in, k, s, mode, false, true);
                }
                // A single input channel runs conv2d with the depth weights.
                sconvCase(type, format, 0, 1, 4, 4, in, k, new long[]{1, 1}, VALID, false, false);
            }
        }
        report();
    }

    // ── deconv2d ────────────────────────────────────────────────────────────

    @Test
    @DisplayName("deconv2d and deconv2d_bp: NCHW / NHWC, VALID / SAME, stride, dilation")
    void deconv2d() {
        // Weight formats 0 ([kH, kW, oC, iC]) and 2 ([iC, kH, kW, oC]): the tensorDot result of both
        // keeps (kH, kW, oC) order, which is the order the CUDA col2im reads for every format.
        long[][][] geometries = {
                {{4, 5}, {3, 3}, {2, 2}, {1, 1}, {1, 1}, {VALID, 0, 1}},
                {{5, 4}, {2, 3}, {2, 1}, {0, 0}, {1, 1}, {SAME, 2, 1}},
                {{3, 4}, {2, 2}, {1, 2}, {0, 0}, {2, 1}, {VALID, 0, 0}},
        };
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : geometries) {
                    for (boolean backward : new boolean[]{false, true}) {
                        deconvCase(type, format, (int) g[5][1], g[0], g[1], g[2], g[3], g[4], (int) g[5][0],
                                g[5][2] != 0, backward);
                    }
                }
            }
        }
        report();
    }

    // ── im2col / col2im ─────────────────────────────────────────────────────

    @Test
    @DisplayName("im2col, im2col_bp and col2im: padding, stride, dilation and pad value")
    void im2colCol2im() {
        long[][][] geometries = {
                {{7, 6}, {3, 3}, {2, 1}, {1, 1}, {1, 1}},
                {{6, 7}, {2, 3}, {1, 2}, {0, 1}, {2, 1}},
                {{5, 5}, {3, 2}, {1, 1}, {1, 0}, {1, 2}},
        };
        for (DataType type : FLOATS) {
            for (long[][] g : geometries) {
                im2colCase(type, g[0], g[1], g[2], g[3], g[4], 0.0);
                im2colCase(type, g[0], g[1], g[2], g[3], g[4], 0.25);
                col2imCase(type, g[0], g[1], g[2], g[3], g[4], true);
                col2imCase(type, g[0], g[1], g[2], g[3], g[4], false);
            }
        }
        report();
    }

    // ── pooling ─────────────────────────────────────────────────────────────

    @Test
    @DisplayName("maxpool2d / avgpool2d and their backprops: NCHW / NHWC, VALID / SAME, padding, dilation, divisors")
    void pooling() {
        long[][][] geometries = {
                {{7, 6}, {3, 3}, {2, 2}, {0, 0}, {1, 1}, {VALID}},
                {{7, 9}, {3, 2}, {2, 2}, {0, 0}, {1, 1}, {SAME}},
                {{8, 7}, {2, 3}, {1, 2}, {1, 1}, {2, 1}, {VALID}},
        };
        for (DataType type : FLOATS) {
            for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
                for (long[][] g : geometries) {
                    for (boolean backward : new boolean[]{false, true}) {
                        poolCase(type, format, g[0], g[1], g[2], g[3], g[4], (int) g[5][0], false, 0, backward);
                        poolCase(type, format, g[0], g[1], g[2], g[3], g[4], (int) g[5][0], true, 0, backward);
                        poolCase(type, format, g[0], g[1], g[2], g[3], g[4], (int) g[5][0], true, 1, backward);
                    }
                }
            }
        }
        // Integer max pooling runs in the integer domain with the -max<T> seed.
        for (int format : new int[]{CHANNELS_FIRST, CHANNELS_LAST}) {
            for (long[][] g : geometries) {
                poolCase(DataType.INT32, format, g[0], g[1], g[2], g[3], g[4], (int) g[5][0], false, 0, false);
            }
        }
        report();
    }

    // ── resize ──────────────────────────────────────────────────────────────

    @Test
    @DisplayName("resize_bilinear / resize_nearest_neighbor: up / down, alignCorners, halfPixelCenters, rank 3 and 4")
    void resize() {
        long[][] sizes = {{5, 7, 9, 4}, {9, 7, 4, 3}, {4, 4, 4, 4}};
        for (DataType type : FLOATS) {
            for (long[] size : sizes) {
                for (int rank : new int[]{3, 4}) {
                    for (int mode = 0; mode < 3; mode++) {
                        resizeCase(type, false, rank, size, mode == 1, mode == 2);
                    }
                }
            }
        }
        // resize_nearest_neighbor's shape function reads IArg 0 as the width and IArg 1 as the height
        // while the op reads them the other way round, so its output sizes here are square.
        long[][] square = {{5, 7, 9, 9}, {9, 7, 4, 4}, {6, 6, 6, 6}};
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.INT32}) {
            for (long[] size : square) {
                for (int mode = 0; mode < 3; mode++) {
                    resizeCase(type, true, 4, size, mode == 1, mode == 2);
                }
            }
        }
        report();
    }

    // ── case builders ───────────────────────────────────────────────────────

    /** conv1d / conv2d / conv3dnew and backprops. Logical x [b, iC, in..], w [k.., iC, oC]. */
    private void convCase(String opName, DataType type, int format, int wFormat, long b, long iC, long oC,
                          long[] in, long[] k, long[] s, long[] argPad, long[] d, int mode, boolean bias,
                          boolean backward) {
        final int spatial = in.length;
        final boolean conv3d = spatial == 3;
        long[] out = new long[spatial];
        long[] pad = new long[spatial];
        for (int i = 0; i < spatial; i++) {
            if (conv3d) {
                out[i] = mode == VALID ? (in[i] + 2 * argPad[i] - effective(k[i], d[i])) / s[i] + 1
                        : ceilDiv(in[i], s[i]);
                pad[i] = mode == VALID ? 0 : (((out[i] - 1) * s[i] + effective(k[i], d[i]) - in[i]) / 2);
            } else {
                out[i] = convOut(in[i], k[i], s[i], argPad[i], d[i], mode);
                pad[i] = mode == SAME ? Math.max(0, ((out[i] - 1) * s[i] + effective(k[i], d[i]) - in[i]) / 2)
                        : mode == CAUSAL ? (k[i] - 1) * d[i] : argPad[i];
            }
        }
        final Window win = new Window(in, out, k, s, pad, d);
        final int[] dataPerm = format == CHANNELS_FIRST ? identity(spatial + 2) : channelLast(spatial + 2);
        final int[] wPerm = weightPerm(spatial, wFormat);
        final long[] xShape = concat(new long[]{b, iC}, in);
        final long[] yShape = concat(new long[]{b, oC}, out);
        final long[] wShape = concat(k, new long[]{iC, oC});

        List<Input> inputs = new ArrayList<>();
        Input x = new Input("x", type, xShape, dataPerm, 0);
        Input w = new Input("w", type, wShape, wPerm, 1);
        Input biasInput = new Input("bias", type, new long[]{oC}, identity(1), 2);
        Input gradO = new Input("gradO", type, yShape, dataPerm, 3);
        inputs.add(x);
        inputs.add(w);
        if (bias) inputs.add(biasInput);
        if (backward) inputs.add(gradO);

        long[] iArgs = new long[4 * spatial + 3];
        for (int i = 0; i < spatial; i++) {
            iArgs[i] = k[i];
            iArgs[spatial + i] = s[i];
            iArgs[2 * spatial + i] = argPad[i];
            iArgs[3 * spatial + i] = d[i];
        }
        iArgs[4 * spatial] = mode;
        iArgs[4 * spatial + 1] = format;
        iArgs[4 * spatial + 2] = wFormat;

        String label = opName + " " + type + " " + formatName(format, spatial) + " wFormat " + wFormat + " in"
                + Arrays.toString(in) + " k" + Arrays.toString(k) + " s" + Arrays.toString(s) + " p"
                + Arrays.toString(argPad) + " d" + Arrays.toString(d) + " " + modeName(mode)
                + (bias ? " bias" : "");
        Spec spec = new Spec(label, opName, type, inputs, iArgs);
        if (!backward) {
            spec.output(x.permuted(yShape), step -> permute(convForward(x.logical(step), w.logical(step),
                    bias ? biasInput.logical(step) : null, (int) b, (int) iC, (int) oC, win), yShape, dataPerm));
        } else {
            spec.output(x.physicalShape(), step -> permute(convGradInput(gradO.logical(step), w.logical(step),
                    (int) b, (int) iC, (int) oC, win), xShape, dataPerm));
            spec.output(w.physicalShape(), step -> permute(convGradWeights(x.logical(step), gradO.logical(step),
                    (int) b, (int) iC, (int) oC, win), wShape, wPerm));
            if (bias) {
                spec.output(new long[]{oC}, step -> channelSums(gradO.logical(step), (int) b, (int) oC,
                        win.outLength()));
            }
        }
        run(spec);
    }

    /** depthwise_conv2d (+bp). Logical w [kH, kW, iC, mC]; output channel ic * mC + m. */
    private void depthwiseCase(DataType type, int format, int wFormat, long[] in, long[] k, long[] s,
                               long[] argPad, long[] d, int mode, boolean bias, boolean backward) {
        final long b = 2;
        final long iC = 3;
        final long mC = 2;
        final long oC = iC * mC;
        long[] out = new long[2];
        long[] pad = new long[2];
        for (int i = 0; i < 2; i++) {
            out[i] = convOut(in[i], k[i], s[i], argPad[i], d[i], mode);
            pad[i] = mode == SAME ? samePad(in[i], out[i], k[i], s[i], d[i]) : argPad[i];
        }
        final Window win = new Window(in, out, k, s, pad, d);
        final int[] dataPerm = format == CHANNELS_FIRST ? identity(4) : channelLast(4);
        final int[] wPerm = weightPerm(2, wFormat);
        final long[] xShape = concat(new long[]{b, iC}, in);
        final long[] yShape = concat(new long[]{b, oC}, out);
        final long[] wShape = concat(k, new long[]{iC, mC});
        Input x = new Input("x", type, xShape, dataPerm, 0);
        Input w = new Input("w", type, wShape, wPerm, 1);
        Input biasInput = new Input("bias", type, new long[]{oC}, identity(1), 2);
        Input gradO = new Input("gradO", type, yShape, dataPerm, 3);
        List<Input> inputs = new ArrayList<>(Arrays.asList(x, w));
        if (bias) inputs.add(biasInput);
        if (backward) inputs.add(gradO);
        String opName = backward ? "depthwise_conv2d_bp" : "depthwise_conv2d";
        String label = opName + " " + type + " " + formatName(format, 2) + " wFormat " + wFormat + " in"
                + Arrays.toString(in) + " k" + Arrays.toString(k) + " s" + Arrays.toString(s) + " p"
                + Arrays.toString(argPad) + " d" + Arrays.toString(d) + " " + modeName(mode)
                + (bias ? " bias" : "");
        Spec spec = new Spec(label, opName, type, inputs, conv2dArgs(k, s, argPad, d, mode, format, wFormat));
        if (!backward) {
            spec.output(x.permuted(yShape), step -> permute(convForward(x.logical(step),
                    depthwiseFull(w.logical(step), k, iC, mC), bias ? biasInput.logical(step) : null, (int) b,
                    (int) iC, (int) oC, win), yShape, dataPerm));
        } else {
            spec.output(x.physicalShape(), step -> permute(convGradInput(gradO.logical(step),
                    depthwiseFull(w.logical(step), k, iC, mC), (int) b, (int) iC, (int) oC, win), xShape, dataPerm));
            spec.output(w.physicalShape(), step -> permute(depthwiseFromFull(convGradWeights(x.logical(step),
                    gradO.logical(step), (int) b, (int) iC, (int) oC, win), k, iC, mC), wShape, wPerm));
            if (bias) {
                spec.output(new long[]{oC}, step -> channelSums(gradO.logical(step), (int) b, (int) oC,
                        win.outLength()));
            }
        }
        run(spec);
    }

    /**
     * sconv2d (+bp): the depthwise convolution into iC * mC channels, then (with pointwise weights
     * [1, 1, iC * mC, oC]) a 1x1 conv2d; the bias belongs to the last convolution. The forward
     * depthwise result is held in the input dtype, as the op holds it.
     */
    private void sconvCase(DataType type, int format, int wFormat, long iC, long mC, long pointC, long[] in,
                           long[] k, long[] s, int mode, boolean pointwise, boolean backward) {
        final long b = 2;
        final long depthC = iC * mC;
        final long oC = pointwise ? pointC : depthC;
        final long[] d = {1, 1};
        final long[] argPad = {0, 0};
        long[] out = new long[2];
        long[] pad = new long[2];
        for (int i = 0; i < 2; i++) {
            out[i] = convOut(in[i], k[i], s[i], argPad[i], d[i], mode);
            pad[i] = mode == SAME ? samePad(in[i], out[i], k[i], s[i], d[i]) : argPad[i];
        }
        final Window win = new Window(in, out, k, s, pad, d);
        final Window point = new Window(out, out, new long[]{1, 1}, new long[]{1, 1}, new long[]{0, 0},
                new long[]{1, 1});
        final int[] dataPerm = format == CHANNELS_FIRST ? identity(4) : channelLast(4);
        final int[] wPerm = weightPerm(2, wFormat);
        final long[] xShape = concat(new long[]{b, iC}, in);
        final long[] depthShape = concat(new long[]{b, depthC}, out);
        final long[] yShape = concat(new long[]{b, oC}, out);
        final long[] wDShape = concat(k, new long[]{iC, mC});
        final long[] wPShape = {1, 1, depthC, pointC};
        Input x = new Input("x", type, xShape, dataPerm, 0);
        Input gradO = new Input("gradO", type, yShape, dataPerm, 3);
        Input wD = new Input("wD", type, wDShape, wPerm, 1);
        Input wP = new Input("wP", type, wPShape, wPerm, 4);
        Input biasInput = new Input("bias", type, new long[]{oC}, identity(1), 2);
        List<Input> inputs = new ArrayList<>();
        inputs.add(x);
        if (backward) inputs.add(gradO);
        inputs.add(wD);
        if (pointwise) inputs.add(wP);
        inputs.add(biasInput);
        String opName = backward ? "sconv2d_bp" : "sconv2d";
        String label = opName + " " + type + " " + formatName(format, 2) + " wFormat " + wFormat + " iC " + iC
                + " in" + Arrays.toString(in) + " k" + Arrays.toString(k) + " s" + Arrays.toString(s) + " "
                + modeName(mode) + (pointwise ? " pointwise" : " depthwise only");
        Spec spec = new Spec(label, opName, type, inputs, conv2dArgs(k, s, argPad, d, mode, format, wFormat));
        IntFunction<double[]> depth = step -> roundTo(type, convForward(x.logical(step),
                depthwiseFull(wD.logical(step), k, iC, mC), null, (int) b, (int) iC, (int) depthC, win));
        if (!backward) {
            if (pointwise) {
                spec.output(x.permuted(yShape), step -> permute(convForward(depth.apply(step), wP.logical(step),
                        biasInput.logical(step), (int) b, (int) depthC, (int) oC, point), yShape, dataPerm));
            } else {
                spec.output(x.permuted(yShape), step -> permute(convForward(x.logical(step),
                        depthwiseFull(wD.logical(step), k, iC, mC), biasInput.logical(step), (int) b, (int) iC,
                        (int) depthC, win), yShape, dataPerm));
            }
            run(spec);
            return;
        }
        // gradient reaching the depthwise result: gradO itself, or back through the pointwise conv.
        IntFunction<double[]> gradDepth = step -> pointwise
                ? convGradInput(gradO.logical(step), wP.logical(step), (int) b, (int) depthC, (int) oC, point)
                : gradO.logical(step);
        spec.output(x.physicalShape(), step -> permute(convGradInput(gradDepth.apply(step),
                depthwiseFull(wD.logical(step), k, iC, mC), (int) b, (int) iC, (int) depthC, win), xShape, dataPerm));
        spec.output(wD.physicalShape(), step -> permute(depthwiseFromFull(convGradWeights(x.logical(step),
                gradDepth.apply(step), (int) b, (int) iC, (int) depthC, win), k, iC, mC), wDShape, wPerm));
        if (pointwise) {
            spec.output(wP.physicalShape(), step -> permute(convGradWeights(depth.apply(step),
                    gradO.logical(step), (int) b, (int) depthC, (int) oC, point), wPShape, wPerm));
        }
        spec.output(new long[]{oC}, step -> channelSums(gradO.logical(step), (int) b, (int) oC, point.outLength()));
        assertArrayEquals(depthShape, concat(new long[]{b, depthC}, out), label + ": depthwise shape");
        run(spec);
    }

    /**
     * deconv2d (+bp). Logical x [b, iC, iH, iW], w [kH, kW, oC, iC], y [b, oC, oH, oW]. The transposed
     * convolution is conv2d's input gradient with the roles of input and output swapped.
     */
    private void deconvCase(DataType type, int format, int wFormat, long[] in, long[] k, long[] s, long[] argPad,
                            long[] d, int mode, boolean bias, boolean backward) {
        final long b = 2;
        final long iC = 3;
        final long oC = 4;
        long[] out = new long[2];
        long[] pad = new long[2];
        for (int i = 0; i < 2; i++) {
            long eK = effective(k[i], d[i]);
            out[i] = mode == SAME ? s[i] * in[i] : s[i] * (in[i] - 1) + eK - 2 * argPad[i];
            pad[i] = mode == SAME ? ((in[i] - 1) * s[i] + eK - out[i]) / 2 : argPad[i];
        }
        // As a convolution: input = the deconv output, output = the deconv input.
        final Window win = new Window(out, in, k, s, pad, d);
        final int[] dataPerm = format == CHANNELS_FIRST ? identity(4) : channelLast(4);
        final int[] wPerm = weightPerm(2, wFormat);
        final long[] xShape = concat(new long[]{b, iC}, in);
        final long[] yShape = concat(new long[]{b, oC}, out);
        final long[] wShape = concat(k, new long[]{oC, iC});
        Input x = new Input("x", type, xShape, dataPerm, 0);
        Input w = new Input("w", type, wShape, wPerm, 1);
        Input biasInput = new Input("bias", type, new long[]{oC}, identity(1), 2);
        Input gradO = new Input("gradO", type, yShape, dataPerm, 3);
        List<Input> inputs = new ArrayList<>(Arrays.asList(x, w));
        if (bias) inputs.add(biasInput);
        if (backward) inputs.add(gradO);
        String opName = backward ? "deconv2d_bp" : "deconv2d";
        String label = opName + " " + type + " " + formatName(format, 2) + " wFormat " + wFormat + " in"
                + Arrays.toString(in) + " k" + Arrays.toString(k) + " s" + Arrays.toString(s) + " p"
                + Arrays.toString(argPad) + " d" + Arrays.toString(d) + " " + modeName(mode)
                + (bias ? " bias" : "");
        Spec spec = new Spec(label, opName, type, inputs, conv2dArgs(k, s, argPad, d, mode, format, wFormat));
        if (!backward) {
            spec.output(x.permuted(yShape), step -> {
                double[] y = convGradInput(x.logical(step), w.logical(step), (int) b, (int) oC, (int) iC, win);
                if (bias) addChannelBias(y, biasInput.logical(step), (int) b, (int) oC, win.inLength());
                return permute(y, yShape, dataPerm);
            });
        } else {
            spec.output(x.physicalShape(), step -> permute(convForward(gradO.logical(step), w.logical(step), null,
                    (int) b, (int) oC, (int) iC, win), xShape, dataPerm));
            spec.output(w.physicalShape(), step -> permute(convGradWeights(gradO.logical(step), x.logical(step),
                    (int) b, (int) oC, (int) iC, win), wShape, wPerm));
            if (bias) {
                spec.output(new long[]{oC}, step -> channelSums(gradO.logical(step), (int) b, (int) oC,
                        win.inLength()));
            }
        }
        run(spec);
    }

    /** im2col: x [b, c, H, W] -> [b, c, kH, kW, oH, oW], out-of-image taps = the TArg pad value. */
    private void im2colCase(DataType type, long[] in, long[] k, long[] s, long[] p, long[] d, double padValue) {
        final long b = 2;
        final long c = 3;
        long[] out = {convOut(in[0], k[0], s[0], p[0], d[0], VALID), convOut(in[1], k[1], s[1], p[1], d[1], VALID)};
        final Window win = new Window(in, out, k, s, p, d);
        Input x = new Input("x", type, new long[]{b, c, in[0], in[1]}, identity(4), 0);
        long[] colShape = {b, c, k[0], k[1], out[0], out[1]};
        String label = "im2col " + type + " in" + Arrays.toString(in) + " k" + Arrays.toString(k) + " s"
                + Arrays.toString(s) + " p" + Arrays.toString(p) + " d" + Arrays.toString(d) + " pad value "
                + padValue;
        Spec spec = new Spec(label, "im2col", type, Collections.singletonList(x), conv2dArgs(k, s, p, d, VALID));
        spec.tArgs = new double[]{padValue};
        spec.output(colShape, step -> im2col(x.logical(step), (int) (b * c), win, padValue));
        run(spec);
    }

    /** im2col_bp (x, gradCol) and col2im (col): the col2im gather sum into the image. */
    private void col2imCase(DataType type, long[] in, long[] k, long[] s, long[] p, long[] d, boolean im2colBp) {
        final long b = 2;
        final long c = 3;
        long[] out = {convOut(in[0], k[0], s[0], p[0], d[0], VALID), convOut(in[1], k[1], s[1], p[1], d[1], VALID)};
        final Window win = new Window(in, out, k, s, p, d);
        long[] imageShape = {b, c, in[0], in[1]};
        Input image = new Input("x", type, imageShape, identity(4), 0);
        Input col = new Input("col", type, new long[]{b, c, k[0], k[1], out[0], out[1]}, identity(6), 1);
        String opName = im2colBp ? "im2col_bp" : "col2im";
        String label = opName + " " + type + " in" + Arrays.toString(in) + " k" + Arrays.toString(k) + " s"
                + Arrays.toString(s) + " p" + Arrays.toString(p) + " d" + Arrays.toString(d);
        // col2im declares nine IArgs (CUSTOM_OP_IMPL(col2im, 1, 1, false, 0, 9)): sH, sW, pH, pW,
        // imgH, imgW, dH, dW, isSameMode. Its shape function reads all nine.
        long[] iArgs = im2colBp ? conv2dArgs(k, s, p, d, VALID)
                : new long[]{s[0], s[1], p[0], p[1], in[0], in[1], d[0], d[1], VALID};
        Spec spec = new Spec(label, opName, type,
                im2colBp ? Arrays.asList(image, col) : Collections.singletonList(col), iArgs);
        spec.output(imageShape, step -> col2im(col.logical(step), (int) (b * c), win));
        run(spec);
    }

    /** maxpool2d / avgpool2d (+bp). IArgs kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, extraParam0, format. */
    private void poolCase(DataType type, int format, long[] in, long[] k, long[] s, long[] argPad, long[] d,
                          int mode, boolean average, int extra, boolean backward) {
        final long b = 2;
        final long c = 3;
        long[] out = new long[2];
        long[] pad = new long[2];
        for (int i = 0; i < 2; i++) {
            out[i] = convOut(in[i], k[i], s[i], argPad[i], d[i], mode);
            pad[i] = mode == SAME ? samePad(in[i], out[i], k[i], s[i], d[i]) : argPad[i];
        }
        final Window win = new Window(in, out, k, s, pad, d);
        final int[] dataPerm = format == CHANNELS_FIRST ? identity(4) : channelLast(4);
        final long[] xShape = {b, c, in[0], in[1]};
        final long[] yShape = {b, c, out[0], out[1]};
        Input x = new Input("x", type, xShape, dataPerm, 0);
        Input gradO = new Input("gradO", type, yShape, dataPerm, 3);
        String opName = (average ? "avgpool2d" : "maxpool2d") + (backward ? "_bp" : "");
        String label = opName + " " + type + " " + formatName(format, 2) + " in" + Arrays.toString(in) + " k"
                + Arrays.toString(k) + " s" + Arrays.toString(s) + " p" + Arrays.toString(argPad) + " d"
                + Arrays.toString(d) + " " + modeName(mode) + (average ? " extraParam0 " + extra : "");
        long[] iArgs = {k[0], k[1], s[0], s[1], argPad[0], argPad[1], d[0], d[1], mode, extra, format};
        Spec spec = new Spec(label, opName, type, backward ? Arrays.asList(x, gradO)
                : Collections.singletonList(x), iArgs);
        double lowest = -maxOf(type);
        if (!backward) {
            spec.output(x.permuted(yShape), step -> permute(pool(x.logical(step), (int) (b * c), win, average,
                    extra, lowest), yShape, dataPerm));
        } else {
            spec.output(x.physicalShape(), step -> permute(poolBackward(x.logical(step), gradO.logical(step),
                    (int) (b * c), win, average, extra, lowest), xShape, dataPerm));
        }
        run(spec);
    }

    /** resize_bilinear / resize_nearest_neighbor on NHWC images; size = {inH, inW, outH, outW}. */
    private void resizeCase(DataType type, boolean nearest, int rank, long[] size, boolean align, boolean half) {
        final long b = rank == 4 ? 2 : 1;
        final long c = 3;
        long[] logicalIn = {b, size[0], size[1], c};
        long[] logicalOut = {b, size[2], size[3], c};
        long[] inShape = rank == 4 ? logicalIn : new long[]{size[0], size[1], c};
        long[] outShape = rank == 4 ? logicalOut : new long[]{size[2], size[3], c};
        Input image = new Input("image", type, inShape, identity(rank), 0);
        String opName = nearest ? "resize_nearest_neighbor" : "resize_bilinear";
        String label = opName + " " + type + " rank " + rank + " " + Arrays.toString(inShape) + " -> "
                + Arrays.toString(outShape) + (align ? " alignCorners" : "") + (half ? " halfPixelCenters" : "");
        Spec spec = new Spec(label, opName, type, Collections.singletonList(image), new long[]{size[2], size[3]});
        // ADR-0134's resize dtype contract (helpers::imageResizeOutputType): floating storage is
        // preserved; integer images produce FLOAT32 except under nearest-neighbor, an exact copy that keeps them.
        spec.outputType = type.isIntType() && !nearest ? DataType.FLOAT : type;
        spec.bArgs = new boolean[]{align, half};
        spec.output(outShape, step -> resize(image.logical(step), (int) b, (int) size[0], (int) size[1], (int) c,
                (int) size[2], (int) size[3], nearest, align, half));
        run(spec);
    }

    // ── runner ──────────────────────────────────────────────────────────────

    /** One logical operand: generated in logical (channel-first, [k.., in, out]) order, stored permuted. */
    private static final class Input {
        final String name;
        final DataType type;
        final long[] logicalShape;
        final int[] perm;
        final int seed;

        Input(String name, DataType type, long[] logicalShape, int[] perm, int seed) {
            this.name = name;
            this.type = type;
            this.logicalShape = logicalShape;
            this.perm = perm;
            this.seed = seed;
        }

        long[] physicalShape() {
            return permuteShape(logicalShape, perm);
        }

        /** The physical shape of another logical tensor stored in this operand's layout. */
        long[] permuted(long[] logical) {
            return permuteShape(logical, perm);
        }

        double[] logical(int step) {
            return values(step, seed, logicalShape, type);
        }

        INDArray array(int step) {
            double[] physical = permute(logical(step), logicalShape, perm);
            float[] data = new float[physical.length];
            for (int i = 0; i < data.length; i++) data[i] = (float) physical[i];
            INDArray result = Nd4j.create(data, physicalShape(), type);
            assertEquals(type, result.dataType(), name + ": generated input dtype");
            return result;
        }
    }

    private static final class Spec {
        final String label;
        final String opName;
        final DataType type;
        final List<Input> inputs;
        final long[] iArgs;
        /** Every output's dtype; the input type unless the op's shape function promotes it. */
        DataType outputType;
        double[] tArgs = new double[0];
        boolean[] bArgs = new boolean[0];
        final List<long[]> outputShapes = new ArrayList<>();
        final List<IntFunction<double[]>> oracles = new ArrayList<>();

        Spec(String label, String opName, DataType type, List<Input> inputs, long[] iArgs) {
            this.label = label;
            this.opName = opName;
            this.type = type;
            this.inputs = inputs;
            this.iArgs = iArgs;
            this.outputType = type;
        }

        void output(long[] shape, IntFunction<double[]> oracle) {
            outputShapes.add(shape);
            oracles.add(oracle);
        }
    }

    private void run(Spec spec) {
        cases++;
        try {
            runChecked(spec);
            log.info("{}: PASS", spec.label);
        } catch (Throwable t) {
            String message = t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
            failures.add(spec.label + ": " + (t instanceof AssertionError ? "" : t.getClass().getSimpleName()
                    + ": ") + message);
            log.warn("{}: FAIL", spec.label, t);
        }
    }

    private void report() {
        if (!failures.isEmpty()) {
            fail(failures.size() + " of " + cases + " cases failed:\n" + String.join("\n", failures));
        }
    }

    private void runChecked(Spec spec) {
        final String label = spec.label;
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), label + ": setDevice must succeed");
        DspDiagnostics.clear();
        // GRAPH_REPLAY for the vulkan_backend capture/replay JSON summary (device_name,
        // num_dispatches, replay_count: libnd4j/include/graph/impl/DspDiagnostics.cpp:677-699);
        // FALLBACK so assertNoFallbacks below observes rather than vacuously passes — the
        // native ring only records a category's events while that category is enabled.
        DspDiagnostics.Scope replayEvents = DspDiagnostics.scope(
                DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.FALLBACK);

        final int numOutputs = spec.outputShapes.size();
        SameDiff sameDiff = SameDiff.create();
        String diagnosticJson;
        try {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            SDVariable[] variables = new SDVariable[spec.inputs.size()];
            for (int i = 0; i < variables.length; i++) {
                Input input = spec.inputs.get(i);
                variables[i] = sameDiff.placeHolder(input.name, input.type, input.physicalShape());
                inputs.put(input.name, input.array(0));
            }
            NamedOp op = new NamedOp(spec.opName, numOutputs, spec.outputType, sameDiff, variables);
            if (spec.iArgs.length != 0) op.addIArgument(spec.iArgs);
            if (spec.tArgs.length != 0) op.addTArgument(spec.tArgs);
            if (spec.bArgs.length != 0) op.addBArgument(spec.bArgs);
            SDVariable[] outputs = op.outputVariables();
            assertEquals(numOutputs, outputs.length, label + ": graph output count");
            String[] outputNames = new String[numOutputs];
            for (int o = 0; o < numOutputs; o++) {
                outputNames[o] = OUTPUT + o;
                sameDiff.updateVariableNameAndReference(outputs[o], outputNames[o]);
            }
            sameDiff.getSessions().clear();
            sameDiff.setDspAutoCompileEnabled(true);
            sameDiff.setDspNativeAutoCompileEnabled(true);
            sameDiff.setDspFallbackToAutoIfTritonUnavailable(false);
            sameDiff.compileDynamicShapePlan(outputNames).assignDevices(Collections.singletonMap(
                    Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));

            Tolerance tolerance = Tolerance.of(spec.type);
            for (int step = 0; step < STEPS; step++) {
                if (step > 0) {
                    for (Input input : spec.inputs) {
                        // assign keeps the step-0 array (and its layout) bound to the plan.
                        inputs.get(input.name).assign(input.array(step));
                    }
                }
                Map<String, INDArray> results = sameDiff.output(inputs, outputNames);
                for (int o = 0; o < numOutputs; o++) {
                    INDArray result = results.get(outputNames[o]);
                    assertNotNull(result, label + ": no output[" + o + "] at step " + step);
                    assertEquals(spec.outputType, result.dataType(), label + ": output[" + o + "] dtype at step " + step);
                    assertArrayEquals(spec.outputShapes.get(o), result.shape(),
                            label + ": output[" + o + "] shape at step " + step);
                    assertClose(spec.oracles.get(o).apply(step), result.dup('c').toFloatVector(), tolerance,
                            label + " output[" + o + "] at step " + step);
                }
            }

            assertEquals(1, sameDiff.dsp().numSegments(), label + ": a one-op graph must compile as exactly one segment");
            DspPlanAssertions.assertOpPresentInPlan(sameDiff, spec.opName, label);
            DspPlanAssertions.assertFullyReplaying(sameDiff, label);
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sameDiff) > 0, label + ": no graph replay was recorded");
            DspPlanAssertions.assertAllSegmentsCompiledWith(sameDiff, "Vulkan", label);
            DspPlanAssertions.assertNoSlotBySlotFallback(sameDiff, label);
            DspPlanAssertions.assertNoFallbacks(sameDiff, label);
            diagnosticJson = nativeOps.dspDiagGetJsonReport();
        } finally {
            replayEvents.close();
            sameDiff.close();
        }

        assertNotNull(diagnosticJson, label + ": Vulkan diagnostic report is null");
        assertTrue(diagnosticJson.contains("vulkan_backend CAPTURE_DONE"),
                () -> label + ": no real Vulkan capture event:\n" + diagnosticJson);
        assertTrue(diagnosticJson.contains("vulkan_backend REPLAY_DONE"),
                () -> label + ": no real Vulkan replay event:\n" + diagnosticJson);
        assertTrue(jsonLongMetric(diagnosticJson, "num_dispatches") >= 1,
                () -> label + ": the op recorded no compute dispatch:\n" + diagnosticJson);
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

    private static final class Tolerance {
        final double abs;
        final double rel;

        Tolerance(double abs, double rel) {
            this.abs = abs;
            this.rel = rel;
        }

        static Tolerance of(DataType type) {
            switch (type) {
                case HALF:
                    return new Tolerance(4.0e-3, 2.0e-3);
                case BFLOAT16:
                    return new Tolerance(3.0e-2, 1.6e-2);
                case FLOAT:
                    return new Tolerance(2.0e-4, 2.0e-4);
                default:
                    return new Tolerance(0.0, 0.0);
            }
        }
    }

    private static void assertClose(double[] expected, float[] actual, Tolerance tolerance, String context) {
        assertNotNull(actual, context + ": actual output is null");
        assertEquals(expected.length, actual.length, context + ": output length");
        // Every mismatched element, not just the first: the pattern (which axes, which blocks) is
        // what separates a wrong address from a partial write or a stale readback.
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length; i++) {
            double difference = Math.abs(expected[i] - actual[i]);
            double allowed = tolerance.abs + tolerance.rel * Math.abs(expected[i]);
            if (!(difference <= allowed)) {
                if (count < 24) {
                    mismatches.append("\n  element[").append(i).append("] expected=").append(expected[i])
                            .append(" actual=").append(actual[i]).append(" allowed=").append(allowed);
                }
                count++;
            }
        }
        if (count != 0) {
            fail(context + ": " + count + " of " + expected.length + " elements differ" + mismatches);
        }
    }

    private static long jsonLongMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*([0-9]+)").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return Long.parseLong(matcher.group(1));
    }

    private static String jsonStringMetric(String json, String key) {
        Matcher matcher = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*\"([^\"]+)\"").matcher(json);
        assertTrue(matcher.find(), () -> "Missing Vulkan diagnostic metric '" + key + "':\n" + json);
        return matcher.group(1);
    }

    /**
     * Graph facade for a registered native op by name with a fixed output count. Shape inference
     * and execution come from the registered descriptor; every output has the input dtype.
     */
    private static final class NamedOp extends DynamicCustomOp {
        private final int outputCount;
        private final DataType outputType;

        private NamedOp(String opName, int outputCount, DataType outputType, SameDiff sameDiff,
                        SDVariable... inputs) {
            super(opName);
            this.outputCount = outputCount;
            this.outputType = outputType;
            setSameDiff(sameDiff);
            setInstanceId();
            sameDiff.addArgsFor(inputs, this);
        }

        @Override
        public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
            return Collections.nCopies(outputCount, outputType);
        }

        @Override
        public int getNumOutputs() {
            return outputCount;
        }
    }

    // ── values and layouts ──────────────────────────────────────────────────

    /** Logical (C-order) values k/64, |k| <= 32 (integers k for integer types). */
    private static double[] values(int step, int operand, long[] shape, DataType type) {
        int n = (int) length(shape);
        double[] out = new double[n];
        long seed = step * 7919L + operand * 104729L;
        for (int i = 0; i < n; i++) {
            long mix = i * 1103L + seed + (i >>> 5) * 13L + (i % 7) * 389L;
            long k = Math.floorMod(mix, 65L) - 32L;
            out[i] = type.isIntType() ? k : k / 64.0;
        }
        return out;
    }

    /** {@code data} (C order over {@code shape}) re-laid out in C order over shape[perm[j]]. */
    private static double[] permute(double[] data, long[] shape, int[] perm) {
        long[] outShape = permuteShape(shape, perm);
        long[] strides = cStrides(shape);
        double[] out = new double[data.length];
        for (int flat = 0; flat < out.length; flat++) {
            long rest = flat;
            long source = 0;
            for (int j = outShape.length - 1; j >= 0; j--) {
                source += (rest % outShape[j]) * strides[perm[j]];
                rest /= outShape[j];
            }
            out[flat] = data[(int) source];
        }
        return out;
    }

    private static long[] permuteShape(long[] shape, int[] perm) {
        long[] out = new long[perm.length];
        for (int j = 0; j < perm.length; j++) out[j] = shape[perm[j]];
        return out;
    }

    private static long[] cStrides(long[] shape) {
        long[] strides = new long[shape.length];
        long running = 1;
        for (int d = shape.length - 1; d >= 0; d--) {
            strides[d] = running;
            running *= shape[d];
        }
        return strides;
    }

    private static int[] identity(int rank) {
        int[] perm = new int[rank];
        for (int i = 0; i < rank; i++) perm[i] = i;
        return perm;
    }

    /** Channel-first logical [b, C, I..] stored channel-last [b, I.., C]. */
    private static int[] channelLast(int rank) {
        int[] perm = new int[rank];
        for (int i = 1; i < rank - 1; i++) perm[i] = i + 1;
        perm[rank - 1] = 1;
        return perm;
    }

    /**
     * Logical weights [k.., in, out] stored in weight format 0 [k.., in, out], 1 [out, in, k..] or
     * 2 [out, k.., in] (deconv2d: in = oC, out = iC; depthwise: out = mC).
     */
    private static int[] weightPerm(int spatial, int wFormat) {
        int[] perm = new int[spatial + 2];
        if (wFormat == 0) return identity(spatial + 2);
        perm[0] = spatial + 1;
        if (wFormat == 1) {
            perm[1] = spatial;
            for (int i = 0; i < spatial; i++) perm[2 + i] = i;
        } else {
            for (int i = 0; i < spatial; i++) perm[1 + i] = i;
            perm[spatial + 1] = spatial;
        }
        return perm;
    }

    private static long[] concat(long[] a, long[] b) {
        long[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static long length(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }

    private static long[] conv2dArgs(long[] k, long[] s, long[] p, long[] d, int mode, int format, int wFormat) {
        return new long[]{k[0], k[1], s[0], s[1], p[0], p[1], d[0], d[1], mode, format, wFormat};
    }

    private static long[] conv2dArgs(long[] k, long[] s, long[] p, long[] d, int mode) {
        return new long[]{k[0], k[1], s[0], s[1], p[0], p[1], d[0], d[1], mode};
    }

    private static String formatName(int format, int spatial) {
        String first = spatial == 1 ? "NCW" : spatial == 2 ? "NCHW" : "NCDHW";
        String last = spatial == 1 ? "NWC" : spatial == 2 ? "NHWC" : "NDHWC";
        return format == CHANNELS_FIRST ? first : last;
    }

    private static String modeName(int mode) {
        return mode == VALID ? "VALID" : mode == SAME ? "SAME" : "CAUSAL";
    }

    /** -DataTypeUtils::max&lt;T&gt;(): the max-pool seed. */
    private static double maxOf(DataType type) {
        switch (type) {
            case HALF:
                return 65504.0;
            case BFLOAT16:
                return 3.3895313892515355e38;
            case FLOAT:
                return Float.MAX_VALUE;
            case INT:
                return Integer.MAX_VALUE;
            default:
                return Double.MAX_VALUE;
        }
    }

    /** {@code v} rounded through the storage type (an intermediate the op holds in the input dtype). */
    private static double[] roundTo(DataType type, double[] v) {
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            float f = (float) v[i];
            if (type == DataType.HALF) {
                // HalfIndexer.fromFloat rounds ties away from zero; the native cast rounds them to even
                out[i] = HalfIndexer.toFloat(HalfPrecisionRounding.halfBits(f));
            } else if (type == DataType.BFLOAT16) {
                int bits = Float.floatToIntBits(f);
                bits = (bits + 0x7FFF + ((bits >>> 16) & 1)) & 0xFFFF0000;
                out[i] = Float.intBitsToFloat(bits);
            } else {
                out[i] = f;
            }
        }
        return out;
    }

    // ── geometry ────────────────────────────────────────────────────────────

    private static long effective(long k, long d) {
        return (k - 1) * d + 1;
    }

    private static long ceilDiv(long a, long b) {
        return (a + b - 1) / b;
    }

    /** ConvolutionUtils::calcOutDimConv: VALID with explicit padding, SAME / CAUSAL = ceil(in / stride). */
    private static long convOut(long in, long k, long s, long p, long d, int mode) {
        long length = mode == VALID ? in + 2 * p - effective(k, d) + 1 : in;
        return Math.floorDiv(length + s - 1, s);
    }

    /** ConvolutionUtils::calcPadding2D SAME: truncating, not clamped. */
    private static long samePad(long in, long out, long k, long s, long d) {
        return ((out - 1) * s + effective(k, d) - in) / 2;
    }

    /** Output position o and tap t read input position o * s - p + t * d (per spatial axis). */
    private static final class Window {
        final long[] in;
        final long[] out;
        final long[] k;
        final long[] s;
        final long[] p;
        final long[] d;

        Window(long[] in, long[] out, long[] k, long[] s, long[] p, long[] d) {
            this.in = in;
            this.out = out;
            this.k = k;
            this.s = s;
            this.p = p;
            this.d = d;
        }

        int inLength() {
            return (int) length(in);
        }

        int outLength() {
            return (int) length(out);
        }

        int kLength() {
            return (int) length(k);
        }

        /** Flat input position of flat output position {@code o} and flat tap {@code t}; -1 when padded. */
        int tap(int o, int t) {
            long result = 0;
            long multiplier = 1;
            long oRest = o;
            long tRest = t;
            for (int dim = in.length - 1; dim >= 0; dim--) {
                long oi = oRest % out[dim];
                oRest /= out[dim];
                long ki = tRest % k[dim];
                tRest /= k[dim];
                long position = oi * s[dim] - p[dim] + ki * d[dim];
                if (position < 0 || position >= in[dim]) return -1;
                result += position * multiplier;
                multiplier *= in[dim];
            }
            return (int) result;
        }
    }

    // ── pure-Java references (double accumulation) ──────────────────────────

    /** y[b, oc, o] = bias[oc] + sum x[b, ic, tap(o, t)] * w[t, ic, oc]. x [b, iC, in..], w [k.., iC, oC]. */
    private static double[] convForward(double[] x, double[] w, double[] bias, int b, int iC, int oC, Window win) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] y = new double[b * oC * outLength];
        for (int bi = 0; bi < b; bi++) {
            for (int oc = 0; oc < oC; oc++) {
                for (int o = 0; o < outLength; o++) {
                    double sum = bias == null ? 0.0 : bias[oc];
                    for (int t = 0; t < kLength; t++) {
                        int position = win.tap(o, t);
                        if (position < 0) continue;
                        for (int ic = 0; ic < iC; ic++) {
                            sum += x[(bi * iC + ic) * inLength + position] * w[(t * iC + ic) * oC + oc];
                        }
                    }
                    y[(bi * oC + oc) * outLength + o] = sum;
                }
            }
        }
        return y;
    }

    /** gradI[b, ic, tap(o, t)] += gradO[b, oc, o] * w[t, ic, oc]. */
    private static double[] convGradInput(double[] gradO, double[] w, int b, int iC, int oC, Window win) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] gradI = new double[b * iC * inLength];
        for (int bi = 0; bi < b; bi++) {
            for (int oc = 0; oc < oC; oc++) {
                for (int o = 0; o < outLength; o++) {
                    double g = gradO[(bi * oC + oc) * outLength + o];
                    for (int t = 0; t < kLength; t++) {
                        int position = win.tap(o, t);
                        if (position < 0) continue;
                        for (int ic = 0; ic < iC; ic++) {
                            gradI[(bi * iC + ic) * inLength + position] += g * w[(t * iC + ic) * oC + oc];
                        }
                    }
                }
            }
        }
        return gradI;
    }

    /** gradW[t, ic, oc] = sum x[b, ic, tap(o, t)] * gradO[b, oc, o]. */
    private static double[] convGradWeights(double[] x, double[] gradO, int b, int iC, int oC, Window win) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] gradW = new double[kLength * iC * oC];
        for (int bi = 0; bi < b; bi++) {
            for (int oc = 0; oc < oC; oc++) {
                for (int o = 0; o < outLength; o++) {
                    double g = gradO[(bi * oC + oc) * outLength + o];
                    for (int t = 0; t < kLength; t++) {
                        int position = win.tap(o, t);
                        if (position < 0) continue;
                        for (int ic = 0; ic < iC; ic++) {
                            gradW[(t * iC + ic) * oC + oc] += x[(bi * iC + ic) * inLength + position] * g;
                        }
                    }
                }
            }
        }
        return gradW;
    }

    /** gradB[c] = sum gradO[b, c, ...]. */
    private static double[] channelSums(double[] gradO, int b, int c, int length) {
        double[] sums = new double[c];
        for (int bi = 0; bi < b; bi++) {
            for (int ci = 0; ci < c; ci++) {
                for (int i = 0; i < length; i++) sums[ci] += gradO[(bi * c + ci) * length + i];
            }
        }
        return sums;
    }

    private static void addChannelBias(double[] y, double[] bias, int b, int c, int length) {
        for (int bi = 0; bi < b; bi++) {
            for (int ci = 0; ci < c; ci++) {
                for (int i = 0; i < length; i++) y[(bi * c + ci) * length + i] += bias[ci];
            }
        }
    }

    /** Depthwise weights [k.., iC, mC] as full conv weights [k.., iC, iC * mC] (zero off the diagonal blocks). */
    private static double[] depthwiseFull(double[] w, long[] k, long iC, long mC) {
        int kLength = (int) length(k);
        int oC = (int) (iC * mC);
        double[] full = new double[kLength * (int) iC * oC];
        for (int t = 0; t < kLength; t++) {
            for (int ic = 0; ic < iC; ic++) {
                for (int m = 0; m < mC; m++) {
                    full[(t * (int) iC + ic) * oC + ic * (int) mC + m] = w[(t * (int) iC + ic) * (int) mC + m];
                }
            }
        }
        return full;
    }

    private static double[] depthwiseFromFull(double[] full, long[] k, long iC, long mC) {
        int kLength = (int) length(k);
        int oC = (int) (iC * mC);
        double[] w = new double[kLength * (int) iC * (int) mC];
        for (int t = 0; t < kLength; t++) {
            for (int ic = 0; ic < iC; ic++) {
                for (int m = 0; m < mC; m++) {
                    w[(t * (int) iC + ic) * (int) mC + m] = full[(t * (int) iC + ic) * oC + ic * (int) mC + m];
                }
            }
        }
        return w;
    }

    /** col[bc, t, o] = x[bc, tap(o, t)] or the pad value. */
    private static double[] im2col(double[] x, int bc, Window win, double padValue) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] col = new double[bc * kLength * outLength];
        for (int c = 0; c < bc; c++) {
            for (int t = 0; t < kLength; t++) {
                for (int o = 0; o < outLength; o++) {
                    int position = win.tap(o, t);
                    col[(c * kLength + t) * outLength + o] = position < 0 ? padValue : x[c * inLength + position];
                }
            }
        }
        return col;
    }

    /** image[bc, i] = sum of col[bc, t, o] over every (t, o) with tap(o, t) == i. */
    private static double[] col2im(double[] col, int bc, Window win) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] image = new double[bc * inLength];
        for (int c = 0; c < bc; c++) {
            for (int t = 0; t < kLength; t++) {
                for (int o = 0; o < outLength; o++) {
                    int position = win.tap(o, t);
                    if (position >= 0) image[c * inLength + position] += col[(c * kLength + t) * outLength + o];
                }
            }
        }
        return image;
    }

    /**
     * pooling2d: padded taps are skipped. Max starts from -max&lt;T&gt; with strict '&gt;'; avg divides
     * by the in-bounds tap count (extraParam0 0) or kH * kW (1).
     */
    private static double[] pool(double[] x, int bc, Window win, boolean average, int extra, double lowest) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] y = new double[bc * outLength];
        for (int c = 0; c < bc; c++) {
            for (int o = 0; o < outLength; o++) {
                double best = lowest;
                double sum = 0.0;
                int count = 0;
                for (int t = 0; t < kLength; t++) {
                    int position = win.tap(o, t);
                    if (position < 0) continue;
                    double v = x[c * inLength + position];
                    if (v > best) best = v;
                    sum += v;
                    count++;
                }
                y[c * outLength + o] = average ? sum / (extra == 1 ? kLength : count) : best;
            }
        }
        return y;
    }

    /**
     * pooling2dBP: max sends each gradient to the window's first argmax (strict '&gt;' in scan order);
     * avg spreads gradO / divisor over the in-bounds taps (0: count, 1: kH * kW, other: 1).
     */
    private static double[] poolBackward(double[] x, double[] gradO, int bc, Window win, boolean average, int extra,
                                         double lowest) {
        int inLength = win.inLength();
        int outLength = win.outLength();
        int kLength = win.kLength();
        double[] gradI = new double[bc * inLength];
        for (int c = 0; c < bc; c++) {
            for (int o = 0; o < outLength; o++) {
                double g = gradO[c * outLength + o];
                if (average) {
                    int count = 0;
                    for (int t = 0; t < kLength; t++) {
                        if (win.tap(o, t) >= 0) count++;
                    }
                    double divisor = extra == 0 ? count : extra == 1 ? kLength : 1.0;
                    for (int t = 0; t < kLength; t++) {
                        int position = win.tap(o, t);
                        if (position >= 0) gradI[c * inLength + position] += g / divisor;
                    }
                } else {
                    double best = lowest;
                    int argmax = -1;
                    for (int t = 0; t < kLength; t++) {
                        int position = win.tap(o, t);
                        if (position < 0) continue;
                        double v = x[c * inLength + position];
                        if (v > best) {
                            best = v;
                            argmax = position;
                        }
                    }
                    if (argmax >= 0) gradI[c * inLength + argmax] += g;
                }
            }
        }
        return gradI;
    }

    /** helpers/cuda/image_resize.cu on NHWC [b, h, w, c] with the float scales of calculateResizeScale. */
    private static double[] resize(double[] in, int b, int h, int w, int c, int oh, int ow, boolean nearest,
                                   boolean align, boolean half) {
        double[] out = new double[b * oh * ow * c];
        if (h == oh && w == ow) {
            return Arrays.copyOf(in, in.length);
        }
        float sy = (align && oh > 1) ? (h - 1) / (float) (oh - 1) : h / (float) oh;
        float sx = (align && ow > 1) ? (w - 1) / (float) (ow - 1) : w / (float) ow;
        for (int bi = 0; bi < b; bi++) {
            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    for (int ci = 0; ci < c; ci++) {
                        double value;
                        if (nearest) {
                            int iy = nearestIndex(y, sy, h, align, half);
                            int ix = nearestIndex(x, sx, w, align, half);
                            value = in[((bi * h + iy) * w + ix) * c + ci];
                        } else {
                            float fy = half ? (y + 0.5f) * sy - 0.5f : y * sy;
                            float fx = half ? (x + 0.5f) * sx - 0.5f : x * sx;
                            int y0 = (int) Math.max((long) Math.floor(fy), 0L);
                            int y1 = (int) Math.min((long) Math.ceil(fy), h - 1);
                            int x0 = (int) Math.max((long) Math.floor(fx), 0L);
                            int x1 = (int) Math.min((long) Math.ceil(fx), w - 1);
                            double yl = fy - Math.floor(fy);
                            double xl = fx - Math.floor(fx);
                            double tl = in[((bi * h + y0) * w + x0) * c + ci];
                            double tr = in[((bi * h + y0) * w + x1) * c + ci];
                            double bl = in[((bi * h + y1) * w + x0) * c + ci];
                            double br = in[((bi * h + y1) * w + x1) * c + ci];
                            double top = tl + (tr - tl) * xl;
                            double bottom = bl + (br - bl) * xl;
                            value = top + (bottom - top) * yl;
                        }
                        out[((bi * oh + y) * ow + x) * c + ci] = value;
                    }
                }
            }
        }
        return out;
    }

    /** resize_nearest_neighbor: FLOOR (or roundf with alignCorners) of the scaled coordinate. */
    private static int nearestIndex(int position, float scale, int extent, boolean align, boolean half) {
        float scaled = half ? (position + 0.5f) * scale : position * scale;
        long index = align ? (long) (scaled >= 0 ? Math.floor(scaled + 0.5) : Math.ceil(scaled - 0.5))
                : (long) Math.floor(scaled);
        index = Math.min(index, extent - 1);
        if (half) index = Math.max(0, index);
        return (int) index;
    }
}
