/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The patched Snippets tokenizer's cycle test is exact reachability (ADR-0141, "Snippets tokenization tests cycles
 * by reachability"; {@code patch_openvino.cmake} over {@code tokenization_utils.cpp:168-203}). The order-bounds proxy
 * it replaced refused a merge whenever a parent of the node was ordered at or above another child of the candidate
 * Subgraph, with or without a path between them.
 *
 * <p>Each copy below is {@code c = a + b; n = c * float(i); out = int(c) + int(n)} (or the same with the final
 * {@code add}'s operands swapped). On x64 every i32 tensor is outside Snippets, so {@code int(c)}, {@code float(i)},
 * {@code int(n)} and the i32 {@code add} stay plugin nodes, and {@code c}, {@code n} are the only tokenizable nodes.
 * Merging {@code n} into {@code c}'s Subgraph closes no cycle: {@code int(c)} reads {@code c} but reaches neither
 * {@code n} nor {@code float(i)}. When the final {@code add} reads {@code int(c)} first, Model::get_ordered_ops'
 * depth-first walk (graph_util.hpp:226-272) orders {@code int(c)} below {@code float(i)}, and the proxy refused the
 * merge; with the operands swapped it did not. The two copies cover both operand orders the lane may emit, so the
 * proxy left 3 Subgraphs and the exact test leaves 2, each holding both {@code c} and {@code n}. The values are small
 * integers, so every float result is exact and the outputs are byte-exact against eager native.
 *
 * <p>The Subgraphs are read from {@code logOpenVinoRuntimeModel} (OpenVinoGraphBackend.cpp), the BACKEND event per
 * node of the compiled runtime model, through {@link DspDiagnostics#getJsonReport()}.
 */
class OpenVinoSnippetsReachabilityTest {
    private static final long N = 16;
    private static final Pattern SUBGRAPH = Pattern.compile(
            "island \\[(\\d+)-(\\d+)\\] runtime node name=(\\S*) layerType=Subgraph runtimePrecision=\\S* "
                    + "originalLayers=([^\"\\\\]*)");
    private static final Pattern STANDALONE_F32_ELTWISE = Pattern.compile(
            "island \\[(\\d+)-(\\d+)\\] runtime node name=(\\S*) layerType=Eltwise runtimePrecision=f32 "
                    + "originalLayers=([^\"\\\\]*)");

    private boolean previousDsp;

    @BeforeEach void setUp() {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase().contains("native"));
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }
    @AfterEach void tearDown() { InferenceSession.setDynamicShapePlanEnabled(previousDsp); }

    private static SDVariable copy(SameDiff sd, String tag, boolean sideReaderFirst) {
        SDVariable a = sd.placeHolder("a" + tag, DataType.FLOAT, N);
        SDVariable b = sd.placeHolder("b" + tag, DataType.FLOAT, N);
        SDVariable i = sd.placeHolder("i" + tag, DataType.INT, N);
        SDVariable c = sd.math().add(a, b);
        SDVariable side = c.castTo(DataType.INT);
        SDVariable n = sd.math().mul(c, i.castTo(DataType.FLOAT));
        SDVariable product = n.castTo(DataType.INT);
        return sideReaderFirst ? sd.math().add(side, product) : sd.math().add(product, side);
    }

    private static void build(SameDiff sd) {
        sd.updateVariableNameAndReference(copy(sd, "A", true), "outA");
        sd.updateVariableNameAndReference(copy(sd, "B", false), "outB");
        sd.setOutputs("outA", "outB");
    }

    private static Map<String, INDArray> inputs() {
        Map<String, INDArray> values = new HashMap<>();
        for (String tag : new String[]{"A", "B"}) {
            int shift = tag.equals("A") ? 0 : 3;
            INDArray a = Nd4j.create(DataType.FLOAT, N);
            INDArray b = Nd4j.create(DataType.FLOAT, N);
            INDArray i = Nd4j.create(DataType.INT, N);
            for (int k = 0; k < N; ++k) {
                a.putScalar(k, (k * 7 + shift) % 41 - 20);
                b.putScalar(k, (k * 5 + 2 * shift) % 37 - 18);
                i.putScalar(k, (k * 3 + shift) % 23 - 11);
            }
            values.put("a" + tag, a);
            values.put("b" + tag, b);
            values.put("i" + tag, i);
        }
        return values;
    }

    private static Map<String, INDArray> reference(Map<String, INDArray> values) {
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            build(sd);
            Map<String, INDArray> out = sd.output(values, "outA", "outB");
            Map<String, INDArray> expected = new HashMap<>();
            for (Map.Entry<String, INDArray> e : out.entrySet()) expected.put(e.getKey(), e.getValue().dup('c'));
            return expected;
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void exact(Map<String, INDArray> expected, Map<String, INDArray> actual) {
        for (String name : new String[]{"outA", "outB"}) {
            INDArray e = expected.get(name);
            INDArray a = actual.get(name);
            assertEquals(e.dataType(), a.dataType(), name);
            assertArrayEquals(e.shape(), a.shape(), name);
            try (INDArray packed = a.dup('c')) {
                assertArrayEquals(e.data().asBytes(), packed.data().asBytes(), name + ": raw storage differs");
            }
        }
    }

    /** Pins every segment to OpenVINO; every op of the model is a mapped elementwise or cast slot, so none declines. */
    private static void pin(DspHandle handle) {
        assertTrue(handle.availableBackends().contains("OpenVINO"));
        assertTrue(handle.numSegments() > 0);
        handle.setBackendPriority("OpenVINO");
        for (int s = 0; s < handle.numSegments(); ++s) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
            handle.invalidateSegmentCache(s);
        }
    }

    @Test
    void sideReaderBelowAnotherParentStillMerges() {
        Map<String, INDArray> values = inputs();
        Map<String, INDArray> expected = reference(values);
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.BACKEND)) {
            DspDiagnostics.clear();
            build(sd);
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(values, "outA", "outB");
            DspHandle handle = sd.dsp();
            pin(handle);
            for (int run = 0; run < 3; ++run) exact(expected, sd.output(values, "outA", "outB"));
            boolean onOpenVino = false;
            for (int s = 0; s < handle.numSegments(); ++s)
                onOpenVino |= String.valueOf(handle.segmentCompiledBackend(s)).contains("OpenVINO");
            assertTrue(onOpenVino, "no segment compiled on OpenVINO");

            String report = DspDiagnostics.getJsonReport();
            // One entry per runtime Subgraph: a recompile of the same island logs the same nodes again.
            Map<String, String> subgraphs = new TreeMap<>();
            Matcher m = SUBGRAPH.matcher(report);
            while (m.find()) subgraphs.put(m.group(1) + "-" + m.group(2) + "/" + m.group(3), m.group(4));
            assertEquals(2, subgraphs.size(), "each copy's c and n must form one Subgraph (the order proxy left "
                    + "3: it refused copy A's merge); runtime Subgraphs: " + subgraphs);
            assertTrue(report.contains("island tokenizer replay builds 2 Snippets Subgraphs"),
                    "tokenizer replay must build exactly 2 Snippets Subgraphs; runtime Subgraphs: " + subgraphs);
            Map<String, String> standaloneF32 = new TreeMap<>();
            Matcher elt = STANDALONE_F32_ELTWISE.matcher(report);
            while (elt.find()) standaloneF32.put(elt.group(1) + "-" + elt.group(2) + "/" + elt.group(3), elt.group(4));
            assertTrue(standaloneF32.isEmpty(),
                    "every f32 op (c, n, and saturating cast prefixes) must fuse into the 2 Subgraphs, "
                            + "not escape as standalone f32 Eltwise nodes: " + standaloneF32
                            + "; runtime Subgraphs: " + subgraphs);
        }
    }
}
