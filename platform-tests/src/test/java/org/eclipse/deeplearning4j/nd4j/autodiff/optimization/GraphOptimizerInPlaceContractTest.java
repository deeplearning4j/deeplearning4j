/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.autodiff.optimization;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract tests for {@link GraphOptimizer#optimizeInPlace(SameDiff, List)}:
 * <ul>
 *   <li>Produces the same topology and numerical outputs as {@link GraphOptimizer#optimize(SameDiff, List)}
 *       while mutating the input graph directly without cloning untouched weight buffers.</li>
 *   <li>Releases superseded pre-fusion weight buffers when fusion passes replace them (preventing
 *       2x peak native RAM on large BF16 transformer models).</li>
 *   <li>Invalidates any pre-existing session/plan state when optimizing a graph that was already executed.</li>
 * </ul>
 */
public class GraphOptimizerInPlaceContractTest {

    private final List<SameDiff> activeGraphs = new ArrayList<>();

    @AfterEach
    void cleanup() {
        for (SameDiff sd : activeGraphs) {
            try {
                sd.close();
            } catch (Exception ignored) {
                // best-effort test cleanup
            }
        }
        activeGraphs.clear();
    }

    private SameDiff track(SameDiff sd) {
        activeGraphs.add(sd);
        return sd;
    }

    private SameDiff buildLinearWithRedundantOps(INDArray weight, INDArray zeroBias) {
        SameDiff sd = track(SameDiff.create());
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 16);
        SDVariable w = sd.constant("w_dense", weight);
        SDVariable z = sd.constant("zero_bias", zeroBias);
        SDVariable dead = sd.constant("dead_const", Nd4j.ones(DataType.FLOAT, 16));
        sd.math().add("dead_add", dead, dead);
        SDVariable xPlusZero = sd.math().add("x_plus_zero", x, z);
        SDVariable out = sd.mmul("out", xPlusZero, w);
        sd.setOutputs(Collections.singletonList(out.name()));
        return sd;
    }

    @Test
    void optimizeInPlaceMatchesOptimizeAndAvoidsWeightDup() {
        Nd4j.getRandom().setSeed(42);
        INDArray wOrigA = Nd4j.randn(DataType.BFLOAT16, 16, 16);
        INDArray zOrigA = Nd4j.zeros(DataType.FLOAT, 1, 16);
        INDArray wOrigB = wOrigA.dup('c');
        INDArray zOrigB = zOrigA.dup('c');

        SameDiff graphA = buildLinearWithRedundantOps(wOrigA, zOrigA);
        SameDiff graphB = buildLinearWithRedundantOps(wOrigB, zOrigB);

        DataBuffer originalWeightBufB = graphB.getConstantArrays().getArray("w_dense").data();
        int opsBeforeA = graphA.getOps().size();

        SameDiff optA = track(GraphOptimizer.optimize(
                graphA, Collections.singletonList("out"), GraphOptimizer.defaultCorrectnessOptimizations()));
        SameDiff optB = GraphOptimizer.optimizeInPlace(
                graphB, Collections.singletonList("out"), GraphOptimizer.defaultCorrectnessOptimizations());

        assertNotSame(graphA, optA, "optimize() must return a distinct copy");
        assertEquals(opsBeforeA, graphA.getOps().size(), "optimize() must leave the input graph unmodified");
        assertSame(graphB, optB, "optimizeInPlace() must mutate and return the input graph");

        DataBuffer afterWeightBufB = optB.getConstantArrays().getArray("w_dense").data();
        assertSame(originalWeightBufB, afterWeightBufB,
                "optimizeInPlace() must preserve untouched weight DataBuffer identity without dup()");

        List<String> opTypesA = optA.getOps().values().stream()
                .map(SameDiffOp::getOp)
                .map(op -> op.opName())
                .sorted()
                .collect(Collectors.toList());
        List<String> opTypesB = optB.getOps().values().stream()
                .map(SameDiffOp::getOp)
                .map(op -> op.opName())
                .sorted()
                .collect(Collectors.toList());
        assertEquals(opTypesA, opTypesB, "optimizeInPlace() must produce the same op types as optimize()");
        assertEquals(optA.outputs(), optB.outputs(), "optimizeInPlace() must preserve outputs identically");

        INDArray input = Nd4j.randn(DataType.FLOAT, 2, 16);
        Map<String, INDArray> resA = optA.output(Collections.singletonMap("x", input), "out");
        Map<String, INDArray> resB = optB.output(Collections.singletonMap("x", input), "out");
        assertTrue(resA.get("out").equalsWithEps(resB.get("out"), 1e-4f),
                "optimizeInPlace() output must match optimize() output");
    }

    @Test
    void optimizeInPlaceInvalidatesPreExecutedSession() {
        Nd4j.getRandom().setSeed(7);
        INDArray w = Nd4j.randn(DataType.FLOAT, 16, 16);
        INDArray z = Nd4j.zeros(DataType.FLOAT, 1, 16);
        SameDiff graph = buildLinearWithRedundantOps(w, z);

        INDArray input = Nd4j.randn(DataType.FLOAT, 2, 16);
        INDArray before = graph.output(Collections.singletonMap("x", input), "out").get("out").dup();

        SameDiff opt = GraphOptimizer.optimizeInPlace(
                graph, Collections.singletonList("out"), GraphOptimizer.defaultCorrectnessOptimizations());
        assertSame(graph, opt);

        INDArray after = opt.output(Collections.singletonMap("x", input), "out").get("out");
        assertTrue(before.equalsWithEps(after, 1e-4f),
                "Execution after in-place optimization of a previously executed graph must match");
        before.close();
    }

    @Test
    void optimizeInPlaceReleasesSupersededSwigluWeightBuffers() {
        Nd4j.getRandom().setSeed(123);
        int hidden = 256;
        int intermediate = 256;
        SameDiff sd = track(SameDiff.create());
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, hidden);
        SDVariable gamma = sd.constant("gamma", Nd4j.ones(DataType.FLOAT, hidden));
        SDVariable norm = new RmsNorm(sd, x, gamma, 1e-5f).outputVariable();

        INDArray wGateArr = Nd4j.randn(DataType.BFLOAT16, intermediate, hidden).mul(0.02f);
        INDArray wUpArr = Nd4j.randn(DataType.BFLOAT16, intermediate, hidden).mul(0.02f);
        INDArray wGateRef = wGateArr.castTo(DataType.FLOAT);
        INDArray wUpRef = wUpArr.castTo(DataType.FLOAT);
        SDVariable wGate = sd.constant("w_gate", wGateArr);
        SDVariable wUp = sd.constant("w_up", wUpArr);

        SDVariable gateProj = new Mmul(sd, norm, wGate, false, true, false).outputVariable();
        SDVariable upProj = new Mmul(sd, norm, wUp, false, true, false).outputVariable();
        SDVariable act = sd.nn().silu("silu", gateProj);
        SDVariable out = sd.math().mul("swiglu_out", act, upProj);
        sd.setOutputs(Collections.singletonList(out.name()));

        INDArray storedGate = sd.getConstantArrays().getArray("w_gate");
        INDArray storedUp = sd.getConstantArrays().getArray("w_up");

        SameDiff optimized = GraphOptimizer.optimizeInPlace(
                sd, Collections.singletonList("swiglu_out"), GraphOptimizer.defaultCorrectnessOptimizations());
        assertSame(sd, optimized);

        // Whenever horizontal/SwiGLU fusion replaces the original weight constants, their native
        // buffers must be closed rather than leaked until JVM exit.
        if (!optimized.hasVariable("w_gate")) {
            assertTrue(storedGate.wasClosed(),
                    "Pruned w_gate weight buffer must be closed when replaced by fusion");
        }
        if (!optimized.hasVariable("w_up")) {
            assertTrue(storedUp.wasClosed(),
                    "Pruned w_up weight buffer must be closed when replaced by fusion");
        }

        INDArray input = Nd4j.randn(DataType.FLOAT, 2, hidden);
        INDArray actual = optimized.output(Collections.singletonMap("x", input), "swiglu_out").get("swiglu_out");

        INDArray meanSq = input.mul(input).mean(true, 1).add(1e-5f);
        INDArray refNorm = input.div(Transforms.sqrt(meanSq, true));
        INDArray refGate = refNorm.mmul(wGateRef.transpose());
        INDArray refUp = refNorm.mmul(wUpRef.transpose());
        INDArray refOut = Transforms.sigmoid(refGate, true).mul(refGate).mul(refUp);

        assertEquals(2L, actual.size(0));
        assertEquals(intermediate, actual.size(1));
        for (float v : actual.toFloatVector()) {
            assertTrue(Float.isFinite(v), "Fused SwiGLU output must be finite");
        }
        assertTrue(refOut.equalsWithEps(actual, 2e-2f),
                "Fused SwiGLU output must match FP32 reference within BF16 tolerance");
        wGateRef.close();
        wUpRef.close();
        meanSq.close();
        refNorm.close();
        refGate.close();
        refUp.close();
        refOut.close();
    }
}
