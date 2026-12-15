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

package org.nd4j.ggml.architecture;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.ExpertResidencyCache;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end integration test verifying {@link RoutedMoeFfn.ResidentExpertBank} backed by
 * {@link ExpertResidencyCache} against full {@link RoutedMoeFfn#build} ground truth.
 */
class RoutedMoeFfnResidencyBankTest {

    private static final int HIDDEN = 8;
    private static final int FF = 6;
    private static final int EXPERTS = 6;
    private static final int TOP_K = 2;
    private static final double TOLERANCE = 2e-4;

    private static INDArray deterministicTensor(int seed, long... shape) {
        long count = 1;
        for (long dim : shape) {
            count *= dim;
        }
        float[] data = new float[(int) count];
        for (int i = 0; i < count; i++) {
            data[i] = (float) (0.3 * Math.sin(0.57 * i + 1.31 * seed + 0.23 * Math.cos(1.1 * i * seed)));
        }
        return Nd4j.createFromArray(data).reshape(shape);
    }

    private static Map<String, INDArray> buildLayerWeights(int layerIdx, int seedBase) {
        String prefix = "blk." + layerIdx;
        Map<String, INDArray> weights = new HashMap<>();
        weights.put(prefix + ".ffn_gate_inp.weight", deterministicTensor(seedBase + 1, EXPERTS, HIDDEN));
        weights.put(prefix + ".ffn_gate_exps.weight", deterministicTensor(seedBase + 2, EXPERTS, FF, HIDDEN));
        weights.put(prefix + ".ffn_up_exps.weight", deterministicTensor(seedBase + 3, EXPERTS, FF, HIDDEN));
        weights.put(prefix + ".ffn_down_exps.weight", deterministicTensor(seedBase + 4, EXPERTS, HIDDEN, FF));
        weights.put(prefix + ".ffn_gate_shexp.weight", deterministicTensor(seedBase + 5, FF, HIDDEN));
        weights.put(prefix + ".ffn_up_shexp.weight", deterministicTensor(seedBase + 6, FF, HIDDEN));
        weights.put(prefix + ".ffn_down_shexp.weight", deterministicTensor(seedBase + 7, HIDDEN, FF));
        weights.put(prefix + ".ffn_gate_inp_shexp.weight", deterministicTensor(seedBase + 8, 1, HIDDEN));
        return weights;
    }

    private static ArchitectureConfig moeConfig() {
        return ArchitectureConfig.builder()
                .hiddenSize(HIDDEN)
                .numExperts(EXPERTS)
                .numExpertsPerToken(TOP_K)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .expertWeightsNorm(true)
                .build();
    }

    @Test
    @DisplayName("ResidentExpertBank matches RoutedMoeFfn.build numerically with bounded slot budget and prefetch")
    void residentBankMatchesFullRoutedMoeWithBoundedSlotsAndPrefetch() {
        ArchitectureConfig cfg = moeConfig();
        Map<String, INDArray> layer0Weights = buildLayerWeights(0, 10);
        Map<String, INDArray> layer1Weights = buildLayerWeights(1, 50);
        Map<String, INDArray> allWeights = new HashMap<>(layer0Weights);
        allWeights.putAll(layer1Weights);

        INDArray inputA = deterministicTensor(101, 1, 2, HIDDEN);
        INDArray inputB = deterministicTensor(202, 1, 2, HIDDEN);

        // Ground truth: full RoutedMoeFfn.build graph on layer 0 for inputA and inputB
        INDArray refA;
        INDArray refB;
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("in", DataType.FLOAT, 1, 2, HIDDEN);
            SDVariable out = RoutedMoeFfn.build(sd, in, 0, cfg, allWeights, DataType.FLOAT);
            Map<String, INDArray> rA = sd.output(Collections.singletonMap("in", inputA), out.name());
            refA = rA.get(out.name()).dup();
            rA.get(out.name()).close();
            Map<String, INDArray> rB = sd.output(Collections.singletonMap("in", inputB), out.name());
            refB = rB.get(out.name()).dup();
            rB.get(out.name()).close();
        }

        // Resident bank strictly smaller than total experts across 2 layers (capacity=4 < 12 total, < 6 per layer)
        long bytesPerExpert = 3L * FF * HIDDEN * 4L;
        try (RoutedMoeFfn.ResidentExpertBank bank = RoutedMoeFfn.ResidentExpertBank.create(4, bytesPerExpert)) {
            bank.registerLayer(0, cfg, allWeights);
            bank.registerLayer(1, cfg, allWeights);

            INDArray gotA = bank.executeRoutedLayer(inputA, 0, cfg, allWeights, DataType.FLOAT);
            assertTensorClose(refA, gotA, TOLERANCE, "Window A parity");
            gotA.close();

            ExpertResidencyCache.LocalityReport afterFirst = bank.localityReport();
            assertTrue(afterFirst.getTotalDemandMisses() > 0, "Cold window must record demand misses");
            assertTrue(afterFirst.getColdBytesRead() >= afterFirst.getTotalDemandMisses() * bytesPerExpert);

            // Re-run identical window A -> must be 100% cache hits
            long missesBeforeRepeat = afterFirst.getTotalDemandMisses();
            long hitsBeforeRepeat = afterFirst.getTotalDemandHits();
            INDArray gotARepeat = bank.executeRoutedLayer(inputA, 0, cfg, allWeights, DataType.FLOAT);
            assertTensorClose(refA, gotARepeat, TOLERANCE, "Window A repeat parity");
            gotARepeat.close();

            ExpertResidencyCache.LocalityReport afterRepeat = bank.localityReport();
            assertEquals(missesBeforeRepeat, afterRepeat.getTotalDemandMisses(),
                    "Repeated identical window must not incur new cold misses");
            assertTrue(afterRepeat.getTotalDemandHits() > hitsBeforeRepeat,
                    "Repeated window must register resident demand hits");

            // Speculatively prefetch next layer's forecast experts into unleased slots
            int prefetched = bank.prefetchNextLayer(1, new int[]{0, 1});
            assertTrue(prefetched >= 0 && prefetched <= 2);

            // Run window B on layer 0 -> must still match full RoutedMoeFfn.build numerically
            INDArray gotB = bank.executeRoutedLayer(inputB, 0, cfg, allWeights, DataType.FLOAT);
            assertTensorClose(refB, gotB, TOLERANCE, "Window B parity");
            gotB.close();

            // Run layer 1 through the same bounded bank
            INDArray gotLayer1 = bank.executeRoutedLayer(inputA, 1, cfg, allWeights, DataType.FLOAT);
            assertNotNull(gotLayer1);
            assertEquals(inputA.length(), gotLayer1.length());
            gotLayer1.close();

            // Verify resident slot inspection works
            assertNotNull(bank.residentSlabsAtSlot(0));
            assertEquals(bytesPerExpert, bank.residentSlabsAtSlot(0).byteSize());
        } finally {
            refA.close();
            refB.close();
            inputA.close();
            inputB.close();
        }
    }

    private static void assertTensorClose(INDArray expected, INDArray actual, double tol, String label) {
        assertEquals(expected.length(), actual.length(), label + " length mismatch");
        float[] exp = expected.toFloatVector();
        float[] got = actual.toFloatVector();
        for (int i = 0; i < exp.length; i++) {
            assertEquals(exp[i], got[i], tol, label + " mismatch at idx " + i);
        }
    }
}
