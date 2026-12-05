/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.backends;

import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2Bp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttentionBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Run independently with each backend.artifactId; no host oracle/fallback dispatch. */
class AttentionBpStagedProgramTest {
    enum Family { FLASH, GROUPED_QUERY, V1, V2 }

    static Stream<Arguments> contracts() {
        return Stream.of(Family.values()).flatMap(family -> Stream.of(false, true)
                .flatMap(view -> Stream.of(false, true)
                        .filter(causal -> family != Family.V1 || !causal)
                        .map(causal -> Arguments.of(family, view, causal))));
    }

    private static INDArray tensor(int steps, int heads, int width, boolean view) {
        INDArray storage = Nd4j.zeros(DataType.FLOAT, 1, view ? 2 * steps : steps, heads, width);
        return view ? storage.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * steps),
                NDArrayIndex.all(), NDArrayIndex.all()) : storage;
    }

    @ParameterizedTest(name = "{0}: steppedInput={1}, rightAlignedCausal={2}")
    @MethodSource("contracts")
    void storageBoundariesAndHeadReduction(Family family, boolean view, boolean causal) {
        int heads = 4;
        int kvHeads = family == Family.V1 ? heads : 2;
        INDArray q = tensor(2, heads, 2, view);
        INDArray k = tensor(3, kvHeads, 2, view);
        INDArray v = tensor(3, kvHeads, 3, view).assign(1.0);
        INDArray go = tensor(2, heads, 3, view);
        // Different head weights detect a head-group/addressing permutation.
        // V is constant along keys, so dP is row-constant and dQ=dK=0.
        for (int row = 0; row < 2; ++row) {
            for (int head = 0; head < heads; ++head) {
                for (int d = 0; d < 3; ++d) go.putScalar(new long[]{0, row, head, d}, head + 1.0);
            }
        }
        boolean legacy = family == Family.V1;
        if (legacy) {
            q = q.permute(0, 2, 3, 1);
            k = k.permute(0, 2, 3, 1);
            v = v.permute(0, 2, 3, 1);
            go = go.permute(0, 2, 3, 1);
        }
        INDArray dq = Nd4j.create(DataType.FLOAT, q.shape(), 'f');
        INDArray dk = Nd4j.create(DataType.FLOAT, k.shape(), 'f');
        INDArray dv = Nd4j.create(DataType.FLOAT, v.shape(), 'f');
        DynamicCustomOp bp;
        if (family == Family.FLASH) {
            bp = new FlashAttentionBp(q, k, v, go, causal, 1.0);
        } else if (family == Family.GROUPED_QUERY) {
            bp = new GroupedQueryAttentionBp(q, k, v, go, heads, kvHeads, causal, 1.0);
        } else if (family == Family.V1) {
            bp = new DotProductAttentionBp();
            bp.addInputArgument(q, k, v, go);
            bp.addIArgument(1);
        } else {
            bp = new DotProductAttentionV2Bp();
            // Native V2 ABI is Q,V,K,forwardOutput,weights,logits,dO;
            // output/weights are ignored and empty logits request recompute.
            bp.addInputArgument(q, v, k, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT),
                    Nd4j.empty(DataType.FLOAT), go);
            bp.addTArgument(1.0, 0.0);
            bp.addBArgument(causal, false);
        }
        if (family == Family.V2) bp.addOutputArgument(dq, dv, dk);
        else bp.addOutputArgument(dq, dk, dv);
        Nd4j.getExecutioner().exec(bp);
        assertEquals(0.0, dq.normmaxNumber().doubleValue(), 2e-5, "dQ");
        assertEquals(0.0, dk.normmaxNumber().doubleValue(), 2e-5, "dK");
        int group = heads / kvHeads;
        for (int head = 0; head < kvHeads; ++head) {
            double headWeight = 0.0;
            for (int g = 0; g < group; ++g) headWeight += head * group + g + 1.0;
            for (int key = 0; key < 3; ++key) {
                double mass = causal ? (key < 2 ? 5.0 / 6.0 : 1.0 / 3.0) : 2.0 / 3.0;
                for (int d = 0; d < 3; ++d) {
                    double actual = legacy ? dv.getDouble(0, head, d, key) : dv.getDouble(0, key, head, d);
                    assertEquals(headWeight * mass, actual, 2e-5, "dV head=" + head + " key=" + key);
                }
            }
        }
    }
}
