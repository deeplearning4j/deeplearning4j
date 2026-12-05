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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link OpenVinoSdpaFusionEdge} on a synthetic diagnostics report and hand-built Q/K: the stated contract is read
 * per op, and the line maximum is the FLOAT32 maximum of the scores with the causal mask added (-inf outside the
 * band). No native call.
 */
public class OpenVinoSdpaFusionEdgeTest {

    private static final String EVENT_PREFIX = "OpenVinoKernelExprLane: vendor fusion rule SDPA stated the attention "
            + "composition of ";

    private static String event(String op, String contract) {
        return "{\"message\":\"" + EVENT_PREFIX + op + " as ov::op::v13::ScaledDotProductAttention " + contract
                + "\"}";
    }

    @Test
    public void theLastStatementForTheOpIsRead() {
        final String report = "[" + event("other", "query=0 key=1 value=2 batch=9 qHeads=1 kvHeads=1 seqQ=1 seqK=1 "
                + "headDim=1 valueDim=1 scale=1 causal=0") + "," + event("flash_attention", "query=0 key=1 value=2 "
                + "batch=1 qHeads=2 kvHeads=1 seqQ=3 seqK=4 headDim=2 valueDim=5 scale=0.707106769 causal=0") + ","
                + event("flash_attention", "query=0 key=1 value=2 batch=1 qHeads=2 kvHeads=1 seqQ=3 seqK=4 headDim=2 "
                + "valueDim=5 scale=0.707106769 causal=1") + "]";
        final OpenVinoSdpaFusionEdge.Stated s = OpenVinoSdpaFusionEdge.stated(report, "flash_attention");
        assertNotNull(s);
        assertEquals(1, s.batch);
        assertEquals(2, s.qHeads);
        assertEquals(1, s.kvHeads);
        assertEquals(3, s.seqQ);
        assertEquals(4, s.seqK);
        assertEquals(2, s.headDim);
        assertEquals(5, s.valueDim);
        assertEquals((float) (1.0 / Math.sqrt(2.0)), s.scale);
        assertTrue(s.causal, "the later statement wins");
        assertEquals(30, s.outputLength());
        assertNull(OpenVinoSdpaFusionEdge.stated(report, "grouped_query_attention"), "an op the rule never fused");
        assertNull(OpenVinoSdpaFusionEdge.stated("[]", "flash_attention"));
    }

    @Test
    public void theLineMaximumOverflowsToInfinityInFloat32() {
        // B=1, Sq=1, Hq=Hkv=1, Sk=2, D=1, Dv=2: scores {2 * 1e38 * 3, 2 * 1 * 1} = {+inf, 2} in FLOAT32.
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("op", 0, 1, 2, 1, 1, 1, 1, 2, 1, 2, 2.0f, false);
        final double[] max = OpenVinoSdpaFusionEdge.rowMax(s, new float[]{1e38f}, new float[]{3.0f, 1.0f / 1e38f}, "t");
        assertEquals(2, max.length);
        assertEquals(Double.POSITIVE_INFINITY, max[0]);
        assertEquals(Double.POSITIVE_INFINITY, max[1]);
    }

    @Test
    public void aFiniteKeyOutsideTheBandNeverRaisesTheMaximum() {
        // Sq=2, Sk=2, causal: row 0 sees key 0 only, row 1 sees both. Key 1's score 200 is masked to -inf in row 0.
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("op", 0, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1.0f, true);
        final double[] max = OpenVinoSdpaFusionEdge.rowMax(s, new float[]{2.0f, 2.0f}, new float[]{3.0f, 100.0f}, "t");
        assertEquals(6.0, max[0], "row 0's key 1 is outside the band");
        assertEquals(200.0, max[1]);
    }

    @Test
    public void aNanOrInfiniteKeyOutsideTheBandPoisonsTheLine() {
        // The mask adds -inf outside the band: +inf + -inf and NaN + -inf are NaN, so row 0's line is NaN.
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("op", 0, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1.0f, true);
        final double[] overflow =
                OpenVinoSdpaFusionEdge.rowMax(s, new float[]{2.0f, 2.0f}, new float[]{3.0f, 3e38f}, "t");
        assertTrue(Double.isNaN(overflow[0]), "row 0's masked key 1 scores +inf");
        assertEquals(Double.POSITIVE_INFINITY, overflow[1]);
        final double[] nan =
                OpenVinoSdpaFusionEdge.rowMax(s, new float[]{2.0f, 2.0f}, new float[]{3.0f, Float.NaN}, "t");
        assertTrue(Double.isNaN(nan[0]), "row 0's masked key 1 scores NaN");
        assertTrue(Double.isNaN(nan[1]));
    }

    @Test
    public void theLaneRowParityFlashAttentionGeometry() {
        // laneRowParity's OPENVINO/flash_attention/FLOAT call: Q, K, V [1, 4, 2, 8] (BSHD) hold
        // KernelCatalogConstruction.EDGES from offsets 0, 3 and 6. Row (s0, h1) is causal row 0: its own score is
        // finite, but the masked key (s1, h1) reads EDGES[27..34], which holds NaN, so the vendor's line is NaN.
        // Row (s0, h0)'s masked keys are all finite, so its line is its own finite score.
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("flash_attention", 0, 1, 2, 1, 2, 2, 4, 4, 8, 8, 0.353553385f, true);
        final double[] edges = KernelCatalogConstruction.EDGES;
        final float[] q = new float[64];
        final float[] k = new float[64];
        for (int i = 0; i < 64; i++) {
            q[i] = i < edges.length ? (float) edges[i] : 1.0f;
            k[i] = i < edges.length ? (float) edges[(i + 3) % edges.length] : 1.0f;
        }
        final double[] max = OpenVinoSdpaFusionEdge.rowMax(s, q, k, "t");
        for (int e = 0; e < 8; e++) {
            assertTrue(Double.isFinite(max[e]), "row (s0, h0) element " + e + ": " + max[e]);
            assertTrue(Double.isNaN(max[8 + e]), "row (s0, h1) element " + e + ": " + max[8 + e]);
        }
    }

    @Test
    public void groupedHeadsReadTheirKvHeadAndNanIsNotFinite() {
        // Hq=2, Hkv=1: both query heads read KV head 0. Head 1's q is NaN, so its line is NaN.
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("op", 0, 1, 2, 1, 2, 1, 1, 1, 1, 1, 0.5f, false);
        final double[] max = OpenVinoSdpaFusionEdge.rowMax(s, new float[]{4.0f, Float.NaN}, new float[]{2.0f}, "t");
        assertEquals(4.0, max[0]);
        assertTrue(Double.isNaN(max[1]));
    }

    @Test
    public void aStatementTheInputsDoNotHoldFails() {
        final OpenVinoSdpaFusionEdge.Stated s =
                new OpenVinoSdpaFusionEdge.Stated("op", 0, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1.0f, false);
        assertThrows(AssertionError.class,
                () -> OpenVinoSdpaFusionEdge.rowMax(s, new float[]{1.0f}, new float[]{1.0f}, "t"));
    }
}
