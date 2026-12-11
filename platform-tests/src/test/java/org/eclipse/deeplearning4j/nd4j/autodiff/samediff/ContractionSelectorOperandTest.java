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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A contraction's magnitude run (ReferenceLaneHarness.cpp's evaluateContractionMagnitude, and the Java comparison that
 * mirrors it) re-runs the row over the absolute values of its operands. A selector -- an index that chooses which
 * elements take part -- is no term of a product: its absolute value would choose other elements, and its DOUBLE form
 * is no index. rowSelectorInputs reads selectors off the rows' own index declarations, and CONTRACT_ROW prints them.
 */
@Tag("fast")
public class ContractionSelectorOperandTest extends BaseNd4jTestWithBackends {

    private static final Pattern CONTRACT_ROW = Pattern.compile("(?m)^CONTRACT_ROW \"([^\"]+)\" ([^\r\n]*)$");

    @Override
    public char ordering() {
        return 'c';
    }

    @Test
    public void selectorOperandsAreReadOffTheRowsOwnDeclarations() {
        // The vendor-ordered contractions whose RowGraph reads a real input only at index positions: moe's
        // expertIndices through onehot, multi-LoRA's adapterIds through gather (and scatter_add in the backward),
        // and sparse_mul_mat's expert indices through gather.
        Map<String, String> expected = new TreeMap<>();
        expected.put("moe_expert_ffn", "3");
        expected.put("multi_lora_matmul", "4");
        expected.put("multi_lora_matmul_bp", "4");
        expected.put("sparse_mul_mat", "2");

        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        Matcher line = CONTRACT_ROW.matcher(report);
        Map<String, String> declared = new TreeMap<>();
        int rows = 0;
        while (line.find()) {
            rows++;
            String row = line.group(1);
            String fields = line.group(2);
            String selectors = KernelCatalogConstruction.contractField(row, fields, "selectorInputs");
            boolean contraction = "1".equals(KernelCatalogConstruction.contractField(row, fields,
                    "vendorOrderedContraction"));
            if (contraction && !"-".equals(selectors)) declared.put(row, selectors);
        }
        assertTrue(rows > 0, "the inventory holds no CONTRACT_ROW line:\n" + report);
        assertEquals(expected, declared, "vendor-ordered contractions with selector inputs");
    }

    @Test
    public void moeMagnitudeTakesNegativeIndicesUnchanged() {
        // x [T=2, H=3], W [E=2, H=3, D=2], r and idx [T=2, K=2]. Token 0 routes to expert -1 (none) and 1; token 1 to
        // expert 0 and 5 (out of range: none). onehot gives a negative or out-of-range index an all-zero row.
        INDArray x = Nd4j.createFromArray(new double[][]{{1, -2, 3}, {-1, 2, -3}});
        INDArray w = Nd4j.createFromArray(new double[]{1, -1, 2, 0, -3, 1, 2, 2, -1, 3, 0, -2}).reshape(2, 3, 2);
        INDArray r = Nd4j.createFromArray(new double[][]{{0.5, -0.25}, {2, 1}});
        INDArray idx = Nd4j.createFromArray(new int[][]{{-1, 1}, {0, 5}});

        // The magnitude run with the selector passed unchanged, against the exact sum of |terms|: every value is a
        // small dyadic, so the DOUBLE run is exact in any order.
        INDArray magnitude = moe(Transforms.abs(x, true), Transforms.abs(w, true), Transforms.abs(r, true), idx);
        double[][] oracle = new double[2][2];
        for (int t = 0; t < 2; t++) {
            for (int e = 0; e < 2; e++) {
                double gate = 0.0;
                for (int k = 0; k < 2; k++) {
                    if (idx.getInt(t, k) == e) gate += Math.abs(r.getDouble(t, k));
                }
                for (int h = 0; h < 3; h++) {
                    for (int d = 0; d < 2; d++) {
                        oracle[t][d] += gate * Math.abs(x.getDouble(t, h)) * Math.abs(w.getDouble(e, h, d));
                    }
                }
            }
        }
        assertEquals(Nd4j.createFromArray(oracle), magnitude, "moe_expert_ffn magnitude over |x|, |W|, |r|, idx");

        // The form the old rule built took the selector's absolute value too: token 0's expert -1 becomes expert 1,
        // whose gate grows from |r[0,1]| = 0.25 to 0.75, so the run sums terms the call never routes.
        INDArray absoluteSelector = moe(Transforms.abs(x, true), Transforms.abs(w, true), Transforms.abs(r, true),
                Transforms.abs(idx, true));
        assertNotEquals(Nd4j.createFromArray(oracle), absoluteSelector,
                "moe_expert_ffn over |idx| routes token 0's expert -1 to expert 1");
    }

    @Test
    public void multiLoraZeroFillsOutOfRangeIdsAndMagnitudeTakesThemUnchanged() {
        // x [B=4, in=3], W [3, 2], A [N=2, 3, r=2], B [N=2, 2, 2], ids [-1, 0, 3, 1]: rows 0 and 2 name no adapter.
        // multi_lora_matmul gathers A and B by id through helpers::gather with checkIndices off, which zero-fills an
        // out-of-range id's slice (ADR-0128), so valid = gather(ones, ids) is 0 there and select keeps base = x @ W.
        INDArray x = Nd4j.createFromArray(new double[][]{{1, -2, 3}, {-1, 2, 1}, {2, 0, -1}, {0, 1, -2}});
        INDArray w = Nd4j.createFromArray(new double[][]{{1, -1}, {2, 0}, {-1, 3}});
        INDArray a = Nd4j.createFromArray(new double[]{1, 0, -1, 2, 0, 1, 2, -1, 0, 1, 1, 0}).reshape(2, 3, 2);
        INDArray b = Nd4j.createFromArray(new double[]{1, -2, 0, 1, -1, 1, 2, 0}).reshape(2, 2, 2);
        INDArray ids = Nd4j.createFromArray(new long[]{-1, 0, 3, 1});
        final long adapters = a.size(0);

        // The op itself on the signed values: base on an out-of-range row, base + (x A_id) B_id on a valid one (alpha
        // 1). Small integers, so every product and sum is exact in DOUBLE.
        INDArray output = multiLora(x, w, a, b, ids);
        INDArray magnitude = multiLora(Transforms.abs(x, true), Transforms.abs(w, true), Transforms.abs(a, true),
                Transforms.abs(b, true), ids);
        double[][] expected = new double[4][2];
        double[][] oracle = new double[4][2];
        for (int row = 0; row < 4; row++) {
            final long id = ids.getLong(row);
            final boolean valid = id >= 0 && id < adapters;
            for (int o = 0; o < 2; o++) {
                double base = 0.0;
                double baseMagnitude = 0.0;
                for (int i = 0; i < 3; i++) {
                    base += x.getDouble(row, i) * w.getDouble(i, o);
                    baseMagnitude += Math.abs(x.getDouble(row, i)) * Math.abs(w.getDouble(i, o));
                }
                double lora = 0.0;
                double loraMagnitude = 0.0;
                if (valid) {
                    for (int k = 0; k < 2; k++) {
                        double inter = 0.0;
                        double interMagnitude = 0.0;
                        for (int i = 0; i < 3; i++) {
                            inter += x.getDouble(row, i) * a.getDouble(id, i, k);
                            interMagnitude += Math.abs(x.getDouble(row, i)) * Math.abs(a.getDouble(id, i, k));
                        }
                        lora += inter * b.getDouble(id, k, o);
                        loraMagnitude += interMagnitude * Math.abs(b.getDouble(id, k, o));
                    }
                }
                expected[row][o] = base + lora;
                oracle[row][o] = baseMagnitude + loraMagnitude;
            }
        }
        assertEquals(Nd4j.createFromArray(expected), output, "multi_lora_matmul with out-of-range ids -1 and 3");
        assertEquals(Nd4j.createFromArray(oracle), magnitude,
                "multi_lora_matmul magnitude over |x|, |W|, |A|, |B|, ids unchanged");

        // The form the old rule built took the ids' absolute value too: row 0's id -1 becomes adapter 1, a valid id,
        // so the run adds |x_0| |A_1| |B_1| = [11, 5] to a row the call keeps at base.
        INDArray absoluteSelector = multiLora(Transforms.abs(x, true), Transforms.abs(w, true),
                Transforms.abs(a, true), Transforms.abs(b, true), Transforms.abs(ids, true));
        assertNotEquals(Nd4j.createFromArray(oracle), absoluteSelector,
                "multi_lora_matmul over |ids| takes row 0's id -1 as adapter 1");
    }

    private static INDArray moe(INDArray x, INDArray w, INDArray r, INDArray idx) {
        return Nd4j.exec(DynamicCustomOp.builder("moe_expert_ffn").addInputs(x, w, r, idx).build())[0];
    }

    private static INDArray multiLora(INDArray x, INDArray w, INDArray a, INDArray b, INDArray ids) {
        return Nd4j.exec(DynamicCustomOp.builder("multi_lora_matmul").addInputs(x, w, a, b, ids).build())[0];
    }
}
