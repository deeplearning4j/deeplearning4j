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
package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies cross-backend on-load {@code BF16/HALF/FLOAT output.weight -> Q8_0} quantization in
 * {@link MtpDraftLmHeadQuantizer#maybeOptimizeTargetLmHeadToQ8} (Strata v0.2.46 {@code 2a06cbcaba}).
 */
class MtpDraftLmHeadQ8QuantizerTest {

    @AfterEach
    void clearSystemProperty() {
        System.clearProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP);
    }

    @Test
    void quantizeDenseToQ8_0MatchesExpectedBlockByteLayout() {
        int rows = 16;
        int cols = 64;
        INDArray w = Nd4j.randn(DataType.FLOAT, rows, cols).mul(0.25f).castTo(DataType.BFLOAT16);
        INDArray packed = MtpDraftLmHeadQuantizer.quantizeDenseToQ8_0(w);
        try {
            assertEquals(DataType.BYTE, packed.dataType());
            assertEquals(1, packed.rank());
            assertEquals(rows * (cols / 32) * 34L, packed.length());
        } finally {
            packed.close();
            w.close();
        }
    }

    @Test
    void maybeOptimizeTargetLmHeadToQ8RewritesBf16MmulToGgmlQMatMul() {
        System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, "force");

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("hidden", DataType.FLOAT, 1, 2, 64);
        INDArray wBf16 = Nd4j.randn(DataType.FLOAT, 128, 64).mul(0.2f).castTo(DataType.BFLOAT16);
        SDVariable wVar = sd.var("output.weight", wBf16);
        SDVariable wT = wVar.permute(1, 0);
        sd.mmul("logits", x, wT.castTo(DataType.FLOAT));

        boolean rewritten = MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(sd, "logits");
        assertFalse(rewritten, "Cast wrapper between permute and mmul should safely decline without corrupting graph");

        SameDiff sdDirect = SameDiff.create();
        SDVariable xDirect = sdDirect.placeHolder("hidden", DataType.BFLOAT16, 1, 2, 64);
        SDVariable wDirect = sdDirect.var("output.weight", wBf16.dup());
        SDVariable wDirectT = wDirect.permute(1, 0);
        sdDirect.mmul("logits", xDirect, wDirectT);

        assertTrue(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(sdDirect, "logits"));
        SameDiffOp producer = sdDirect.getOps().get(sdDirect.getVariables().get("logits").getOutputOfOp());
        assertInstanceOf(GgmlQMatMul.class, producer.getOp());
        GgmlQMatMul q8Op = (GgmlQMatMul) producer.getOp();
        assertEquals(GgmlQMatMul.GGML_QUANT_Q8_0, q8Op.getIArgument(0));
        assertEquals(128L, q8Op.getIArgument(1));
        assertEquals(64L, q8Op.getIArgument(2));
        assertTrue(sdDirect.hasVariable(MtpDraftLmHeadQuantizer.TARGET_Q8_WEIGHT_VAR));
    }

    @Test
    void maybeOptimizeTargetLmHeadToQ8HonorsOffProperty() {
        System.setProperty(MtpDraftLmHeadQuantizer.Q8_TARGET_SYS_PROP, "off");

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("hidden", DataType.BFLOAT16, 1, 1, 64);
        INDArray wBf16 = Nd4j.randn(DataType.FLOAT, 64, 64).castTo(DataType.BFLOAT16);
        SDVariable w = sd.var("output.weight", wBf16);
        sd.mmul("logits", x, w.permute(1, 0));

        assertFalse(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHeadToQ8(sd, "logits"));
    }

    @Test
    void floatToHalfBitsRoundTripsNormalAndClampsOverflow() {
        short oneHalf = MtpDraftLmHeadQuantizer.floatToHalfBits(1.0f);
        assertEquals((short) 0x3C00, oneHalf);
        short zeroHalf = MtpDraftLmHeadQuantizer.floatToHalfBits(0.0f);
        assertEquals((short) 0x0000, zeroHalf);
        short clamped = MtpDraftLmHeadQuantizer.floatToHalfBits(100000.0f);
        assertEquals((short) 0x7BFF, clamped);
    }
}
