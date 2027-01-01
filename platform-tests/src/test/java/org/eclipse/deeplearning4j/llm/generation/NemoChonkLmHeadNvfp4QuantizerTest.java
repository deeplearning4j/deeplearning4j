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
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies streaming chunked dense BF16/FLOAT {@code lm_head} -> NVFP4 quantization for bundled MTP draft
 * heads and opt-in target {@code logits} heads (pulled from {@code nemochonk-fast-inference} Core 2310 / D5).
 */
@DisplayName("Chunked BF16/FP32 lm_head NVFP4 quantization (draft & opt-in target)")
public class NemoChonkLmHeadNvfp4QuantizerTest {

    @BeforeEach
    void seed() {
        Nd4j.getRandom().setSeed(2310L);
    }

    @AfterEach
    void clearProps() {
        System.clearProperty(MtpDraftLmHeadQuantizer.SYS_PROP);
        System.clearProperty(MtpDraftLmHeadQuantizer.TARGET_SYS_PROP);
    }

    @Test
    @DisplayName("Draft quantizer rewires dense BF16 mtp_logits to NVFP4 while target logits stays exact until opted in")
    void draftAndOptInTargetBf16LmHeadQuantization() {
        int vocab = 64;
        int hidden = 64;

        SameDiff sd = SameDiff.create();
        SDVariable targetH = sd.placeHolder("h_target", DataType.BFLOAT16, 1, 2, hidden);
        SDVariable draftH = sd.placeHolder("h_draft", DataType.BFLOAT16, 1, 2, hidden);
        INDArray lmHeadW = Nd4j.randn(DataType.FLOAT, vocab, hidden).mul(0.25f).castTo(DataType.BFLOAT16);
        SDVariable wVar = sd.var("output.weight", lmHeadW);

        MMulTranspose transposeB = MMulTranspose.builder().transposeB(true).build();
        new Mmul(sd, targetH, wVar, transposeB, Mmul.Arithmetic.LEGACY, DataType.FLOAT).outputVariable().rename("logits");
        // Exercise the permuted-weight Mmul path (SERIAL_FMA/FP32) on mtp_logits
        new Mmul(sd, draftH, wVar.permute(1, 0), MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY, DataType.FLOAT)
                .outputVariable().rename("mtp_logits");

        INDArray hIn = Nd4j.randn(DataType.FLOAT, 1, 2, hidden).castTo(DataType.BFLOAT16);
        INDArray refLogits = sd.outputSingle(Map.of("h_target", hIn), "logits");
        INDArray refMtp = sd.outputSingle(Map.of("h_draft", hIn), "mtp_logits");

        // 1. Default: target opt-in is OFF
        assertFalse(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHead(sd, "logits"));

        // 2. Quantize bundled MTP draft head only
        System.setProperty(MtpDraftLmHeadQuantizer.SYS_PROP, "force");
        assertTrue(MtpDraftLmHeadQuantizer.maybeOptimize(sd, "mtp_logits"));

        SameDiffOp mtpOp = sd.getOps().get(sd.getVariables().get("mtp_logits").getOutputOfOp());
        SameDiffOp targetOpBefore = sd.getOps().get(sd.getVariables().get("logits").getOutputOfOp());
        assertInstanceOf(ModelOptNvfp4Linear.class, mtpOp.getOp());
        assertInstanceOf(Mmul.class, targetOpBefore.getOp());

        INDArray nvMtp = sd.outputSingle(Map.of("h_draft", hIn), "mtp_logits");
        INDArray exactTarget = sd.outputSingle(Map.of("h_target", hIn), "logits");
        assertTrue(Transforms.abs(exactTarget.sub(refLogits)).maxNumber().doubleValue() < 1e-5,
                "Target logits must remain exact when only draft head is quantized");
        assertTrue(cosine(nvMtp, refMtp) > 0.98, "NVFP4 draft logits cosine=" + cosine(nvMtp, refMtp));

        // 3. Opt-in target lm_head NVFP4 quantization (Core 2310 / D5)
        System.setProperty(MtpDraftLmHeadQuantizer.TARGET_SYS_PROP, "force");
        assertTrue(MtpDraftLmHeadQuantizer.maybeOptimizeTargetLmHead(sd, "logits"));
        SameDiffOp targetOpAfter = sd.getOps().get(sd.getVariables().get("logits").getOutputOfOp());
        assertInstanceOf(ModelOptNvfp4Linear.class, targetOpAfter.getOp());

        INDArray nvTarget = sd.outputSingle(Map.of("h_target", hIn), "logits");
        assertTrue(cosine(nvTarget, refLogits) > 0.98, "NVFP4 target logits cosine=" + cosine(nvTarget, refLogits));
    }

    private static double cosine(INDArray a, INDArray b) {
        double dot = a.mul(b).sumNumber().doubleValue();
        double na = Math.sqrt(a.mul(a).sumNumber().doubleValue());
        double nb = Math.sqrt(b.mul(b).sumNumber().doubleValue());
        return dot / Math.max(1e-12, na * nb);
    }
}
