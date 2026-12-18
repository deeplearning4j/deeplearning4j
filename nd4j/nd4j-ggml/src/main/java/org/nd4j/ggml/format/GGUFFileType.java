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

package org.nd4j.ggml.format;

/**
 * Canonical GGUF {@code general.file_type} ({@code llama_ftype}) enumeration matching llama.cpp.
 *
 * <p>Identifies the overall quantization/storage format declared in a GGUF file header so users
 * and importers know immediately what kind of GGUF checkpoint is being loaded.</p>
 */
public enum GGUFFileType {
    ALL_F32(0, "F32", "All 32-bit float", false),
    MOSTLY_F16(1, "F16", "Mostly 16-bit float", false),
    MOSTLY_Q4_0(2, "Q4_0", "Mostly 4-bit legacy (Q4_0)", true),
    MOSTLY_Q4_1(3, "Q4_1", "Mostly 4-bit legacy with min (Q4_1)", true),
    MOSTLY_Q8_0(7, "Q8_0", "Mostly 8-bit (Q8_0)", true),
    MOSTLY_Q5_0(8, "Q5_0", "Mostly 5-bit legacy (Q5_0)", true),
    MOSTLY_Q5_1(9, "Q5_1", "Mostly 5-bit legacy with min (Q5_1)", true),
    MOSTLY_Q2_K(10, "Q2_K", "Mostly 2-bit K-quant (Q2_K)", true),
    MOSTLY_Q3_K_S(11, "Q3_K_S", "Mostly 3-bit K-quant small (Q3_K_S)", true),
    MOSTLY_Q3_K_M(12, "Q3_K_M", "Mostly 3-bit K-quant medium (Q3_K_M)", true),
    MOSTLY_Q3_K_L(13, "Q3_K_L", "Mostly 3-bit K-quant large (Q3_K_L)", true),
    MOSTLY_Q4_K_S(14, "Q4_K_S", "Mostly 4-bit K-quant small (Q4_K_S)", true),
    MOSTLY_Q4_K_M(15, "Q4_K_M", "Mostly 4-bit K-quant medium (Q4_K_M)", true),
    MOSTLY_Q5_K_S(16, "Q5_K_S", "Mostly 5-bit K-quant small (Q5_K_S)", true),
    MOSTLY_Q5_K_M(17, "Q5_K_M", "Mostly 5-bit K-quant medium (Q5_K_M)", true),
    MOSTLY_Q6_K(18, "Q6_K", "Mostly 6-bit K-quant (Q6_K)", true),
    MOSTLY_IQ2_XXS(19, "IQ2_XXS", "Mostly 2-bit importance quant XXS (IQ2_XXS)", true),
    MOSTLY_IQ2_XS(20, "IQ2_XS", "Mostly 2-bit importance quant XS (IQ2_XS)", true),
    MOSTLY_Q2_K_S(21, "Q2_K_S", "Mostly 2-bit K-quant small (Q2_K_S)", true),
    MOSTLY_IQ3_XS(22, "IQ3_XS", "Mostly 3-bit importance quant XS (IQ3_XS)", true),
    MOSTLY_IQ3_XXS(23, "IQ3_XXS", "Mostly 3-bit importance quant XXS (IQ3_XXS)", true),
    MOSTLY_IQ1_S(24, "IQ1_S", "Mostly 1-bit importance quant small (IQ1_S)", true),
    MOSTLY_IQ4_NL(25, "IQ4_NL", "Mostly 4-bit non-linear importance quant (IQ4_NL)", true),
    MOSTLY_IQ3_S(26, "IQ3_S", "Mostly 3-bit importance quant small (IQ3_S)", true),
    MOSTLY_IQ3_M(27, "IQ3_M", "Mostly 3-bit importance quant medium (IQ3_M)", true),
    MOSTLY_IQ2_S(28, "IQ2_S", "Mostly 2-bit importance quant small (IQ2_S)", true),
    MOSTLY_IQ2_M(29, "IQ2_M", "Mostly 2-bit importance quant medium (IQ2_M)", true),
    MOSTLY_IQ4_XS(30, "IQ4_XS", "Mostly 4-bit importance quant XS (IQ4_XS)", true),
    MOSTLY_IQ1_M(31, "IQ1_M", "Mostly 1-bit importance quant medium (IQ1_M)", true),
    MOSTLY_BF16(32, "BF16", "Mostly 16-bit bfloat (BF16)", false),
    MOSTLY_TQ1_0(36, "TQ1_0", "Mostly 1.58-bit ternary quant (TQ1_0)", true),
    MOSTLY_TQ2_0(37, "TQ2_0", "Mostly 2-bit ternary quant (TQ2_0)", true),
    MOSTLY_MXFP4_MOE(38, "MXFP4_MOE", "Mostly MXFP4 MoE expert quant (MXFP4_MOE)", true),
    MOSTLY_Q1_0(39, "Q1_0", "Mostly 1-bit quant (Q1_0)", true);

    private final int code;
    private final String shortName;
    private final String description;
    private final boolean quantized;

    GGUFFileType(int code, String shortName, String description, boolean quantized) {
        this.code = code;
        this.shortName = shortName;
        this.description = description;
        this.quantized = quantized;
    }

    public int getCode() {
        return code;
    }

    public String getShortName() {
        return shortName;
    }

    public String getDescription() {
        return description;
    }

    public boolean isQuantized() {
        return quantized;
    }

    /**
     * Resolve a GGUF {@code general.file_type} integer code, or {@code null} if unknown.
     */
    public static GGUFFileType fromCode(int code) {
        for (GGUFFileType ft : values()) {
            if (ft.code == code) {
                return ft;
            }
        }
        return null;
    }

    /**
     * Human-readable short name for a {@code general.file_type} code (e.g. {@code "Q4_K_M"} or {@code "TYPE_99"}).
     */
    public static String shortNameForCode(int code) {
        GGUFFileType ft = fromCode(code);
        return ft != null ? ft.shortName : ("TYPE_" + code);
    }
}
