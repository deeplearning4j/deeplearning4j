/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ2_XXS: d[2], qs[64]; four grid indices and packed parity signs/scale per 32 values. */
public class IQ2_XXSDequantizer extends GgmlIqDequantizer {
    public IQ2_XXSDequantizer() { super(GGMLDataType.GGML_TYPE_IQ2_XXS); }
}
