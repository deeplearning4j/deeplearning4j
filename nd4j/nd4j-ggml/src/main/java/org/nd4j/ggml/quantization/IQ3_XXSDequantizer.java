/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ3_XXS: d[2], qs[64], packed scales/signs[32], with four-value codebook entries. */
public class IQ3_XXSDequantizer extends GgmlIqDequantizer {
    public IQ3_XXSDequantizer() { super(GGMLDataType.GGML_TYPE_IQ3_XXS); }
}
