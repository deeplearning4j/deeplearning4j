/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ4_XS: d[2], scales_h[2], scales_l[4], qs[128]; one six-bit scale per 32 values. */
public class IQ4_XSDequantizer extends GgmlIqDequantizer {
    public IQ4_XSDequantizer() { super(GGMLDataType.GGML_TYPE_IQ4_XS); }
}
