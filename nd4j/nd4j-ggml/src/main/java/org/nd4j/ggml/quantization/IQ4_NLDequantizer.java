/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ4_NL: d[2], qs[16]; low and high nibbles encode separate 16-value halves. */
public class IQ4_NLDequantizer extends GgmlIqDequantizer {
    public IQ4_NLDequantizer() { super(GGMLDataType.GGML_TYPE_IQ4_NL); }
}
