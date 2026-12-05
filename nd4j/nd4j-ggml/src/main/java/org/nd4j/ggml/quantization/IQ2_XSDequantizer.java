/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ2_XS: d[2], qs[64], scales[8]; nine-bit grid indices and seven-bit parity signs. */
public class IQ2_XSDequantizer extends GgmlIqDequantizer {
    public IQ2_XSDequantizer() { super(GGMLDataType.GGML_TYPE_IQ2_XS); }
}
