/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ2_S: d[2], qs[64], qh[8], scales[8]; qs contains 32 grid indices and 32 sign bytes. */
public class IQ2_SDequantizer extends GgmlIqDequantizer {
    public IQ2_SDequantizer() { super(GGMLDataType.GGML_TYPE_IQ2_S); }
}
