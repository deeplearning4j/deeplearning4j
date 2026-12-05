/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ3_S: d[2], qs[64], qh[8], signs[32], scales[4], exactly 110 bytes per 256 values. */
public class IQ3_SDequantizer extends GgmlIqDequantizer {
    public IQ3_SDequantizer() { super(GGMLDataType.GGML_TYPE_IQ3_S); }
}
