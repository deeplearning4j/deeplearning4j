/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ1_S: d[2], qs[32], qh[16]; grid index, scale and delta are packed in qh. */
public class IQ1_SDequantizer extends GgmlIqDequantizer {
    public IQ1_SDequantizer() { super(GGMLDataType.GGML_TYPE_IQ1_S); }
}
