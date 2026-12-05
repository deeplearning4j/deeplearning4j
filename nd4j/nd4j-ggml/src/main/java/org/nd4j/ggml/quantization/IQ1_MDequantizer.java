/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.ggml.quantization;
import org.nd4j.ggml.format.GGMLDataType;

/** IQ1_M: qs[32], qh[16], scales[8]; FP16 scale bits occupy the scale words' high nibbles. */
public class IQ1_MDequantizer extends GgmlIqDequantizer {
    public IQ1_MDequantizer() { super(GGMLDataType.GGML_TYPE_IQ1_M); }
}
