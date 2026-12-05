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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import org.nd4j.linalg.api.buffer.DataType;

import java.util.List;

/**
 * Output data type of the quantized convolution contract (libnd4j helpers/convolutions_quantized.h): UINT8 or INT8
 * data convolved with INT8 weights accumulates in int32 and writes FLOAT32. Every other dtype pair is the product of
 * the data and the weights, so it has their joined type ({@link DataType#resultType(DataType)}): integer data
 * convolved with floating weights is floating. The native shape functions of conv2d, depthwise_conv2d, deconv2d
 * and sconv2d apply the same rule (helpers::matmulOutputType), so SameDiff's Java-side type inference agrees with
 * what the op allocates.
 */
public final class QuantizedConvolutionTypes {

    private QuantizedConvolutionTypes() {
    }

    /** Whether (data, weights) is the quantized pair: UINT8 or INT8 data, INT8 weights. */
    public static boolean isQuantizedPair(DataType data, DataType weights) {
        return (data == DataType.UINT8 || data == DataType.INT8) && weights == DataType.INT8;
    }

    /** FLOAT for the quantized pair, otherwise the joined type of the data and the weights. */
    public static DataType outputType(DataType data, DataType weights) {
        return isQuantizedPair(data, weights) ? DataType.FLOAT : data.resultType(weights);
    }

    /**
     * The output type of a forward convolution with the quantized contract (conv2d, depthwise_conv2d, sconv2d,
     * deconv2d), over its operand types in input order (native helpers::convolutionOutputType,
     * ops/declarable/helpers/convolution_output_type.h). FLOAT for the quantized pair, the contract's output: its bias
     * does not join, as the contract takes a FLOAT bias and rejects any other. Every other call has
     * {@link #unquantizedOutputType}.
     */
    public static DataType outputType(List<DataType> operandTypes) {
        if (isQuantizedPair(operandTypes.get(0), operandTypes.get(1)))
            return DataType.FLOAT;
        return unquantizedOutputType(operandTypes);
    }

    /**
     * The output type of a forward convolution outside the quantized contract (and of conv1d, conv3dnew and deconv3d,
     * which have none), over its operand types in input order. A floating product of the data and the weights is the
     * output type: a wider bias or wider sconv2d pointwise weights leave it unchanged, as the native body computes in
     * their type and rounds into the output once (convolution_compute_target.h). A non-floating product joins every
     * further operand, so a floating bias makes the output floating instead of being truncated into an integer one.
     */
    public static DataType unquantizedOutputType(List<DataType> operandTypes) {
        DataType output = operandTypes.get(0).resultType(operandTypes.get(1));
        if (output.isFPType())
            return output;
        for (int i = 2; i < operandTypes.size(); i++)
            output = output.resultType(operandTypes.get(i));
        return output;
    }
}
