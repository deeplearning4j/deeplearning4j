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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;

/**
 * The Java image of native {@code joinedFloatingOutputType} (ops/declarable/helpers/joined_floating_output_type.h):
 * the one floating type of an op that computes a floating result from several operands, each of which may arrive in
 * its own type (the adapter products lora/lokr/loha/dora_matmul and their gradients, xw_plus_b_bp's gradients, and
 * the convolution, upsampling and recurrent gradients of org.nd4j.linalg.api.ops.impl.layers).
 * <ul>
 *   <li>The type-promotion join (ADR-0166, {@link DataType#resultType(DataType)}) of every floating operand type, so
 *   no floating operand is narrowed, when the op's floating-only output admits it.</li>
 *   <li>Otherwise native's fallback, the central output rule for operand 0 (DataTypeAdmission.h pickOutputDataType):
 *   an FP8 operand 0 (the join of FP8 operands is FP8, which a floating-only output does not admit) gives HALF, the
 *   first type that output admits; any other operand 0 (no operand is floating) gives the default floating type
 *   (DataTypeUtils::pickFloatingType).</li>
 * </ul>
 * Callers pass the op's VALUE operands only, in order: an op with an index or shape operand leaves it out, as its
 * native shape function does. A forward's native body computes in this type, every value operand converted to it
 * (ADR-0131). A gradient op takes it only for the gradients that widen ({@link #gradientOf}): every other gradient
 * keeps the type its own rule gives. Either way SameDiff allocates what native computes.
 */
public final class JoinedFloatingOutputType {

    private JoinedFloatingOutputType() {
    }

    public static DataType of(List<DataType> operandTypes) {
        DataType joined = null;
        for (DataType type : operandTypes) {
            if (type.isFPType())
                joined = joined == null ? type : joined.resultType(type);
        }
        if (joined != null && !isFp8(joined))
            return joined;
        return isFp8(operandTypes.get(0)) ? DataType.HALF : Nd4j.defaultFloatingPointType();
    }

    /**
     * Widen only: the type of a gradient whose own rule gives {@code ownType} (native widenedGradientType,
     * ops/declarable/helpers/widened_gradient_operands.h). That type itself when it is floating, FP8 included (the
     * op's FP8 legalization computes it), so a call accepted before keeps every gradient's type (dL/dW of a HALF
     * weight stays HALF under FLOAT data); otherwise (an integer or boolean type, which the floating-only gradient
     * output rejects) {@link #of} over the op's value operands.
     */
    public static DataType gradientOf(DataType ownType, List<DataType> valueTypes) {
        return ownType.isFPType() ? ownType : of(valueTypes);
    }

    /**
     * The gradient types of an op whose gradient i is operand i's, for the first {@code count} operands (the adapter
     * products' and xw_plus_b_bp's gradients): {@link #gradientOf} of each operand's type, in order.
     */
    public static List<DataType> gradientsOf(List<DataType> valueTypes, int count) {
        List<DataType> gradients = new ArrayList<>(count);
        for (int i = 0; i < count; i++)
            gradients.add(gradientOf(valueTypes.get(i), valueTypes));
        return gradients;
    }

    /**
     * Widen only, for a gradient of x whose own rule is x's type and whose values come from the upstream gradient
     * (slice_bp, strided_slice_bp, cumsum_bp, cumprod_bp, cumprod_bp_scan; native operandGradientType,
     * ops/declarable/helpers/operand_gradient_type.h). A floating x keeps its type (the gradient of a variable has the
     * variable's type), as does a string x or upstream; otherwise the type-promotion join of x and the upstream,
     * which is x itself whenever x already holds the upstream's values.
     */
    public static DataType operandGradientOf(DataType ownType, DataType upstreamType) {
        boolean keepsOwn = ownType.isFPType() || isString(ownType) || isString(upstreamType);
        return keepsOwn ? ownType : ownType.resultType(upstreamType);
    }

    private static boolean isString(DataType type) {
        return type == DataType.UTF8 || type == DataType.UTF16 || type == DataType.UTF32;
    }

    private static boolean isFp8(DataType type) {
        return type == DataType.FLOAT8 || type == DataType.FLOAT8_E5M2;
    }
}
