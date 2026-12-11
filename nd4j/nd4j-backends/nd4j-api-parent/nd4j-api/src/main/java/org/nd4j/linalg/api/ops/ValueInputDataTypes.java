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

package org.nd4j.linalg.api.ops;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.List;

/**
 * The floating output type of an op whose value inputs are converted to that type before it runs, as the native
 * shape functions compute it (libnd4j ops/declarable/helpers/joined_floating_output_type.h and
 * value_input_stage.h: a join of the FLOATING inputs, the default floating type when none is floating). No floating
 * input is narrowed by either rule.
 */
public final class ValueInputDataTypes {

    private ValueInputDataTypes() {
    }

    /**
     * The type-promotion join of the floating types among {@code types}; the default floating type when none of them
     * is floating, matching native's value-input stage for an all-non-floating call.
     */
    public static DataType joinOfFloating(List<DataType> types) {
        DataType joined = null;
        for (DataType type : types) {
            if (type.isFPType())
                joined = joined == null ? type : joined.resultType(type);
        }
        return joined == null ? Nd4j.defaultFloatingPointType() : joined;
    }

    /**
     * {@code keyed} when it is floating: the output of an op keyed on one input keeps that input's type. Otherwise
     * {@link #joinOfFloating(List)} of {@code valueInputs}, so a floating operand beside a non-floating keyed input
     * (a DOUBLE gradient beside an integer activation input) decides the type instead of the default.
     */
    public static DataType keyedOrJoinOfFloating(DataType keyed, List<DataType> valueInputs) {
        return keyed.isFPType() ? keyed : joinOfFloating(valueInputs);
    }
}
