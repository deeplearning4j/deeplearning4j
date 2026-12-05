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

import lombok.Getter;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.List;

/**
 * Per-TAD key/value pair sort along the given dimensions, ordered by the {@code values} array.
 * <p>
 * Routes through the backend-portable {@code sortTadByValue} NativeOps free function: within each
 * tensor-along-dimension slice, {@code values} is sorted and {@code keys} is permuted identically.
 * Admits BOOL plus every numeric type for either array independently.
 * <p>
 * Inputs:
 *   0: keys — carried along, reordered to match sorted values
 *   1: values — drives the sort order
 * <p>
 * Outputs:
 *   0: keys, reordered to match sorted values
 *   1: values, sorted
 * <p>
 * Bool args:
 *   0: descending (default: false = ascending)
 * <p>
 * Int args:
 *   0..: dimensions to sort along (must not be empty)
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class LegacySortTadByValue extends DynamicCustomOp {

    @Getter private boolean descending = false;
    @Getter private long[] dimensions = new long[0];

    public LegacySortTadByValue(INDArray keys, INDArray values, boolean descending, long... dimensions) {
        super(new INDArray[]{keys, values}, null);
        requireDimensions(dimensions);
        this.descending = descending;
        this.dimensions = dimensions;
        addBArgument(descending);
        addIArgument(dimensions);
    }

    public LegacySortTadByValue(SameDiff sameDiff, SDVariable keys, SDVariable values, boolean descending,
                                long... dimensions) {
        super(null, sameDiff, new SDVariable[]{keys, values}, false);
        requireDimensions(dimensions);
        this.descending = descending;
        this.dimensions = dimensions;
        addBArgument(descending);
        addIArgument(dimensions);
    }

    private static void requireDimensions(long[] dimensions) {
        if (dimensions == null || dimensions.length == 0) {
            throw new IllegalArgumentException("legacy_sort_tad_by_value: dimensions must not be empty");
        }
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (bArguments.size() > 0) this.descending = bArguments.get(0);
        if (iArguments.size() > 0) {
            this.dimensions = new long[iArguments.size()];
            for (int i = 0; i < iArguments.size(); i++) this.dimensions[i] = iArguments.get(i);
        }
    }

    @Override
    public String opName() {
        return "legacy_sort_tad_by_value";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return new ArrayList<>(inputDataTypes);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
