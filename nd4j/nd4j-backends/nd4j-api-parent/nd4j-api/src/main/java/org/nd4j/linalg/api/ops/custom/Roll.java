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
package org.nd4j.linalg.api.ops.custom;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class Roll extends DynamicCustomOp {

    public Roll() {}

    public Roll(@NonNull INDArray input, @NonNull INDArray shifts, @NonNull INDArray axes) {
        Preconditions.checkArgument(axes.rank() == shifts.rank(), "Roll: shifts and axes should be the same rank");
        Preconditions.checkArgument(axes.length() == shifts.length(), "Roll: shifts and axes should be the same length");
        addInputArgument(input, shifts, axes);
    }

    public Roll(@NonNull INDArray input, int shift) {
        addInputArgument(input);
        addIArgument(shift);
    }

    public Roll(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable shift) {
        super("", sameDiff, new SDVariable[]{input,shift});
    }

    public Roll(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable shift, @NonNull SDVariable axes) {
        super("", sameDiff, new SDVariable[]{input,shift,axes});
    }

    public Roll(@NonNull SameDiff sameDiff, @NonNull SDVariable input, int shift) {
        super("", sameDiff, new SDVariable[]{input});
        addIArgument(shift);
    }

    /**
     * Bare single-input constructor with no I-args pre-wired,
     * for callers that need to wire a multi-axis {@code shift, axis, axis, ...} I-arg list
     * (one shift applied to every listed axis, parity_ops/roll.cpp) themselves via {@link #addIArgument(long...)} rather than the single-shift
     * convenience constructor above.
     */
    public Roll(@NonNull SameDiff sameDiff, @NonNull SDVariable input) {
        super("", sameDiff, new SDVariable[]{input});
    }

    @Override
    public String opName() {
        return "roll";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        List<SDVariable> result = new ArrayList<>();
        SDVariable dx = sameDiff.zerosLike(arg(0));
        if (arg(0).dataType().isFPType()) {
            SDVariable eps = gradients.get(0);
            SDVariable shifts;
            SDVariable axes;
            boolean linear = args().length == 2 || (args().length == 1 && numIArguments() == 1);
            if (args().length > 1) {
                shifts = arg(1).castTo(DataType.INT64);
                axes = args().length == 3 ? arg(2).castTo(DataType.INT64) : sameDiff.zerosLike(shifts);
            } else if (linear) {
                shifts = sameDiff.constant(getIArgument(0));
                axes = sameDiff.constant(0L);
            } else {
                long[] fixedAxes = new long[numIArguments() - 1];
                long[] fixedShifts = new long[fixedAxes.length];
                for (int i = 0; i < fixedAxes.length; i++) {
                    fixedAxes[i] = getIArgument(i + 1);
                    fixedShifts[i] = getIArgument(0);
                }
                axes = sameDiff.constant(Nd4j.createFromArray(fixedAxes));
                shifts = sameDiff.constant(Nd4j.createFromArray(fixedShifts));
            }
            SDVariable values = linear ? eps.reshape(-1) : eps;
            SDVariable rank = sameDiff.rank(values).castTo(DataType.INT64);
            SDVariable normalizedAxes = sameDiff.math().floorMod(axes, rank);
            SDVariable dimensions = sameDiff.gather(sameDiff.shape(values), normalizedAxes, 0);
            SDVariable safeDimensions = sameDiff.math().max(dimensions, sameDiff.onesLike(dimensions));
            SDVariable inverseShift = sameDiff.math().floorMod(shifts, safeDimensions).neg();
            dx = new Roll(sameDiff, values, inverseShift, normalizedAxes).outputVariable();
            if (linear) dx = sameDiff.reshape(dx, sameDiff.shape(arg(0)));
        }
        result.add(dx);
        for (int i = 1; i < args().length; i++) result.add(sameDiff.zerosLike(arg(i)));
        return result;
    }

    @Override
    public String tensorflowName() {
        return "Roll";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
