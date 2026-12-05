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

import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

/**
 * Swin window partition: splits an NHWC image into non-overlapping square windows.
 * <p>
 * Input 0: [N, H, W, C] (floating), with H and W divisible by the window size.<br>
 * Integer argument 0: window size w.<br>
 * Output 0: [N*(H/w)*(W/w), w, w, C] in the input's type. Window (n, i, j) holds rows i*w..i*w+w-1 and
 * columns j*w..j*w+w-1 of image n, and windows are ordered by n, then i, then j.
 * <p>
 * {@link WinUnpart} is the inverse.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class WinPart extends DynamicCustomOp {

    @Getter private long windowSize;

    public WinPart(@NonNull SameDiff sameDiff, @NonNull SDVariable input, long windowSize) {
        super(null, sameDiff, new SDVariable[]{input}, false);
        configure(windowSize);
    }

    public WinPart(@NonNull INDArray input, long windowSize) {
        this(input, null, windowSize);
    }

    public WinPart(@NonNull INDArray input, INDArray output, long windowSize) {
        super(null, new INDArray[]{input}, output == null ? null : new INDArray[]{output});
        configure(windowSize);
    }

    private void configure(long windowSize) {
        Preconditions.checkArgument(windowSize > 0, "win_part window size must be positive, got %s", windowSize);
        this.windowSize = windowSize;
        addIArgument(windowSize);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (!iArguments.isEmpty()) this.windowSize = iArguments.get(0);
    }

    @Override
    public String opName() {
        return "win_part";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        return Collections.singletonList(GradientMatrixSupport.unpartition(sameDiff, gradients.get(0), arg(),
                getIArgument(0)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1,
                "Expected 1 input data type for win_part, got %s", inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
