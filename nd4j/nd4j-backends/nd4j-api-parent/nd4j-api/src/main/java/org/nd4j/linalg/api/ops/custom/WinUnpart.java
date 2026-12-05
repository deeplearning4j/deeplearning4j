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
 * Swin window unpartition: reassembles square windows into NHWC images, the inverse of {@link WinPart}.
 * <p>
 * Input 0: [numWindows, w, w, C] (floating), with numWindows a multiple of (H/w)*(W/w).<br>
 * Integer arguments: 0 = window size w, 1 = image height H, 2 = image width W; H and W are positive multiples
 * of w.<br>
 * Output 0: [numWindows/((H/w)*(W/w)), H, W, C] in the input's type.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class WinUnpart extends DynamicCustomOp {

    @Getter private long windowSize;
    @Getter private long height;
    @Getter private long width;

    public WinUnpart(@NonNull SameDiff sameDiff, @NonNull SDVariable input, long windowSize, long height, long width) {
        super(null, sameDiff, new SDVariable[]{input}, false);
        configure(windowSize, height, width);
    }

    public WinUnpart(@NonNull INDArray input, long windowSize, long height, long width) {
        this(input, null, windowSize, height, width);
    }

    public WinUnpart(@NonNull INDArray input, INDArray output, long windowSize, long height, long width) {
        super(null, new INDArray[]{input}, output == null ? null : new INDArray[]{output});
        configure(windowSize, height, width);
    }

    private void configure(long windowSize, long height, long width) {
        Preconditions.checkArgument(windowSize > 0 && height > 0 && width > 0
                        && height % windowSize == 0 && width % windowSize == 0,
                "win_unpart needs positive H (%s) and W (%s) divisible by a positive window size (%s)",
                height, width, windowSize);
        this.windowSize = windowSize;
        this.height = height;
        this.width = width;
        addIArgument(windowSize, height, width);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() >= 3) {
            this.windowSize = iArguments.get(0);
            this.height = iArguments.get(1);
            this.width = iArguments.get(2);
        }
    }

    @Override
    public String opName() {
        return "win_unpart";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        return Collections.singletonList(GradientMatrixSupport.partition(sameDiff, gradients.get(0), getIArgument(0)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1,
                "Expected 1 input data type for win_unpart, got %s", inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
