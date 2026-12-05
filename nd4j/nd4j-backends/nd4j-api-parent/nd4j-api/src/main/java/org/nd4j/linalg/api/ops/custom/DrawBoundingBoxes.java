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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class DrawBoundingBoxes extends DynamicCustomOp {
    public DrawBoundingBoxes() {}

    public DrawBoundingBoxes(INDArray images, INDArray boxes, INDArray colors) {
        inputArguments.add(images);
        inputArguments.add(boxes);
        inputArguments.add(colors);
    }

    public DrawBoundingBoxes(INDArray images, INDArray boxes, INDArray colors,
                             INDArray output) {
        this(images, boxes, colors);
        outputArguments.add(output);
    }

    public DrawBoundingBoxes(SameDiff sameDiff, SDVariable images, SDVariable boxes, SDVariable colors) {
        super("", sameDiff, new SDVariable[]{images, boxes, colors});
    }

    @Override
    public String opName() {
        return "draw_bounding_boxes";
    }

    @Override
    public String[] tensorflowNames() {
        return new String[]{"DrawBoundingBoxes", "DrawBoundingBoxesV2"};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * helpers/cpu/image_draw_bounding_boxes.cpp copies the images, then paints each box's frame, box
     * b in color row b % numColors, later boxes over earlier ones. Channel c of a painted pixel is
     * colors[row, c] when the colors have a column c, else the constant 1. So:
     * <ul>
     *   <li>images receive g wherever no box painted the pixel, and zero where one did;</li>
     *   <li>colors[row, c] receives g summed over the pixels that row painted last, for every channel
     *       c the colors supply;</li>
     *   <li>boxes receive zero: the pixels a box covers are piecewise constant in its coordinates.</li>
     * </ul>
     * The last painter of each pixel is read back by drawing the same boxes over zeros with each
     * color row coded as its row index + 1 (0 = unpainted).
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable images = arg(0);
        SDVariable boxes = arg(1);
        SDVariable colors = arg(2);
        SDVariable g = gradients.get(0);
        SDVariable numColors = sameDiff.sizeAt(colors, 0).castTo(DataType.LONG);
        SDVariable colorColumns = sameDiff.sizeAt(colors, 1).castTo(DataType.LONG);
        SDVariable channels = sameDiff.sizeAt(images, 3).castTo(DataType.LONG);
        SDVariable one = sameDiff.constant(Nd4j.scalar(1L));
        SDVariable rows = sameDiff.reshape(numColors.add(1), 1);

        SDVariable codes = sameDiff.reshape(sameDiff.range(one, numColors.add(1), one, colors.dataType()), -1, 1)
                .mul(sameDiff.onesLike(colors, colors.dataType()));
        SDVariable painted = new DrawBoundingBoxes(sameDiff, sameDiff.zerosLike(images), boxes, codes).outputVariable();
        SDVariable painter = sameDiff.max(painted, 3);

        SDVariable unpainted = painter.eq(0.0).castTo(g.dataType());
        SDVariable dImages = g.mul(sameDiff.expandDims(unpainted, 3));

        SDVariable perRow = sameDiff.scatterAdd(
                sameDiff.fill(sameDiff.concat(0, rows, sameDiff.reshape(channels, 1)), g.dataType(), 0.0),
                sameDiff.reshape(painter.castTo(DataType.LONG), -1),
                sameDiff.reshape(g, sameDiff.concat(0, sameDiff.constant(Nd4j.createFromArray(-1L)),
                        sameDiff.reshape(channels, 1))));
        // Row 0 collected the unpainted pixels; channels the colors do not supply are dropped and
        // columns past the image's channels get zero.
        SDVariable widened = sameDiff.concat(1, perRow,
                sameDiff.fill(sameDiff.concat(0, rows, sameDiff.reshape(colorColumns, 1)), g.dataType(), 0.0));
        SDVariable dColors = sameDiff.slice(widened, sameDiff.constant(Nd4j.createFromArray(1L, 0L)),
                sameDiff.concat(0, sameDiff.reshape(numColors, 1), sameDiff.reshape(colorColumns, 1)))
                .castTo(colors.dataType());
        return Arrays.asList(dImages, sameDiff.zerosLike(boxes), dColors);
    }
}