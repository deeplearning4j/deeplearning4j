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

package org.nd4j.linalg.api.ops.impl.image;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * AffineGrid operation - generates a 2D or 3D sampling grid from affine transformation matrices.
 * Used with GridSample for spatial transformer networks.
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class AffineGrid extends DynamicCustomOp {
    private boolean alignCorners = false;

    public AffineGrid(@NonNull SameDiff sameDiff, @NonNull SDVariable theta, @NonNull SDVariable size,
                      boolean alignCorners) {
        super(sameDiff, new SDVariable[]{theta, size});
        this.alignCorners = alignCorners;
        addArgs();
    }

    public AffineGrid(@NonNull SameDiff sameDiff, @NonNull SDVariable theta, @NonNull SDVariable size) {
        this(sameDiff, theta, size, false);
    }

    public AffineGrid(@NonNull INDArray theta, @NonNull INDArray size, boolean alignCorners, INDArray output) {
        super(new INDArray[]{theta, size}, wrapOrNull(output));
        this.alignCorners = alignCorners;
        addArgs();
    }

    public AffineGrid(@NonNull INDArray theta, @NonNull INDArray size, boolean alignCorners) {
        this(theta, size, alignCorners, null);
    }

    @Override
    public String opName() {
        return "affine_grid";
    }

    protected void addArgs() {
        addIArgument(alignCorners ? 1 : 0);
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // The identity transform produces the normalized coordinate basis for the runtime size.
        // Appending its homogeneous coordinate gives the basis whose outer product with the
        // upstream gradient is the affine transform's adjoint, for both 2D and 3D grids.
        SDVariable theta = arg(0);
        SDVariable sizeVar = arg(1);
        SDVariable dimensions = sameDiff.sizeAt(theta, 1);
        SDVariable batch = sameDiff.sizeAt(theta, 0);
        SDVariable zero = sameDiff.constant(0L);
        SDVariable one = sameDiff.constant(1L);
        SDVariable rows = sameDiff.range(zero, dimensions, one, DataType.INT64).reshape(-1, 1);
        SDVariable columns = sameDiff.range(zero, dimensions.add(1), one, DataType.INT64).reshape(1, -1);
        SDVariable identity = rows.eq(columns).castTo(theta.dataType());
        SDVariable identityTheta = sameDiff.broadcastTo(sameDiff.expandDims(identity, 0), sameDiff.shape(theta));
        SDVariable grid = new AffineGrid(sameDiff, identityTheta, sizeVar, alignCorners).outputVariable()
                .reshape(sameDiff.stack(0, batch, sameDiff.constant(-1L), dimensions));
        SDVariable homogeneous = sameDiff.concat(2, grid, sameDiff.onesLike(grid.sum(true, 2)));
        SDVariable base = homogeneous.reshape(sameDiff.stack(0, batch, sameDiff.constant(-1L), one, dimensions.add(1)));
        SDVariable upstream = grad.get(0).reshape(sameDiff.stack(0, batch, sameDiff.constant(-1L), dimensions, one));
        SDVariable dTheta = upstream.mul(base).sum(1);
        return Arrays.asList(dTheta, sameDiff.zerosLike(sizeVar));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2,
                "Expected 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
