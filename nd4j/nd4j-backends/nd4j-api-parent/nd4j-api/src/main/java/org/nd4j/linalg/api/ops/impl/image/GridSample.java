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
import org.nd4j.autodiff.samediff.SDIndex;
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

/**
 * GridSample operation - samples input tensor using grid coordinates.
 * Implements bilinear/nearest/bicubic interpolation with various padding modes.
 *
 * @author Adam Gibson
 */
@NoArgsConstructor
public class GridSample extends DynamicCustomOp {
    public enum Mode { BILINEAR, NEAREST, BICUBIC }
    public enum PaddingMode { ZEROS, BORDER, REFLECTION }

    private Mode mode = Mode.BILINEAR;
    private PaddingMode paddingMode = PaddingMode.ZEROS;
    private boolean alignCorners = false;

    public GridSample(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable grid,
                      @NonNull Mode mode, @NonNull PaddingMode paddingMode, boolean alignCorners) {
        super(sameDiff, new SDVariable[]{input, grid});
        this.mode = mode;
        this.paddingMode = paddingMode;
        this.alignCorners = alignCorners;
        addArgs();
    }

    public GridSample(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable grid) {
        this(sameDiff, input, grid, Mode.BILINEAR, PaddingMode.ZEROS, false);
    }

    public GridSample(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable grid,
                      @NonNull String mode, @NonNull String paddingMode, boolean alignCorners) {
        this(sameDiff, input, grid, parseMode(mode), parsePaddingMode(paddingMode), alignCorners);
    }

    private static Mode parseMode(String mode) {
        switch (mode.toLowerCase()) {
            case "bilinear": return Mode.BILINEAR;
            case "nearest": return Mode.NEAREST;
            case "bicubic": return Mode.BICUBIC;
            default: throw new IllegalArgumentException("Unknown mode: " + mode + ". Expected: bilinear, nearest, or bicubic");
        }
    }

    private static PaddingMode parsePaddingMode(String paddingMode) {
        switch (paddingMode.toLowerCase()) {
            case "zeros": return PaddingMode.ZEROS;
            case "border": return PaddingMode.BORDER;
            case "reflection": return PaddingMode.REFLECTION;
            default: throw new IllegalArgumentException("Unknown padding mode: " + paddingMode + ". Expected: zeros, border, or reflection");
        }
    }

    public GridSample(@NonNull INDArray input, @NonNull INDArray grid,
                      @NonNull Mode mode, @NonNull PaddingMode paddingMode, boolean alignCorners, INDArray output) {
        super(new INDArray[]{input, grid}, wrapOrNull(output));
        this.mode = mode;
        this.paddingMode = paddingMode;
        this.alignCorners = alignCorners;
        addArgs();
    }

    public GridSample(@NonNull INDArray input, @NonNull INDArray grid,
                      @NonNull Mode mode, @NonNull PaddingMode paddingMode, boolean alignCorners) {
        this(input, grid, mode, paddingMode, alignCorners, null);
    }

    @Override
    public String opName() {
        return "grid_sample";
    }

    protected void addArgs() {
        addIArgument(mode.ordinal());
        addIArgument(paddingMode.ordinal());
        addIArgument(alignCorners ? 1 : 0);
    }

    private static final double GRIDSAMPLE_BICUBIC_A = -0.5; // SpatialSamplingPrimitives.h sdKeysCubicWeight's `a`

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // grid_sample (libnd4j/include/ops/declarable/helpers/cpu/affine_grid.cpp gridSample2D_, using
        // SpatialSamplingPrimitives.h) samples input [N,C,inH,inW] at grid [N,Ho,Wo,2] (grid[...,0]=x,
        // grid[...,1]=y). Every mode shares the same unnormalize step (sdGridSampleUnnormalize) and the
        // same per-axis padding-mode index resolution (sdResolvePaddedIndex, see resolveAxis below);
        // only the tap pattern and per-tap weight formula differ (sdGridSampleNearest2D: 1 tap, weight
        // 1; sdGridSampleBilinear2D: 4 taps, linear weight; sdGridSampleBicubic2D: 16 taps, Keys cubic
        // weight, see keysCubicWeightAndDeriv below). The resolved integer tap index is piecewise
        // constant in the continuous coordinate a.e. regardless of padding mode (floor/round only
        // change value at measure-zero crossings), so dGrid is, for every mode and every padding mode,
        // exactly the sum over taps of (the other axis's weight) times (this axis's weight derivative)
        // times (the masked gathered value) -- padding mode only changes which value/mask each tap
        // contributes, never this structure. NEAREST's single tap has weight 1 (derivative 0), so
        // dGrid is always exactly zero there, the same a.e. convention as Rint/Round elsewhere in this
        // codebase.
        SDVariable input = arg(0);
        SDVariable gridVar = arg(1);
        DataType gridDtype = gridVar.dataType();
        DataType inDtype = input.dataType();

        // n/inH/inW/ho/wo are read dynamically (sizeAt), never via getShape(): input/gridVar are genuine
        // activations in general, and SDVariable.getShape() returns null unconditionally for VariableType.
        // ARRAY. inH==0/inW==0 (an empty image) is treated as already-degenerate upstream, same as every
        // other formula here that assumes a non-empty input; it is not specially guarded. Every
        // coordinate/weight below is built in gridDtype (the grid's own dtype), never a hardcoded
        // DOUBLE, and cast to inDtype only where it must combine with an input/output-dtype tensor.
        SDVariable nV = sameDiff.sizeAt(input, 0).castTo(DataType.INT64);
        SDVariable inHV = sameDiff.sizeAt(input, 2).castTo(DataType.INT64);
        SDVariable inWV = sameDiff.sizeAt(input, 3).castTo(DataType.INT64);
        SDVariable hoV = sameDiff.sizeAt(gridVar, 1).castTo(DataType.INT64);
        SDVariable woV = sameDiff.sizeAt(gridVar, 2).castTo(DataType.INT64);
        SDVariable inHF = inHV.castTo(gridDtype);
        SDVariable inWF = inWV.castTo(gridDtype);
        SDVariable nhwShape = sameDiff.concat(0, nV.reshape(1), hoV.reshape(1), woV.reshape(1));
        SDVariable nhw1Shape = sameDiff.concat(0, nhwShape, sameDiff.constant(Nd4j.createFromArray(1L)));

        SDVariable dIxDgx = alignCorners ? inWF.sub(1.0).div(2.0) : inWF.div(2.0);
        SDVariable dIyDgy = alignCorners ? inHF.sub(1.0).div(2.0) : inHF.div(2.0);

        SDVariable gx = gridVar.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(0)).reshape(nhwShape);
        SDVariable gy = gridVar.get(SDIndex.all(), SDIndex.all(), SDIndex.all(), SDIndex.point(1)).reshape(nhwShape);
        SDVariable ix = alignCorners
                ? gx.add(1.0).mul(dIxDgx)
                : gx.add(1.0).mul(inWF).sub(1.0).mul(0.5);
        SDVariable iy = alignCorners
                ? gy.add(1.0).mul(dIyDgy)
                : gy.add(1.0).mul(inHF).sub(1.0).mul(0.5);

        SDVariable batchIdxVec = sameDiff.range(sameDiff.constant(Nd4j.scalar(gridDtype, 0.0)),
                nV.castTo(gridDtype), sameDiff.constant(Nd4j.scalar(gridDtype, 1.0)), gridDtype);
        SDVariable zeroCanvas = gx.mul(sameDiff.constant(Nd4j.scalar(gridDtype, 0.0)));
        SDVariable batchIdxConst = batchIdxVec.reshape(-1, 1, 1).add(zeroCanvas).castTo(DataType.INT32);

        SDVariable inputNHWC = input.permute(0, 2, 3, 1);
        SDVariable dOutNHWC = grad.get(0).permute(0, 2, 3, 1);

        SDVariable dInputNHWC;
        SDVariable dGrid;

        if (mode == Mode.NEAREST) {
            SDVariable pyR = sameDiff.math().round(iy);
            SDVariable pxR = sameDiff.math().round(ix);
            SDVariable[] ry = resolveAxis(pyR, inHF, gridDtype);
            SDVariable[] rx = resolveAxis(pxR, inWF, gridDtype);
            SDVariable mask = ry[1].mul(rx[1]).castTo(inDtype).reshape(nhw1Shape);
            SDVariable indices = sameDiff.stack(3, batchIdxConst, ry[0], rx[0]);
            SDVariable contrib = dOutNHWC.mul(mask);
            dInputNHWC = sameDiff.scatterNdAdd(sameDiff.zerosLike(inputNHWC), indices, contrib);
            dGrid = sameDiff.zerosLike(gridVar);
        } else {
            SDVariable y0f = sameDiff.math().floor(iy);
            SDVariable x0f = sameDiff.math().floor(ix);
            SDVariable fy = iy.sub(y0f);
            SDVariable fx = ix.sub(x0f);

            // BILINEAR taps at offset 0/1 from floor; BICUBIC taps at offset -1..2 (Keys' 4x4 window).
            int[] offsets = (mode == Mode.BILINEAR) ? new int[]{0, 1} : new int[]{-1, 0, 1, 2};
            int nTap = offsets.length;

            SDVariable[] wy = new SDVariable[nTap];
            SDVariable[] dwy = new SDVariable[nTap];
            SDVariable[] wx = new SDVariable[nTap];
            SDVariable[] dwx = new SDVariable[nTap];
            SDVariable[] ryIdx = new SDVariable[nTap];
            SDVariable[] ryMask = new SDVariable[nTap];
            SDVariable[] rxIdx = new SDVariable[nTap];
            SDVariable[] rxMask = new SDVariable[nTap];

            for (int t = 0; t < nTap; t++) {
                int k = offsets[t];
                if (mode == Mode.BILINEAR) {
                    // wy0=1-fy (d/dfy=-1), wy1=fy (d/dfy=+1); same for wx. iy=y0f+fy with y0f locally
                    // constant a.e., so d/d(iy) == d/d(fy).
                    wy[t] = (k == 0) ? fy.rsub(1.0) : fy;
                    dwy[t] = sameDiff.constant(Nd4j.scalar(gridDtype, k == 0 ? -1.0 : 1.0));
                    wx[t] = (k == 0) ? fx.rsub(1.0) : fx;
                    dwx[t] = sameDiff.constant(Nd4j.scalar(gridDtype, k == 0 ? -1.0 : 1.0));
                } else {
                    // wy[k] = sdKeysCubicWeight(k - fy); d(wy[k])/d(iy) = d/d(fy) = W'(k-fy) * (-1).
                    SDVariable[] wdY = keysCubicWeightAndDeriv(fy.rsub((double) k), gridDtype);
                    wy[t] = wdY[0];
                    dwy[t] = wdY[1].mul(-1.0);
                    SDVariable[] wdX = keysCubicWeightAndDeriv(fx.rsub((double) k), gridDtype);
                    wx[t] = wdX[0];
                    dwx[t] = wdX[1].mul(-1.0);
                }
                SDVariable py = y0f.add((double) k);
                SDVariable[] ry = resolveAxis(py, inHF, gridDtype);
                ryIdx[t] = ry[0];
                ryMask[t] = ry[1];
                SDVariable px = x0f.add((double) k);
                SDVariable[] rx = resolveAxis(px, inWF, gridDtype);
                rxIdx[t] = rx[0];
                rxMask[t] = rx[1];
            }

            SDVariable dInputAccum = sameDiff.zerosLike(inputNHWC);
            SDVariable dIx = null;
            SDVariable dIy = null;
            for (int ty = 0; ty < nTap; ty++) {
                for (int tx = 0; tx < nTap; tx++) {
                    SDVariable indices = sameDiff.stack(3, batchIdxConst, ryIdx[ty], rxIdx[tx]);
                    SDVariable maskTap = ryMask[ty].mul(rxMask[tx]).castTo(inDtype).reshape(nhw1Shape);
                    SDVariable gatheredTap = sameDiff.gatherNd(inputNHWC, indices).mul(maskTap);

                    SDVariable weight = wy[ty].mul(wx[tx]).castTo(inDtype).reshape(nhw1Shape);
                    SDVariable contrib = dOutNHWC.mul(weight).mul(maskTap);
                    dInputAccum = sameDiff.scatterNdAdd(dInputAccum, indices, contrib);

                    SDVariable termX = wy[ty].mul(dwx[tx]).castTo(inDtype).reshape(nhw1Shape).mul(gatheredTap);
                    SDVariable termY = dwy[ty].mul(wx[tx]).castTo(inDtype).reshape(nhw1Shape).mul(gatheredTap);
                    dIx = (dIx == null) ? termX : dIx.add(termX);
                    dIy = (dIy == null) ? termY : dIy.add(termY);
                }
            }
            dInputNHWC = dInputAccum;

            SDVariable dIxTotal = sameDiff.sum(dOutNHWC.mul(dIx), false, 3);
            SDVariable dIyTotal = sameDiff.sum(dOutNHWC.mul(dIy), false, 3);
            SDVariable dgx = dIxTotal.mul(dIxDgx.castTo(inDtype));
            SDVariable dgy = dIyTotal.mul(dIyDgy.castTo(inDtype));
            dGrid = sameDiff.stack(3, dgx, dgy).castTo(gridDtype);
        }

        SDVariable dInput = dInputNHWC.permute(0, 3, 1, 2);
        return Arrays.asList(dInput, dGrid);
    }

    /**
     * Resolves one axis of a candidate integer-valued coordinate (already offset by a tap) to a safe
     * INT32 gather/scatter index plus a contribution mask, matching SpatialSamplingPrimitives.h's
     * sdResolvePaddedIndex for all 3 PaddingMode values. ZEROS masks out-of-range taps to 0 (the
     * resolved/clamped index itself is unused whenever mask==0, exactly as sdResolvePaddedIndex's
     * caller contract requires); BORDER/REFLECTION are always in-range so mask==1 and the resolved
     * index is the real sampled position (clamped / reflected respectively).
     */
    private SDVariable[] resolveAxis(SDVariable pF, SDVariable extentF, DataType gridDtype) {
        SDVariable zero = sameDiff.constant(Nd4j.scalar(gridDtype, 0.0));
        SDVariable one = sameDiff.constant(Nd4j.scalar(gridDtype, 1.0));
        SDVariable extentMinus1 = extentF.sub(one);
        SDVariable resolvedF;
        SDVariable mask;
        switch (paddingMode) {
            case BORDER:
                resolvedF = sameDiff.math().max(sameDiff.math().min(pF, extentMinus1), zero);
                mask = sameDiff.onesLike(pF);
                break;
            case REFLECTION: {
                SDVariable period = alignCorners ? extentMinus1.mul(2.0) : extentF.mul(2.0);
                SDVariable iMod = sameDiff.math().floorMod(pF, period);
                SDVariable inRange = sameDiff.lt(iMod, extentF).castTo(gridDtype);
                SDVariable reflected = alignCorners ? period.sub(iMod) : period.sub(iMod).sub(one);
                resolvedF = iMod.mul(inRange).add(reflected.mul(inRange.rsub(1.0)));
                mask = sameDiff.onesLike(pF);
                break;
            }
            case ZEROS:
            default: {
                SDVariable inRange = sameDiff.gte(pF, zero).castTo(gridDtype)
                        .mul(sameDiff.lt(pF, extentF).castTo(gridDtype));
                resolvedF = sameDiff.math().max(sameDiff.math().min(pF, extentMinus1), zero);
                mask = inRange;
                break;
            }
        }
        return new SDVariable[]{resolvedF.castTo(DataType.INT32), mask};
    }

    /**
     * Keys cubic convolution weight and its derivative w.r.t. u (same Horner form and a=-0.5
     * coefficient as SpatialSamplingPrimitives.h's sdKeysCubicWeight, differentiated analytically:
     * dW/du = sign(u) * f'(|u|), continuous through the s==1 piece boundary and zero at/after s==2).
     */
    private SDVariable[] keysCubicWeightAndDeriv(SDVariable u, DataType gridDtype) {
        SDVariable one = sameDiff.constant(Nd4j.scalar(gridDtype, 1.0));
        SDVariable two = sameDiff.constant(Nd4j.scalar(gridDtype, 2.0));
        SDVariable a = sameDiff.constant(Nd4j.scalar(gridDtype, GRIDSAMPLE_BICUBIC_A));
        SDVariable s = sameDiff.math().abs(u);

        SDVariable isAtLeastOne = sameDiff.gte(s, one).castTo(gridDtype);
        SDVariable isFar = sameDiff.gte(s, two).castTo(gridDtype);
        SDVariable isMid = isAtLeastOne.mul(isFar.rsub(1.0));
        SDVariable isNear = isAtLeastOne.rsub(1.0);

        SDVariable vMid = a.mul(s).sub(a.mul(5.0)).mul(s).add(a.mul(8.0));
        SDVariable wMid = vMid.mul(s).sub(a.mul(4.0));
        SDVariable wNear = a.add(2.0).mul(s).sub(a.add(3.0)).mul(s).mul(s).add(1.0);
        SDVariable weight = wNear.mul(isNear).add(wMid.mul(isMid));

        SDVariable dNear = a.add(2.0).mul(3.0).mul(s).sub(a.add(3.0).mul(2.0)).mul(s);
        SDVariable dMid = a.mul(3.0).mul(s).sub(a.mul(10.0)).mul(s).add(a.mul(8.0));
        SDVariable derivAbs = dNear.mul(isNear).add(dMid.mul(isMid));
        SDVariable deriv = sameDiff.math().sign(u).mul(derivAbs);

        return new SDVariable[]{weight, deriv};
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 2,
                "Expected 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
