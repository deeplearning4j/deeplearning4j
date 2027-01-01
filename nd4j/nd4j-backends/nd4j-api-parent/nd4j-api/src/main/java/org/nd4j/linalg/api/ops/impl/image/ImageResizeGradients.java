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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.CoordinateTransformationMode;
import org.nd4j.enums.NearestMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Shared per-axis gradient weight-matrix construction for ImageResize, ResizeBicubic and ResizeImages,
 * grounded in libnd4j/include/ops/declarable/helpers/image_resize.h and its cpu/image_resize.cpp. Every
 * builder here returns a dense, row-stochastic [outSize x inSize] weight matrix (never a sparse
 * gather/scatter), and {@link #applySeparableWeights} contracts gradOut against two such matrices
 * (H then W) using only mul/sum/div/reshape. This is deliberate: GatherBp (used by ResizeBilinear and
 * ResizeNearestNeighbor's own doDiff) has no doDiff of its own ("backward primitive"), which blocks
 * second-order differentiation; mul/sum/div/reshape all do, so a dense weight matrix is the only one of
 * the two patterns that supports grad-of-grad.
 */
final class ImageResizeGradients {

    private ImageResizeGradients() {
    }

    enum WindowKernel {TRIANGLE, GAUSSIAN, LANCZOS3, LANCZOS5, MITCHELL, KEYS_CUBIC}

    /**
     * The image (or its output gradient) as NHWC. Every resize op accepts an NHWC (rank 4) or HWC (rank 3)
     * image (image_resize.cpp, resize_linear.cpp, resize_neighbor.cpp, resize_bicubic.cpp, resize_area.cpp:
     * inRank == 4 || inRank == 3), so each doDiff reads H/W/C from the end and folds every leading axis
     * into one batch axis (-1: the batch for NHWC, 1 for HWC). The per-axis weights and contractions then
     * run on one layout, and the gradient is reshaped back to the input's own shape.
     */
    static SDVariable asNhwc(SameDiff sd, SDVariable image) {
        SDVariable shape = sd.concat(0,
                sd.constant(Nd4j.createFromArray(-1L)),
                sd.sizeAt(image, -3).castTo(DataType.INT64).reshape(1),
                sd.sizeAt(image, -2).castTo(DataType.INT64).reshape(1),
                sd.sizeAt(image, -1).castTo(DataType.INT64).reshape(1));
        return image.reshape(shape);
    }

    /** image_resize.h ImageResizerStateCommon::calculateResizeScale. outSizeF is a graph value (not a Java
     * int) so this also covers resize_images' preserveAspectRatio, whose actual width is only known from
     * the native shape function at runtime. */
    static SDVariable axisScale(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF, boolean alignCorners) {
        SDVariable plain = inSizeF.div(outSizeF);
        if (!alignCorners) {
            return plain;
        }
        // Where has no doDiff, so blend arithmetically (as windowKernelValue's MITCHELL/KEYS_CUBIC
        // branches already do) rather than select. The aligned branch divides by outSizeF-1, so clamp
        // that denominator away from zero first (same clamp-before-divide idiom as the LANCZOS kernel's
        // safeS below) -- otherwise the masked-out 0/0 would poison the blend via 0*NaN=NaN.
        SDVariable useAligned = outSizeF.gt(1.0).castTo(DataType.DOUBLE);
        SDVariable safeDenom = sd.math().max(outSizeF.sub(1.0), sd.constant(1.0).castTo(DataType.DOUBLE));
        SDVariable aligned = inSizeF.sub(1.0).div(safeDenom);
        return aligned.mul(useAligned).add(plain.mul(useAligned.mul(-1.0).add(1.0)));
    }

    /** image_resize.h legacy_scaler/HalfPixelScaler/HalfPixelScalerNN/PyTorchHalfPixelScaler, vectorized over outIdxF. */
    static SDVariable axisPosition(SDVariable outIdxF, SDVariable scale, CoordinateTransformationMode coorMode) {
        return axisPosition(outIdxF, scale, null, coorMode);
    }

    static SDVariable axisPosition(SDVariable outIdxF, SDVariable scale, SDVariable outSizeF,
                                   CoordinateTransformationMode coorMode) {
        switch (coorMode) {
            case HALF_PIXEL:
                return outIdxF.add(0.5).mul(scale).sub(0.5);
            case PYTORCH_HALF_PIXEL: {
                SDVariable hp = outIdxF.add(0.5).mul(scale).sub(0.5);
                if (outSizeF == null) {
                    return hp;
                }
                SDVariable multi = outSizeF.gt(1.0).castTo(DataType.DOUBLE);
                return hp.mul(multi);
            }
            case HALF_PIXEL_NN:
                return outIdxF.add(0.5).mul(scale);
            default:
                return outIdxF.mul(scale);
        }
    }

    private static SDVariable axisRange(SameDiff sd, SDVariable sizeF, boolean column) {
        SDVariable idx = sd.range(sd.constant(0.0), sizeF, sd.constant(1.0), DataType.DOUBLE);
        return column ? idx.reshape(-1, 1) : idx.reshape(1, -1);
    }

    private static SDVariable zero(SameDiff sd) {
        return sd.constant(0.0).castTo(DataType.DOUBLE);
    }

    /**
     * resize_neighbor.cpp / image_resize.h resizeNearestAxisIndex, generalized over coorMode and
     * nearestMode and expressed as a one-hot [outSize x inSize] matrix (eq-comparison, not GatherBp) so
     * it stays twice-differentiable. ROUND_PREFER_CEIL = floor(x+0.5) and ROUND_PREFER_FLOOR = ceil(x-0.5)
     * are exact closed forms of platformmath.h's p_round_prefer_ceil/floor on the domain reached here
     * (verified against the final clamp to [0, inSize-1], which absorbs the only place the two
     * formulations could otherwise disagree).
     */
    static SDVariable nearestAxisWeights(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF, boolean alignCorners,
                                          CoordinateTransformationMode coorMode, NearestMode nearestMode) {
        SDVariable scale = axisScale(sd, inSizeF, outSizeF, alignCorners);
        SDVariable outIdx = axisRange(sd, outSizeF, true);
        SDVariable pos = axisPosition(outIdx, scale, outSizeF, coorMode);
        SDVariable rounded;
        switch (nearestMode) {
            case CEIL:
                rounded = sd.math().ceil(pos);
                break;
            case ROUND_PREFER_FLOOR:
                rounded = sd.math().ceil(pos.sub(0.5));
                break;
            case ROUND_PREFER_CEIL:
                rounded = sd.math().floor(pos.add(0.5));
                break;
            default:
                rounded = sd.math().floor(pos);
                break;
        }
        SDVariable idx = sd.math().max(sd.math().min(rounded, inSizeF.sub(1.0)), zero(sd));
        SDVariable inIdx = axisRange(sd, inSizeF, false);
        return idx.eq(inIdx).castTo(DataType.DOUBLE);
    }

    /**
     * image_resize.h computeBilinearAxisTap (classic 2-tap), expressed as a dense one/two-hot matrix.
     * Matches ResizeBilinear.doDiff's own alignCorners-overrides-halfPixelCenters ternary exactly (used
     * by ResizeImages, which always calls with halfPixelCenters=false per resizeImagesFunctor).
     */
    static SDVariable bilinearAxisWeights(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF, boolean alignCorners,
                                           boolean halfPixelCenters) {
        SDVariable scale = axisScale(sd, inSizeF, outSizeF, alignCorners);
        SDVariable outIdx = axisRange(sd, outSizeF, true);
        SDVariable pos = alignCorners ? outIdx.mul(scale)
                : (halfPixelCenters ? axisPosition(outIdx, scale, CoordinateTransformationMode.HALF_PIXEL)
                : outIdx.mul(scale));
        SDVariable posFloor = sd.math().floor(pos);
        SDVariable bottom = sd.math().max(posFloor, zero(sd));
        SDVariable top = sd.math().min(sd.math().ceil(pos), inSizeF.sub(1.0));
        SDVariable frac = pos.sub(posFloor);
        SDVariable oneMinusFrac = frac.mul(-1.0).add(1.0);
        SDVariable inIdx = axisRange(sd, inSizeF, false);
        SDVariable isBottom = bottom.eq(inIdx).castTo(DataType.DOUBLE);
        SDVariable isTop = top.eq(inIdx).castTo(DataType.DOUBLE);
        return isBottom.mul(oneMinusFrac).add(isTop.mul(frac));
    }

    /** image_resize.h resizeAreaAxisSpan/resizeArea, ported from ResizeArea.doDiff's own
     * areaAxisWeightsDynamic with outSizeF generalized to a graph value. */
    static SDVariable areaAxisWeights(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF, boolean alignCorners) {
        SDVariable scale = axisScale(sd, inSizeF, outSizeF, alignCorners);
        SDVariable posIdx = axisRange(sd, outSizeF, true);
        SDVariable coordStart = posIdx.mul(scale);
        SDVariable coordEnd = posIdx.add(1.0).mul(scale);
        SDVariable iIdx = axisRange(sd, inSizeF, false);
        SDVariable left = sd.math().max(iIdx, coordStart);
        SDVariable right = sd.math().min(iIdx.add(1.0), coordEnd);
        SDVariable overlap = sd.math().max(right.sub(left), zero(sd));
        SDVariable rowSum = sd.sum(overlap, true, 1);
        SDVariable safeRowSum = sd.math().max(rowSum, sd.constant(1e-10).castTo(DataType.DOUBLE));
        return overlap.div(safeRowSum);
    }

    /**
     * image_resize.h getWeightsAndIndices (classic 4-tap Keys-cubic convolution), expressed as a dense
     * four-hot matrix. Reproduces the 1024-entry coeffs_table quantization of the fractional offset
     * (kTableSize) so analytic weights match the native forward's actual (quantized, not continuous)
     * values; on the domain reached here (delta in [0,1), taps at delta+{-1,0,1,2} relative to the
     * sample) calc_less1pt0/calc_less2pt0 agree at every shared boundary (algebraically both are exactly
     * 0 at |s|=1 regardless of coefficient), so no |s|&gt;=1/|s|&gt;=2 branch is needed -- see
     * bicubicAxisWeights' four weight expressions below, each evaluated unconditionally in its own
     * branch's native domain.
     */
    static SDVariable bicubicAxisWeights(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF, boolean alignCorners,
                                          CoordinateTransformationMode coorMode, boolean excludeOutside,
                                          double coefficient) {
        SDVariable scale = axisScale(sd, inSizeF, outSizeF, alignCorners);
        SDVariable outIdx = axisRange(sd, outSizeF, true);
        SDVariable pos = axisPosition(outIdx, scale, outSizeF, coorMode);
        SDVariable inLoc = sd.math().floor(pos);
        SDVariable delta = pos.sub(inLoc);
        SDVariable quantDelta = sd.math().round(delta.mul(1024.0)).div(1024.0);

        SDVariable p0 = inLoc.sub(1.0);
        SDVariable p1 = inLoc;
        SDVariable p2 = inLoc.add(1.0);
        SDVariable p3 = inLoc.add(2.0);
        SDVariable maxIdx = inSizeF.sub(1.0);
        SDVariable idx0 = sd.math().max(sd.math().min(p0, maxIdx), zero(sd));
        SDVariable idx1 = sd.math().max(sd.math().min(p1, maxIdx), zero(sd));
        SDVariable idx2 = sd.math().max(sd.math().min(p2, maxIdx), zero(sd));
        SDVariable idx3 = sd.math().max(sd.math().min(p3, maxIdx), zero(sd));

        SDVariable w0 = keysCubicOuter(quantDelta.add(1.0), coefficient);
        SDVariable w1 = keysCubicInner(quantDelta, coefficient);
        SDVariable w2 = keysCubicInner(sd.constant(1.0).castTo(DataType.DOUBLE).sub(quantDelta), coefficient);
        SDVariable w3 = keysCubicOuter(sd.constant(2.0).castTo(DataType.DOUBLE).sub(quantDelta), coefficient);

        if (excludeOutside) {
            SDVariable m0 = idx0.eq(p0).castTo(DataType.DOUBLE);
            SDVariable m1 = idx1.eq(p1).castTo(DataType.DOUBLE);
            SDVariable m2 = idx2.eq(p2).castTo(DataType.DOUBLE);
            SDVariable m3 = idx3.eq(p3).castTo(DataType.DOUBLE);
            w0 = w0.mul(m0);
            w1 = w1.mul(m1);
            w2 = w2.mul(m2);
            w3 = w3.mul(m3);
            SDVariable sum = w0.add(w1).add(w2).add(w3);
            SDVariable safeSum = sd.math().max(sum, sd.constant(1e-10).castTo(DataType.DOUBLE));
            w0 = w0.div(safeSum);
            w1 = w1.div(safeSum);
            w2 = w2.div(safeSum);
            w3 = w3.div(safeSum);
        }

        SDVariable inIdx = axisRange(sd, inSizeF, false);
        SDVariable weight = idx0.eq(inIdx).castTo(DataType.DOUBLE).mul(w0);
        weight = weight.add(idx1.eq(inIdx).castTo(DataType.DOUBLE).mul(w1));
        weight = weight.add(idx2.eq(inIdx).castTo(DataType.DOUBLE).mul(w2));
        weight = weight.add(idx3.eq(inIdx).castTo(DataType.DOUBLE).mul(w3));
        return weight;
    }

    /** KeysCubicKernelFunc::calc_less1pt0, s in [0,1) on the domain this is called from. */
    private static SDVariable keysCubicInner(SDVariable s, double coef) {
        SDVariable v = s.mul(coef + 2.0).sub(coef + 3.0);
        return v.mul(s).mul(s).add(1.0);
    }

    /** KeysCubicKernelFunc::calc_less2pt0, s in [1,2] on the domain this is called from. */
    private static SDVariable keysCubicOuter(SDVariable s, double coef) {
        SDVariable v = s.mul(coef).sub(5.0 * coef);
        v = v.mul(s).add(8.0 * coef);
        return v.mul(s).sub(4.0 * coef);
    }

    /**
     * image_resize.h computeSpans, used (only via image_resize, never resize_images/resize_bicubic) for
     * ResizeBilinear(always)/ResizeBicubic(antialias=true)/Gaussian/Lanczos3/Lanczos5/Mitchellcubic. No
     * alignCorners concept exists here (the native computeSpans caller never threads one through), and
     * kernelScale widens the kernel under antialias+downsampling exactly as the native helper does. Built
     * as a dense matrix directly (computeSpans' banded start/length bookkeeping is a performance device
     * for the native fixed-size buffer; the kernel functions already vanish outside their radius, so the
     * dense form is mathematically identical, just denser).
     */
    static SDVariable windowedKernelAxisWeights(SameDiff sd, SDVariable inSizeF, SDVariable outSizeF,
                                                 boolean antialias, WindowKernel kernel, double coefficient) {
        SDVariable scaleClassic = inSizeF.div(outSizeF);
        SDVariable outIdx = axisRange(sd, outSizeF, true);
        SDVariable inClassic = outIdx.add(0.5).mul(scaleClassic).sub(0.5);
        SDVariable kernelScale = antialias
                ? sd.math().max(scaleClassic, sd.constant(1.0).castTo(DataType.DOUBLE))
                : sd.constant(1.0).castTo(DataType.DOUBLE);
        SDVariable inIdx = axisRange(sd, inSizeF, false);
        SDVariable kernelPos = inIdx.sub(inClassic).div(kernelScale);
        SDVariable raw = windowKernelValue(sd, kernelPos, kernel, coefficient);
        SDVariable rowSum = sd.sum(raw, true, 1);
        SDVariable safeRowSum = sd.math().max(rowSum, sd.constant(1e-10).castTo(DataType.DOUBLE));
        return raw.div(safeRowSum);
    }

    private static SDVariable windowKernelValue(SameDiff sd, SDVariable s, WindowKernel kernel, double coefficient) {
        SDVariable absS = sd.math().abs(s);
        switch (kernel) {
            case TRIANGLE: {
                return sd.math().max(sd.constant(1.0).castTo(DataType.DOUBLE).sub(absS), zero(sd));
            }
            case GAUSSIAN: {
                double radius = 1.5;
                double sigma = radius / 3.0;
                SDVariable val = sd.math().exp(absS.mul(absS).mul(-1.0 / (2.0 * sigma * sigma)));
                return val.mul(absS.lt(radius).castTo(DataType.DOUBLE));
            }
            case LANCZOS3:
            case LANCZOS5: {
                double radius = kernel == WindowKernel.LANCZOS3 ? 3.0 : 5.0;
                // clamp away from the removable singularity at s=0 (true limit is 1); error is O(eps^2)
                SDVariable safeS = sd.math().max(absS, sd.constant(1e-6).castTo(DataType.DOUBLE));
                double pi = Math.PI;
                SDVariable sinc = sd.math().sin(safeS.mul(pi)).mul(sd.math().sin(safeS.mul(pi / radius)))
                        .div(safeS.mul(safeS).mul(pi * pi)).mul(radius);
                return sinc.mul(absS.lt(radius).castTo(DataType.DOUBLE));
            }
            case MITCHELL: {
                SDVariable less1 = absS.lt(1.0).castTo(DataType.DOUBLE);
                SDVariable outer = absS.mul(-7.0 / 18.0).add(2.0).mul(absS).sub(10.0 / 3.0).mul(absS).add(16.0 / 9.0);
                SDVariable inner = absS.mul(7.0 / 6.0).sub(2.0).mul(absS).mul(absS).add(8.0 / 9.0);
                SDVariable val = inner.mul(less1).add(outer.mul(less1.mul(-1.0).add(1.0)));
                return val.mul(absS.lt(2.0).castTo(DataType.DOUBLE));
            }
            case KEYS_CUBIC: {
                SDVariable less1 = absS.lt(1.0).castTo(DataType.DOUBLE);
                SDVariable inner = keysCubicInner(absS, coefficient);
                SDVariable outer = keysCubicOuter(absS, coefficient);
                SDVariable val = inner.mul(less1).add(outer.mul(less1.mul(-1.0).add(1.0)));
                return val.mul(absS.lt(2.0).castTo(DataType.DOUBLE));
            }
            default:
                throw new IllegalStateException("Unhandled window kernel: " + kernel);
        }
    }

    /**
     * Contracts gradOut [N,outH,outW,C] against separable per-axis weight matrices wH[outH,inH],
     * wW[outW,inW] into dIn [N,inH,inW,C], via the same two-step broadcast-multiply-then-sum used by
     * ResizeArea.doDiff -- generalized to read N/inH/C from {@code input} and outH/outW from {@code
     * gradOut} (rather than from a static Java int), so it is correct even when the forward's actual
     * output size was only resolved at runtime (resize_images' preserveAspectRatio).
     */
    static SDVariable applySeparableWeights(SameDiff sd, SDVariable input, SDVariable gradOut,
                                             SDVariable wH, SDVariable wW) {
        SDVariable nV = sd.sizeAt(input, 0).castTo(DataType.INT64);
        SDVariable inHV = sd.sizeAt(input, 1).castTo(DataType.INT64);
        SDVariable cV = sd.sizeAt(input, 3).castTo(DataType.INT64);
        SDVariable outHV = sd.sizeAt(gradOut, 1).castTo(DataType.INT64);
        SDVariable outWV = sd.sizeAt(gradOut, 2).castTo(DataType.INT64);

        SDVariable one = sd.constant(Nd4j.scalar(1L)).reshape(1);
        SDVariable negOne = sd.constant(Nd4j.scalar(-1L)).reshape(1);

        SDVariable gradOut5Shape = sd.concat(0, nV.reshape(1), outHV.reshape(1), one, outWV.reshape(1), cV.reshape(1));
        SDVariable gradOut5 = gradOut.reshape(gradOut5Shape);
        SDVariable wH5Shape = sd.concat(0, one, outHV.reshape(1), negOne, one, one);
        SDVariable wH5 = wH.castTo(gradOut.dataType()).reshape(wH5Shape);
        SDVariable tmp = sd.sum(gradOut5.mul(wH5), false, 1);

        SDVariable tmp5Shape = sd.concat(0, nV.reshape(1), inHV.reshape(1), outWV.reshape(1), one, cV.reshape(1));
        SDVariable tmp5 = tmp.reshape(tmp5Shape);
        SDVariable wW5Shape = sd.concat(0, one, one, outWV.reshape(1), negOne, one);
        SDVariable wW5 = wW.castTo(gradOut.dataType()).reshape(wW5Shape);
        return sd.sum(tmp5.mul(wW5), false, 2);
    }
}
