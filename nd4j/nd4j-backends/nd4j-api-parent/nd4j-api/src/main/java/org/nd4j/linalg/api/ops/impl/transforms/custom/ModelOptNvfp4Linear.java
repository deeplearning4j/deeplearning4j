/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.linalg.api.ops.impl.transforms.custom;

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
 * ModelOpt NVFP4 inference linear: X[...,K] times packed W[N,K/2] transposed.
 * X is any numeric type (float, FP8 or integer); W is UBYTE with the even K
 * element in the low nibble.
 * Block scales are FLOAT8 E4M3 [N,K/16], and the global scale is a positive
 * finite FLOAT rank-zero scalar. K must be divisible by 16. Dequantization
 * multiplies block/global scales in FP32, then E2M1 in FP32, then rounds the
 * weight to X's dtype (an integer or FP8 X's weights stay FP32); products
 * accumulate in X's compute type (FP32; FP64 for DOUBLE). The output is
 * [...,N], with X's dtype unless floatOutput requests FLOAT; an integer output
 * is the saturating store (truncated toward zero, clamped to the type's range,
 * NaN to 0), an FP8 output the FP8 type's round to nearest even (E4M3
 * saturates to +-448, E5M2 overflows to infinity).
 * Native validation owns shapes, scale values and output alias rejection.
 */
public class ModelOptNvfp4Linear extends DynamicCustomOp {
    public ModelOptNvfp4Linear() {
        // Serialization restores inputs and IArgs, which are the source of truth.
    }

    public ModelOptNvfp4Linear(SameDiff sd, SDVariable x, SDVariable w,
                              SDVariable scale, SDVariable secondScale, boolean floatOutput) {
        super(null, sd, new SDVariable[]{x, w, scale, secondScale});
        addIArgument(floatOutput ? 1 : 0);
    }

    public ModelOptNvfp4Linear(INDArray x, INDArray w, INDArray scale,
                              INDArray secondScale, boolean floatOutput) {
        super(null, new INDArray[]{x, w, scale, secondScale}, null);
        addIArgument(floatOutput ? 1 : 0);
    }

    @Override
    public String opName() {
        return "modelopt_nvfp4_linear";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && inputDataTypes.size() == 4,
                "ModelOptNvfp4Linear requires four input dtypes");
        DataType x = inputDataTypes.get(0);
        Preconditions.checkArgument(x.isNumerical(), "ModelOptNvfp4Linear activation must be numeric, got %s", x);
        Preconditions.checkArgument(inputDataTypes.get(1) == DataType.UBYTE
                        && inputDataTypes.get(2) == DataType.FLOAT8 && inputDataTypes.get(3) == DataType.FLOAT,
                "ModelOptNvfp4Linear requires UBYTE weights, FLOAT8 blocks and FLOAT global scale");
        Preconditions.checkArgument(iArguments.size() == 1 && (iArguments.get(0) == 0 || iArguments.get(0) == 1),
                "ModelOptNvfp4Linear requires one floatOutput IArg (0 or 1)");
        return Collections.singletonList(iArguments.get(0) == 1 ? DataType.FLOAT : x);
    }

    /**
     * No modelopt_nvfp4_linear_bp exists, but exactly as with GgmlQMatMulBp/ModelOptFp8Linear the
     * frozen weight is just dequantized and used as a constant matrix: dActivations = gradOut @
     * dequant(W), weight/scale gradients zero. Dequantization mirrors helpers/modelopt_linear.h
     * {@code ModelOptNvfp4::weight()} + types/float4.h {@code float4_e2m1::operator float()}: each
     * packed UBYTE holds two E2M1 nibbles (even k low, odd k high); a 4-bit E2M1 code's magnitude
     * (bits 0-2) maps to {0, 0.5, 1, 1.5, 2, 3, 4, 6} and the sign bit (bit 3) negates. That decode
     * is folded into two 256-entry byte-to-float tables (one per nibble position) so the dequant is a
     * composed {@code gather} instead of bitwise ops; each weight's block scale (FLOAT8, one per 16
     * elements along K) and the FLOAT32 global scale are then applied. All weight and scale
     * reshapes use symbolic extents, including weights supplied as intermediate graph values.
     *
     * <p>Unlike the packed nibble bytes (discrete storage -- zero gradient, like GGML's packed
     * weights), blockScale and globalScale are real-valued multiplicative factors with no rounding
     * between them and the output, so both need no straight-through approximation: {@code dequantW =
     * interleaved * blockScaleExpanded * globalScale} is an ordinary product of three continuous
     * factors, so by the product rule {@code dL/d(globalScale) = sum_{n,k} dDequantW[n,k] *
     * interleaved[n,k] * blockScaleExpanded[n,k]} and {@code dL/d(blockScale[n,blk]) = globalScale *
     * sum_{k in blk} dDequantW[n,k] * interleaved[n,k]}, where {@code dDequantW = gradOut2d^T @ x2d}
     * is the same [N,K] accumulation a trainable {@code Linear} layer would compute for its weight.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable blockScale = arg(2);
        SDVariable globalScale = arg(3);
        SDVariable gradOut = gradients.get(0);

        SDVariable nOut = sameDiff.sizeAt(w, 0);
        SDVariable k = sameDiff.sizeAt(w, 1).mul(2);
        SDVariable numBlocks = k.div(16);
        SDVariable matrixShape = sameDiff.stack(0, nOut, k);
        SDVariable inferred = sameDiff.constant(-1L);

        double[] magnitude = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        double[] lowTable = new double[256];
        double[] highTable = new double[256];
        for (int b = 0; b < 256; b++) {
            int lowCode = b & 0xF;
            int highCode = (b >> 4) & 0xF;
            lowTable[b] = (lowCode >= 8 ? -1.0 : 1.0) * magnitude[lowCode & 7];
            highTable[b] = (highCode >= 8 ? -1.0 : 1.0) * magnitude[highCode & 7];
        }
        SDVariable lowTableConst = sameDiff.constant(Nd4j.createFromArray(lowTable).castTo(x.dataType()));
        SDVariable highTableConst = sameDiff.constant(Nd4j.createFromArray(highTable).castTo(x.dataType()));

        SDVariable wBytes = w.castTo(DataType.INT32);
        SDVariable lowVals = sameDiff.gather(lowTableConst, wBytes, 0);
        SDVariable highVals = sameDiff.gather(highTableConst, wBytes, 0);
        SDVariable interleaved = sameDiff.stack(2, lowVals, highVals).reshape(matrixShape);

        SDVariable blockScale3d = blockScale.castTo(x.dataType())
                .reshape(sameDiff.stack(0, nOut, numBlocks, sameDiff.constant(1L)));
        SDVariable onesBlock = sameDiff.constant(Nd4j.ones(1, 1, 16).castTo(x.dataType()));
        SDVariable blockScaleExpanded = blockScale3d.mul(onesBlock).reshape(matrixShape);

        SDVariable dequantW = interleaved.mul(blockScaleExpanded).mul(globalScale);
        SDVariable x2d = x.reshape(sameDiff.stack(0, inferred, k));
        SDVariable gradOut2d = gradOut.reshape(sameDiff.stack(0, inferred, nOut));
        SDVariable dX2d = gradOut2d.mmul(dequantW);
        SDVariable dX = dX2d.reshape(sameDiff.shape(x));

        SDVariable dDequantW = gradOut2d.permute(1, 0).mmul(x2d);
        SDVariable dDequantWTimesInterleaved = dDequantW.mul(interleaved);
        SDVariable dGlobalScale = dDequantWTimesInterleaved.mul(blockScaleExpanded).sum().reshape(sameDiff.shape(globalScale));
        SDVariable dBlockScaleFloat = sameDiff.sum(dDequantWTimesInterleaved.reshape(
                sameDiff.stack(0, nOut, numBlocks, sameDiff.constant(16L))), false, 2).mul(globalScale);
        // The gradient keeps the type it was computed in. blockScale's own FLOAT8 holds three fraction bits: cast
        // to it, a gradient of -0.2331 and one of -0.2350 both become -0.234375
        SDVariable dBlockScale = dBlockScaleFloat.reshape(sameDiff.shape(blockScale));
        return Arrays.asList(dX, sameDiff.zerosLike(w), dBlockScale, dGlobalScale);
    }
}
