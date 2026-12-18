/* SPDX-License-Identifier: Apache-2.0 */
package org.nd4j.linalg.api.ops.impl.transforms.custom;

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
 * ModelOpt FP8 inference linear: X[...,K] times FLOAT8 E4M3 W[N,K] transposed.
 * X is any numeric type (float, FP8 or integer). The third input is weightScale and
 * the fourth is inputScale: both positive finite FLOAT rank-zero dequantization
 * scales. Activations are quantized using saturated E4M3 round-to-nearest-even
 * of X/inputScale. Products of (quantized X * inputScale) and (W * weightScale)
 * accumulate in X's compute type (FP32; FP64 for DOUBLE). Output [...,N] has
 * X's dtype, or FLOAT when requested; an integer output is the saturating store
 * (truncated toward zero, clamped to the type's range, NaN to 0), an FP8 output
 * the FP8 type's round to nearest even (E4M3 saturates to +-448, E5M2 overflows
 * to infinity).
 * Native validation owns shapes, scale values and output alias rejection.
 */
public class ModelOptFp8Linear extends DynamicCustomOp {
    public ModelOptFp8Linear() {
        // Serialization restores inputs and IArgs, which are the source of truth.
    }

    public ModelOptFp8Linear(SameDiff sd, SDVariable x, SDVariable w,
                            SDVariable scale, SDVariable secondScale, boolean floatOutput) {
        super(null, sd, new SDVariable[]{x, w, scale, secondScale});
        addIArgument(floatOutput ? 1 : 0);
    }

    /** Weight-only FP8 (W8A16/W8A32): unquantized X[...,K], FLOAT8 E4M3 W[N,K],
     *  per-tensor ([], [1], [1,1]) or per-channel ([N], [N,1]) FLOAT weightScale. */
    public ModelOptFp8Linear(SameDiff sd, SDVariable x, SDVariable w,
                            SDVariable weightScale, boolean floatOutput) {
        super(null, sd, new SDVariable[]{x, w, weightScale});
        addIArgument(floatOutput ? 1 : 0, 1);
    }

    public ModelOptFp8Linear(INDArray x, INDArray w, INDArray scale,
                            INDArray secondScale, boolean floatOutput) {
        super(null, new INDArray[]{x, w, scale, secondScale}, null);
        addIArgument(floatOutput ? 1 : 0);
    }

    /** Eager weight-only FP8 (W8A16/W8A32). */
    public ModelOptFp8Linear(INDArray x, INDArray w, INDArray weightScale, boolean floatOutput) {
        super(null, new INDArray[]{x, w, weightScale}, null);
        addIArgument(floatOutput ? 1 : 0, 1);
    }

    @Override
    public String opName() {
        return "modelopt_fp8_linear";
    }

    @Override
    public int getNumOutputs() {
        return 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkArgument(inputDataTypes != null && (inputDataTypes.size() == 3 || inputDataTypes.size() == 4),
                "ModelOptFp8Linear requires three (weight-only) or four (W8A8) input dtypes");
        boolean weightOnly = inputDataTypes.size() == 3;
        DataType x = inputDataTypes.get(0);
        Preconditions.checkArgument(x.isNumerical(), "ModelOptFp8Linear activation must be numeric, got %s", x);
        if (weightOnly) {
            Preconditions.checkArgument(inputDataTypes.get(1) == DataType.FLOAT8
                            && inputDataTypes.get(2) == DataType.FLOAT,
                    "ModelOptFp8Linear weight-only requires FLOAT8 weights and FLOAT weightScale");
            Preconditions.checkArgument(iArguments.size() == 2
                            && (iArguments.get(0) == 0 || iArguments.get(0) == 1)
                            && iArguments.get(1) == 1,
                    "ModelOptFp8Linear weight-only requires IArgs {floatOutput(0|1), 1}");
        } else {
            Preconditions.checkArgument(inputDataTypes.get(1) == DataType.FLOAT8
                            && inputDataTypes.get(2) == DataType.FLOAT && inputDataTypes.get(3) == DataType.FLOAT,
                    "ModelOptFp8Linear requires FLOAT8 weights and FLOAT scales");
            Preconditions.checkArgument(iArguments.size() == 1 && (iArguments.get(0) == 0 || iArguments.get(0) == 1),
                    "ModelOptFp8Linear requires one floatOutput IArg (0 or 1)");
        }
        return Collections.singletonList(iArguments.get(0) == 1 ? DataType.FLOAT : x);
    }

    /**
     * No modelopt_fp8_linear_bp exists, but the weights are frozen (not trainable), exactly as with
     * GgmlQMatMulBp: dActivations = gradOut @ dequant(W), with the weight bytes' own gradient zero (they are
     * discrete storage, like GGML's packed weights). helpers/modelopt_linear.h {@code ModelOptFp8::weight()}:
     * {@code dequant(W)[n,k] = W[n,k] * weightScale} -- a plain elementwise scale with NO rounding between
     * weightScale and the output, so (unlike the activation path below) weightScale's gradient needs no
     * straight-through approximation at all: it is the ordinary calculus gradient of a linear layer's weight,
     * {@code dL/d(weightScale) = sum_{n,k} dL/d(dequantW)[n,k] * wUnscaled[n,k]}, where
     * {@code dL/d(dequantW) = gradOut2d^T @ x2d} is the same [N,K] accumulation a trainable {@code Linear}
     * layer would compute for its own weight. Forward computes
     * {@code out[...,N] = fakeQuantize(X,inputScale)[...,K] @ dequant(W)[N,K]^T}, so by the matmul adjoint,
     * {@code dX[...,K] = gradOut[...,N] @ dequant(W)[N,K]} (no transpose -- the transpose was already
     * consumed by the forward). inputScale's own gradient stays zero: {@code modelOptFakeQuantize(x,s) =
     * Q(x/s)*s} (modelopt_linear.h) is a quantize/dequantize round trip through a rounding function, and this
     * op's forward comment above documents the standard straight-through-estimator convention of treating
     * that round trip as the identity function of x for gradient purposes ({@code dX} already assumes
     * {@code fakeQuantize(X,inputScale) == X}, independent of inputScale) -- consistent with the native
     * header's own description of inputScale as a "static input scale" (modelopt_linear.h:174-175), i.e. a
     * calibration constant, not a trained parameter. Weight extents and the input reshape are
     * resolved symbolically, including weights supplied as intermediate graph values.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        boolean weightOnly = args().length == 3;
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable weightScale = arg(2);
        SDVariable gradOut = gradients.get(0);

        SDVariable nOut = sameDiff.sizeAt(w, 0);
        SDVariable k = sameDiff.sizeAt(w, 1);
        SDVariable inferred = sameDiff.constant(-1L);

        SDVariable wUnscaled = w.castTo(x.dataType());
        SDVariable weightScaleCast = weightScale.dataType() == x.dataType()
                ? weightScale : weightScale.castTo(x.dataType());
        long[] wsShape = weightScale.getShape();
        boolean perChannel = wsShape != null && ((wsShape.length == 1 && wsShape[0] > 1)
                || (wsShape.length == 2 && wsShape[0] > 1));
        SDVariable weightScaleBcast = (perChannel && wsShape.length == 1)
                ? weightScaleCast.reshape(-1, 1) : weightScaleCast;
        SDVariable gradOutCast = gradOut.dataType() == x.dataType()
                ? gradOut : gradOut.castTo(x.dataType());
        SDVariable dequantW = wUnscaled.mul(weightScaleBcast);
        SDVariable x2d = x.reshape(sameDiff.stack(0, inferred, k));
        SDVariable gradOut2d = gradOutCast.reshape(sameDiff.stack(0, inferred, nOut));
        SDVariable dX2d = gradOut2d.mmul(dequantW);
        SDVariable dX = dX2d.reshape(sameDiff.shape(x));

        SDVariable dDequantW = gradOut2d.permute(1, 0).mmul(x2d);
        SDVariable dScaleElem = dDequantW.mul(wUnscaled);
        SDVariable dWeightScale = perChannel
                ? dScaleElem.sum(true, 1).reshape(sameDiff.shape(weightScale))
                : dScaleElem.sum().reshape(sameDiff.shape(weightScale));
        if (dWeightScale.dataType() != weightScale.dataType()) {
            dWeightScale = dWeightScale.castTo(weightScale.dataType());
        }
        if (weightOnly) {
            return Arrays.asList(dX, sameDiff.zerosLike(w), dWeightScale);
        }
        SDVariable inputScale = arg(3);
        return Arrays.asList(dX, sameDiff.zerosLike(w), dWeightScale, sameDiff.zerosLike(inputScale));
    }
}
